"""
Ad Detection in Video via CLIP Embedding Similarity
----------------------------------------------------
Scans an MP4 video and reports every time interval where the ad template
appears in the two known ad quadrants (last row, col 1 and col 4 of a 4×4
grid).

Performance design:
  1. PyAV sequential decode — avoids H264 random-seek overhead entirely.
  2. Exact quadrant targeting — sliding window only inside the 2 known ad cells.
  3. Pixel pre-filter — skip GPU entirely for uniform/blank quadrants (cheap std check).
  4. Single contiguous H2D transfer per batch via non_blocking=True.
  5. All F.interpolate + normalization on the GPU inside flush_batch.
  6. torch.autocast fp16 for ViT inference — ~2× faster on tensor cores.
  7. torch.compile — fuses ViT attention layers into single kernels.

Usage:
    python detect_video.py --video last20.mp4 --checkpoint ~/clip_weights/ViT-B-32.pt
    python detect_video.py --video last20.mp4 --checkpoint ~/clip_weights/ViT-B-32.pt \
        --sample-fps 2 --output-csv results.csv --results-dir results
"""

import argparse
import csv
import os
import queue
import sys
import threading
from pathlib import Path

import av
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

from detect_ad import embed_image, load_clip_model, CLIP_MEAN, CLIP_STD


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(
        description="Detect ad template appearances in a video via CLIP"
    )
    p.add_argument("--video",         required=True,
                   help="Path to the input MP4 video")
    p.add_argument("--template",      default="Screenshot 2026-04-08 223300.jpg",
                   help="Path to the ad template image")
    p.add_argument("--checkpoint",    default=str(Path("~/clip_weights/ViT-B-32.pt").expanduser()),
                   help="Path to local model weights (.pt or .safetensors)")
    p.add_argument("--model",         default="ViT-B-32")
    p.add_argument("--pretrained",    default="openai")
    p.add_argument("--threshold",     type=float, default=0.75,
                   help="Cosine similarity threshold (default: 0.70)")
    p.add_argument("--scales",        type=float, nargs="+", default=[0.75, 1.0, 1.25, 1.5],
                   help="Scale multipliers applied to template size for sliding window")
    p.add_argument("--stride-factor", type=float, default=0.5,
                   help="Stride as fraction of patch size (default: 0.5)")
    p.add_argument("--sample-fps",    type=float, default=1.0,
                   help="Frames per second to sample (default: 1.0)")
    p.add_argument("--batch-size",    type=int,   default=2048,
                   help="Patches accumulated across frames per GPU call (default: 2048)")
    p.add_argument("--gap-tolerance",   type=float, default=2.0,
                   help="Seconds of gap to bridge when merging segments (default: 2.0)")
    p.add_argument("--prefilter-std",   type=float, default=8.0,
                   help="Skip quadrant if pixel std-dev is below this (0=off, default: 8.0)")
    p.add_argument("--output-csv",    default=None,
                   help="Optional path to save results as CSV")
    p.add_argument("--results-dir",   default="results",
                   help="Directory to save matched frames with bounding boxes (default: results)")
    return p.parse_args()


# ---------------------------------------------------------------------------
# GPU-side normalization constants (used in flush_batch)
# ---------------------------------------------------------------------------

_CLIP_MEAN_GPU: torch.Tensor | None = None
_CLIP_STD_GPU:  torch.Tensor | None = None

def _get_norm_tensors(device: torch.device):
    """Lazily create and cache GPU normalization tensors."""
    global _CLIP_MEAN_GPU, _CLIP_STD_GPU
    if _CLIP_MEAN_GPU is None or _CLIP_MEAN_GPU.device != device:
        _CLIP_MEAN_GPU = torch.tensor(CLIP_MEAN, device=device).view(1, 3, 1, 1)
        _CLIP_STD_GPU  = torch.tensor(CLIP_STD,  device=device).view(1, 3, 1, 1)
    return _CLIP_MEAN_GPU, _CLIP_STD_GPU


# ---------------------------------------------------------------------------
# Patch extraction — sliding window within a region, raw NumPy only
# ---------------------------------------------------------------------------

def extract_patches(
    region_rgb: np.ndarray,   # (H, W, 3) uint8 RGB — already cropped to target region
    patch_geom: list,         # [(pw, ph, sx, sy), ...]
) -> tuple[list, list]:
    """
    Slides windows over the region and returns raw uint8 numpy patches.

    Returns
    -------
    patches   : list of np.ndarray, each shape (ph, pw, 3) uint8
    positions : list of (x, y, pw, ph) ints — coords within the region
    """
    H, W = region_rgb.shape[:2]
    patches:   list = []
    positions: list = []

    for pw, ph, sx, sy in patch_geom:
        xs = list(range(0, W - pw + 1, sx))
        if xs and xs[-1] != W - pw:
            xs.append(W - pw)
        ys = list(range(0, H - ph + 1, sy))
        if ys and ys[-1] != H - ph:
            ys.append(H - ph)
        if not xs or not ys:
            continue
        for y in ys:
            for x in xs:
                patches.append(region_rgb[y : y + ph, x : x + pw])
                positions.append((x, y, pw, ph))

    return patches, positions


# ---------------------------------------------------------------------------
# Producer thread — sequential PyAV decode (avoids H264 random-seek overhead)
# ---------------------------------------------------------------------------

def _produce_frames(
    video_path: str,
    frame_indices: list[int],   # sorted list of frame indices to sample
    quadrant_rects: list,       # [(qx, qy, qw, qh), ...] full-frame coords of ad quadrants
    patch_geom: list,           # [(pw, ph, sx, sy), ...] sliding-window geometry
    out_queue: queue.Queue,
    prefilter_std: float,       # skip quadrant if pixel std < this (0 = disabled)
) -> None:
    """
    Runs in a background thread.
    Decodes the video sequentially, runs a sliding-window patch scan inside
    each known ad quadrant, and pushes (frame_idx, patches, positions) into
    the queue.  Positions are in full-frame coordinates.

    Quadrants whose pixel std-dev is below prefilter_std are skipped entirely
    before any patch extraction or GPU work — cheap CPU gate for blank frames.
    """
    try:
        target_set = set(frame_indices)
        max_fi     = frame_indices[-1] if frame_indices else 0

        container = av.open(video_path)
        stream    = container.streams.video[0]

        fi = 0
        for frame in container.decode(stream):
            if fi in target_set:
                img = frame.to_ndarray(format="rgb24")   # (H, W, 3) uint8, no BGR swap
                all_patches:   list = []
                all_positions: list = []
                for qx, qy, qw, qh in quadrant_rects:
                    region = img[qy : qy + qh, qx : qx + qw]
                    # Pre-filter: uniform/blank regions can't contain an ad
                    if prefilter_std > 0 and float(region.std()) < prefilter_std:
                        continue
                    patches, positions = extract_patches(region, patch_geom)
                    for patch, (x, y, pw, ph) in zip(patches, positions):
                        all_patches.append(patch)
                        all_positions.append((x + qx, y + qy, pw, ph))  # → full-frame
                if all_patches:
                    out_queue.put((fi, all_patches, all_positions))
            fi += 1
            if fi > max_fi:
                break

        container.close()

    except Exception as exc:
        out_queue.put(("error", str(exc)))

    out_queue.put(None)  # sentinel


# ---------------------------------------------------------------------------
# GPU batch flush
# All heavy lifting (resize, letterbox, normalise) happens here on the GPU.
# ---------------------------------------------------------------------------

CLIP_SIZE = 224


def flush_batch(
    batch: list,               # [(fi, patch_np, pos), ...]  pos = (x, y, pw, ph)
    template_emb: torch.Tensor,
    model,
    device: torch.device,
    frame_scores: dict,
    frame_best: dict,
) -> None:
    if not batch:
        return

    frame_indices = [fi  for fi, _,  _   in batch]
    positions     = [pos for _,  _,  pos in batch]

    # ---- 1. Group patches by (ph, pw) so each group can be stacked + sent in one H2D call ---- #
    from collections import defaultdict
    size_groups: dict[tuple, list] = defaultdict(list)
    for idx, (_, patch, pos) in enumerate(batch):
        pw, ph = pos[2], pos[3]
        size_groups[(ph, pw)].append((idx, patch))

    processed  = [None] * len(batch)   # final (3, 224, 224) GPU tensors, indexed by batch pos
    clip_mean, clip_std = _get_norm_tensors(device)

    for (ph, pw), items in size_groups.items():
        indices   = [i for i, _ in items]
        # np.stack: one contiguous array → one as_tensor call → one H2D transfer per size group
        group_np  = np.stack([p for _, p in items])                    # (B, ph, pw, 3)
        raw = (
            torch.as_tensor(group_np.copy(), dtype=torch.float32)      # (B, ph, pw, 3)
            .permute(0, 3, 1, 2)                                        # (B, 3, ph, pw)
            .to(device, non_blocking=True)
            .div_(255.0)
        )

        scale = min(CLIP_SIZE / pw, CLIP_SIZE / ph)
        new_w = max(1, int(pw * scale))
        new_h = max(1, int(ph * scale))
        resized = F.interpolate(raw, size=(new_h, new_w), mode="bilinear", align_corners=False)

        canvas = torch.full((len(items), 3, CLIP_SIZE, CLIP_SIZE), 127.0 / 255.0, device=device)
        px = (CLIP_SIZE - new_w) // 2
        py = (CLIP_SIZE - new_h) // 2
        canvas[:, :, py : py + new_h, px : px + new_w] = resized
        canvas = (canvas - clip_mean) / clip_std   # (B, 3, 224, 224)

        for local_i, global_i in enumerate(indices):
            processed[global_i] = canvas[local_i]

    # ---- 2. Embed + score ---- #
    stacked = torch.stack(processed)   # (N, 3, 224, 224) — already on GPU
    _autocast = torch.autocast(device_type=device.type, dtype=torch.float16,
                               enabled=(device.type == "cuda"))
    with torch.no_grad(), _autocast:
        feats = F.normalize(model.encode_image(stacked), dim=-1)
    tmpl  = template_emb.to(device=feats.device, dtype=feats.dtype)
    scores = (feats @ tmpl.T).squeeze(-1).float().cpu()

    for fi, score, pos in zip(frame_indices, scores.tolist(), positions):
        if score > frame_scores.get(fi, -1.0):
            frame_scores[fi] = score
            frame_best[fi]   = pos


# ---------------------------------------------------------------------------
# Segment consolidation
# ---------------------------------------------------------------------------

def consolidate_segments(
    frame_scores: dict,
    threshold: float,
    sample_fps: float,
    gap_tolerance: float,
) -> list:
    detected = sorted(fi for fi, s in frame_scores.items() if s >= threshold)
    if not detected:
        return []

    gap_frames = gap_tolerance * sample_fps
    segments   = []
    seg_start  = detected[0]
    seg_end    = detected[0]
    seg_peak   = frame_scores[detected[0]]

    for fi in detected[1:]:
        if (fi - seg_end) <= gap_frames:
            seg_end  = fi
            seg_peak = max(seg_peak, frame_scores[fi])
        else:
            segments.append((seg_start / sample_fps, seg_end / sample_fps, seg_peak))
            seg_start = fi
            seg_end   = fi
            seg_peak  = frame_scores[fi]

    segments.append((seg_start / sample_fps, seg_end / sample_fps, seg_peak))
    return segments


# ---------------------------------------------------------------------------
# Save matched frames with bounding boxes (second-pass decode via cv2)
# ---------------------------------------------------------------------------

def save_detected_frames(
    video_path: str,
    frame_scores: dict,
    frame_best: dict,
    threshold: float,
    video_fps: float,
    results_dir: str,
) -> None:
    detected = sorted(fi for fi, s in frame_scores.items() if s >= threshold)
    if not detected:
        return

    out_dir = Path(results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nSaving {len(detected)} matched frame(s) to '{out_dir}/'...")

    cap   = cv2.VideoCapture(video_path)
    saved = 0

    for fi in detected:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ret, bgr = cap.read()
        if not ret:
            continue

        x, y, pw, ph = frame_best[fi]   # positions are full-frame coords
        score = frame_scores[fi]

        cv2.rectangle(bgr, (x, y), (x + pw, y + ph), (0, 255, 0), 3)
        cv2.putText(bgr, f"{score:.3f}",
                    (x, max(0, y - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2, cv2.LINE_AA)

        ts_sec = fi / video_fps
        ts_int = int(ts_sec)
        h, rem = divmod(ts_int, 3600)
        m, sec = divmod(rem, 60)
        cs     = int((ts_sec - ts_int) * 100)
        fname  = f"{h:02d}-{m:02d}-{sec:02d}.{cs:02d}.jpg"

        cv2.imwrite(str(out_dir / fname), bgr)
        saved += 1

    cap.release()
    print(f"Saved {saved} frame(s) to '{out_dir}/'")


# ---------------------------------------------------------------------------
# Table output
# ---------------------------------------------------------------------------

def fmt_time(seconds: float) -> str:
    s = int(seconds)
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{h}:{m:02d}:{sec:02d}"


def print_table(segments: list, output_csv: str | None = None) -> None:
    header = f"{'#':>3}  {'Start':>8}  {'End':>8}  {'Duration':>9}  {'Peak Score':>10}"
    sep    = "-" * len(header)
    print("\n=== AD DETECTION RESULTS ===")
    print(header)
    print(sep)

    if not segments:
        print("  (no ad appearances detected)")
        return

    for i, (start, end, peak) in enumerate(segments, 1):
        duration = int(end - start)
        print(f"{i:>3}  {fmt_time(start):>8}  {fmt_time(end):>8}  {duration:>8}s  {peak:>10.4f}")

    if output_csv:
        with open(output_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["#", "start_sec", "end_sec", "duration_sec", "peak_score"])
            for i, (start, end, peak) in enumerate(segments, 1):
                w.writerow([i, f"{start:.1f}", f"{end:.1f}", f"{end - start:.1f}", f"{peak:.4f}"])
        print(f"\nResults saved to: {output_csv}")


# ---------------------------------------------------------------------------
# Video scan — orchestrates producer thread + GPU consumer
# ---------------------------------------------------------------------------

def scan_video(
    video_path: str,
    template_emb: torch.Tensor,
    model,
    device: torch.device,
    args,
) -> tuple:
    """Returns (segments, frame_scores, frame_best, video_fps)."""

    # --- probe video metadata via cv2 (lightweight) ---
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        sys.exit(f"Cannot open video: {video_path}")

    video_fps    = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_w      = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h      = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc_int   = int(cap.get(cv2.CAP_PROP_FOURCC))
    codec_name   = "".join(chr((fourcc_int >> 8 * i) & 0xFF) for i in range(4)).strip()
    cap.release()

    if args.sample_fps > video_fps:
        print(f"Warning: --sample-fps {args.sample_fps} exceeds video fps {video_fps:.1f}; "
              f"clamped to {video_fps:.1f}")
        args.sample_fps = video_fps

    frame_step = max(1, round(video_fps / args.sample_fps))

    # --- fixed quadrant rects: last row, col 1 and col 4 of 4×4 grid ---
    cell_w = frame_w // 4
    cell_h = frame_h // 4
    quadrant_rects = [
        (0,          3 * cell_h, cell_w, cell_h),   # last row, col 1
        (3 * cell_w, 3 * cell_h, cell_w, cell_h),   # last row, col 4
    ]

    # --- sliding-window geometry within each quadrant ---
    tw, th = args.template_wh
    patch_geom = []
    for scale in args.scales:
        pw = max(1, int(tw * scale))
        ph = max(1, int(th * scale))
        if pw > cell_w or ph > cell_h:
            continue
        sx = max(1, int(pw * args.stride_factor))
        sy = max(1, int(ph * args.stride_factor))
        patch_geom.append((pw, ph, sx, sy))

    # Build list of frame indices to actually sample
    target_frames = list(range(0, total_frames, frame_step))
    total_steps   = len(target_frames)

    duration_s = total_frames / video_fps
    print(f"Video:  {frame_w}×{frame_h}px  |  {video_fps:.1f} fps  |  {codec_name.upper()}  |  "
          f"{fmt_time(duration_s)} ({total_frames} frames)")
    prefilter_str = f"std<{args.prefilter_std}" if args.prefilter_std > 0 else "off"
    print(f"Scan:   2 quadrants ({cell_w}×{cell_h}px each)  |  {len(patch_geom)} scale(s)  |  "
          f"sample every {frame_step} frames ({args.sample_fps:.1f} fps)  |  "
          f"{total_steps} samples  |  pre-filter {prefilter_str}")
    print(f"Batch:  {args.batch_size} patches")

    # --- producer thread fills queue; GPU consumer drains it ---
    q        = queue.Queue(maxsize=32)
    producer = threading.Thread(
        target=_produce_frames,
        args=(video_path, target_frames, quadrant_rects, patch_geom, q, args.prefilter_std),
        daemon=True,
    )
    producer.start()

    batch: list        = []
    frame_scores: dict = {}
    frame_best:   dict = {}

    with tqdm(total=total_steps, unit="frame", desc="Scanning") as pbar:
        while True:
            item = q.get()

            if item is None:
                break
            if item[0] == "error":
                sys.exit(f"Video decode error: {item[1]}")

            frame_idx, patches, positions = item
            batch.extend((frame_idx, p, pos) for p, pos in zip(patches, positions))

            while len(batch) >= args.batch_size:
                flush_batch(batch[:args.batch_size], template_emb, model, device,
                            frame_scores, frame_best)
                batch = batch[args.batch_size:]

            pbar.update(1)

    if batch:
        flush_batch(batch, template_emb, model, device, frame_scores, frame_best)

    producer.join()

    segments = consolidate_segments(
        frame_scores, args.threshold, video_fps, args.gap_tolerance
    )
    return segments, frame_scores, frame_best, video_fps


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args   = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    for label, path in [("Video", args.video), ("Template", args.template)]:
        if not Path(path).exists():
            sys.exit(f"{label} not found: {path}")

    model = load_clip_model(args.model, args.pretrained, device, args.checkpoint)

    if device.type == "cuda" and hasattr(torch, "compile"):
        print("Compiling model with torch.compile …")
        model = torch.compile(model)

    template_img     = Image.open(args.template).convert("RGB")
    tw, th           = template_img.size
    args.template_wh = (tw, th)
    print(f"Template: {tw}×{th}px")

    template_emb = embed_image(template_img, model, device)

    segments, frame_scores, frame_best, video_fps = scan_video(
        args.video, template_emb, model, device, args
    )

    print_table(segments, args.output_csv)

    save_detected_frames(
        args.video, frame_scores, frame_best,
        args.threshold, video_fps, args.results_dir,
    )


if __name__ == "__main__":
    main()