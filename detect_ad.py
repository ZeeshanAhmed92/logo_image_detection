"""
Ad Detection via CLIP Embedding Similarity
-------------------------------------------
Detects a small ad template inside a larger broadcast frame using
zero-shot sliding-window cosine similarity with a CLIP visual encoder.

Usage:
    python detect_ad.py
    python detect_ad.py --threshold 0.65 --scales 0.75 1.0 1.25 1.5 --top-k 5
"""

import argparse
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="Detect ad template in a broadcast frame via CLIP")
    p.add_argument("--template", default="WhatsApp Image 2026-04-05 at 12.01.58 AM.jpeg",
                   help="Path to the ad template image (small snippet)")
    p.add_argument("--frame", default="WhatsApp Image 2026-04-05 at 12.01.58 AM (1).jpeg",
                   help="Path to the main frame image to search in")
    p.add_argument("--output", default="result.jpg",
                   help="Path to save the annotated output image")
    p.add_argument("--model", default="ViT-B-32",
                   help="open_clip model name (default: ViT-B-32)")
    p.add_argument("--pretrained", default="openai",
                   help="Pretrained weights token (default: openai)")
    p.add_argument("--threshold", type=float, default=0.70,
                   help="Cosine similarity threshold for detection (default: 0.70)")
    p.add_argument("--scales", type=float, nargs="+", default=[0.75, 1.0, 1.25, 1.5],
                   help="Scale multipliers for sliding window (default: 0.75 1.0 1.25 1.5)")
    p.add_argument("--stride-factor", type=float, default=0.5,
                   help="Stride as fraction of patch size (default: 0.5)")
    p.add_argument("--batch-size", type=int, default=64,
                   help="Number of patches per CLIP forward pass (default: 64)")
    p.add_argument("--top-k", type=int, default=5,
                   help="Number of top matches to print (default: 5)")
    p.add_argument("--checkpoint", default=None,
                   help="Path to a local model weights file (.pt or .safetensors). "
                        "When set, skips all network downloads and forces offline mode.")
    return p.parse_args()


# ---------------------------------------------------------------------------
# CLIP model loading
# ---------------------------------------------------------------------------

def load_clip_model(model_name: str, pretrained: str, device: torch.device,
                    checkpoint: str | None = None):
    try:
        import open_clip
    except ImportError:
        sys.exit("open_clip_torch not installed. Run: pip install open_clip_torch")

    if checkpoint:
        checkpoint = str(Path(checkpoint).expanduser().resolve())
        if not Path(checkpoint).exists():
            sys.exit(f"Checkpoint not found: {checkpoint}")
        # Block any accidental network calls from huggingface_hub
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        pretrained_src = checkpoint
        print(f"Loading CLIP model {model_name} from local file: {checkpoint}")
    else:
        pretrained_src = pretrained
        print(f"Loading CLIP model {model_name} ({pretrained})...")

    # weights_only=False is required for OpenAI TorchScript .pt archives
    weights_only = checkpoint is None
    model, _, _ = open_clip.create_model_and_transforms(
        model_name, pretrained=pretrained_src, weights_only=weights_only)
    model.eval().to(device)
    return model


# ---------------------------------------------------------------------------
# Preprocessing — letterbox (NOT CenterCrop)
# ---------------------------------------------------------------------------

# CLIP's canonical normalization constants
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD  = (0.26862954, 0.26130258, 0.27577711)

_normalize = transforms.Normalize(mean=CLIP_MEAN, std=CLIP_STD)


def letterbox_to_tensor(img: Image.Image, clip_size: int = 224) -> torch.Tensor:
    """
    Resize a PIL image to fit within clip_size x clip_size preserving aspect ratio,
    pad with gray (127,127,127), normalize with CLIP constants.
    Returns a (3, clip_size, clip_size) float tensor.
    """
    w, h = img.size
    scale = min(clip_size / w, clip_size / h)
    new_w, new_h = max(1, int(w * scale)), max(1, int(h * scale))
    resized = img.resize((new_w, new_h), Image.LANCZOS)

    canvas = Image.new("RGB", (clip_size, clip_size), (127, 127, 127))
    paste_x = (clip_size - new_w) // 2
    paste_y = (clip_size - new_h) // 2
    canvas.paste(resized, (paste_x, paste_y))

    tensor = transforms.functional.to_tensor(canvas)  # (3, H, W) float [0,1]
    return _normalize(tensor)


# ---------------------------------------------------------------------------
# Embedding helpers
# ---------------------------------------------------------------------------

def embed_image(img: Image.Image, model, device: torch.device) -> torch.Tensor:
    """Returns an L2-normalized embedding of shape (1, D)."""
    tensor = letterbox_to_tensor(img).unsqueeze(0).to(device)
    with torch.no_grad():
        feats = model.encode_image(tensor)
        feats = F.normalize(feats, dim=-1)
    return feats.cpu()


def embed_patches_batched(
    patches: list,
    model,
    device: torch.device,
    batch_size: int,
) -> torch.Tensor:
    """
    patches: list of (x1, y1, x2, y2, PIL.Image)
    Returns: (N, D) tensor of L2-normalized embeddings.
    """
    tensors = [letterbox_to_tensor(p[4]) for p in patches]
    all_embs = []
    for i in range(0, len(tensors), batch_size):
        batch = torch.stack(tensors[i : i + batch_size]).to(device)
        with torch.no_grad():
            feats = model.encode_image(batch)
            feats = F.normalize(feats, dim=-1)
        all_embs.append(feats.cpu())
    return torch.cat(all_embs, dim=0)


# ---------------------------------------------------------------------------
# Sliding window
# ---------------------------------------------------------------------------

def extract_patches(
    frame: Image.Image,
    patch_w: int,
    patch_h: int,
    stride_x: int,
    stride_y: int,
) -> list:
    """
    Returns list of (x1, y1, x2, y2, crop) for every sliding-window position.
    Always includes the rightmost/bottommost strip so no edge is missed.
    """
    fw, fh = frame.size
    if patch_w > fw or patch_h > fh:
        return []

    xs = list(range(0, fw - patch_w + 1, stride_x))
    ys = list(range(0, fh - patch_h + 1, stride_y))

    # ensure last column/row is always included
    if xs and xs[-1] != fw - patch_w:
        xs.append(fw - patch_w)
    if ys and ys[-1] != fh - patch_h:
        ys.append(fh - patch_h)

    patches = []
    for y in ys:
        for x in xs:
            crop = frame.crop((x, y, x + patch_w, y + patch_h))
            patches.append((x, y, x + patch_w, y + patch_h, crop))
    return patches


# ---------------------------------------------------------------------------
# Matching
# ---------------------------------------------------------------------------

def find_top_matches(
    template_emb: torch.Tensor,
    patch_embs: torch.Tensor,
    patches: list,
    top_k: int,
) -> list:
    """
    Returns list of dicts sorted by descending score, up to top_k entries.
    """
    scores = (patch_embs @ template_emb.T).squeeze(-1)  # (N,)
    top_k = min(top_k, len(scores))
    top_indices = scores.topk(top_k).indices.tolist()
    results = []
    for idx in top_indices:
        x1, y1, x2, y2, _ = patches[idx]
        results.append({"box": (x1, y1, x2, y2), "score": scores[idx].item()})
    return results


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

def draw_result(frame_path: str, best: dict, output_path: str):
    img = cv2.imread(frame_path)
    if img is None:
        print(f"Warning: could not load frame for annotation: {frame_path}")
        return

    x1, y1, x2, y2 = best["box"]
    score = best["score"]
    color = (0, 255, 0)  # green

    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
    label = f"Ad detected: {score:.3f}"
    label_y = max(y1 - 8, 14)
    cv2.putText(img, label, (x1, label_y), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, color, 2, cv2.LINE_AA)

    cv2.imwrite(output_path, img)
    print(f"Saved: {output_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Validate inputs
    for path in (args.template, args.frame):
        if not Path(path).exists():
            sys.exit(f"File not found: {path}")

    # Load model
    model = load_clip_model(args.model, args.pretrained, device, args.checkpoint)

    # Embed template
    template_img = Image.open(args.template).convert("RGB")
    tw, th = template_img.size
    print(f"Template: {tw}x{th}px")
    template_emb = embed_image(template_img, model, device)  # (1, D)

    # Load frame
    frame_img = Image.open(args.frame).convert("RGB")
    fw, fh = frame_img.size
    print(f"Frame:    {fw}x{fh}px")

    # Multi-scale sliding window
    all_patches = []
    print(f"Scales: {args.scales}")
    for scale in args.scales:
        pw = max(1, int(tw * scale))
        ph = max(1, int(th * scale))
        sx = max(1, int(pw * args.stride_factor))
        sy = max(1, int(ph * args.stride_factor))
        patches = extract_patches(frame_img, pw, ph, sx, sy)
        print(f"  scale {scale:.2f} ({pw}x{ph}px, stride {sx}x{sy}): {len(patches)} windows")
        all_patches.extend(patches)

    print(f"Total: {len(all_patches)} windows, {-(-len(all_patches) // args.batch_size)} batches")

    if not all_patches:
        sys.exit("No patches extracted — template may be larger than the frame.")

    # Embed all patches
    print("Running CLIP embeddings...")
    patch_embs = embed_patches_batched(all_patches, model, device, args.batch_size)

    # Find matches
    matches = find_top_matches(template_emb, patch_embs, all_patches, args.top_k)

    # Report
    best = matches[0]
    print(f"\n=== DETECTION RESULT ===")
    print(f"Best match: box={best['box']}  score={best['score']:.4f}")
    detected = best["score"] >= args.threshold
    print(f"Status: {'DETECTED' if detected else 'NOT DETECTED'}  (threshold={args.threshold})")

    print(f"\nTop-{len(matches)} matches:")
    for i, m in enumerate(matches, 1):
        print(f"  {i}. box={m['box']}  score={m['score']:.4f}")

    # Annotate and save
    draw_result(args.frame, best, args.output)


if __name__ == "__main__":
    main()
