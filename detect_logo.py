"""
Logo Detector
=============
Detects brand logo appearances in a video file and reports each segment's
exact start time, end time, and duration.

Two operating modes (controlled by SEARCH_ROI):

  ROI mode  (SEARCH_ROI set)  — fast, for known/fixed on-screen position.
    Multi-scale template match + red-pixel ratio inside the defined region.

  Full-frame mode  (SEARCH_ROI = None)  — robust, works on any video.
    Multi-scale template match across the entire frame, then SIFT and/or ORB
    + RANSAC homography to cut false positives. PNG alpha is composited and
    used for masked matching when present.

Boundary refinement:
    Coarse scan at SAMPLE_FPS. The optional refine pass uses template + color
    only (no SIFT/ORB) so it stays fast. Set REFINE_SEGMENTS = False to use
    coarse times only.
"""

import cv2
import numpy as np
import json
import time
import sys
import os
import subprocess

os.environ["OPENCV_LOG_LEVEL"] = "SILENT"

# ─────────────────────────── configuration ───────────────────────────────────

VIDEO_PATH  = "0800.mpd.mp4"
LOGO_PATH   = "Goldee_group.png"
OUTPUT_JSON = "detections.json"

# Sampling rates
SAMPLE_FPS  = 2     # coarse scan (1 check every 0.5s — catches logo even on transition frames)
REFINE_SEGMENTS = True   # False → use coarse boundaries only (fastest)
REFINE_FPS  = 10         # refinement: 10 checks/s (0.1s resolution)
REFINE_WIN  = 1.5        # ± seconds around each coarse boundary to search
# In refinement, skip SIFT/ORB (same TM+color as coarse, much faster; better on edge frames)
REFINE_SKIP_GEOM = True
# When refining segment end: if two hits are farther apart than this, treat as new burst
REFINE_END_GAP_SEC = 1.2

# ── Search region ─────────────────────────────────────────────────────────────
# Set to (x1, y1, x2, y2) when you know where the logo appears (faster,
# fewer false positives).  Set to None to scan the full frame — slower but
# works regardless of logo position or channel layout.
#
# ── How to set SEARCH_ROI ─────────────────────────────────────────────────────
# 1. First run: set SEARCH_ROI = None to scan full frame and find logo position.
# 2. Extract a detected frame:  ffmpeg -ss <ts> -i video.mp4 -vframes 1 out.jpg
# 3. Measure the logo bounding box in that frame and set SEARCH_ROI = (x1,y1,x2,y2)
# 4. All subsequent runs will be fast and have almost zero false positives.
#
# Known positions:
#   Kamla Pasand  on NDTV India (720×576): (580, 470, 720, 576)
#   Goldee Group  on NDTV India (720×576): set to None until confirmed
#
SEARCH_ROI  = None   # full-frame discovery mode — find where Goldee actually appears

# ── Template matching ─────────────────────────────────────────────────────────
# Scales relative to the source logo image.  Wider range handles logos that
# appear at very different sizes across different videos/channels.
# Fewer scales = faster coarse pass; add steps only if logos vary a lot in size
TM_SCALES   = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
TM_MIN      = 0.65   # higher in full-frame mode — no ROI guard, needs stricter TM

# ── Color verification ────────────────────────────────────────────────────────
# Minimum HSV hue-histogram correlation between the logo and the matched region.
# The detector auto-derives the color fingerprint from the logo image — no
# per-logo tuning required.
#   0.40  — recommended default (works across most colored logos)
#   0.0   — disable color gate entirely (rely on TM score alone)
# The gate is automatically skipped when the logo has no saturated colors
# (e.g. a near-black/white logo).
COLOR_HIST_MIN = 0.38   # hue histogram correlation threshold

# ── Feature verification (full-frame mode only) ────────────────────────────────
# SIFT works on textured marks; ORB helps text / edge-heavy logos (e.g. wordmarks).
# Pass if either verifier finds enough RANSAC inliers.
SIFT_MIN_INLIERS = 6   # minimum RANSAC inliers to confirm detection (raised; 4 is near-noise)
ORB_MIN_INLIERS  = 8   # raised; 5 inliers is too lenient for reliable homography
ORB_FEATURES     = 800   # coarse pass only; lower = faster init + matching

# ── Segment merging & filtering ──────────────────────────────────────────────
GAP_SEC          = 6.0   # bridge gaps ≤ this into one segment
MIN_DURATION_SEC = 1.5   # discard segments shorter than this (likely false positives)

# ─────────────────────────── helpers ─────────────────────────────────────────

def hms(sec: float) -> str:
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = sec % 60
    return f"{h:02d}:{m:02d}:{s:06.3f}"


def get_video_info(path: str):
    """
    Returns (duration_sec, width, height, needs_deinterlace).

    Resolution is read from the video so the script works on any input —
    SD broadcast (720×576), HD (1920×1080), vertical (1080×1920), etc.
    yadif is only applied for interlaced MPEG-2; skipped for H.264/H.265.
    """
    try:
        out = subprocess.check_output(
            ["ffprobe", "-v", "quiet", "-select_streams", "v:0",
             "-show_entries", "stream=codec_name,field_order,width,height",
             "-show_entries", "format=duration",
             "-of", "json", path],
            stderr=subprocess.DEVNULL)
        info      = json.loads(out)
        duration  = float(info.get("format", {}).get("duration", 0))
        stream    = info.get("streams", [{}])[0]
        codec     = stream.get("codec_name", "")
        field_ord = stream.get("field_order", "progressive")
        width     = int(stream.get("width",  720))
        height    = int(stream.get("height", 576))
        interlaced_codecs = {"mpeg2video", "mpeg1video"}
        interlaced_fields = {"tt", "bb", "tb", "bt"}
        needs_di  = codec in interlaced_codecs or field_ord in interlaced_fields
        return duration, width, height, needs_di
    except Exception:
        return 0.0, 720, 576, True   # safe defaults


def pipe_frames(video_path: str, W: int, H: int,
                fps: float, t_start: float = 0.0, duration: float = None,
                deinterlace: bool = True):
    """
    Yields (timestamp_sec, frame_bgr) from a video segment via ffmpeg pipe.
    yadif deinterlacing is applied only when `deinterlace=True` (interlaced
    MPEG-2 broadcasts).  For progressive video (H.264, H.265, …) skipping
    yadif allows ffmpeg to output only the sampled frames without decoding
    every intermediate frame, giving a large speed improvement.
    """
    vf  = f"yadif,fps={fps},scale={W}:{H}" if deinterlace else f"fps={fps},scale={W}:{H}"
    cmd = ["ffmpeg"]
    if t_start > 0:
        cmd += ["-ss", f"{t_start:.3f}"]
    cmd += ["-i", video_path]
    if duration is not None:
        cmd += ["-t", f"{duration:.3f}"]
    cmd += ["-vf", vf, "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    frame_bytes = W * H * 3
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL,
                            bufsize=frame_bytes * 8)
    fi = 0
    try:
        while True:
            data = proc.stdout.read(frame_bytes)
            if len(data) < frame_bytes:
                break
            frame = np.frombuffer(data, dtype=np.uint8).reshape(H, W, 3)
            yield t_start + fi / fps, frame
            fi += 1
    finally:
        proc.stdout.close()   # unblocks ffmpeg if pipe buffer was full
        proc.terminate()
        proc.wait()


def load_logo_bgr_and_mask(logo_path: str):
    """
    Load a reference logo. PNGs with alpha are composited onto white so
    transparent pixels are not read as black (which breaks TM and hue stats).
    Returns (bgr, mask) where mask is 255 on visible pixels, or None if no alpha.
    """
    raw = cv2.imread(logo_path, cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise FileNotFoundError(f"Cannot read logo: {logo_path}")
    if raw.ndim == 2:
        return cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR), None
    if raw.shape[2] == 3:
        return raw, None
    # BGRA
    bgr = raw[:, :, :3]
    a = raw[:, :, 3].astype(np.float32) / 255.0
    white = np.full_like(bgr, 255, dtype=np.float32)
    comp = (bgr.astype(np.float32) * a[..., None] + white * (1.0 - a[..., None])).astype(np.uint8)
    mask = (raw[:, :, 3] > 8).astype(np.uint8) * 255
    return comp, mask


# ─────────────────────────── detector ────────────────────────────────────────

class LogoDetector:
    """
    Detects a logo in a video frame using:
      - Multi-scale template match (CCOEFF or masked CCORR for PNG alpha)
      - HSV hue histogram (optional; relaxes when TM is very strong)
      - SIFT and/or ORB + RANSAC homography in full-frame mode
    Reference images with transparency are composited onto white and matched with a mask.
    """

    def __init__(self, logo_path: str, frame_w: int, frame_h: int):
        logo, alpha_mask = load_logo_bgr_and_mask(logo_path)

        self.logo_bgr   = logo
        self.logo_mask  = alpha_mask  # full-res mask for feature detection / masked TM
        self.logo_gray  = cv2.cvtColor(logo, cv2.COLOR_BGR2GRAY)
        self.lh, self.lw = self.logo_gray.shape

        # Decide search area
        self.roi = SEARCH_ROI   # None → full frame
        search_w = (SEARCH_ROI[2] - SEARCH_ROI[0]) if SEARCH_ROI else frame_w
        search_h = (SEARCH_ROI[3] - SEARCH_ROI[1]) if SEARCH_ROI else frame_h

        # Pre-compute templates that fit within the search area.
        # With alpha: TM_CCORR_NORMED + mask; without: TM_CCOEFF_NORMED.
        self.templates = []
        self._tm_use_mask = alpha_mask is not None
        for s in TM_SCALES:
            tw, th = int(self.lw * s), int(self.lh * s)
            if 10 <= tw <= search_w and 8 <= th <= search_h:
                g = cv2.resize(self.logo_gray, (tw, th))
                if alpha_mask is not None:
                    m = cv2.resize(alpha_mask, (tw, th), interpolation=cv2.INTER_NEAREST)
                    # matchTemplate requires mask type CV_8U, non-zero where template contributes
                    if cv2.countNonZero(m) < max(20, tw * th // 100):
                        continue
                    self.templates.append((s, g, m))
                else:
                    self.templates.append((s, g, None))

        if not self.templates:
            raise ValueError(
                "No template scales fit the search area — use a smaller logo "
                "image or a larger frame / SEARCH_ROI.")

        # Color histogram fingerprint (saturated pixels only; optional alpha mask)
        self.logo_hist = self._build_color_hist(self.logo_bgr, self.logo_mask)

        # SIFT + ORB on logo (mask excludes transparent padding)
        feat_mask = self.logo_mask
        self.sift = cv2.SIFT_create(nfeatures=500)
        self.logo_kp, self.logo_des = self.sift.detectAndCompute(
            self.logo_gray, feat_mask)
        self.bf = cv2.BFMatcher()

        self.orb = cv2.ORB_create(nfeatures=ORB_FEATURES)
        self.logo_kp_orb, self.logo_des_orb = self.orb.detectAndCompute(
            self.logo_gray, feat_mask)
        self.bf_orb = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

        self._logo_sift_ok = (
            self.logo_des is not None and len(self.logo_kp) >= SIFT_MIN_INLIERS)
        self._logo_orb_ok = (
            self.logo_des_orb is not None and len(self.logo_kp_orb) >= 4)

        self._frame_shape = (frame_h, frame_w)
        self._use_sift = (SEARCH_ROI is None)

        mode = "full-frame + SIFT/ORB" if self._use_sift else f"ROI {SEARCH_ROI}"
        color = f"hist≥{COLOR_HIST_MIN}" if self.logo_hist is not None else "disabled (no dominant hue)"
        tm_note = "masked CCORR" if self._tm_use_mask else "CCOEFF_NORMED"
        print(f"[+] Logo    : {self.lw}×{self.lh} px  |  "
              f"SIFT kp: {len(self.logo_kp) if self.logo_kp else 0}  |  "
              f"ORB kp: {len(self.logo_kp_orb) if self.logo_kp_orb else 0}")
        print(f"[+] Mode    : {mode}")
        print(f"[+] TM      : {tm_note}")
        print(f"[+] Color   : {color}")
        print(f"[+] Scales  : {[t[0] for t in self.templates]}")

    # ── color histogram helpers ───────────────────────────────────────────────

    @staticmethod
    def _build_color_hist(img_bgr: np.ndarray, alpha_mask=None):
        """
        Build a normalised HSV hue histogram from the saturated pixels of an
        image.  Returns None when the image has no saturated colors (e.g. a
        near-black/white logo) so the color gate is skipped automatically.
        Optional `alpha_mask` restricts pixels to non-transparent logo areas.
        """
        hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
        sat = (hsv[:, :, 1] > 40).astype(np.uint8) * 255  # saturation > ~16%
        if alpha_mask is not None:
            if alpha_mask.shape[:2] != sat.shape[:2]:
                alpha_mask = cv2.resize(alpha_mask, (sat.shape[1], sat.shape[0]),
                                          interpolation=cv2.INTER_NEAREST)
            sat = cv2.bitwise_and(sat, alpha_mask)
        if cv2.countNonZero(sat) < 50:
            return None  # too few colored pixels — skip gate
        hist = cv2.calcHist([hsv], [0], sat, [18], [0, 180])  # 18 hue bins
        cv2.normalize(hist, hist, norm_type=cv2.NORM_L1)
        return hist

    def _color_verify(self, region_bgr: np.ndarray) -> bool:
        """
        Compare the hue histogram of a candidate region against the logo's histogram.
        Returns True when Pearson correlation >= COLOR_HIST_MIN.
        Skipped when logo has no dominant hue (e.g. black/white logo).
        """
        if COLOR_HIST_MIN == 0 or self.logo_hist is None:
            return True
        region_hist = self._build_color_hist(region_bgr)
        if region_hist is None:
            return False   # candidate has no saturated pixels — reject
        corr = cv2.compareHist(self.logo_hist, region_hist, cv2.HISTCMP_CORREL)
        return corr >= COLOR_HIST_MIN

    # ── template match + color verification ──────────────────────────────────

    def _tm_check(self, search_area: np.ndarray):
        """
        Run multi-scale TM on `search_area`.
        Returns (passed, score, match_box) where match_box = (x,y,w,h) in
        search_area coordinates.
        """
        gray = cv2.cvtColor(search_area, cv2.COLOR_BGR2GRAY)
        sh, sw = gray.shape
        best_sc, best_loc, best_s = 0.0, None, 1.0

        for s, tmpl, tmask in self.templates:
            th, tw = tmpl.shape
            if tw > sw or th > sh:
                continue
            if tmask is not None:
                res = cv2.matchTemplate(gray, tmpl, cv2.TM_CCORR_NORMED, mask=tmask)
            else:
                res = cv2.matchTemplate(gray, tmpl, cv2.TM_CCOEFF_NORMED)
            _, mx, _, mloc = cv2.minMaxLoc(res)
            if mx > best_sc:
                best_sc, best_loc, best_s = mx, mloc, s

        if best_sc < TM_MIN or best_loc is None:
            return False, best_sc, None

        x, y   = best_loc
        tw, th = int(self.lw * best_s), int(self.lh * best_s)

        region = search_area[y:y + th, x:x + tw]
        if region.size == 0:
            return False, best_sc, None
        if not self._color_verify(region):
            return False, best_sc, None

        return True, round(best_sc, 4), (x, y, tw, th)

    # ── SIFT homography verification ─────────────────────────────────────────

    def _roi_for_geom(self, box, roi_offset):
        """Expanded gray ROI for feature matching (search-area → frame coords)."""
        ox, oy = roi_offset
        x, y, w, h = box
        margin = int(max(w, h) * 0.65)
        fh, fw = self._frame_shape[0], self._frame_shape[1]
        ry1 = max(0, oy + y - margin)
        ry2 = min(fh, oy + y + h + margin)
        rx1 = max(0, ox + x - margin)
        rx2 = min(fw, ox + x + w + margin)
        return ry1, ry2, rx1, rx2

    def _sift_verify(self, frame_gray: np.ndarray, box, roi_offset):
        """
        SIFT + RANSAC homography. Returns False if not enough keypoints on logo
        or match fails.
        """
        if not self._logo_sift_ok:
            return False

        ry1, ry2, rx1, rx2 = self._roi_for_geom(box, roi_offset)
        region = frame_gray[ry1:ry2, rx1:rx2]
        kp2, des2 = self.sift.detectAndCompute(region, None)
        if des2 is None or len(kp2) < SIFT_MIN_INLIERS:
            return False

        matches = self.bf.knnMatch(self.logo_des, des2, k=2)
        good = [m for pair in matches if len(pair) == 2
                for m, n in [pair] if m.distance < 0.75 * n.distance]

        if len(good) < SIFT_MIN_INLIERS:
            return False

        src_pts = np.float32(
            [self.logo_kp[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        dst_pts = np.float32(
            [kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

        _, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
        if mask is None:
            return False
        return int(mask.ravel().sum()) >= SIFT_MIN_INLIERS

    def _orb_verify(self, frame_gray: np.ndarray, box, roi_offset):
        """ORB + RANSAC — stronger on text / edge-heavy wordmarks than SIFT."""
        if not self._logo_orb_ok:
            return False

        ry1, ry2, rx1, rx2 = self._roi_for_geom(box, roi_offset)
        region = frame_gray[ry1:ry2, rx1:rx2]
        kp2, des2 = self.orb.detectAndCompute(region, None)
        if des2 is None or len(kp2) < 4:
            return False

        matches = self.bf_orb.knnMatch(self.logo_des_orb, des2, k=2)
        good = [m for pair in matches if len(pair) == 2
                for m, n in [pair] if m.distance < 0.75 * n.distance]

        if len(good) < 4:
            return False

        src_pts = np.float32(
            [self.logo_kp_orb[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        dst_pts = np.float32(
            [kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

        _, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 4.0)
        if mask is None:
            return False
        return int(mask.ravel().sum()) >= ORB_MIN_INLIERS

    def _geom_verify(self, frame_gray: np.ndarray, box, roi_offset):
        """
        Full-frame mode: accept if SIFT or ORB homography succeeds.
        If neither verifier has enough keypoints, reject (don't guess).
        """
        if self._sift_verify(frame_gray, box, roi_offset):
            return True
        if self._orb_verify(frame_gray, box, roi_offset):
            return True
        return False

    # ── public API ────────────────────────────────────────────────────────────

    def check(self, frame_bgr: np.ndarray, skip_geom: bool = False):
        """
        Returns (detected: bool, score: float).
        If skip_geom is True, only template match + color run (use in refinement
        for speed; boundaries often fail full SIFT/ORB on fades/blur anyway).
        """
        if self.roi:
            x1, y1, x2, y2 = self.roi
            search = frame_bgr[y1:y2, x1:x2]
            roi_offset = (x1, y1)
        else:
            search = frame_bgr
            roi_offset = (0, 0)

        passed, score, box = self._tm_check(search)
        if not passed:
            return False, score

        if self._use_sift and not skip_geom:
            frame_gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
            if not self._geom_verify(frame_gray, box, roi_offset):
                return False, score

        return True, score


# ─────────────────────── boundary refinement ─────────────────────────────────

def refine_start(video_path, detector, coarse_ts, W, H, deinterlace=True,
                 skip_geom: bool = True):
    """
    Scan from (coarse_ts − REFINE_WIN) forward and return the timestamp of
    the very first detection. Stops on first hit.
    """
    t0 = max(0.0, coarse_ts - REFINE_WIN)
    span = REFINE_WIN + 0.65   # must cover up to ~coarse_ts from t0
    for ts, frame in pipe_frames(video_path, W, H, REFINE_FPS,
                                  t_start=t0, duration=span,
                                  deinterlace=deinterlace):
        detected, _ = detector.check(frame, skip_geom=skip_geom)
        if detected:
            return ts
    return coarse_ts


def refine_end(video_path, detector, coarse_ts, W, H, deinterlace=True,
               skip_geom: bool = True):
    """
    Scan a window around coarse end time; return last timestamp in the first
    contiguous cluster of hits (large gap ⇒ segment ended).
    """
    t0 = max(0.0, coarse_ts - 1.0)
    last_valid = None
    span = 1.0 + REFINE_WIN
    for ts, frame in pipe_frames(video_path, W, H, REFINE_FPS,
                                  t_start=t0, duration=span,
                                  deinterlace=deinterlace):
        detected, _ = detector.check(frame, skip_geom=skip_geom)
        if detected:
            if last_valid is not None and (ts - last_valid) > REFINE_END_GAP_SEC:
                break
            last_valid = ts
    return last_valid if last_valid is not None else coarse_ts


# ─────────────────────── segment merge ───────────────────────────────────────

def merge(hits: list) -> list:
    """Merge (timestamp, score) hits within GAP_SEC into segments."""
    if not hits:
        return []
    segs = []
    s_ts, e_ts, best = hits[0][0], hits[0][0], hits[0][1]
    for ts, sc in hits[1:]:
        if ts - e_ts <= GAP_SEC:
            e_ts = ts
            best = max(best, sc)
        else:
            segs.append((s_ts, e_ts, best))
            s_ts, e_ts, best = ts, ts, sc
    segs.append((s_ts, e_ts, best))
    return segs


# ─────────────────────── main ────────────────────────────────────────────────

def run(video_path: str, logo_path: str, output_json: str):
    print(f"\n{'='*62}")
    print(f"  Logo Detection")
    print(f"  Video : {video_path}")
    print(f"  Logo  : {logo_path}")
    print(f"{'='*62}\n")

    dur_sec, W, H, deinterlace = get_video_info(video_path)

    detector = LogoDetector(logo_path, W, H)

    di_label = "yadif ON (interlaced)" if deinterlace else "yadif OFF (progressive)"
    print(f"\n[+] Video   : {hms(dur_sec)} duration  |  {W}×{H}  |  {di_label}")
    print(f"[+] Coarse  : {SAMPLE_FPS} fps → ≈{int(dur_sec * SAMPLE_FPS):,} checks")
    rg = "off" if not REFINE_SEGMENTS else (
        f"{REFINE_FPS} fps, ±{REFINE_WIN}s, TM+color only"
        if REFINE_SKIP_GEOM else f"{REFINE_FPS} fps, full verify")
    print(f"[+] Refine  : {rg}\n")

    # ── Pass 1: coarse scan ───────────────────────────────────────────────────
    hits = []
    t0   = time.time()

    for ts, frame in pipe_frames(video_path, W, H, SAMPLE_FPS,
                                  deinterlace=deinterlace):
        detected, score = detector.check(frame)
        if detected:
            hits.append((ts, score))

        fi = int(ts * SAMPLE_FPS)
        if fi % 150 == 0 or detected:
            pct = ts / max(dur_sec, 1) * 100
            eta = ((time.time() - t0) / max(ts, 0.1)) * (dur_sec - ts)
            tag = f" ← LOGO  tm={score:.3f}" if detected else ""
            print(f"  {pct:5.1f}%  {hms(ts)}  hits={len(hits):>3}"
                  f"  ETA {eta:>4.0f}s{tag}")

    elapsed = time.time() - t0
    print(f"\n[+] Coarse scan: {elapsed:.0f}s  |  raw hits: {len(hits)}")

    coarse_segments = merge(hits)
    print(f"[+] Coarse segments: {len(coarse_segments)}")

    # ── Pass 2: boundary refinement (optional) ────────────────────────────────
    segments = []
    skip_g = REFINE_SKIP_GEOM
    if not REFINE_SEGMENTS:
        print(f"\n[+] Refine skipped (REFINE_SEGMENTS = False) — using coarse bounds")
        for s_coarse, e_coarse, best_sc in coarse_segments:
            dur = e_coarse - s_coarse
            if dur < MIN_DURATION_SEC:
                continue
            segments.append((s_coarse, e_coarse, best_sc))
    else:
        print(f"\n[+] Refining boundaries …")
        for i, (s_coarse, e_coarse, best_sc) in enumerate(coarse_segments, 1):
            print(f"  [{i}/{len(coarse_segments)}]  start @ {hms(s_coarse)} …", end="", flush=True)
            s_exact = refine_start(video_path, detector, s_coarse, W, H,
                                   deinterlace, skip_geom=skip_g)
            print(f" → {hms(s_exact)}   end @ {hms(e_coarse)} …", end="", flush=True)
            e_exact = refine_end(video_path, detector, e_coarse, W, H,
                                 deinterlace, skip_geom=skip_g)
            dur = e_exact - s_exact
            if dur < MIN_DURATION_SEC:
                print(f" DROPPED ({dur:.2f}s < {MIN_DURATION_SEC}s)")
                continue
            segments.append((s_exact, e_exact, best_sc))
            print(f" → {hms(e_exact)}  ({dur:.2f}s)")

    # ── Print results ─────────────────────────────────────────────────────────
    print(f"\n{'─'*62}")
    if not segments:
        print("  >> Logo NOT detected in this video.")
    else:
        hdr = (f"{'#':<4}  {'Start':>12}  {'End':>12}  "
               f"{'Duration':>10}  {'TM Score':>10}")
        print(hdr)
        print("─" * len(hdr))
        for i, (s, e, sc) in enumerate(segments, 1):
            print(f"{i:<4}  {hms(s):>12}  {hms(e):>12}  "
                  f"{e - s:>9.2f}s  {sc:>10.4f}")
    print(f"{'─'*62}")

    # ── Save JSON ─────────────────────────────────────────────────────────────
    payload = {
        "video":            video_path,
        "logo":             logo_path,
        "total_appearances": len(segments),
        "appearances": [
            {
                "index":        i,
                "start_hms":    hms(s),
                "end_hms":      hms(e),
                "duration_sec": round(e - s, 3),
                "tm_score":     sc,
            }
            for i, (s, e, sc) in enumerate(segments, 1)
        ],
    }
    with open(output_json, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\n[+] Saved → {output_json}")

    return segments


def extract_template(video_path: str, timestamp_sec: float, out_path: str = "logo_from_video.png"):
    """
    Extract the ROI region from a single confirmed-detection frame and save it
    as a lossless PNG.  Use this image as LOGO_PATH instead of a JPEG for much
    better template matching (no JPEG artifacts, exact broadcast colours/size).

    Usage:
        python detect_logo.py --extract 250.75
        → saves logo_from_video.png cropped to SEARCH_ROI at t=250.75s
    """
    if SEARCH_ROI is None:
        print("[!] Set SEARCH_ROI before extracting a template.")
        return
    x1, y1, x2, y2 = SEARCH_ROI
    W, H = 720, 576
    cmd = ["ffmpeg", "-ss", f"{timestamp_sec:.3f}", "-i", video_path,
           "-vf", f"scale={W}:{H}", "-vframes", "1",
           "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    frame_bytes = W * H * 3
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    data = proc.stdout.read(frame_bytes)
    proc.stdout.close(); proc.wait()
    if len(data) < frame_bytes:
        print(f"[!] Could not read frame at {timestamp_sec}s")
        return
    frame = np.frombuffer(data, dtype=np.uint8).reshape(H, W, 3)
    roi = frame[y1:y2, x1:x2]
    cv2.imwrite(out_path, roi)
    print(f"[+] Template saved → {out_path}  ({roi.shape[1]}×{roi.shape[0]} px)")
    print(f"    Set LOGO_PATH = \"{out_path}\" for best matching accuracy.")


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--extract":
        vp  = sys.argv[3] if len(sys.argv) > 3 else VIDEO_PATH
        out = sys.argv[4] if len(sys.argv) > 4 else "logo_from_video.png"
        extract_template(vp, float(sys.argv[2]), out)
        sys.exit(0)

    vp = sys.argv[1] if len(sys.argv) > 1 else VIDEO_PATH
    lp = sys.argv[2] if len(sys.argv) > 2 else LOGO_PATH
    oj = sys.argv[3] if len(sys.argv) > 3 else OUTPUT_JSON
    for p in (vp, lp):
        if not os.path.exists(p):
            print(f"[!] File not found: {p}")
            sys.exit(1)
    run(vp, lp, oj)
