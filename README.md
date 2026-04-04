# Logo Detection from Video

Detects brand logo appearances in broadcast video files and reports each segment's **exact start time, end time, and duration** — saved to JSON.

---

## How It Works

### Detection Pipeline

```
Video file
    │
    ▼
[ffmpeg pipe]  ←── yadif deinterlace + fps subsampling + scale to 720×576
    │                (handles interlaced MPEG-2 broadcasts that OpenCV cannot decode)
    │
    ▼ frame at t=0.5s, 1.0s, 1.5s …
┌───────────────────────────────────────────────────────────────────┐
│                     COARSE SCAN  (2 fps)                          │
│                                                                   │
│  ┌─────────────────────────────────────────────────────────────┐  │
│  │  1. Crop search area                                        │  │
│  │     ROI mode  → fixed region (e.g. bottom-right corner)    │  │
│  │     Full-frame mode → entire 720×576 frame                 │  │
│  └──────────────────────────┬──────────────────────────────────┘  │
│                             │                                     │
│  ┌──────────────────────────▼──────────────────────────────────┐  │
│  │  2. Multi-scale template matching                           │  │
│  │     Try scales: 0.3× 0.4× 0.5× 0.6× 0.7× 0.8× 1.0× 1.2×  │  │
│  │     Method: cv2.TM_CCOEFF_NORMED (normalised correlation)  │  │
│  │     Pass if best score ≥ TM_MIN (0.60)                     │  │
│  └──────────────────────────┬──────────────────────────────────┘  │
│                             │ candidate location                  │
│  ┌──────────────────────────▼──────────────────────────────────┐  │
│  │  3. Color histogram verification                            │  │
│  │     Build HSV hue histogram from logo's saturated pixels   │  │
│  │     Compare with candidate region histogram (correlation)  │  │
│  │     Pass if correlation ≥ COLOR_HIST_MIN (0.40)            │  │
│  │     → works for any logo color, auto-derived from image    │  │
│  │     → skipped automatically for near-black/white logos     │  │
│  └──────────────────────────┬──────────────────────────────────┘  │
│                             │ (full-frame mode only)              │
│  ┌──────────────────────────▼──────────────────────────────────┐  │
│  │  4. SIFT + RANSAC homography  [full-frame mode only]        │  │
│  │     Extract ~800 SIFT keypoints from logo and candidate     │  │
│  │     Match with BFMatcher + Lowe's ratio test (0.75)        │  │
│  │     Fit homography via RANSAC (5 px reprojection error)    │  │
│  │     Pass if inliers ≥ SIFT_MIN_INLIERS (4)                 │  │
│  │     → eliminates false positives from other red+white      │  │
│  │       elements at different locations in the frame         │  │
│  └──────────────────────────┬──────────────────────────────────┘  │
│                             │                                     │
│                         HIT  (ts, score)                          │
└───────────────────────────────────────────────────────────────────┘
    │
    ▼
[Merge hits into segments]  ←── bridge gaps ≤ GAP_SEC (6 s)
    │
    ▼
┌───────────────────────────────────────────────────────────────────┐
│               BOUNDARY REFINEMENT  (10 fps)                       │
│                                                                   │
│  For each coarse segment (start ± 2s  and  end ± 2s):            │
│    → seek with ffmpeg -ss to that window                          │
│    → re-run detection at 10 fps                                   │
│    → first hit  = refined start   (0.1 s accuracy)               │
│    → last  hit  = refined end     (0.1 s accuracy)               │
└───────────────────────────────────────────────────────────────────┘
    │
    ▼
  detections.json
```

---

## Requirements

```
Python  ≥ 3.10
opencv-python   (cv2)
numpy
ffmpeg          (CLI, must be on PATH)
ffprobe         (CLI, bundled with ffmpeg)
```

Install Python packages:
```bash
pip install opencv-python numpy
```

---

## Usage

```bash
# Default (uses VIDEO_PATH / LOGO_PATH / OUTPUT_JSON from config section)
python detect_logo.py

# Custom paths
python detect_logo.py  path/to/video.mp4  path/to/logo.jpg  output.json
```

---

## Configuration

All settings are at the top of `detect_logo.py`:

| Variable | Default | Description |
|---|---|---|
| `VIDEO_PATH` | `0800.mpd.mp4` | Input video |
| `LOGO_PATH` | `kamla pasand logo.jpeg` | Logo image to find |
| `OUTPUT_JSON` | `detections.json` | Results file |
| `SAMPLE_FPS` | `2` | Coarse scan rate (fps) |
| `REFINE_FPS` | `10` | Boundary refinement rate (fps) |
| `REFINE_WIN` | `2.0` | Seconds ± around each boundary to re-scan |
| `SEARCH_ROI` | `(580,470,720,576)` | Region to search; `None` = full frame |
| `TM_SCALES` | `[0.5…1.0]` | Logo scales to try during template match |
| `TM_MIN` | `0.60` | Template match confidence threshold |
| `COLOR_HIST_MIN` | `0.40` | Hue histogram correlation threshold (auto-adapts to any logo color; `0` = disable) |
| `SIFT_MIN_INLIERS` | `4` | RANSAC inlier count (full-frame mode) |
| `GAP_SEC` | `6.0` | Max gap to merge into one segment |
| `MIN_DURATION_SEC` | `1.5` | Drop segments shorter than this after refinement (false positive filter) |

---

## Output Format

```json
{
  "video": "0800.mpd.mp4",
  "logo": "kamla pasand logo.jpeg",
  "total_appearances": 21,
  "appearances": [
    {
      "index": 1,
      "start_hms": "00:04:11.000",
      "end_hms":   "00:04:14.500",
      "start_sec":    251.0,
      "end_sec":      254.5,
      "duration_sec":   3.5,
      "tm_score":     0.6657
    },
    ...
  ]
}
```

---

## Operating Modes

### ROI Mode (default — fast)

```python
SEARCH_ROI = (580, 470, 720, 576)   # x1, y1, x2, y2
```

- Restricts search to a fixed screen region
- ~3–4 min for a 1-hour video at 2 fps
- Best when you already know where the logo appears (sponsor badges, watermarks, tickers)
- SIFT step is **skipped** — TM + red ratio is sufficient when the ROI is tight

**When to use:** Same channel, same layout across multiple episodes.

### Full-Frame Mode (robust)

```python
SEARCH_ROI = None
```

- Searches the entire frame
- Adds SIFT + homography verification to control false positives
- ~10–15 min for a 1-hour video at 2 fps (SIFT adds time per candidate)
- Works regardless of where the logo appears on screen

**When to use:** Unknown channel, logo could appear anywhere, first-time analysis.

---

## Robustness — Honest Assessment

| Situation | Handled? | Notes |
|---|---|---|
| Fixed ROI, same channel | ✅ Very well | Calibrated for NDTV India |
| Different ROI position | ✅ | Set `SEARCH_ROI = None` |
| Logo smaller/larger | ✅ | `TM_SCALES` covers 0.3×–1.5× |
| Logo slightly rotated | ⚠️ Partially | TM fails; SIFT handles up to ~15° |
| Logo heavily rotated (>30°) | ❌ | Would need rotation-invariant matching |
| Different lighting/brightness | ⚠️ | `TM_CCOEFF_NORMED` is somewhat robust; extreme changes may require lower `TM_MIN` |
| Logo partially occluded | ⚠️ | Works if >60% of logo is visible |
| Compressed/blurry logo in video | ⚠️ | Lower `TM_MIN` to 0.50–0.55; also lower `RED_MIN` |
| Animated/flashing logo | ✅ | Boundary refinement catches edge frames |
| Interlaced MPEG-2 video | ✅ | ffmpeg yadif filter handles it |
| H.264 / H.265 video | ✅ | ffmpeg handles all common codecs |

### What can cause false positives

- Other brand logos with a similar **red-on-white rectangle** design (Nippon, MDH)
  → Fix: increase `TM_MIN` or switch to full-frame + SIFT mode
- News graphics with matching **color profile** (BREAKING, WAR ZONE banners)
  → Fix: tighten `SEARCH_ROI` to avoid the main content area
- Static sponsor cards that look very similar to the logo
  → These may be genuine matches — inspect manually

### What can cause false negatives (missed detections)

- Logo appears outside `SEARCH_ROI`
  → Fix: enlarge ROI or use `SEARCH_ROI = None`
- Logo appears at a scale outside `TM_SCALES` range
  → Fix: add smaller/larger values to `TM_SCALES`
- Logo appears with very different color due to compression or overlay effects
  → Fix: lower `RED_MIN` (e.g. 0.10) and check visually

---

## Tuning for a New Video

1. **First run** with `SEARCH_ROI = None` to find where the logo appears.
2. **Extract a sample frame** at a detected timestamp:
   ```bash
   ffmpeg -ss 251 -i video.mp4 -vframes 1 sample.jpg
   ```
3. Note the screen region — set `SEARCH_ROI` to that bounding box (adds a margin).
4. **Verify** by checking 2–3 detected frames and 2–3 non-detected frames visually.
5. If too many false positives → raise `TM_MIN` or `RED_MIN`.
6. If missing real appearances → lower `TM_MIN` (try 0.55) or widen `SEARCH_ROI`.
