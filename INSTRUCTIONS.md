# Ad Detection — Setup & Usage

Detects when an ad template appears in a broadcast image or video using CLIP embedding similarity.

---

## Requirements

- Python 3.11
- pyenv (for virtualenv management)
- aria2 (for model download)
- CUDA GPU recommended (CPU works but is slow)

---

## 1. Create the Virtual Environment

```bash
pyenv virtualenv 3.11.4 ad_detect
pyenv local ad_detect        # sets .python-version in this folder
```

---

## 2. Install Dependencies

```bash
pip install open_clip_torch tqdm pillow numpy opencv-python

# GPU (recommended):
pip install torch torchvision

# CPU only (smaller download):
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

---

## 3. Download the CLIP Model Weights

The model must be downloaded once before first use. The Python downloader stalls on some networks — use aria2 instead:

```bash
mkdir -p ~/clip_weights

aria2c \
  -x 8 -s 8 -k 5M \
  --dir ~/clip_weights \
  --out ViT-B-32.pt \
  "https://openaipublic.azureedge.net/clip/models/40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af/ViT-B-32.pt"
```

If aria2 is not installed: `sudo apt install aria2`

---

## 4. Prepare Your Files

Place the following in the project directory (`~/python/ad_detect/`):

| File | Description |
|------|-------------|
| `template.jpeg` | Small ad snippet (the thing to search for) |
| `frame.jpeg` | Single broadcast frame (for image detection) |
| `video.mp4` | Broadcast recording (for video detection) |

---

## 5. Detect Ad in a Single Image

```bash
python detect_ad.py \
  --template "template.jpeg" \
  --frame "frame.jpeg" \
  --checkpoint ~/clip_weights/ViT-B-32.pt
```

Output: annotated `result.jpg` with a bounding box around the detected ad.

**Key options:**

| Flag | Default | Description |
|------|---------|-------------|
| `--threshold` | `0.70` | Similarity cutoff; lower = more detections |
| `--scales` | `0.75 1.0 1.25 1.5` | Window size multipliers |
| `--top-k` | `5` | Number of candidate matches to print |
| `--output` | `result.jpg` | Output image path |

---

## 6. Detect Ad in a Video

```bash
python detect_video.py \
  --video "video.mp4" \
  --template "template.jpeg" \
  --checkpoint ~/clip_weights/ViT-B-32.pt \
  --output-csv results.csv
```

Output: table printed to terminal + optional CSV.

```
=== AD DETECTION RESULTS ===
  #     Start       End  Duration  Peak Score
-----------------------------------------------
  1   0:02:15   0:02:47       32s      0.8910
  2   0:14:22   0:14:38       16s      0.8470
```

**Key options:**

| Flag | Default | Description |
|------|---------|-------------|
| `--sample-fps` | `1.0` | Frames per second to scan (higher = slower but more precise) |
| `--threshold` | `0.70` | Similarity cutoff |
| `--gap-tolerance` | `2.0` | Seconds of gap to bridge between detections |
| `--lower-frac` | `0.333` | Fraction of frame height to scan from bottom (ad is in lower third) |
| `--output-csv` | None | Save results table to a CSV file |

**Quick test** (scans faster, good for verifying setup):

```bash
python detect_video.py \
  --video "video.mp4" \
  --template "template.jpeg" \
  --checkpoint ~/clip_weights/ViT-B-32.pt \
  --sample-fps 2
```

---

## 7. Tuning Tips

**Getting too many false positives** → raise `--threshold` (e.g. `0.75`)

**Missing appearances** → lower `--threshold` (e.g. `0.65`) or raise `--sample-fps`

**Segments being split when they shouldn't** → raise `--gap-tolerance` (e.g. `5`)

**Slow on CPU** → reduce `--scales` to just `1.0` and lower `--sample-fps` to `0.5`
