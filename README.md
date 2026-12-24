<div align="center">

# 🏷️ Broadcast Ad & Logo Detection with CLIP

**Find every moment an ad or logo template appears on screen in broadcast video, with start time, end time, duration and confidence, using CLIP embedding similarity.**

![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-GPU-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![OpenCLIP](https://img.shields.io/badge/OpenCLIP-ViT--B%2F32-412991?style=flat-square)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=flat-square&logo=opencv&logoColor=white)
![PyAV](https://img.shields.io/badge/PyAV-fast%20decode-007808?style=flat-square)

</div>

---

## 📌 Overview

Media monitoring teams need to prove **when and for how long** a brand's on-screen ad or logo was visible. Instead of training a detector for every new brand, this tool takes **one small template image** and searches broadcast frames for it using **CLIP visual embeddings**. Any new ad can be tracked with zero training.

It works on single frames and on full recordings, and outputs a timeline of detected appearances.

```text
=== AD DETECTION RESULTS ===
  #     Start       End  Duration  Peak Score
-----------------------------------------------
  1   0:02:15   0:02:47       32s      0.8910
  2   0:14:22   0:14:38       16s      0.8470
```

## ✨ Highlights

- 🧠 **Zero-shot matching**: CLIP ViT-B/32 embeddings compare a template with multi-scale sliding windows, so no per-brand training is needed
- 🎯 **Targeted search**: scans only the screen regions where ads appear (e.g. the lower third), which cuts compute sharply
- ⚡ **GPU-optimized video pipeline**:
  - PyAV sequential decoding (no costly H.264 random seeks)
  - Cheap pixel pre-filter skips blank or uniform regions before touching the GPU
  - Batched, non-blocking host-to-GPU transfers, with resizing and normalization done on the GPU
  - `torch.autocast` fp16 inference (~2× faster on tensor cores) and `torch.compile`
- 🧩 **Clean segments**: nearby detections are merged with configurable gap tolerance into start/end intervals, exportable to CSV

## 🏗️ How It Works

```text
 template.jpeg ──► CLIP embed ───────────────┐
                                             ▼
 video.mp4 ─► PyAV decode ─► sample @ N fps ─► crop target regions
           ─► multi-scale windows ─► CLIP embed (fp16, batched)
           ─► cosine similarity ≥ threshold ─► merge into segments ─► table / CSV
```

## 🚀 Getting Started

```bash
# 1. Install dependencies (Python 3.11)
pip install -r requirements.txt
#    CPU-only PyTorch (smaller):
#    pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# 2. Download CLIP ViT-B/32 weights once (see INSTRUCTIONS.md)

# 3. Detect in a single frame
python detect_ad.py --template template.jpeg --frame frame.jpeg \
    --checkpoint ~/clip_weights/ViT-B-32.pt

# 4. Detect across a full video
python detect_video.py --video video.mp4 --template template.jpeg \
    --checkpoint ~/clip_weights/ViT-B-32.pt --output-csv results.csv
```

## ⚙️ Key Options

| Flag | Default | Description |
|---|---|---|
| `--threshold` | `0.70` | Similarity cutoff (lower = more detections) |
| `--sample-fps` | `1.0` | Frames per second to scan |
| `--gap-tolerance` | `2.0` | Seconds of gap to bridge between detections |
| `--lower-frac` | `0.333` | Fraction of frame height to scan from the bottom |
| `--scales` | `0.75 1.0 1.25 1.5` | Sliding-window size multipliers |
| `--output-csv` | none | Save the results table to CSV |

Full setup steps and tuning tips are in [`INSTRUCTIONS.md`](INSTRUCTIONS.md).

## 🧰 Tech Stack

Python · PyTorch · OpenCLIP (ViT-B/32) · PyAV · OpenCV · NumPy · Pillow

---

<div align="center">

Built by **[Zeeshan Ahmed](https://github.com/ZeeshanAhmed92)** · AI Engineer · [LinkedIn](https://www.linkedin.com/in/zeeshanahmed2015)

</div>
