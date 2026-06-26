# CST 544 — Week 7: Real-Time Object Detection with YOLOv8

A local, real-time object detection application built with **YOLOv8** and **OpenCV**.
Detects objects from a live webcam feed or video file, draws bounding boxes with class
labels and confidence scores, and displays everything in a live preview window.

---

## How It Works

```
Webcam / Video File
        │
        ▼
  OpenCV VideoCapture          ← reads frames one at a time
        │
        ▼
  YOLOv8 Inference (ultralytics) ← runs the pre-trained neural network
        │                           on each frame (CPU or GPU)
        ▼
  Bounding Box Rendering       ← overlays boxes, labels, and confidence
        │
        ▼
  cv2.imshow()                 ← displays the annotated frame live
        │
        ▼
  Press Q → clean shutdown     ← releases camera + destroys window
```

YOLOv8 (You Only Look Once, version 8) is a single-stage object detector. It processes
the entire image in one forward pass of the neural network, predicting bounding boxes
and class probabilities simultaneously. This architecture is what makes YOLO fast enough
for real-time use even on a standard laptop CPU.

---

## Quick Start

### 1 — Install dependencies

```bash
pip install -r requirements.txt
```

> On first run, `ultralytics` will automatically download the YOLOv8 nano weights
> (`yolov8n.pt`, ~6 MB) from the Ultralytics CDN.

### 2 — Run with default webcam

```bash
python realtime_yolo_app.py
```

### 3 — Run with a video file

```bash
python realtime_yolo_app.py --source path/to/video.mp4
```

### 4 — Run with a different model or confidence threshold

```bash
# Larger model (more accurate, slower)
python realtime_yolo_app.py --model yolov8s.pt

# Only show detections with ≥ 70 % confidence
python realtime_yolo_app.py --conf 0.7
```

Press **Q** in the detection window to quit cleanly at any time.

---

## Command-Line Options

| Flag | Default | Description |
|------|---------|-------------|
| `--source` | `0` | `0` for default webcam, `1`/`2` for additional cameras, or a video file path |
| `--model` | `yolov8n.pt` | Model weights file — see Model Selection below |
| `--conf` | `0.4` | Confidence threshold (0.0–1.0); lower = more detections, higher = fewer false positives |

---

## Model Selection

YOLOv8 ships in five sizes. Choose based on your hardware:

| Model | Size | Speed (CPU) | Accuracy |
|-------|------|-------------|----------|
| `yolov8n.pt` | ~6 MB | Fastest | Good |
| `yolov8s.pt` | ~22 MB | Fast | Better |
| `yolov8m.pt` | ~52 MB | Moderate | Good+ |
| `yolov8l.pt` | ~87 MB | Slow | Great |
| `yolov8x.pt` | ~130 MB | Slowest | Best |

**Recommendation for assignment use:** `yolov8n.pt` (default) runs at 10–20 FPS on most
modern laptop CPUs. If you have a CUDA-capable GPU, the same nano model runs at 60+ FPS.

All models are pre-trained on the **COCO dataset** (80 object classes: person, car,
dog, laptop, chair, etc.).

---

## CPU / GPU Fallback

The application detects CUDA availability at startup via `torch.cuda.is_available()`:

- **GPU available** → inference runs on CUDA, typically 3–10× faster.
- **No GPU** → inference runs on CPU automatically; no configuration change needed.

A status message is printed at startup:

```
[INFO] Running inference on: CPU
```

or

```
[INFO] Running inference on: CUDA
```

---

## Project Structure

```
Week7/
├── realtime_yolo_app.py   ← main application
├── requirements.txt       ← Python dependencies
└── README.md              ← this file
```

Model weights (`.pt` files) are downloaded automatically by `ultralytics` to its
internal cache directory the first time the application runs.

---

## How the Application Works — Section by Section

### Argument Parsing (`parse_args`)
Reads optional CLI flags so the script can be re-used without editing source code.
Defaults make it work out of the box with just `python realtime_yolo_app.py`.

### Model Loading (`load_model`)
Loads pre-trained YOLOv8 weights. `ultralytics` handles the download on first use.
`torch.cuda.is_available()` controls whether inference targets CUDA or CPU.

### Video Source (`open_video_source`)
`cv2.VideoCapture` handles both integer device indices (webcams) and file paths.
Resolution is capped at 640×480 to keep per-frame inference time low on CPU.

### Inference Loop (`main`)
The core loop reads one frame, calls `model(frame)`, draws results, and shows the
annotated frame. `cv2.waitKey(1)` keeps the window responsive and checks for the
quit key without blocking.

### Drawing (`draw_detections`)
Iterates over detected boxes, filters by confidence, draws a green rectangle, and
overlays a filled label background with class name and confidence score.

### FPS Counter (`draw_fps`)
Measures elapsed time per frame and displays a rolling FPS estimate in the corner
so you can monitor performance in real time.

---

## Scaling Strategies

| Strategy | Benefit |
|----------|---------|
| Use `yolov8n.pt` on CPU | Highest FPS on constrained hardware |
| Lower input resolution (e.g., 320×240) | Reduces inference time roughly proportionally |
| Use GPU (CUDA or MPS) | 3–10× speedup; no code change needed |
| Batch frames | Possible in offline processing; not practical for live feeds |
| TensorRT / ONNX export | For production/edge deployment — model quantization cuts latency further |
| Multi-threading | Decouple frame capture from inference to avoid I/O bottlenecks |

---

## Ethical Concerns

Real-time object detection with person detection capabilities raises important ethical
questions that practitioners must consider:

- **Privacy**: Continuous video analysis of people without consent violates privacy
  expectations. Any deployment in public or semi-public spaces requires clear disclosure.
- **Surveillance misuse**: The same technology that detects a person walking into a store
  can be used for mass surveillance or tracking individuals across time.
- **Bias in training data**: COCO-trained models may underperform on demographic groups
  underrepresented in the training set, leading to unequal accuracy.
- **Consent**: Users of any system powered by this technology should be informed that
  computer vision is active and what data, if any, is retained.
- **Data retention**: Even in local deployments, video frames or detection logs could be
  stored inadvertently. Default-to-not-storing is the safer design choice.

This application processes video only in memory and stores nothing to disk, which
minimizes risk for an educational context.

---

## Challenges and Insights

- **CPU performance**: A single YOLOv8n forward pass takes 40–80 ms on a mid-range CPU,
  yielding ~12–25 FPS — sufficient for object detection but below broadcast-quality video.
  GPU acceleration or a smaller input resolution closes this gap significantly.
- **Model download on first run**: The automatic weight download is convenient but
  requires internet access. For fully offline environments, download `yolov8n.pt` manually
  from the Ultralytics GitHub releases and place it in the working directory.
- **Class coverage**: COCO's 80 classes cover everyday objects well but miss domain-
  specific objects (medical equipment, industrial parts, etc.). Fine-tuning on a custom
  dataset would be needed for specialized applications.
- **Confidence tuning**: The default threshold of 0.4 balances recall and precision for
  general use. Indoor, well-lit environments may benefit from a higher threshold (0.6+)
  to reduce false positives.

---

## Troubleshooting

### Webcam not opening

```
[ERROR] Cannot open video source: '0'
```

- Make sure no other application (Teams, Zoom, etc.) is using the camera.
- On Windows, check Privacy Settings → Camera and ensure app access is enabled.
- Try `--source 1` if you have multiple cameras and device 0 is the wrong one.
- On some systems, install `opencv-python-headless` instead of `opencv-python` if you
  see import errors, then switch back to `opencv-python` for GUI support.

### Package installation errors

```
ERROR: Could not find a version that satisfies the requirement ultralytics
```

- Ensure pip is up to date: `python -m pip install --upgrade pip`
- Use a virtual environment to avoid conflicts: `python -m venv venv && venv\Scripts\activate`
- Python 3.8+ is required; check with `python --version`.

### Model download fails

```
OSError: [WinError 10060] A connection attempt failed
```

- Download `yolov8n.pt` manually from:
  `https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8n.pt`
  and place it in the same folder as `realtime_yolo_app.py`.

### Window does not appear / immediate crash

- Ensure `opencv-python` (not `opencv-python-headless`) is installed — headless builds
  omit the GUI (`cv2.imshow`) functionality.
- On WSL (Windows Subsystem for Linux), GUI windows require an X server. Run the
  application from a native Windows terminal instead.

### Very low FPS (< 5)

- Use the nano model: `--model yolov8n.pt`
- Reduce resolution by editing `cap.set(cv2.CAP_PROP_FRAME_WIDTH, 320)` in the source.
- Close other CPU-intensive applications.
- If you have a compatible NVIDIA GPU, install the CUDA version of PyTorch:
  ```bash
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
  ```
