# =============================================================================
# CST 544 - Week 7: Real-Time Object Detection with YOLO
# =============================================================================
# This application uses a pre-trained YOLOv8 model to detect objects in real
# time from a webcam feed or video file using OpenCV.
# =============================================================================

import cv2
import time
import argparse
import sys
from pathlib import Path

# --- Import Ultralytics YOLO (YOLOv8) ---
try:
    from ultralytics import YOLO
except ImportError:
    print("[ERROR] 'ultralytics' package not found.")
    print("Run: pip install ultralytics")
    sys.exit(1)


def parse_args():
    """Parse optional command-line arguments for video source and model."""
    parser = argparse.ArgumentParser(
        description="Real-Time Object Detection with YOLOv8"
    )
    parser.add_argument(
        "--source",
        type=str,
        default="0",
        help="Video source: '0' for webcam, or path to a video file (default: 0)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="yolov8n.pt",
        help="YOLOv8 model weights to use (default: yolov8n.pt — nano, fastest)",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.4,
        help="Minimum confidence threshold for detections (default: 0.4)",
    )
    return parser.parse_args()


def load_model(model_name: str) -> YOLO:
    """
    Load the YOLO model. Ultralytics auto-downloads weights on first run.
    Available nano→xlarge: yolov8n.pt, yolov8s.pt, yolov8m.pt, yolov8l.pt, yolov8x.pt
    Larger models are more accurate but slower on CPU.
    """
    print(f"[INFO] Loading model: {model_name}")
    model = YOLO(model_name)

    # --- CPU / GPU selection ---
    # Ultralytics automatically uses CUDA if available; otherwise falls back to CPU.
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Running inference on: {device.upper()}")
    model.to(device)

    return model


def open_video_source(source: str) -> cv2.VideoCapture:
    """
    Open a webcam index or video file path.
    On Windows, tries DirectShow (DSHOW) first, then the default MSMF backend,
    because MSMF can fail with error -1072875772 when another app holds the camera.
    """
    src = int(source) if source.isdigit() else source

    # For webcam indices on Windows, prefer DirectShow — it is more permissive
    # than the default MSMF backend and avoids the -1072875772 read error.
    backends = (
        [(src, cv2.CAP_DSHOW), (src, cv2.CAP_MSMF), (src, cv2.CAP_ANY)]
        if isinstance(src, int)
        else [(src, cv2.CAP_ANY)]
    )

    cap = None
    for device, backend in backends:
        candidate = cv2.VideoCapture(device, backend)
        if candidate.isOpened():
            # Verify we can actually grab a frame before committing
            ok, _ = candidate.read()
            if ok:
                cap = candidate
                backend_name = {cv2.CAP_DSHOW: "DirectShow", cv2.CAP_MSMF: "MSMF"}.get(backend, "default")
                print(f"[INFO] Camera opened with backend: {backend_name}")
                break
            candidate.release()

    if cap is None:
        print(f"[ERROR] Cannot open video source: '{source}'")
        print("  - Close any app using the camera (Teams, Zoom, browser, etc.).")
        print("  - Try a different index: --source 1")
        print("  - Or point to a video file: --source path/to/video.mp4")
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print(f"[INFO] Video source opened: {source}")
    return cap


def draw_detections(frame, results, conf_threshold: float):
    """
    Draw bounding boxes, class labels, and confidence scores on the frame.
    Each detected object gets a green rectangle with a label above it.
    """
    # results[0].boxes contains all detections for the first (only) image
    for box in results[0].boxes:
        confidence = float(box.conf[0])
        if confidence < conf_threshold:
            continue  # skip low-confidence detections

        # Bounding box coordinates (top-left x, y and bottom-right x, y)
        x1, y1, x2, y2 = map(int, box.xyxy[0])

        # Class index and human-readable label from the model's name map
        class_id = int(box.cls[0])
        label = results[0].names[class_id]

        # Build the display string, e.g. "person 0.87"
        display_text = f"{label} {confidence:.2f}"

        # Draw bounding box rectangle (green, 2px thick)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # Draw a filled background rectangle behind the label for readability
        (text_w, text_h), baseline = cv2.getTextSize(
            display_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
        )
        cv2.rectangle(
            frame,
            (x1, y1 - text_h - baseline - 4),
            (x1 + text_w, y1),
            (0, 255, 0),
            cv2.FILLED,
        )

        # Draw label text in black over the green background
        cv2.putText(
            frame,
            display_text,
            (x1, y1 - baseline - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )

    return frame


def draw_fps(frame, fps: float):
    """Overlay the current frames-per-second counter in the top-left corner."""
    cv2.putText(
        frame,
        f"FPS: {fps:.1f}",
        (10, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 200, 255),
        2,
        cv2.LINE_AA,
    )
    return frame


def main():
    args = parse_args()

    # --- Load model ---
    model = load_model(args.model)

    # --- Open video source ---
    cap = open_video_source(args.source)

    print("[INFO] Starting detection loop. Press 'q' to quit.")

    # FPS tracking variables
    prev_time = time.time()
    fps = 0.0

    # ==========================================================================
    # Main detection loop — reads frames, runs inference, displays results
    # ==========================================================================
    while True:
        ret, frame = cap.read()
        if not ret:
            # End of video file or webcam disconnected
            print("[INFO] No more frames to read. Exiting.")
            break

        # --- Run YOLO inference on the current frame ---
        # verbose=False suppresses per-frame console output for cleaner logs
        results = model(frame, verbose=False)

        # --- Draw bounding boxes and labels onto the frame ---
        frame = draw_detections(frame, results, args.conf)

        # --- Calculate and display FPS ---
        curr_time = time.time()
        fps = 1.0 / (curr_time - prev_time + 1e-6)
        prev_time = curr_time
        frame = draw_fps(frame, fps)

        # --- Show the annotated frame in a named window ---
        cv2.imshow("YOLOv8 Real-Time Detection  |  Press Q to quit", frame)

        # --- Quit cleanly when the user presses 'q' ---
        if cv2.waitKey(1) & 0xFF == ord("q"):
            print("[INFO] Quit key pressed. Shutting down.")
            break

    # --- Release resources ---
    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Resources released. Goodbye.")


if __name__ == "__main__":
    main()
