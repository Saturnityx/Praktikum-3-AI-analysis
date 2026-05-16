"""
Webcam Capture + YOLOv8 Analysis for macOS
------------------------------------------
Requirements:
    pip install opencv-python ultralytics Pillow

Usage:
    python webcam_yolo.py                  # capture + analyze, show result
    python webcam_yolo.py --save           # also save annotated image to disk
    python webcam_yolo.py --model yolov8m  # use a larger model (n/s/m/l/x)
    python webcam_yolo.py --no-preview     # skip the OpenCV display window
"""

import argparse
import sys
import time
from pathlib import Path
from datetime import datetime

import cv2
from ultralytics import YOLO
from PIL import Image


# ── CLI args ────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Webcam → YOLOv8 on macOS")
    parser.add_argument(
        "--model",
        default="yolov8n",
        choices=["yolov8n", "yolov8s", "yolov8m", "yolov8l", "yolov8x"],
        help="YOLOv8 model variant (n=fastest, x=most accurate). Default: yolov8n",
    )
    parser.add_argument(
        "--camera", type=int, default=0,
        help="Camera device index (0 = built-in FaceTime camera). Default: 0",
    )
    parser.add_argument(
        "--warmup", type=float, default=1.5,
        help="Seconds to let the camera warm up before capturing. Default: 1.5",
    )
    parser.add_argument(
        "--conf", type=float, default=0.25,
        help="Minimum confidence threshold (0-1). Default: 0.25",
    )
    parser.add_argument(
        "--save", action="store_true",
        help="Save the annotated image to disk.",
    )
    parser.add_argument(
        "--no-preview", dest="preview", action="store_false",
        help="Skip the OpenCV display window.",
    )
    parser.set_defaults(preview=True)
    return parser.parse_args()


# ── Camera helpers ───────────────────────────────────────────────────────────

def open_camera(index: int) -> cv2.VideoCapture:
    """Open the webcam; raises RuntimeError if it can't be accessed."""
    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        raise RuntimeError(
            f"Cannot open camera at index {index}. "
            "Make sure macOS has granted Terminal/Python camera access in:\n"
            "  System Settings → Privacy & Security → Camera"
        )
    # Prefer a decent resolution
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    return cap


def capture_frame(cap: cv2.VideoCapture, warmup_secs: float):
    """
    Read frames for `warmup_secs` so the sensor auto-exposure stabilises,
    then return the final frame as a BGR numpy array.
    """
    print(f"  ↳ Warming up camera for {warmup_secs}s …")
    deadline = time.time() + warmup_secs
    frame = None
    while time.time() < deadline:
        ok, frame = cap.read()
        if not ok:
            raise RuntimeError("Failed to read a frame from the camera.")
    return frame  # last captured frame


# ── YOLO helpers ─────────────────────────────────────────────────────────────

def load_model(model_name: str) -> YOLO:
    """Download (first run) and load a YOLOv8 model."""
    print(f"  ↳ Loading {model_name} …")
    return YOLO(f"{model_name}.pt")


def run_inference(model: YOLO, frame_bgr, conf: float):
    """
    Run YOLOv8 on a BGR frame.
    Returns (results, annotated_bgr_frame).
    """
    # ultralytics expects BGR by default when passing numpy arrays
    results = model(frame_bgr, conf=conf, verbose=False)
    annotated = results[0].plot()  # BGR frame with bounding boxes drawn
    return results[0], annotated


def print_detections(result) -> None:
    """Pretty-print detection summary to stdout."""
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        print("\n  No objects detected above confidence threshold.")
        return

    names = result.names  # {class_id: class_name}
    print(f"\n  {'CLASS':<20} {'CONFIDENCE':>10}  {'BOUNDING BOX (x1,y1,x2,y2)'}")
    print("  " + "─" * 70)
    for box in boxes:
        cls_id   = int(box.cls[0])
        label    = names[cls_id]
        conf_val = float(box.conf[0])
        xyxy     = [round(v) for v in box.xyxy[0].tolist()]
        print(f"  {label:<20} {conf_val:>10.2%}  {xyxy}")
    print(f"\n  Total detections: {len(boxes)}")


# ── Preview / save ───────────────────────────────────────────────────────────

def show_preview(annotated_bgr) -> None:
    """Display the annotated image in an OpenCV window until a key is pressed."""
    window = "YOLOv8 Detection — press any key to close"
    cv2.imshow(window, annotated_bgr)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def save_image(annotated_bgr) -> Path:
    """Save the annotated image and return its path."""
    ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = Path(f"yolo_result_{ts}.jpg")
    cv2.imwrite(str(path), annotated_bgr)
    return path


# ── Main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    args = parse_args()

    print("\n🎥  Step 1 — Opening webcam …")
    try:
        cap = open_camera(args.camera)
    except RuntimeError as e:
        sys.exit(f"[ERROR] {e}")

    try:
        frame = capture_frame(cap, args.warmup)
    finally:
        cap.release()

    print(f"     Captured frame: {frame.shape[1]}×{frame.shape[0]} px")

    print(f"\n🤖  Step 2 — Running YOLOv8 inference …")
    model  = load_model(args.model)
    result, annotated = run_inference(model, frame, conf=args.conf)

    print(f"\n📋  Step 3 — Detections (conf ≥ {args.conf:.0%}):")
    print_detections(result)

    if args.save:
        path = save_image(annotated)
        print(f"\n💾  Annotated image saved → {path.resolve()}")

    if args.preview:
        print("\n🖼   Showing annotated image (press any key to close) …")
        show_preview(annotated)

    print("\n✅  Done.\n")


if __name__ == "__main__":
    main()
