"""
detect.py — OpenCV Object Detection using YOLOv3 (DNN Module)
Supports: image files, video files, and live webcam feed.
"""

import cv2
import numpy as np
import argparse
import os
import time

# ── Config ──────────────────────────────────────────────────────────────────

MODEL_DIR    = "models"
WEIGHTS_PATH = os.path.join(MODEL_DIR, "yolov3.weights")
CONFIG_PATH  = os.path.join(MODEL_DIR, "yolov3.cfg")
LABELS_PATH  = os.path.join(MODEL_DIR, "coco.names")

CONFIDENCE_THRESHOLD = 0.5
NMS_THRESHOLD        = 0.4

# ── Helpers ──────────────────────────────────────────────────────────────────

def load_model():
    """Load YOLO model and class labels."""
    if not all(os.path.exists(p) for p in [WEIGHTS_PATH, CONFIG_PATH, LABELS_PATH]):
        raise FileNotFoundError(
            "Model files not found. Run: python download_model.py"
        )

    with open(LABELS_PATH) as f:
        labels = [line.strip() for line in f.readlines()]

    net = cv2.dnn.readNetFromDarknet(CONFIG_PATH, WEIGHTS_PATH)
    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

    layer_names   = net.getLayerNames()
    output_layers = [layer_names[i - 1] for i in net.getUnconnectedOutLayers()]

    # Assign a unique color per class
    np.random.seed(42)
    colors = np.random.randint(0, 255, size=(len(labels), 3), dtype="uint8")

    return net, output_layers, labels, colors


def detect_objects(frame, net, output_layers):
    """Run YOLO forward pass on a frame."""
    h, w = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(frame, 1 / 255.0, (416, 416),
                                  swapRB=True, crop=False)
    net.setInput(blob)
    start  = time.time()
    outs   = net.forward(output_layers)
    elapsed = time.time() - start
    return outs, h, w, elapsed


def parse_detections(outs, h, w, labels, confidence_thresh=CONFIDENCE_THRESHOLD):
    """Extract boxes, confidences, and class IDs from YOLO output."""
    boxes, confidences, class_ids = [], [], []

    for out in outs:
        for detection in out:
            scores     = detection[5:]
            class_id   = int(np.argmax(scores))
            confidence = float(scores[class_id])

            if confidence > confidence_thresh:
                cx, cy, bw, bh = (detection[:4] * np.array([w, h, w, h])).astype(int)
                x = int(cx - bw / 2)
                y = int(cy - bh / 2)
                boxes.append([x, y, int(bw), int(bh)])
                confidences.append(confidence)
                class_ids.append(class_id)

    return boxes, confidences, class_ids


def draw_detections(frame, boxes, confidences, class_ids, labels, colors):
    """Apply NMS and draw bounding boxes on the frame."""
    indices = cv2.dnn.NMSBoxes(boxes, confidences,
                                CONFIDENCE_THRESHOLD, NMS_THRESHOLD)
    count = 0
    if len(indices) > 0:
        for i in indices.flatten():
            x, y, bw, bh = boxes[i]
            color = [int(c) for c in colors[class_ids[i]]]
            label = f"{labels[class_ids[i]]}: {confidences[i]:.2f}"

            cv2.rectangle(frame, (x, y), (x + bw, y + bh), color, 2)
            cv2.rectangle(frame, (x, y - 22), (x + len(label) * 11, y), color, -1)
            cv2.putText(frame, label, (x, y - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            count += 1
    return frame, count


# ── Modes ────────────────────────────────────────────────────────────────────

def run_image(path, net, output_layers, labels, colors):
    """Detect objects in a single image file."""
    frame = cv2.imread(path)
    if frame is None:
        raise FileNotFoundError(f"Could not load image: {path}")

    outs, h, w, elapsed = detect_objects(frame, net, output_layers)
    boxes, confidences, class_ids = parse_detections(outs, h, w, labels)
    frame, count = draw_detections(frame, boxes, confidences, class_ids, labels, colors)

    print(f"[INFO] Detected {count} object(s) in {elapsed:.3f}s")

    out_path = "output_" + os.path.basename(path)
    cv2.imwrite(out_path, frame)
    print(f"[INFO] Saved result to: {out_path}")

    cv2.imshow("Detection", frame)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def run_video(source, net, output_layers, labels, colors):
    """Detect objects in a video file or live webcam (source=0)."""
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise IOError(f"Cannot open video source: {source}")

    print("[INFO] Press 'q' to quit.")
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        outs, h, w, elapsed = detect_objects(frame, net, output_layers)
        boxes, confidences, class_ids = parse_detections(outs, h, w, labels)
        frame, count = draw_detections(frame, boxes, confidences, class_ids, labels, colors)

        fps_label = f"FPS: {1/elapsed:.1f}  Objects: {count}"
        cv2.putText(frame, fps_label, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        cv2.imshow("Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description="OpenCV YOLOv3 Object Detector",
        formatter_class=argparse.RawTextHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python detect.py --image images/street.jpg\n"
            "  python detect.py --video samples/traffic.mp4\n"
            "  python detect.py --webcam\n"
            "  python detect.py --image images/dog.jpg --confidence 0.6\n"
        )
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--image",   type=str, help="Path to an input image")
    group.add_argument("--video",   type=str, help="Path to an input video")
    group.add_argument("--webcam",  action="store_true", help="Use live webcam")
    parser.add_argument("--confidence", type=float, default=CONFIDENCE_THRESHOLD,
                        help=f"Min detection confidence (default: {CONFIDENCE_THRESHOLD})")
    return parser.parse_args()


def main():
    args = parse_args()

    global CONFIDENCE_THRESHOLD
    CONFIDENCE_THRESHOLD = args.confidence

    print("[INFO] Loading YOLO model...")
    net, output_layers, labels, colors = load_model()
    print(f"[INFO] Loaded {len(labels)} class labels.")

    if args.image:
        run_image(args.image, net, output_layers, labels, colors)
    elif args.video:
        run_video(args.video, net, output_layers, labels, colors)
    elif args.webcam:
        run_video(0, net, output_layers, labels, colors)


if __name__ == "__main__":
    main()
