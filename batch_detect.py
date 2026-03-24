"""
batch_detect.py — Run object detection on all images in a folder.
Results are saved to an output directory with bounding boxes drawn.
"""

import cv2
import os
import argparse
import json
from detect import load_model, detect_objects, parse_detections, draw_detections

SUPPORTED = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def run_batch(input_dir, output_dir, confidence):
    os.makedirs(output_dir, exist_ok=True)

    print("[INFO] Loading model...")
    net, output_layers, labels, colors = load_model()

    results = {}
    image_files = [
        f for f in os.listdir(input_dir)
        if os.path.splitext(f)[1].lower() in SUPPORTED
    ]

    if not image_files:
        print(f"[WARN] No supported images found in: {input_dir}")
        return

    print(f"[INFO] Processing {len(image_files)} image(s)...\n")

    for filename in sorted(image_files):
        src  = os.path.join(input_dir, filename)
        dest = os.path.join(output_dir, filename)

        frame = cv2.imread(src)
        if frame is None:
            print(f"  [SKIP] {filename} — could not read.")
            continue

        outs, h, w, elapsed = detect_objects(frame, net, output_layers)
        boxes, confidences, class_ids = parse_detections(
            outs, h, w, labels, confidence_thresh=confidence
        )
        frame, count = draw_detections(frame, boxes, confidences, class_ids, labels, colors)

        cv2.imwrite(dest, frame)

        detected = [labels[class_ids[i]] for i in range(len(class_ids))]
        results[filename] = {"count": count, "objects": detected, "inference_s": round(elapsed, 4)}
        print(f"  ✓ {filename:<30} {count} object(s)  [{elapsed:.3f}s]")

    # Save JSON summary
    summary_path = os.path.join(output_dir, "results.json")
    with open(summary_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n[INFO] Results saved to: {output_dir}")
    print(f"[INFO] JSON summary:     {summary_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Batch object detection")
    parser.add_argument("--input",      default="images",  help="Input image folder")
    parser.add_argument("--output",     default="output",  help="Output folder for results")
    parser.add_argument("--confidence", type=float, default=0.5, help="Confidence threshold")
    args = parser.parse_args()
    run_batch(args.input, args.output, args.confidence)
