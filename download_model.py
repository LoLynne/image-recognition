"""
download_model.py — Downloads YOLOv3 weights, config, and COCO labels.
Only needs to be run once before using detect.py.
"""

import urllib.request
import os
import sys

MODEL_DIR = "models"
FILES = {
    "yolov3.weights": "https://pjreddie.com/media/files/yolov3.weights",
    "yolov3.cfg":     "https://raw.githubusercontent.com/pjreddie/darknet/master/cfg/yolov3.cfg",
    "coco.names":     "https://raw.githubusercontent.com/pjreddie/darknet/master/data/coco.names",
}


def progress(block_num, block_size, total_size):
    downloaded = block_num * block_size
    if total_size > 0:
        pct = min(downloaded / total_size * 100, 100)
        bar = "█" * int(pct // 2) + "░" * (50 - int(pct // 2))
        mb  = downloaded / 1_000_000
        sys.stdout.write(f"\r  [{bar}] {pct:5.1f}%  {mb:.1f} MB")
        sys.stdout.flush()
        if downloaded >= total_size:
            print()


def main():
    os.makedirs(MODEL_DIR, exist_ok=True)

    for filename, url in FILES.items():
        dest = os.path.join(MODEL_DIR, filename)
        if os.path.exists(dest):
            print(f"[SKIP] {filename} already exists.")
            continue
        print(f"[DOWN] Downloading {filename} ...")
        urllib.request.urlretrieve(url, dest, reporthook=progress)
        print(f"[OK]   Saved to {dest}")

    print("\n✅ All model files downloaded. You're ready to run detect.py!")


if __name__ == "__main__":
    main()
