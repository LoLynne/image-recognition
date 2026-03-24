# 🔍 OpenCV Object Detection

Real-time object detection using **YOLOv3** and **OpenCV's DNN module** — no PyTorch or TensorFlow required. Detects 80 object classes from the [COCO dataset](https://cocodataset.org/) in images, videos, and live webcam feeds.

---

## Features

- 🖼️ **Image detection** — process a single image file
- 🎬 **Video detection** — process a video file frame-by-frame
- 📷 **Live webcam** — real-time detection with FPS overlay
- 📦 **Batch processing** — run on an entire folder with a JSON summary
- 🎨 **Color-coded bounding boxes** — unique color per object class
- ⚙️ **Configurable confidence threshold**

---

## Project Structure

```
image-recognition/
├── detect.py          # Main detection script (image / video / webcam)
├── batch_detect.py    # Batch process a folder of images
├── download_model.py  # One-time model download helper
├── requirements.txt
├── .gitignore
├── models/            # Config + labels tracked; weights downloaded locally
│   ├── yolov3.cfg
│   └── coco.names
├── images/            # Place your test images here
└── samples/           # Place your test videos here
```

---

## Quick Start

### 1. Clone & install dependencies

```bash
git clone https://github.com/YOUR_USERNAME/image-recognition.git
cd image-recognition
pip install -r requirements.txt
```

### 2. Download the YOLO model files

```bash
python download_model.py
```

This downloads three files into `models/`:
| File | Size | Description |
|------|------|-------------|
| `yolov3.weights` | ~236 MB | Pre-trained weights (COCO) |
| `yolov3.cfg` | ~8 KB | Network architecture |
| `coco.names` | ~1 KB | 80 class labels |

> ⚠️ `yolov3.weights` is excluded from git via `.gitignore` due to its size. Every user runs `download_model.py` once.

### 3. Run detection

```bash
# On an image
python detect.py --image images/street.jpg

# On a video file
python detect.py --video samples/traffic.mp4

# Live webcam
python detect.py --webcam

# Adjust confidence threshold (default: 0.5)
python detect.py --image images/dog.jpg --confidence 0.65
```

### 4. Batch process a folder

```bash
python batch_detect.py --input images/ --output output/
```

Results are saved to `output/` with bounding boxes drawn, plus a `results.json` summary.

---

## Detected Object Classes (80)

YOLO is trained on COCO, which includes:

> person, bicycle, car, motorcycle, airplane, bus, train, truck, boat, traffic light, fire hydrant, stop sign, parking meter, bench, bird, cat, dog, horse, sheep, cow, elephant, bear, zebra, giraffe, backpack, umbrella, handbag, tie, suitcase, frisbee, skis, snowboard, sports ball, kite, baseball bat, baseball glove, skateboard, surfboard, tennis racket, bottle, wine glass, cup, fork, knife, spoon, bowl, banana, apple, sandwich, orange, broccoli, carrot, hot dog, pizza, donut, cake, chair, couch, potted plant, bed, dining table, toilet, tv, laptop, mouse, remote, keyboard, cell phone, microwave, oven, toaster, sink, refrigerator, book, clock, vase, scissors, teddy bear, hair drier, toothbrush

---

## Output Example

Each detected object gets a **labeled bounding box** with the class name and confidence score. In video/webcam mode, a live FPS counter is shown in the top-left corner.

---

## Requirements

- Python 3.8+
- OpenCV 4.8+
- NumPy 1.24+
- No GPU required (runs on CPU via OpenCV DNN)

---

## How It Works

1. The input frame is converted to a **blob** (416×416, normalized)
2. The blob is passed through the **YOLOv3 network** via OpenCV's `dnn.readNetFromDarknet`
3. Raw detections are filtered by **confidence threshold**
4. **Non-Maximum Suppression (NMS)** removes overlapping boxes
5. Surviving boxes are drawn with labels onto the original frame

---

## Extending This Project

Some ideas to build on this:
- Swap in **YOLOv4** or **YOLOv8** (ONNX export) for better accuracy
- Add **object tracking** across video frames (SORT, DeepSORT)
- Log detections to a **CSV or SQLite database**
- Add a **Flask/FastAPI web interface** for uploads
- Fine-tune on a **custom dataset** using Roboflow or LabelImg

---

## License

MIT License — free to use and modify.

---

## Author

[Your Name](https://github.com/YOUR_USERNAME)
