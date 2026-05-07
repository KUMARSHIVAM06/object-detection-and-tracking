# 🎯 AI Object Detection & Tracking

**Task 4 — AI Internship Project**  
Real-time object detection using **YOLOv8** and object tracking using a **Centroid Tracker (SORT-style)** built with OpenCV and Flask.

---

## 🚀 Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run web app
python app.py

# Open browser
http://127.0.0.1:5000
```

---

## 📁 Project Structure

```
object_detection/
│
├── app.py               ← Flask web application (API + UI)
├── detector.py          ← Core YOLOv8 detection + Centroid Tracker
├── detect_image.py      ← Standalone image detection (CLI)
├── detect_video.py      ← Standalone video detection + tracking (CLI)
├── detect_webcam.py     ← Real-time webcam detection (live window)
├── requirements.txt     ← Dependencies
├── README.md
│
├── templates/
│   └── index.html       ← Web UI (MUST be in templates/)
├── uploads/             ← Uploaded input files
└── output/              ← Detection results saved here
```

---

## 🛠️ Features

| Feature | Details |
|---------|---------|
| **Model** | YOLOv8 (Nano/Small/Medium/Large/XLarge) |
| **Detection** | 80 COCO object classes |
| **Tracking** | Centroid Tracker (SORT-style) |
| **Inputs** | Image, Video, Webcam |
| **Output** | Annotated image/video with bounding boxes + IDs |
| **UI** | Dark-themed Flask web interface |
| **CLI** | 3 standalone command-line scripts |

---

## ⚙️ How It Works

```
Video Frame → YOLOv8 Detection → Bounding Boxes
      ↓
Centroid Tracker → Assign/Update Object IDs
      ↓
Draw Boxes + Labels + Track IDs → Output Frame
```

1. **YOLOv8** processes each frame and outputs bounding boxes with class + confidence
2. **Centroid Tracker** computes centroids of each box and uses distance matrix to assign consistent IDs across frames
3. Objects that disappear for >30 frames are removed from tracking
4. Annotated frames are written to output video

---

## 💻 CLI Usage

```bash
# Image detection
python detect_image.py --input photo.jpg --conf 0.4 --model n

# Video detection + tracking
python detect_video.py --input video.mp4 --conf 0.4 --model n

# Real-time webcam (opens live window, press Q to quit)
python detect_webcam.py --conf 0.4 --model n --cam 0
```

---

## 🧠 YOLOv8 Model Sizes

| Model | Speed | Accuracy | Use Case |
|-------|-------|----------|----------|
| Nano (n) | ⚡⚡⚡⚡ | ⭐⭐ | Real-time, low GPU |
| Small (s) | ⚡⚡⚡ | ⭐⭐⭐ | Balanced |
| Medium (m) | ⚡⚡ | ⭐⭐⭐⭐ | Better accuracy |
| Large (l) | ⚡ | ⭐⭐⭐⭐ | High accuracy |
| XLarge (x) | 🐢 | ⭐⭐⭐⭐⭐ | Best accuracy |

**Note:** Model weights download automatically on first run (~6MB for nano).

---

## 📦 Tech Stack

- **YOLOv8** (ultralytics) — Object detection
- **OpenCV** — Video I/O and frame processing
- **Flask** — Web application
- **NumPy** — Numerical operations
- **Centroid Tracker** — Custom SORT-style tracking

---

## 🎓 Internship

**Task 4: Object Detection and Tracking**  
AI Internship Program

---

## 📄 License

MIT License
