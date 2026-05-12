"""
detector.py
-----------
Core object detection (YOLOv8 via ultralytics) +
Simple SORT-style centroid tracker for object tracking.

Supports:
  - Image detection
  - Video detection + tracking
  - Webcam real-time detection
"""

import cv2
import numpy as np
import os
import time
from datetime import datetime
import torch

# Patch torch.load to bypass weights_only=True default in PyTorch 2.6+
# This fixes the WeightsUnpickler error when loading ultralytics YOLO models.
_original_torch_load = torch.load
def _patched_torch_load(*args, **kwargs):
    kwargs['weights_only'] = False
    return _original_torch_load(*args, **kwargs)
torch.load = _patched_torch_load

# ── COCO class names (80 classes) ────────────────────────────
COCO_CLASSES = [
    'person','bicycle','car','motorcycle','airplane','bus','train','truck',
    'boat','traffic light','fire hydrant','stop sign','parking meter','bench',
    'bird','cat','dog','horse','sheep','cow','elephant','bear','zebra','giraffe',
    'backpack','umbrella','handbag','tie','suitcase','frisbee','skis','snowboard',
    'sports ball','kite','baseball bat','baseball glove','skateboard','surfboard',
    'tennis racket','bottle','wine glass','cup','fork','knife','spoon','bowl',
    'banana','apple','sandwich','orange','broccoli','carrot','hot dog','pizza',
    'donut','cake','chair','couch','potted plant','bed','dining table','toilet',
    'tv','laptop','mouse','remote','keyboard','cell phone','microwave','oven',
    'toaster','sink','refrigerator','book','clock','vase','scissors',
    'teddy bear','hair drier','toothbrush'
]

# ── Distinct colors for each class ───────────────────────────
np.random.seed(42)
COLORS = np.random.randint(0, 255, size=(len(COCO_CLASSES), 3), dtype=np.uint8)


# ══════════════════════════════════════════════════════════════
#  Simple Centroid Tracker (SORT-style, no extra library needed)
# ══════════════════════════════════════════════════════════════
class CentroidTracker:
    def __init__(self, max_disappeared=30):
        self.next_id      = 0
        self.objects      = {}   # id → centroid
        self.disappeared  = {}   # id → frames missing
        self.class_names  = {}   # id → class name
        self.max_dis      = max_disappeared

    def register(self, centroid, class_name):
        self.objects[self.next_id]     = centroid
        self.disappeared[self.next_id] = 0
        self.class_names[self.next_id] = class_name
        self.next_id += 1

    def deregister(self, oid):
        del self.objects[oid]
        del self.disappeared[oid]
        del self.class_names[oid]

    def update(self, rects, class_names_list):
        """
        rects           : list of (x1,y1,x2,y2)
        class_names_list: list of class names matching rects
        Returns         : dict {id: (cx,cy)}
        """
        if len(rects) == 0:
            for oid in list(self.disappeared):
                self.disappeared[oid] += 1
                if self.disappeared[oid] > self.max_dis:
                    self.deregister(oid)
            return self.objects

        input_centroids = []
        for (x1, y1, x2, y2) in rects:
            cx = int((x1 + x2) / 2)
            cy = int((y1 + y2) / 2)
            input_centroids.append((cx, cy))

        if len(self.objects) == 0:
            for i, c in enumerate(input_centroids):
                self.register(c, class_names_list[i])
        else:
            obj_ids   = list(self.objects.keys())
            obj_cents = list(self.objects.values())

            # Compute distance matrix
            D = np.zeros((len(obj_cents), len(input_centroids)))
            for i, oc in enumerate(obj_cents):
                for j, ic in enumerate(input_centroids):
                    D[i, j] = np.linalg.norm(np.array(oc) - np.array(ic))

            rows = D.min(axis=1).argsort()
            cols = D.argmin(axis=1)[rows]

            used_rows, used_cols = set(), set()
            for r, c in zip(rows, cols):
                if r in used_rows or c in used_cols:
                    continue
                oid = obj_ids[r]
                self.objects[oid]    = input_centroids[c]
                self.class_names[oid] = class_names_list[c]
                self.disappeared[oid] = 0
                used_rows.add(r); used_cols.add(c)

            unused_rows = set(range(D.shape[0])) - used_rows
            unused_cols = set(range(D.shape[1])) - used_cols

            for r in unused_rows:
                oid = obj_ids[r]
                self.disappeared[oid] += 1
                if self.disappeared[oid] > self.max_dis:
                    self.deregister(oid)

            for c in unused_cols:
                self.register(input_centroids[c], class_names_list[c])

        return self.objects


# ══════════════════════════════════════════════════════════════
#  YOLOv8 Detector
# ══════════════════════════════════════════════════════════════
class YOLODetector:
    def __init__(self, model_size='n', conf=0.4, iou=0.45):
        """
        model_size: 'n' (nano/fastest), 's', 'm', 'l', 'x'
        conf      : confidence threshold
        iou       : IOU threshold for NMS
        """
        self.conf  = conf
        self.iou   = iou
        self.model = None
        self._load_model(model_size)

    def _load_model(self, size):
        try:
            from ultralytics import YOLO
            model_name = f"yolov8{size}.pt"
            print(f"[+] Loading {model_name} (downloads on first run)...")
            self.model = YOLO(model_name)
            print(f"[+] Model loaded: {model_name}")
        except ImportError:
            print("[!] ultralytics not installed. Run: pip install ultralytics")
            raise
        except Exception as e:
            print(f"[!] Model load error: {e}")
            raise

    def detect(self, frame):
        """
        Run detection on a single frame.
        Returns: boxes [(x1,y1,x2,y2)], scores [float], class_ids [int], class_names [str]
        """
        results = self.model(frame, conf=self.conf, iou=self.iou, verbose=False)[0]
        boxes, scores, class_ids, class_names = [], [], [], []

        for box in results.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            score   = float(box.conf[0])
            cls_id  = int(box.cls[0])
            cls_name = COCO_CLASSES[cls_id] if cls_id < len(COCO_CLASSES) else str(cls_id)
            boxes.append((x1, y1, x2, y2))
            scores.append(score)
            class_ids.append(cls_id)
            class_names.append(cls_name)

        return boxes, scores, class_ids, class_names


# ══════════════════════════════════════════════════════════════
#  Drawing helpers
# ══════════════════════════════════════════════════════════════
def draw_detections(frame, boxes, scores, class_ids, class_names, track_ids=None):
    """Draw bounding boxes, labels, and (optionally) track IDs."""
    for i, (x1, y1, x2, y2) in enumerate(boxes):
        color = tuple(int(c) for c in COLORS[class_ids[i] % len(COLORS)])
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        label = f"{class_names[i]} {scores[i]:.2f}"
        if track_ids and i < len(track_ids):
            label = f"ID:{track_ids[i]} {label}"

        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)
        cv2.putText(frame, label, (x1 + 2, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    return frame


def draw_tracking(frame, tracker):
    """Draw centroid dots + track ID labels."""
    for oid, (cx, cy) in tracker.objects.items():
        cls_name = tracker.class_names.get(oid, '?')
        cv2.circle(frame, (cx, cy), 5, (0, 255, 0), -1)
        cv2.putText(frame, f"ID {oid} ({cls_name})", (cx - 10, cy - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
    return frame


def draw_stats(frame, n_objects, fps, elapsed):
    """Draw stats overlay."""
    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (240, 80), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)
    cv2.putText(frame, f"Objects: {n_objects}", (8, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    cv2.putText(frame, f"FPS: {fps:.1f}", (8, 46),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)
    cv2.putText(frame, f"Time: {elapsed:.1f}s", (8, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 200, 0), 2)
    return frame


# ══════════════════════════════════════════════════════════════
#  Process IMAGE
# ══════════════════════════════════════════════════════════════
def process_image(input_path, output_path, conf=0.4, model_size='n'):
    detector = YOLODetector(model_size=model_size, conf=conf)
    frame    = cv2.imread(input_path)
    if frame is None:
        raise ValueError(f"Cannot read image: {input_path}")

    t0 = time.time()
    boxes, scores, class_ids, class_names = detector.detect(frame)
    elapsed = time.time() - t0

    frame = draw_detections(frame, boxes, scores, class_ids, class_names)

    # Summary text
    counts = {}
    for cn in class_names:
        counts[cn] = counts.get(cn, 0) + 1
    summary = " | ".join([f"{v}× {k}" for k, v in counts.items()])

    cv2.imwrite(output_path, frame)
    return {
        "objects":  len(boxes),
        "classes":  counts,
        "summary":  summary or "No objects detected",
        "time_ms":  round(elapsed * 1000, 1),
        "out_path": output_path,
    }


# ══════════════════════════════════════════════════════════════
#  Process VIDEO
# ══════════════════════════════════════════════════════════════
def process_video(input_path, output_path, conf=0.4, model_size='n',
                  progress_cb=None):
    detector = YOLODetector(model_size=model_size, conf=conf)
    tracker  = CentroidTracker(max_disappeared=30)

    cap  = cv2.VideoCapture(input_path)
    fps  = cap.get(cv2.CAP_PROP_FPS) or 25
    w    = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h    = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total= int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out    = cv2.VideoWriter(output_path, fourcc, fps, (w, h))

    frame_no  = 0
    t_start   = time.time()
    all_classes = {}

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        t0 = time.time()
        boxes, scores, class_ids, class_names = detector.detect(frame)

        # Update tracker
        tracker.update(boxes, class_names)

        # Draw
        frame = draw_detections(frame, boxes, scores, class_ids, class_names)
        frame = draw_tracking(frame, tracker)

        elapsed = time.time() - t_start
        cur_fps = frame_no / elapsed if elapsed > 0 else 0
        frame   = draw_stats(frame, len(tracker.objects), cur_fps, elapsed)

        out.write(frame)
        frame_no += 1

        for cn in class_names:
            all_classes[cn] = all_classes.get(cn, 0) + 1

        if progress_cb and frame_no % 10 == 0:
            pct = round(frame_no / total * 100) if total else 0
            progress_cb(frame_no, total, pct)

    cap.release()
    out.release()

    return {
        "frames":   frame_no,
        "classes":  all_classes,
        "time_s":   round(time.time() - t_start, 1),
        "out_path": output_path,
    }


# ══════════════════════════════════════════════════════════════
#  Webcam (save N seconds)
# ══════════════════════════════════════════════════════════════
def process_webcam(output_path, duration=10, conf=0.4, model_size='n', camera_index=0):
    detector = YOLODetector(model_size=model_size, conf=conf)
    tracker  = CentroidTracker(max_disappeared=20)

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open webcam (index {camera_index}). Please check your connection and camera permissions.")
    fps = 20
    w   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out    = cv2.VideoWriter(output_path, fourcc, fps, (w, h))

    t_start = time.time()
    frame_no = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if time.time() - t_start > duration:
            break

        boxes, scores, class_ids, class_names = detector.detect(frame)
        tracker.update(boxes, class_names)

        frame = draw_detections(frame, boxes, scores, class_ids, class_names)
        frame = draw_tracking(frame, tracker)
        elapsed = time.time() - t_start
        frame = draw_stats(frame, len(tracker.objects),
                           frame_no / elapsed if elapsed > 0 else 0, elapsed)
        out.write(frame)
        frame_no += 1

    cap.release()
    out.release()
    
    if frame_no == 0:
        if os.path.exists(output_path):
            os.remove(output_path)
        raise RuntimeError(f"No frames captured from webcam (index {camera_index}). This is usually a macOS permissions issue. Please grant your terminal camera access and try again.")
        
    return {"frames": frame_no, "out_path": output_path}


if __name__ == "__main__":
    print("Object Detection module loaded. Use app.py for web interface.")
