"""
detect_webcam.py — Real-time webcam object detection + tracking
Usage: python detect_webcam.py
Press Q to quit.
"""
import cv2, time, argparse
from detector import YOLODetector, CentroidTracker, draw_detections, draw_tracking, draw_stats

def main():
    ap = argparse.ArgumentParser(description="Real-time Webcam Detection")
    ap.add_argument("--conf",  type=float, default=0.4)
    ap.add_argument("--model", default='n', choices=['n','s','m','l','x'])
    ap.add_argument("--cam",   type=int,   default=0, help="Camera index")
    a = ap.parse_args()

    print(f"\n[+] Loading YOLOv8{a.model} model...")
    detector = YOLODetector(model_size=a.model, conf=a.conf)
    tracker  = CentroidTracker(max_disappeared=20)

    cap = cv2.VideoCapture(a.cam)
    if not cap.isOpened():
        print("[ERROR] Cannot open webcam!")
        return

    print("[+] Webcam opened. Press Q to quit.\n")

    t_start  = time.time()
    frame_no = 0
    fps      = 0
    fps_timer = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        boxes, scores, class_ids, class_names = detector.detect(frame)
        tracker.update(boxes, class_names)

        frame = draw_detections(frame, boxes, scores, class_ids, class_names)
        frame = draw_tracking(frame, tracker)

        elapsed = time.time() - t_start
        frame   = draw_stats(frame, len(tracker.objects), fps, elapsed)

        # FPS calculation
        frame_no += 1
        if time.time() - fps_timer >= 1.0:
            fps = frame_no / elapsed
            fps_timer = time.time()

        cv2.imshow("YOLOv8 Object Detection + Tracking  [Q to quit]", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"\n[+] Done! Processed {frame_no} frames in {elapsed:.1f}s")

if __name__ == "__main__":
    main()
