"""
detect_video.py — Standalone video detection + tracking script
Usage: python detect_video.py --input video.mp4
"""
import argparse, os, sys
from detector import process_video

def progress(frame_no, total, pct):
    bar = '█' * (pct // 5) + '░' * (20 - pct // 5)
    sys.stdout.write(f"\r  [{bar}] {pct}% ({frame_no}/{total} frames)")
    sys.stdout.flush()

def main():
    ap = argparse.ArgumentParser(description="YOLOv8 + Tracking on Video")
    ap.add_argument("--input",  required=True, help="Input video path")
    ap.add_argument("--output", default=None,  help="Output video path")
    ap.add_argument("--conf",   type=float, default=0.4)
    ap.add_argument("--model",  default='n', choices=['n','s','m','l','x'])
    a = ap.parse_args()

    if not os.path.exists(a.input):
        print(f"[ERROR] File not found: {a.input}")
        return

    os.makedirs("output", exist_ok=True)
    out = a.output or os.path.join("output",
          os.path.basename(a.input).rsplit('.',1)[0] + "_tracked.mp4")

    print(f"\n[+] Processing: {a.input}")
    print(f"[+] Model: yolov8{a.model}.pt  |  Confidence: {a.conf}")
    print(f"[+] Output: {out}\n")

    result = process_video(a.input, out, conf=a.conf,
                           model_size=a.model, progress_cb=progress)
    print(f"\n\n{'='*45}")
    print(f"  Frames processed : {result['frames']}")
    print(f"  Processing time  : {result['time_s']}s")
    print(f"  Output saved     : {out}")
    print(f"{'='*45}")

if __name__ == "__main__":
    main()
