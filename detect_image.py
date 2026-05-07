"""
detect_image.py — Standalone image detection script
Usage: python detect_image.py --input image.jpg --conf 0.4
"""
import argparse, os, cv2
from detector import process_image

def main():
    ap = argparse.ArgumentParser(description="YOLOv8 Image Object Detection")
    ap.add_argument("--input",  required=True, help="Input image path")
    ap.add_argument("--output", default=None,  help="Output image path")
    ap.add_argument("--conf",   type=float, default=0.4, help="Confidence threshold")
    ap.add_argument("--model",  default='n',
                    choices=['n','s','m','l','x'], help="YOLOv8 model size")
    a = ap.parse_args()

    if not os.path.exists(a.input):
        print(f"[ERROR] File not found: {a.input}")
        return

    out = a.output or a.input.rsplit('.',1)[0] + "_detected.jpg"
    os.makedirs("output", exist_ok=True)
    if not a.output:
        out = os.path.join("output", os.path.basename(out))

    print(f"\n[+] Processing: {a.input}")
    print(f"[+] Model: yolov8{a.model}.pt  |  Confidence: {a.conf}\n")

    result = process_image(a.input, out, conf=a.conf, model_size=a.model)

    print(f"\n{'='*45}")
    print(f"  Objects detected : {result['objects']}")
    print(f"  Classes          : {result['summary']}")
    print(f"  Inference time   : {result['time_ms']} ms")
    print(f"  Output saved     : {out}")
    print(f"{'='*45}")

if __name__ == "__main__":
    main()
