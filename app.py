"""
app.py — Flask web application for Object Detection & Tracking
Run  : python app.py
Open : http://127.0.0.1:5000
"""

import os, threading, uuid, json
from datetime import datetime
from flask import (
    Flask, render_template, request, jsonify,
    send_file, url_for
)

app = Flask(__name__)

UPLOAD_DIR = "uploads"
OUTPUT_DIR = "output"
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

ALLOWED_IMG = {'jpg','jpeg','png','bmp','webp'}
ALLOWED_VID = {'mp4','avi','mov','mkv','webm'}

# ── Job tracking ──────────────────────────────────────────────
jobs = {}   # job_id → {status, result, error, progress}


def allowed(filename, allowed_set):
    return '.' in filename and filename.rsplit('.',1)[1].lower() in allowed_set


# ── Routes ────────────────────────────────────────────────────
@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/detect/image', methods=['POST'])
def detect_image():
    if 'file' not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    f = request.files['file']
    if not allowed(f.filename, ALLOWED_IMG):
        return jsonify({"error": "Invalid image format"}), 400

    conf       = float(request.form.get('conf', 0.4))
    model_size = request.form.get('model', 'n')

    job_id   = str(uuid.uuid4())[:8]
    ext      = f.filename.rsplit('.',1)[1].lower()
    in_path  = os.path.join(UPLOAD_DIR, f"{job_id}_input.{ext}")
    out_path = os.path.join(OUTPUT_DIR, f"{job_id}_result.jpg")
    f.save(in_path)

    jobs[job_id] = {"status": "running", "result": None, "error": None, "progress": 0}

    def run():
        try:
            from detector import process_image
            result = process_image(in_path, out_path, conf=conf, model_size=model_size)
            jobs[job_id]["result"]   = result
            jobs[job_id]["status"]   = "done"
            jobs[job_id]["progress"] = 100
        except Exception as e:
            jobs[job_id]["error"]  = str(e)
            jobs[job_id]["status"] = "error"

    threading.Thread(target=run, daemon=True).start()
    return jsonify({"job_id": job_id})


@app.route('/api/detect/video', methods=['POST'])
def detect_video():
    if 'file' not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    f = request.files['file']
    if not allowed(f.filename, ALLOWED_VID):
        return jsonify({"error": "Invalid video format"}), 400

    conf       = float(request.form.get('conf', 0.4))
    model_size = request.form.get('model', 'n')

    job_id   = str(uuid.uuid4())[:8]
    ext      = f.filename.rsplit('.',1)[1].lower()
    in_path  = os.path.join(UPLOAD_DIR, f"{job_id}_input.{ext}")
    out_path = os.path.join(OUTPUT_DIR, f"{job_id}_result.mp4")
    f.save(in_path)

    jobs[job_id] = {"status": "running", "result": None, "error": None, "progress": 0}

    def progress_cb(frame_no, total, pct):
        jobs[job_id]["progress"] = pct

    def run():
        try:
            from detector import process_video
            result = process_video(in_path, out_path, conf=conf,
                                   model_size=model_size, progress_cb=progress_cb)
            jobs[job_id]["result"]   = result
            jobs[job_id]["status"]   = "done"
            jobs[job_id]["progress"] = 100
        except Exception as e:
            jobs[job_id]["error"]  = str(e)
            jobs[job_id]["status"] = "error"

    threading.Thread(target=run, daemon=True).start()
    return jsonify({"job_id": job_id})


@app.route('/api/detect/webcam', methods=['POST'])
def detect_webcam():
    data       = request.get_json() or {}
    duration   = int(data.get('duration', 10))
    conf       = float(data.get('conf', 0.4))
    model_size = data.get('model', 'n')
    cam_index  = int(data.get('cam', 0))

    job_id   = str(uuid.uuid4())[:8]
    out_path = os.path.join(OUTPUT_DIR, f"{job_id}_webcam.mp4")

    jobs[job_id] = {"status": "running", "result": None, "error": None, "progress": 0}

    def run():
        try:
            from detector import process_webcam
            result = process_webcam(out_path, duration=duration,
                                    conf=conf, model_size=model_size, camera_index=cam_index)
            jobs[job_id]["result"]   = result
            jobs[job_id]["status"]   = "done"
            jobs[job_id]["progress"] = 100
        except Exception as e:
            jobs[job_id]["error"]  = str(e)
            jobs[job_id]["status"] = "error"

    threading.Thread(target=run, daemon=True).start()
    return jsonify({"job_id": job_id})


@app.route('/api/job/<job_id>')
def job_status(job_id):
    if job_id not in jobs:
        return jsonify({"error": "Job not found"}), 404
    return jsonify(jobs[job_id])


@app.route('/api/download/<filename>')
def download(filename):
    path = os.path.join(OUTPUT_DIR, filename)
    if not os.path.exists(path):
        return jsonify({"error": "File not found"}), 404
    return send_file(path, as_attachment=True)


@app.route('/api/preview/<filename>')
def preview(filename):
    path = os.path.join(OUTPUT_DIR, filename)
    if not os.path.exists(path):
        return jsonify({"error": "File not found"}), 404
    return send_file(path)


@app.route('/api/results')
def list_results():
    files = []
    for f in sorted(os.listdir(OUTPUT_DIR), reverse=True):
        p = os.path.join(OUTPUT_DIR, f)
        files.append({
            "name": f,
            "size": round(os.path.getsize(p) / 1024, 1),
            "time": datetime.fromtimestamp(os.path.getmtime(p)).strftime("%d %b %Y, %H:%M"),
            "type": "image" if f.endswith('.jpg') else "video"
        })
    return jsonify({"files": files})


if __name__ == '__main__':
    print("\n" + "="*48)
    print("  Object Detection & Tracking — Flask App")
    print("  Open: http://127.0.0.1:5005")
    print("="*48 + "\n")
    app.run(debug=True, port=5005)
