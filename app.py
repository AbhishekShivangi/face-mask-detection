"""
Face Mask Detection Web Application
Flask Backend - app.py
"""

import os
import cv2
import base64
import sqlite3
import csv
import io
import json
import time
import threading
from datetime import datetime
from flask import Flask, Response, render_template, jsonify, request, send_file, stream_with_context
from detect import MaskDetector

app = Flask(__name__)
app.config['SECRET_KEY'] = 'mask-detection-secret-2024'

# Global state
detector = MaskDetector()
camera = None
camera_lock = threading.Lock()
camera_active = False
latest_frame = None
detection_active = False

# ─── DATABASE ────────────────────────────────────────────────────────────────

def init_db():
    conn = sqlite3.connect('database.db')
    c = conn.cursor()
    c.execute('''
        CREATE TABLE IF NOT EXISTS detections (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            status TEXT NOT NULL,
            confidence REAL,
            face_count INTEGER DEFAULT 1,
            screenshot_path TEXT
        )
    ''')
    conn.commit()
    conn.close()

def log_detection(status, confidence, face_count=1, screenshot_path=None):
    conn = sqlite3.connect('database.db')
    c = conn.cursor()
    c.execute('''
        INSERT INTO detections (timestamp, status, confidence, face_count, screenshot_path)
        VALUES (?, ?, ?, ?, ?)
    ''', (datetime.now().strftime('%Y-%m-%d %H:%M:%S'), status, confidence, face_count, screenshot_path))
    conn.commit()
    conn.close()

def get_stats():
    conn = sqlite3.connect('database.db')
    c = conn.cursor()
    c.execute('SELECT COUNT(*) FROM detections')
    total = c.fetchone()[0]
    c.execute("SELECT COUNT(*) FROM detections WHERE status = 'Mask'")
    mask_count = c.fetchone()[0]
    c.execute("SELECT COUNT(*) FROM detections WHERE status = 'No Mask'")
    no_mask_count = c.fetchone()[0]
    c.execute('SELECT * FROM detections ORDER BY id DESC LIMIT 100')
    logs = c.fetchall()
    conn.close()
    return {
        'total': total,
        'mask': mask_count,
        'no_mask': no_mask_count,
        'logs': [
            {
                'id': row[0],
                'timestamp': row[1],
                'status': row[2],
                'confidence': round(row[3] * 100, 1) if row[3] else 0,
                'face_count': row[4],
                'screenshot': row[5]
            }
            for row in logs
        ]
    }

def get_hourly_stats():
    conn = sqlite3.connect('database.db')
    c = conn.cursor()
    c.execute('''
        SELECT strftime('%H:00', timestamp) as hour,
               SUM(CASE WHEN status='Mask' THEN 1 ELSE 0 END) as mask,
               SUM(CASE WHEN status='No Mask' THEN 1 ELSE 0 END) as no_mask
        FROM detections
        WHERE date(timestamp) = date('now')
        GROUP BY hour
        ORDER BY hour
    ''')
    rows = c.fetchall()
    conn.close()
    return [{'hour': r[0], 'mask': r[1], 'no_mask': r[2]} for r in rows]

# ─── CAMERA ──────────────────────────────────────────────────────────────────

def get_camera():
    global camera
    if camera is None or not camera.isOpened():
        camera = cv2.VideoCapture(0)
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        camera.set(cv2.CAP_PROP_FPS, 30)
    return camera

def release_camera():
    global camera, camera_active
    with camera_lock:
        camera_active = False
        if camera is not None:
            camera.release()
            camera = None

# ─── FRAME GENERATOR ─────────────────────────────────────────────────────────

_last_log_time = 0
_log_interval = 2  # seconds between DB logs

def generate_frames():
    global latest_frame, _last_log_time, camera_active
    cam = get_camera()

    while camera_active:
        with camera_lock:
            success, frame = cam.read()
        if not success:
            time.sleep(0.05)
            continue

        frame = cv2.flip(frame, 1)

        # Run detection
        result_frame, detections = detector.detect(frame)

        # Log periodically
        now = time.time()
        if detections and (now - _last_log_time) > _log_interval:
            for det in detections:
                screenshot_path = None
                if det['label'] == 'No Mask':
                    # Save screenshot
                    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
                    path = f'static/screenshots/alert_{ts}.jpg'
                    os.makedirs('static/screenshots', exist_ok=True)
                    cv2.imwrite(path, frame)
                    screenshot_path = path
                log_detection(det['label'], det['confidence'],
                              face_count=len(detections),
                              screenshot_path=screenshot_path)
            _last_log_time = now

        latest_frame = result_frame.copy()

        ret, buffer = cv2.imencode('.jpg', result_frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ret:
            continue

        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')


# ─── ROUTES ──────────────────────────────────────────────────────────────────

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/dashboard')
def dashboard():
    return render_template('dashboard.html')

@app.route('/video_feed')
def video_feed():
    global camera_active
    camera_active = True
    return Response(
        stream_with_context(generate_frames()),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )

@app.route('/api/camera/start', methods=['POST'])
def start_camera():
    global camera_active
    camera_active = True
    return jsonify({'status': 'started'})

@app.route('/api/camera/stop', methods=['POST'])
def stop_camera():
    global camera_active
    camera_active = False
    return jsonify({'status': 'stopped'})

@app.route('/api/stats')
def api_stats():
    return jsonify(get_stats())

@app.route('/api/hourly')
def api_hourly():
    return jsonify(get_hourly_stats())

@app.route('/api/logs/clear', methods=['POST'])
def clear_logs():
    conn = sqlite3.connect('database.db')
    c = conn.cursor()
    c.execute('DELETE FROM detections')
    conn.commit()
    conn.close()
    return jsonify({'status': 'cleared'})

@app.route('/api/logs/export')
def export_logs():
    conn = sqlite3.connect('database.db')
    c = conn.cursor()
    c.execute('SELECT id, timestamp, status, confidence, face_count FROM detections ORDER BY id DESC')
    rows = c.fetchall()
    conn.close()

    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(['ID', 'Timestamp', 'Status', 'Confidence (%)', 'Face Count'])
    for row in rows:
        writer.writerow([row[0], row[1], row[2], round(row[3]*100, 1) if row[3] else 0, row[4]])

    output.seek(0)
    return send_file(
        io.BytesIO(output.getvalue().encode()),
        mimetype='text/csv',
        as_attachment=True,
        download_name=f'mask_detection_logs_{datetime.now().strftime("%Y%m%d_%H%M%S")}.csv'
    )

@app.route('/api/screenshot', methods=['POST'])
def capture_screenshot():
    global latest_frame
    if latest_frame is None:
        return jsonify({'error': 'No frame available'}), 400
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    path = f'static/screenshots/manual_{ts}.jpg'
    os.makedirs('static/screenshots', exist_ok=True)
    cv2.imwrite(path, latest_frame)
    ret, buffer = cv2.imencode('.jpg', latest_frame)
    b64 = base64.b64encode(buffer).decode('utf-8')
    return jsonify({'path': path, 'image': b64})

@app.route('/api/detection/status')
def detection_status():
    global camera_active
    return jsonify({'active': camera_active})


if __name__ == '__main__':
    init_db()
    os.makedirs('static/screenshots', exist_ok=True)
    os.makedirs('model', exist_ok=True)
    print("🚀 Face Mask Detection App starting...")
    print("📡 Open http://localhost:5000 in your browser")
    app.run(debug=True, threaded=True, host='0.0.0.0', port=5000)
