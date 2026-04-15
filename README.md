# 🛡️ MaskGuard — AI Face Mask Detection Web App

A production-ready, real-time face mask detection system built with Flask + OpenCV + MobileNetV2 (ONNX), featuring a modern dark/light dashboard UI.

---

## 🚀 Features

| Feature | Detail |
|---|---|
| **Real-time Detection** | Live webcam stream with face bounding boxes |
| **Multi-face Support** | Detects and classifies every face individually |
| **Confidence Display** | Shows % confidence per detection on frame |
| **Visual + Sound Alert** | Red overlay + audio beep on "No Mask" |
| **Auto Screenshots** | Saves a JPEG whenever "No Mask" is triggered |
| **SQLite Logging** | Every detection logged with timestamp |
| **Analytics Dashboard** | Donut, bar & line charts with hourly breakdown |
| **CSV Export** | One-click download of all detection logs |
| **Dark / Light Mode** | Toggle with preference saved to `localStorage` |
| **Camera Toggle** | Start / Stop camera without page reload |
| **Mobile Responsive** | Tailwind-based layout works on any screen size |

---

## 🗂️ Project Structure

```
face-mask-app/
├── app.py                  # Flask app — routes, camera, DB
├── detect.py               # Detection pipeline (face + mask classifier)
├── requirements.txt
├── database.db             # SQLite (auto-created)
├── model/
│   ├── deploy.prototxt         # Auto-downloaded
│   ├── res10_300x300_ssd_iter_140000.caffemodel  # Auto-downloaded
│   └── mask_detector.onnx      # Auto-created stub (replace with real model)
├── templates/
│   ├── index.html          # Live detection page
│   └── dashboard.html      # Analytics dashboard
└── static/
    └── screenshots/        # Auto-saved alert screenshots
```

---

## ⚙️ Setup — Local (Recommended)

### Prerequisites
- Python 3.10 or higher
- pip
- A webcam

### Step 1 — Clone / extract the project

```bash
cd face-mask-app
```

### Step 2 — Create a virtual environment

```bash
python -m venv venv

# macOS / Linux
source venv/bin/activate

# Windows
venv\Scripts\activate
```

### Step 3 — Install dependencies

```bash
pip install -r requirements.txt
```

> **Note:** `opencv-python-headless` is used (no GUI windows needed — Flask streams the video).

### Step 4 — Run the app

```bash
python app.py
```

On first run the app will:
1. Create `database.db` automatically
2. Download the OpenCV SSD face detector (~8 MB) from GitHub
3. Create a lightweight ONNX stub classifier (replace with real weights for production accuracy)

### Step 5 — Open in browser

```
http://localhost:5000
```

---

## 🎯 Using a Real Pretrained Mask Model (Recommended for Production)

The default ONNX stub uses a heuristic classifier. For real accuracy, replace it:

### Option A — MobileNetV2 from Kaggle / GitHub

1. Download `mask_detector.onnx` from a pretrained source, e.g.:
   - https://github.com/chandrikadeb7/Face-Mask-Detection (Keras → convert to ONNX)
   - Search Kaggle for "face mask detection onnx"

2. Place the file at `model/mask_detector.onnx`

3. The app will automatically use it on next start.

### Option B — Convert a Keras/TF model to ONNX

```bash
pip install tf2onnx tensorflow
python -m tf2onnx.convert --saved-model saved_model/ --output model/mask_detector.onnx
```

---

## 🌐 Deployment — Render (Free Tier)

### Prerequisites
- [Render account](https://render.com)
- Project pushed to a GitHub repo

### render.yaml (add to project root)

```yaml
services:
  - type: web
    name: maskguard
    env: python
    buildCommand: pip install -r requirements.txt
    startCommand: gunicorn app:app --worker-class gevent --workers 1 --bind 0.0.0.0:$PORT
    envVars:
      - key: PYTHON_VERSION
        value: 3.11.0
```

### Additional dependencies for Render

Add to `requirements.txt`:
```
gunicorn>=21.2.0
gevent>=23.9.0
```

> **Note:** Webcam streaming requires direct hardware access, so it works best locally or on a dedicated server with a USB camera. For cloud deployments, consider replacing the webcam stream with uploaded image/video processing.

---

## 🔧 Configuration

| Variable | Default | Description |
|---|---|---|
| `_log_interval` | `2` seconds | Minimum gap between DB writes |
| Face confidence threshold | `0.5` | SSD detector confidence cutoff |
| JPEG stream quality | `85` | Frame compression (lower = faster) |

---

## 🐛 Troubleshooting

| Problem | Solution |
|---|---|
| **Camera not found** | Check `cv2.VideoCapture(0)` index; try `1` or `2` |
| **Model download fails** | Check internet; files are ~8 MB from GitHub |
| **Port 5000 in use** | Change `port=5000` in `app.py` or `export FLASK_RUN_PORT=5001` |
| **Webcam permission denied** | Allow browser camera access; on Linux check `/dev/video0` permissions |
| **Slow stream** | Lower JPEG quality in `app.py` or reduce frame resolution |

---

## 📄 License

MIT — free for personal and commercial use.
