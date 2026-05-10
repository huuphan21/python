"""
Face Recognition Web App
Chạy: python app.py
Mở browser: http://localhost:5000
"""

import os, base64, json
import numpy as np
import cv2
import face_recognition
from flask import Flask, render_template, request, jsonify, session, redirect, url_for
from datetime import datetime

app = Flask(__name__)
app.secret_key = "face_recognition_secret_2024"

# =============================================
# CẤU HÌNH
# =============================================
KNOWN_FACES_DIR = "known_faces"
TOLERANCE       = 0.52
SETUP_PASSWORD  = "123123"   # ← Đổi mật khẩu ở đây
# =============================================

os.makedirs(KNOWN_FACES_DIR, exist_ok=True)

# Cache encodings để không load lại mỗi request
_cache = {"encodings": [], "names": [], "loaded": False}


def load_known_faces():
    """Load và cache tất cả khuôn mặt đã đăng ký."""
    encodings, names = [], []
    files = [f for f in os.listdir(KNOWN_FACES_DIR)
             if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    for filename in files:
        path = os.path.join(KNOWN_FACES_DIR, filename)
        arr  = np.fromfile(path, dtype=np.uint8)
        bgr  = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        rgb  = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), dtype=np.uint8)
        encs = face_recognition.face_encodings(rgb)
        if not encs:
            continue
        stem  = os.path.splitext(filename)[0]
        parts = stem.split('_')
        name  = '_'.join(parts[:-1]) if parts[-1].isdigit() else stem
        name  = name.replace('_', ' ').title()
        encodings.append(encs[0])
        names.append(name)
    _cache.update({"encodings": encodings, "names": names, "loaded": True})
    return encodings, names


def get_face_list():
    """Lấy danh sách người đã đăng ký (không trùng tên)."""
    files = [f for f in os.listdir(KNOWN_FACES_DIR)
             if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    names = set()
    for f in files:
        stem  = os.path.splitext(f)[0]
        parts = stem.split('_')
        name  = '_'.join(parts[:-1]) if parts[-1].isdigit() else stem
        names.add(name.replace('_', ' ').title())
    return sorted(names)


# ── Routes ──────────────────────────────────────────────

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/login', methods=['POST'])
def login():
    if request.json.get('password') == SETUP_PASSWORD:
        session['auth'] = True
        return jsonify({"ok": True})
    return jsonify({"ok": False, "msg": "Sai mật khẩu!"})


@app.route('/setup')
def setup():
    if not session.get('auth'):
        return redirect('/')
    return render_template('setup.html', faces=get_face_list())


@app.route('/recognize')
def recognize_page():
    return render_template('recognize.html')


@app.route('/api/register', methods=['POST'])
def api_register():
    """Nhận ảnh base64 + tên, lưu vào known_faces."""
    if not session.get('auth'):
        return jsonify({"ok": False, "msg": "Chưa đăng nhập"})

    data   = request.json
    name   = data.get('name', '').strip().replace(' ', '_').lower()
    img_b64 = data.get('image', '')

    if not name or not img_b64:
        return jsonify({"ok": False, "msg": "Thiếu tên hoặc ảnh"})

    # Decode base64 → numpy array
    img_data = base64.b64decode(img_b64.split(',')[-1])
    arr      = np.frombuffer(img_data, dtype=np.uint8)
    bgr      = cv2.imdecode(arr, cv2.IMREAD_COLOR)

    if bgr is None:
        return jsonify({"ok": False, "msg": "Không đọc được ảnh"})

    # Kiểm tra có khuôn mặt không
    rgb  = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), dtype=np.uint8)
    encs = face_recognition.face_encodings(rgb)
    if not encs:
        return jsonify({"ok": False, "msg": "Không tìm thấy khuôn mặt trong ảnh!"})

    # Đếm ảnh hiện có để đặt số thứ tự
    existing = [f for f in os.listdir(KNOWN_FACES_DIR) if f.startswith(name + '_')]
    idx      = len(existing) + 1
    filename = f"{name}_{idx}.jpg"
    path     = os.path.join(KNOWN_FACES_DIR, filename)

    # Lưu ảnh
    _, buf = cv2.imencode('.jpg', bgr)
    buf.tofile(path)

    # Reset cache
    _cache["loaded"] = False

    return jsonify({"ok": True, "msg": f"Đã lưu {filename}", "name": name.replace('_', ' ').title()})


@app.route('/api/delete', methods=['POST'])
def api_delete():
    if not session.get('auth'):
        return jsonify({"ok": False})
    name  = request.json.get('name', '').lower().replace(' ', '_')
    files = [f for f in os.listdir(KNOWN_FACES_DIR)
             if os.path.splitext(f)[0].rsplit('_', 1)[0] == name]
    for f in files:
        os.remove(os.path.join(KNOWN_FACES_DIR, f))
    _cache["loaded"] = False
    return jsonify({"ok": True, "deleted": len(files)})


@app.route('/api/faces')
def api_faces():
    return jsonify({"faces": get_face_list()})


@app.route('/api/recognize', methods=['POST'])
def api_recognize():
    """Nhận frame base64, trả về danh sách khuôn mặt + tên."""
    img_b64 = request.json.get('image', '')
    if not img_b64:
        return jsonify({"faces": []})

    # Load cache nếu chưa có
    if not _cache["loaded"]:
        load_known_faces()

    known_encs  = _cache["encodings"]
    known_names = _cache["names"]

    # Decode frame
    img_data = base64.b64decode(img_b64.split(',')[-1])
    arr      = np.frombuffer(img_data, dtype=np.uint8)
    bgr      = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        return jsonify({"faces": []})

    # Thu nhỏ để xử lý nhanh
    small = cv2.resize(bgr, (0, 0), fx=0.5, fy=0.5)
    rgb   = np.ascontiguousarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB), dtype=np.uint8)

    locs  = face_recognition.face_locations(rgb)
    encs  = face_recognition.face_encodings(rgb, locs)

    results = []
    for (top, right, bottom, left), enc in zip(locs, encs):
        name     = "Nguoi la"
        is_known = False
        if known_encs:
            dists    = face_recognition.face_distance(known_encs, enc)
            best_idx = np.argmin(dists)
            if dists[best_idx] <= TOLERANCE:
                name     = known_names[best_idx]
                is_known = True
        results.append({
            "name": name, "known": is_known,
            # Scale tọa độ về frame gốc (x2)
            "box": [top*2, right*2, bottom*2, left*2]
        })

    return jsonify({"faces": results})


if __name__ == '__main__':
    print("=" * 45)
    print("  Face Recognition Web App")
    print("  http://localhost:5000")
    print(f"  Mat khau setup: {SETUP_PASSWORD}")
    print("=" * 45)
    load_known_faces()
    app.run(debug=True, host='0.0.0.0', port=5000)