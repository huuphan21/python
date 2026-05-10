"""
BƯỚC 2: Nhận diện khuôn mặt real-time
- Chạy file này sau khi đã đăng ký ít nhất 1 khuôn mặt ở bước 1
- Nhấn [Q] để thoát | [S] để chụp screenshot
"""

import face_recognition
import cv2
import os
import numpy as np
from datetime import datetime

# =============================================
# CẤU HÌNH
# =============================================
KNOWN_FACES_DIR  = "known_faces"
TOLERANCE        = 0.55
SCALE_FACTOR     = 0.5
PROCESS_EVERY_N  = 2
SCREENSHOT_DIR   = "screenshots"
# =============================================


def load_known_faces():
    """Load ảnh bằng cv2 (tránh lỗi load_image_file) rồi tạo encoding."""
    known_encodings = []
    known_names     = []

    if not os.path.exists(KNOWN_FACES_DIR):
        print(f"Khong tim thay thu muc '{KNOWN_FACES_DIR}'!")
        print("Hay chay file '1_register_face.py' truoc.")
        return [], []

    image_files = [
        f for f in os.listdir(KNOWN_FACES_DIR)
        if f.lower().endswith(('.jpg', '.jpeg', '.png'))
    ]

    if not image_files:
        print(f"Khong co anh nao trong '{KNOWN_FACES_DIR}'!")
        return [], []

    print(f"Dang load {len(image_files)} anh tu '{KNOWN_FACES_DIR}'...\n")

    for filename in image_files:
        filepath = os.path.join(KNOWN_FACES_DIR, filename)

        # Dùng cv2 để load (tránh lỗi encoding file path tiếng Việt / unicode)
        # Fix đường dẫn tiếng Việt trên Windows
        img_array = np.fromfile(filepath, dtype=np.uint8)
        bgr = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
        if bgr is None:
            print(f"  [SKIP] Khong doc duoc file: {filename}")
            continue

        # Chuyển BGR → RGB, đảm bảo contiguous uint8
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rgb = np.ascontiguousarray(rgb, dtype=np.uint8)

        # Tạo encoding
        encodings = face_recognition.face_encodings(rgb)
        if len(encodings) == 0:
            print(f"  [SKIP] Khong tim thay khuon mat trong: {filename}")
            continue

        # Lấy tên từ tên file:  an_1.jpg → "An"
        stem  = os.path.splitext(filename)[0]
        parts = stem.split('_')
        name  = '_'.join(parts[:-1]) if parts[-1].isdigit() else stem
        name  = name.replace('_', ' ').title()

        known_encodings.append(encodings[0])
        known_names.append(name)
        print(f"  [OK] {name}  ({filename})")

    print(f"\nTong cong: {len(known_names)} nguoi da dang ky\n")
    return known_encodings, known_names


def draw_box(frame, top, right, bottom, left, name, is_known):
    color = (0, 200, 0) if is_known else (0, 0, 220)
    cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
    cv2.rectangle(frame, (left, bottom - 32), (right, bottom), color, cv2.FILLED)
    cv2.putText(frame, name, (left + 6, bottom - 8),
                cv2.FONT_HERSHEY_DUPLEX, 0.65, (255, 255, 255), 1)


def run_recognition():
    os.makedirs(SCREENSHOT_DIR, exist_ok=True)

    known_encodings, known_names = load_known_faces()
    if not known_encodings:
        input("Nhan Enter de thoat...")
        return

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Khong mo duoc webcam!")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    print("Camera dang chay... Nhan [Q] thoat | [S] screenshot\n")

    frame_count    = 0
    face_locations = []
    face_names     = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1

        if frame_count % PROCESS_EVERY_N == 0:

            # Thu nhỏ frame
            small = cv2.resize(frame, (0, 0), fx=SCALE_FACTOR, fy=SCALE_FACTOR)

            # Đảm bảo đúng format trước khi đưa vào face_recognition
            if small.ndim == 2:                    # grayscale → BGR
                small = cv2.cvtColor(small, cv2.COLOR_GRAY2BGR)
            if small.shape[2] == 4:                # BGRA → BGR
                small = cv2.cvtColor(small, cv2.COLOR_BGRA2BGR)

            rgb_small = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            rgb_small = np.ascontiguousarray(rgb_small, dtype=np.uint8)

            # Phát hiện + tạo encoding
            face_locations = face_recognition.face_locations(rgb_small)
            face_encodings = face_recognition.face_encodings(rgb_small, face_locations)

            face_names = []
            for enc in face_encodings:
                name     = "Nguoi la"
                is_known = False

                distances = face_recognition.face_distance(known_encodings, enc)
                if len(distances) > 0:
                    best_idx = np.argmin(distances)
                    if distances[best_idx] <= TOLERANCE:
                        name     = known_names[best_idx]
                        is_known = True

                face_names.append((name, is_known))

        # Scale tọa độ về kích thước frame gốc
        s = 1 / SCALE_FACTOR
        for (top, right, bottom, left), (name, is_known) in zip(face_locations, face_names):
            draw_box(frame,
                     int(top*s), int(right*s), int(bottom*s), int(left*s),
                     name, is_known)

        # Thông tin góc trên
        cv2.putText(frame,
                    f"Phat hien: {len(face_locations)} nguoi | [Q] Thoat | [S] Screenshot",
                    (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 0), 2)

        cv2.imshow("Face Recognition", frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q') or key == ord('Q'):
            print("Da thoat.")
            break

        elif key == ord('s') or key == ord('S'):
            ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
            path = f"{SCREENSHOT_DIR}/screenshot_{ts}.jpg"
            cv2.imwrite(path, frame)
            print(f"[Screenshot] Da luu: {path}")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run_recognition()
