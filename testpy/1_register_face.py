"""
BƯỚC 1: Đăng ký khuôn mặt
- Chạy file này để chụp ảnh khuôn mặt và lưu vào thư mục known_faces/
- Mỗi người cần chụp ít nhất 1 ảnh
- Tên file = tên người đó (vd: nguyen_van_a.jpg)

Cách dùng:
    python 1_register_face.py
    
Khi cửa sổ camera mở:
    - Nhìn thẳng vào camera
    - Nhấn [S] để chụp và lưu
    - Nhấn [Q] để thoát
"""

import cv2
import os

# Tạo thư mục lưu ảnh nếu chưa có
os.makedirs("known_faces", exist_ok=True)


def register_face():
    # Nhập tên người cần đăng ký
    name = input("Nhập tên người cần đăng ký (không dấu, không cách): ").strip()
    if not name:
        print("Tên không được để trống!")
        return

    # Mở webcam (0 = webcam mặc định)
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Không mở được webcam! Kiểm tra lại kết nối.")
        return

    # Load bộ phát hiện khuôn mặt của OpenCV
    face_detector = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    print(f"\nĐang mở camera cho: {name}")
    print("Nhấn [S] để chụp ảnh | Nhấn [Q] để thoát\n")

    photo_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Không đọc được frame từ camera!")
            break

        # Phát hiện khuôn mặt trong frame
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

        # Vẽ hình chữ nhật quanh khuôn mặt
        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        # Hiển thị hướng dẫn lên màn hình
        status = f"Khuon mat phat hien: {len(faces)}"
        cv2.putText(frame, status, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(frame, "[S] Chup | [Q] Thoat", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        cv2.putText(frame, f"Ten: {name}", (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2)

        cv2.imshow("Dang ky khuon mat - Nhan [S] de chup", frame)

        key = cv2.waitKey(1) & 0xFF

        # Nhấn S để chụp
        if key == ord('s') or key == ord('S'):
            if len(faces) == 0:
                print("Không phát hiện khuôn mặt! Hãy nhìn thẳng vào camera.")
                continue

            if len(faces) > 1:
                print("Phát hiện nhiều hơn 1 khuôn mặt! Chỉ để 1 người trong khung hình.")
                continue

            # Lưu ảnh
            photo_count += 1
            filename = f"known_faces/{name}_{photo_count}.jpg"
            cv2.imwrite(filename, frame)
            print(f"✅ Đã lưu ảnh: {filename}")

            # Hỏi có muốn chụp thêm không
            more = input("Chụp thêm ảnh? (y/n): ").strip().lower()
            if more != 'y':
                break

        # Nhấn Q để thoát
        elif key == ord('q') or key == ord('Q'):
            break

    cap.release()
    cv2.destroyAllWindows()

    if photo_count > 0:
        print(f"\n✅ Đăng ký thành công! Đã lưu {photo_count} ảnh cho '{name}'")
        print("Bây giờ chạy file '2_recognize.py' để nhận diện!")
    else:
        print("\n⚠️  Chưa chụp ảnh nào. Chạy lại để đăng ký.")


if __name__ == "__main__":
    register_face()
