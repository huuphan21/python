# debug.py - chạy file này trước
import cv2
import numpy as np
import face_recognition
import os

filepath = "known_faces/" + os.listdir("known_faces")[0]
print("File:", filepath)

bgr = cv2.imread(filepath)
print("BGR shape:", bgr.shape)
print("BGR dtype:", bgr.dtype)

rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
print("RGB shape:", rgb.shape)
print("RGB dtype:", rgb.dtype)
print("C-contiguous:", rgb.flags['C_CONTIGUOUS'])

# Thử load bằng face_recognition trực tiếp
img2 = face_recognition.load_image_file(filepath)
print("face_recognition load shape:", img2.shape)
print("face_recognition load dtype:", img2.dtype)
# Thêm vào cuối debug.py
print("\n--- Test face_encodings ---")

# Cách 1: dùng cv2
try:
    enc1 = face_recognition.face_encodings(rgb)
    print("cv2 load → encodings:", len(enc1))
except Exception as e:
    print("cv2 load → LOI:", e)

# Cách 2: dùng face_recognition load
try:
    enc2 = face_recognition.face_encodings(img2)
    print("face_rec load → encodings:", len(enc2))
except Exception as e:
    print("face_rec load → LOI:", e)

# Cách 3: dùng PIL (cách chắc nhất)
from PIL import Image
img3 = np.array(Image.open(filepath).convert('RGB'))
try:
    enc3 = face_recognition.face_encodings(img3)
    print("PIL load → encodings:", len(enc3))
except Exception as e:
    print("PIL load → LOI:", e)