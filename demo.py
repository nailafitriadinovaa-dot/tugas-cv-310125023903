import json
from datetime import datetime
import cv2
from ultralytics import YOLO

print("NIM :", "310125023903")
print("Waktu:", datetime.now().strftime("%d-%m-%Y %H:%M:%S"))

nama = input("Nama file foto: ").strip()
gambar = cv2.imread("foto/" + nama)
if gambar is None:
    raise SystemExit("Foto tidak ditemukan.")

# ROI yang sama dengan main.py
with open("roi.json") as f:
    x, y, w, h = json.load(f)
tinggi, lebar = gambar.shape[:2]
roi = gambar[int(y*tinggi):int((y+h)*tinggi), int(x*lebar):int((x+w)*lebar)]

model = YOLO("yolo11n.pt")
hasil = model.predict(roi, conf=0.25, classes=[0], verbose=False)[0]

print("Jumlah person:", len(hasil.boxes))
for nilai in hasil.boxes.conf.tolist():
    print("Confidence:", round(nilai, 2))

tampil = hasil.plot()
skala = 700 / tampil.shape[0]
cv2.imshow("Hasil Deteksi", cv2.resize(tampil, None, fx=skala, fy=skala))
cv2.waitKey(0)
cv2.destroyAllWindows()