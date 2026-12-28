# Tugas Akhir Computer Vision - Studi Kasus 24

Eksperimen deteksi orang dengan YOLO11n pretrained pada kondisi biasa, memakai helm, masker, jas hujan, dan gabungan.

**NIM:** 310125023903

## Instalasi
1. Install Python.
2. Unduh atau clone repository ini.
3. Install library:
```
pip install ultralytics opencv-python pandas matplotlib openpyxl
```

## Cara Menjalankan
1. Pastikan folder `foto` dan `metadata.csv` tersedia (minimal 20 foto).
2. Jalankan `python main.py`.
3. Masukkan confidence threshold (default 0.25).
4. Gunakan ROI tersimpan, atau pilih ROI baru dengan mouse lalu tekan Enter.
5. Hasil tersimpan di `hasil/threshold_<nilai>/`.

## Fitur
- Deteksi kelas person dengan YOLO11n
- Pengaturan confidence threshold
- Gambar hasil anotasi bounding box
- Batch processing semua foto
- Pemilihan dan penyimpanan ROI
- Folder hasil terpisah per threshold
- Ringkasan dan detection rate per kondisi
- Grafik statistik
- Analisis warna jas hujan
- Ekspor hasil ke CSV dan Excel
- Log eksekusi dan waktu inferensi

## Hasil (threshold 0.25)
| Kondisi | Terdeteksi | Rata-rata confidence |
|---|---|---|
| Biasa | 4/4 | 0.795 |
| Helm | 4/4 | 0.825 |
| Masker | 4/4 | 0.805 |
| Jas Hujan | 11/16 | 0.620 |
| Gabungan | 4/4 | 0.742 |

Rata-rata confidence dihitung dari foto yang terdeteksi.

## Jurnal
Scan jurnal tulis tangan: `jurnal_310125023903.pdf`
