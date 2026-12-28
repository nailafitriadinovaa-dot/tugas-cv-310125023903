import json
from datetime import datetime
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import pandas as pd
from ultralytics import YOLO


# ==========================================
# IDENTITAS DAN WAKTU EKSEKUSI
# ==========================================

NIM = "310125023903"

print("NIM :", NIM)
print("Waktu:", datetime.now().strftime("%d-%m-%Y %H:%M:%S"))

waktu_mulai = datetime.now()


# ==========================================
# 1. KONFIGURASI PROGRAM
# ==========================================

FOLDER_UTAMA = Path(__file__).parent
FOLDER_FOTO = FOLDER_UTAMA / "foto"
FOLDER_HASIL = FOLDER_UTAMA / "hasil"
FOLDER_BUKTI = FOLDER_UTAMA / "bukti"
FILE_METADATA = FOLDER_UTAMA / "metadata.csv"
FILE_ROI = FOLDER_UTAMA / "roi.json"

print("=" * 50)
print("EKSPERIMEN YOLO - STUDI KASUS 24")
print("Helm, Masker, dan Jas Hujan")
print("=" * 50)


# ==========================================
# 2. CONFIDENCE THRESHOLD
# ==========================================

try:
    masukan = input("Masukkan confidence threshold (default 0.25): ").strip()
    threshold = float(masukan) if masukan else 0.25

    if not 0 < threshold <= 1:
        raise ValueError

except ValueError:
    print("Threshold tidak valid. Gunakan angka antara 0 dan 1.")
    raise SystemExit

# Setiap threshold punya folder sendiri agar hasil tidak saling menimpa
FOLDER_RUN = FOLDER_HASIL / f"threshold_{threshold}"
FOLDER_ANOTASI = FOLDER_RUN / "anotasi"

FOLDER_ANOTASI.mkdir(parents=True, exist_ok=True)
FOLDER_BUKTI.mkdir(exist_ok=True)


# ==========================================
# 3. MEMBACA METADATA
# ==========================================

if not FILE_METADATA.exists():
    print("ERROR: File metadata.csv belum tersedia.")
    raise SystemExit

metadata = pd.read_csv(FILE_METADATA)

kolom_wajib = ["filename", "condition", "raincoat_color", "source_code"]

if not all(kolom in metadata.columns for kolom in kolom_wajib):
    print("ERROR: Kolom metadata.csv tidak lengkap.")
    raise SystemExit

if metadata["condition"].isna().any():
    print("ERROR: Ada kondisi foto yang belum diisi.")
    raise SystemExit

# Seragamkan penulisan agar "jas hujan " dan "Jas Hujan" dianggap sama
metadata["filename"] = metadata["filename"].astype(str).str.strip()
metadata["condition"] = metadata["condition"].astype(str).str.strip().str.title()
metadata["raincoat_color"] = (
    metadata["raincoat_color"].fillna("-").astype(str).str.strip().str.title()
)

if metadata["filename"].duplicated().any():
    print("ERROR: Ada nama foto yang duplikat di metadata.csv.")
    raise SystemExit


# ==========================================
# 4. MEMBACA DAFTAR FOTO
# ==========================================

if not FOLDER_FOTO.exists():
    print("ERROR: Folder foto belum tersedia.")
    raise SystemExit

daftar_foto = sorted(
    file for file in FOLDER_FOTO.iterdir()
    if file.suffix.lower() in [".jpg", ".jpeg", ".png"]
)

if len(daftar_foto) < 20:
    print(f"ERROR: Foto baru tersedia {len(daftar_foto)}. Minimal 20 foto.")
    raise SystemExit

foto_tanpa_metadata = {f.name for f in daftar_foto} - set(metadata["filename"])

if foto_tanpa_metadata:
    print("ERROR: Ada foto yang belum tercatat di metadata.csv:")
    for nama in sorted(foto_tanpa_metadata):
        print("-", nama)
    raise SystemExit


# ==========================================
# 5. REGION OF INTEREST (ROI)
# ==========================================

def pilih_roi(foto):
    gambar = cv2.imread(str(foto))

    if gambar is None:
        print("ERROR: Foto acuan ROI tidak dapat dibaca.")
        raise SystemExit

    tinggi, lebar = gambar.shape[:2]
    skala = min(1050 / lebar, 600 / tinggi, 1.0)
    lebar_preview = max(1, int(lebar * skala))
    tinggi_preview = max(1, int(tinggi * skala))

    preview = cv2.resize(
        gambar, (lebar_preview, tinggi_preview), interpolation=cv2.INTER_AREA
    )

    print("\nPilih area ROI pada foto pertama.")
    print("Tarik kotak dengan mouse, lalu tekan ENTER atau SPACE.")
    print("Tekan C untuk membatalkan.")

    x, y, w, h = cv2.selectROI(
        "Pilih Region of Interest (ROI)",
        preview,
        showCrosshair=True,
        fromCenter=False
    )
    cv2.destroyAllWindows()

    if w == 0 or h == 0:
        print("ERROR: ROI belum dipilih. Program dihentikan.")
        raise SystemExit

    # Disimpan sebagai proporsi agar berlaku untuk berbagai ukuran foto
    return [
        x / lebar_preview,
        y / tinggi_preview,
        w / lebar_preview,
        h / tinggi_preview
    ]


pakai_lama = False

if FILE_ROI.exists():
    jawab = input("Pakai ROI yang sudah tersimpan? (y/n, default y): ")
    pakai_lama = jawab.strip().lower() != "n"

if pakai_lama:
    roi_normal = json.loads(FILE_ROI.read_text())
else:
    roi_normal = pilih_roi(daftar_foto[0])
    FILE_ROI.write_text(json.dumps(roi_normal))

print("ROI diterapkan ke seluruh foto.")


# ==========================================
# 6. MEMUAT MODEL YOLO
# ==========================================

print("\nMemuat model YOLO...")

model = YOLO("yolo11n.pt")

kelas_person = next(
    (nomor for nomor, nama in model.names.items() if nama == "person"),
    None
)

if kelas_person is None:
    print("ERROR: Kelas person tidak ditemukan.")
    raise SystemExit

# Pemanasan model agar waktu foto pertama tidak jauh lebih lambat
pemanasan = cv2.imread(str(daftar_foto[0]))

if pemanasan is not None:
    model.predict(source=pemanasan, verbose=False)

print("Model berhasil dimuat.")
print("Threshold:", threshold)


# ==========================================
# 7. DETEKSI SEMUA FOTO
# ==========================================

hasil_data = []

print("\nMemulai proses deteksi foto...\n")

for nomor, foto in enumerate(daftar_foto, start=1):

    data_foto = metadata[metadata["filename"] == foto.name].iloc[0]

    try:
        waktu_proses = datetime.now()

        gambar_asli = cv2.imread(str(foto))

        if gambar_asli is None:
            raise IOError("Foto tidak dapat dibaca.")

        tinggi_foto, lebar_foto = gambar_asli.shape[:2]

        x_roi = max(0, min(int(roi_normal[0] * lebar_foto), lebar_foto - 1))
        y_roi = max(0, min(int(roi_normal[1] * tinggi_foto), tinggi_foto - 1))
        x2_roi = min(x_roi + int(roi_normal[2] * lebar_foto), lebar_foto)
        y2_roi = min(y_roi + int(roi_normal[3] * tinggi_foto), tinggi_foto)

        area_roi = gambar_asli[y_roi:y2_roi, x_roi:x2_roi]

        if area_roi.size == 0:
            raise ValueError("Area ROI tidak valid pada foto ini.")

        hasil = model.predict(
            source=area_roi,
            conf=threshold,
            classes=[kelas_person],
            verbose=False
        )[0]

        confidence = hasil.boxes.conf.cpu().numpy().tolist()
        koordinat_box = hasil.boxes.xyxy.cpu().numpy().tolist()

        jumlah_person = len(confidence)

        if jumlah_person > 0:
            rata_confidence = sum(confidence) / jumlah_person
            status = "Terdeteksi"
        else:
            rata_confidence = None
            status = "Tidak terdeteksi"

        # Gambar ROI dan bounding box
        gambar_anotasi = gambar_asli.copy()

        cv2.rectangle(
            gambar_anotasi, (x_roi, y_roi), (x2_roi, y2_roi), (255, 0, 0), 2
        )

        for box, nilai in zip(koordinat_box, confidence):
            x1, y1, x2, y2 = map(int, box)
            x1, x2 = x1 + x_roi, x2 + x_roi
            y1, y2 = y1 + y_roi, y2 + y_roi

            cv2.rectangle(gambar_anotasi, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                gambar_anotasi,
                f"person {nilai:.2f}",
                (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

        lokasi_anotasi = FOLDER_ANOTASI / f"{foto.stem}_deteksi.jpg"

        if not cv2.imwrite(str(lokasi_anotasi), gambar_anotasi):
            raise IOError("Gagal menyimpan gambar anotasi.")

        durasi = (datetime.now() - waktu_proses).total_seconds()

        hasil_data.append({
            "filename": foto.name,
            "condition": data_foto["condition"],
            "raincoat_color": data_foto["raincoat_color"],
            "source_code": data_foto["source_code"],
            "threshold": threshold,
            "person_count": jumlah_person,
            "average_confidence": rata_confidence,
            "processing_time": durasi,
            "inference_time_ms": hasil.speed["inference"],
            "status": status,
            "roi_x": x_roi,
            "roi_y": y_roi,
            "roi_width": x2_roi - x_roi,
            "roi_height": y2_roi - y_roi
        })

        print(f"[{nomor}/{len(daftar_foto)}] {foto.name}")
        print("Jumlah person:", jumlah_person)
        print("Rata-rata confidence:", rata_confidence)
        print("Status:", status)
        print("-" * 40)

    except Exception as error:
        print(f"ERROR pada {foto.name}: {error}")
        raise SystemExit


# ==========================================
# 8. SIMPAN CSV
# ==========================================

df = pd.DataFrame(hasil_data)

# Pastikan numerik, termasuk jika ada kondisi yang gagal total
df["average_confidence"] = pd.to_numeric(df["average_confidence"])

df.to_csv(FOLDER_RUN / "hasil_deteksi.csv", index=False, encoding="utf-8-sig")


# ==========================================
# 9. RINGKASAN BERDASARKAN KONDISI
# ==========================================

ringkasan = df.groupby("condition").agg(
    total_foto=("filename", "count"),
    foto_terdeteksi=("person_count", lambda x: (x > 0).sum()),
    total_person=("person_count", "sum"),
    rata_rata_confidence=("average_confidence", "mean")
).reset_index()

ringkasan["foto_tidak_terdeteksi"] = (
    ringkasan["total_foto"] - ringkasan["foto_terdeteksi"]
)
ringkasan["detection_rate"] = (
    ringkasan["foto_terdeteksi"] / ringkasan["total_foto"] * 100
)

ringkasan.to_csv(
    FOLDER_RUN / "ringkasan_kondisi.csv", index=False, encoding="utf-8-sig"
)


# ==========================================
# 10. GRAFIK
# ==========================================

def simpan_grafik(x, y, judul, label_x, label_y, nama_file, batas=None):
    plt.figure(figsize=(10, 6))
    plt.bar(x, y)
    plt.title(f"{judul} (threshold {threshold})")
    plt.xlabel(label_x)
    plt.ylabel(label_y)
    if batas:
        plt.ylim(*batas)
    plt.xticks(rotation=20)
    plt.tight_layout()
    plt.savefig(FOLDER_RUN / nama_file)
    plt.close()


simpan_grafik(
    ringkasan["condition"],
    ringkasan["rata_rata_confidence"].fillna(0),
    "Rata-rata Confidence Deteksi Person",
    "Kondisi Perlengkapan",
    "Rata-rata Confidence",
    "grafik_confidence.png",
    batas=(0, 1)
)

simpan_grafik(
    ringkasan["condition"],
    ringkasan["total_person"],
    "Jumlah Objek Person Berdasarkan Kondisi",
    "Kondisi Perlengkapan",
    "Jumlah Bounding Box Person",
    "grafik_jumlah_person.png"
)

plt.figure(figsize=(10, 6))
plt.bar(ringkasan["condition"], ringkasan["foto_terdeteksi"], label="Terdeteksi")
plt.bar(
    ringkasan["condition"],
    ringkasan["foto_tidak_terdeteksi"],
    bottom=ringkasan["foto_terdeteksi"],
    label="Tidak terdeteksi"
)
plt.title(f"Foto Terdeteksi dan Tidak Terdeteksi (threshold {threshold})")
plt.xlabel("Kondisi Perlengkapan")
plt.ylabel("Jumlah Foto")
plt.xticks(rotation=20)
plt.legend()
plt.tight_layout()
plt.savefig(FOLDER_RUN / "grafik_status_deteksi.png")
plt.close()


# ==========================================
# 11. ANALISIS WARNA JAS HUJAN
# ==========================================

analisis_warna = None

data_warna = df[
    df["condition"].isin(["Jas Hujan", "Gabungan"])
    & ~df["raincoat_color"].str.lower().isin(["-", "", "nan"])
]

if not data_warna.empty:

    # Dipisah per kondisi agar warna pada foto Gabungan tidak tercampur
    analisis_warna = data_warna.groupby(["condition", "raincoat_color"]).agg(
        total_foto=("filename", "count"),
        foto_terdeteksi=("person_count", lambda x: (x > 0).sum()),
        rata_rata_confidence=("average_confidence", "mean")
    ).reset_index()

    analisis_warna.to_csv(
        FOLDER_RUN / "analisis_warna.csv", index=False, encoding="utf-8-sig"
    )

    label_warna = (
        analisis_warna["condition"] + " - " + analisis_warna["raincoat_color"]
    )

    simpan_grafik(
        label_warna,
        analisis_warna["rata_rata_confidence"].fillna(0),
        "Confidence Berdasarkan Warna Jas Hujan",
        "Kondisi dan Warna",
        "Rata-rata Confidence",
        "grafik_warna.png",
        batas=(0, 1)
    )


# ==========================================
# 12. EXPORT KE EXCEL
# ==========================================

with pd.ExcelWriter(FOLDER_RUN / "hasil_deteksi.xlsx", engine="openpyxl") as writer:
    df.to_excel(writer, sheet_name="Hasil Deteksi", index=False)
    ringkasan.to_excel(writer, sheet_name="Ringkasan Kondisi", index=False)

    if analisis_warna is not None:
        analisis_warna.to_excel(writer, sheet_name="Analisis Warna", index=False)

print("\nFile Excel berhasil disimpan.")


# ==========================================
# 13. LOG EKSEKUSI
# ==========================================

waktu_selesai = datetime.now()
jumlah_terdeteksi = (df["person_count"] > 0).sum()
jumlah_gagal = (df["person_count"] == 0).sum()

with open(FOLDER_BUKTI / "log_eksekusi.txt", "a", encoding="utf-8") as file:
    file.write("\n" + "=" * 40 + "\n")
    file.write(f"NIM: {NIM}\n")
    file.write(f"Waktu mulai: {waktu_mulai}\n")
    file.write(f"Waktu selesai: {waktu_selesai}\n")
    file.write(f"Confidence threshold: {threshold}\n")
    file.write(
        f"ROI proporsional: x={roi_normal[0]:.4f}, y={roi_normal[1]:.4f}, "
        f"lebar={roi_normal[2]:.4f}, tinggi={roi_normal[3]:.4f}\n"
    )
    file.write(f"Jumlah foto: {len(df)}\n")
    file.write(f"Foto terdeteksi: {jumlah_terdeteksi}\n")
    file.write(f"Foto tidak terdeteksi: {jumlah_gagal}\n")


# ==========================================
# 14. SELESAI
# ==========================================

print("\n" + "=" * 50)
print("EKSEKUSI SELESAI")
print("=" * 50)
print("Total foto:", len(df))
print("Foto terdeteksi:", jumlah_terdeteksi)
print("Foto tidak terdeteksi:", jumlah_gagal)
print("\nRingkasan kondisi:")
print(ringkasan.to_string(index=False))
print(f"\nSemua hasil tersimpan di folder: {FOLDER_RUN}")
print("Log eksekusi tersimpan di folder bukti.")