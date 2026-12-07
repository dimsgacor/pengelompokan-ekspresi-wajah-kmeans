
from pathlib import Path
import cv2
import csv

# ==========================================
# 1. KONFIGURASI
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

FOLDER_DATASET = BASE_DIR / "dataset_foto"
FOLDER_LABEL = BASE_DIR / "dataset_label_manual"

FOLDER_SENANG = FOLDER_LABEL / "senang"
FOLDER_NETRAL = FOLDER_LABEL / "netral"

FOLDER_HASIL = BASE_DIR / "hasil_preprocessing"

JUMLAH_TARGET = 168

# ==========================================
# 2. PEMERIKSAAN FOLDER
# ==========================================

folder_wajib = [
    FOLDER_DATASET,
    FOLDER_SENANG,
    FOLDER_NETRAL
]

for folder in folder_wajib:
    if not folder.is_dir():
        raise SystemExit(f"Folder tidak ditemukan: {folder}")

FOLDER_HASIL.mkdir(parents=True, exist_ok=True)

# ==========================================
# 3. MEMBACA DAFTAR FOTO
# ==========================================

dataset = {
    f.name: f
    for f in FOLDER_DATASET.iterdir()
    if f.is_file() and f.suffix.lower() == ".jpg"
}

senang = {
    f.name
    for f in FOLDER_SENANG.iterdir()
    if f.is_file() and f.suffix.lower() == ".jpg"
}

netral = {
    f.name
    for f in FOLDER_NETRAL.iterdir()
    if f.is_file() and f.suffix.lower() == ".jpg"
}

# ==========================================
# 4. PEMERIKSAAN KELENGKAPAN LABEL
# ==========================================

semua_label = senang | netral

belum_dilabeli = sorted(set(dataset) - semua_label)
label_tidak_dikenal = sorted(semua_label - set(dataset))
label_ganda = sorted(senang & netral)

# ==========================================
# 5. PEMERIKSAAN NAMA DATASET
# ==========================================

nama_diharapkan = {
    f"foto_{i:03d}.jpg"
    for i in range(1, JUMLAH_TARGET + 1)
}

nama_hilang = sorted(nama_diharapkan - set(dataset))
nama_tidak_sesuai = sorted(set(dataset) - nama_diharapkan)

# ==========================================
# 6. PEMERIKSAAN KONDISI GAMBAR
# ==========================================

hasil_gambar = []

for nama, path in sorted(dataset.items()):
    gambar = cv2.imread(str(path))

    if gambar is None:
        status = "Gagal dibaca"
        lebar = 0
        tinggi = 0
    else:
        tinggi, lebar = gambar.shape[:2]
        status = "Berhasil dibaca"

    hasil_gambar.append({
        "nama_foto": nama,
        "lebar": lebar,
        "tinggi": tinggi,
        "status": status
    })

foto_rusak = [
    item["nama_foto"]
    for item in hasil_gambar
    if item["status"] != "Berhasil dibaca"
]

# ==========================================
# 7. MENYIMPAN LAPORAN CSV
# ==========================================

file_laporan = FOLDER_HASIL / "laporan_validasi_dataset.csv"

with file_laporan.open(
    "w",
    newline="",
    encoding="utf-8-sig"
) as file:
    kolom = ["nama_foto", "lebar", "tinggi", "status"]
    writer = csv.DictWriter(file, fieldnames=kolom, delimiter=";")
    writer.writeheader()
    writer.writerows(hasil_gambar)

# ==========================================
# 8. MENAMPILKAN HASIL
# ==========================================

print("=" * 50)
print("HASIL VALIDASI DATASET")
print("=" * 50)

print(f"Total foto dataset : {len(dataset)}")
print(f"Label Senang       : {len(senang)}")
print(f"Label Netral       : {len(netral)}")
print(f"Total berlabel     : {len(semua_label)}")

print("\n=== PEMERIKSAAN ===")
print(f"Foto belum berlabel       : {len(belum_dilabeli)}")
print(f"Label tidak dikenal       : {len(label_tidak_dikenal)}")
print(f"Foto dengan label ganda   : {len(label_ganda)}")
print(f"Nama file tidak sesuai    : {len(nama_tidak_sesuai)}")
print(f"Nama file yang hilang     : {len(nama_hilang)}")
print(f"Foto gagal dibaca         : {len(foto_rusak)}")

if belum_dilabeli:
    print("\nFoto belum berlabel:")
    print(belum_dilabeli)

if label_ganda:
    print("\nFoto dengan label ganda:")
    print(label_ganda)

if foto_rusak:
    print("\nFoto gagal dibaca:")
    print(foto_rusak)

# ==========================================
# 9. KESIMPULAN VALIDASI
# ==========================================

valid = (
    len(dataset) == JUMLAH_TARGET
    and len(senang) + len(netral) == JUMLAH_TARGET
    and len(semua_label) == JUMLAH_TARGET
    and len(belum_dilabeli) == 0
    and len(label_tidak_dikenal) == 0
    and len(label_ganda) == 0
    and len(nama_hilang) == 0
    and len(nama_tidak_sesuai) == 0
    and len(foto_rusak) == 0
)

print("\n=== KESIMPULAN ===")

if valid:
    print("VALID: Dataset siap untuk tahap ekstraksi fitur.")
else:
    print("BELUM VALID: Periksa masalah yang ditemukan.")

print(f"\nLaporan tersimpan: {file_laporan}")
