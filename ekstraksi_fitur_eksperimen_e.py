
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd


# =====================================================
# 1. KONFIGURASI
# =====================================================

BASE_DIR = Path(__file__).resolve().parent

FOLDER_DATASET = BASE_DIR / "dataset_foto"
FOLDER_LABEL = BASE_DIR / "dataset_label_manual"

FOLDER_HASIL = BASE_DIR / "hasil_ekstraksi"

# Folder khusus eksperimen E (fitur geometri parabola bibir)
FOLDER_VISUALISASI = FOLDER_HASIL / "visualisasi_eksperimen_e"

MODEL_PATH = BASE_DIR / "face_landmarker.task"

# File baru agar hasil eksperimen A dan B tidak tertimpa
OUTPUT_CSV = FOLDER_HASIL / "fitur_wajah_eksperimen_e.csv"

# Tujuh fitur untuk eksperimen E:
# empat fitur lama + tiga fitur geometri parabola bibir
FITUR = [
    "EAR",
    "MAR",
    "Mouth_Width_Ratio",
    "Mouth_Corner_Slope",
    "Upper_Lip_Parabola_A",
    "Lower_Lip_Parabola_A",
    "Lip_Parabola_Curvature_Difference"
]


# Warna BGR
HIJAU = (50, 220, 50)
BIRU = (255, 150, 50)
MERAH = (50, 50, 255)
KUNING = (0, 220, 255)
PUTIH = (255, 255, 255)
ABU = (180, 180, 180)
HITAM = (25, 25, 25)
UNGU = (220, 50, 220)


# =====================================================
# 2. PEMERIKSAAN AWAL
# =====================================================

for folder in [
    FOLDER_DATASET,
    FOLDER_LABEL / "senang",
    FOLDER_LABEL / "netral"
]:
    if not folder.is_dir():
        raise SystemExit(f"Folder tidak ditemukan: {folder}")

if not MODEL_PATH.is_file():
    raise SystemExit("File face_landmarker.task tidak ditemukan.")

FOLDER_HASIL.mkdir(parents=True, exist_ok=True)
FOLDER_VISUALISASI.mkdir(parents=True, exist_ok=True)

daftar_foto = sorted(
    FOLDER_DATASET.glob("*.jpg"),
    key=lambda f: f.name.lower()
)

if not daftar_foto:
    raise SystemExit("Dataset foto kosong.")


# =====================================================
# 3. MEMBACA LABEL MANUAL
# =====================================================

label_manual = {}

for kategori in ["senang", "netral"]:

    folder = FOLDER_LABEL / kategori

    for foto in folder.glob("*.jpg"):

        if foto.name in label_manual:
            raise SystemExit(
                f"Label ganda ditemukan: {foto.name}"
            )

        label_manual[foto.name] = kategori.capitalize()

nama_dataset = {foto.name for foto in daftar_foto}

if nama_dataset != set(label_manual):
    raise SystemExit(
        "Nama foto dataset dan label manual belum cocok."
    )


# =====================================================
# 4. KONFIGURASI MEDIAPIPE
# =====================================================

BaseOptions = mp.tasks.BaseOptions
FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

options = FaceLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path=str(MODEL_PATH)
    ),
    running_mode=RunningMode.IMAGE,
    num_faces=1
)


# =====================================================
# 5. FUNGSI PERHITUNGAN
# =====================================================

def jarak(a, b):
    return float(np.linalg.norm(a - b))


def hitung_ear(p, indeks):

    a, b, c, d, e, f = [p[i] for i in indeks]

    lebar = jarak(a, d)

    if lebar <= 1e-9:
        return np.nan

    tinggi_1 = jarak(b, f)
    tinggi_2 = jarak(c, e)

    return (tinggi_1 + tinggi_2) / (2 * lebar)


def hitung_koefisien_parabola_bibir(p, indeks_kontur, lebar_mulut):
    """
    Adaptasi geometri parabola pada kontur bibir.

    Kontur diproyeksikan ke sistem koordinat lokal:
    - sumbu x mengikuti garis sudut kiri ke sudut kanan mulut
    - sumbu y tegak lurus terhadap sumbu x
    - koordinat x dan y dinormalisasi dengan lebar mulut

    Kemudian dilakukan fitting kuadratik:
        y = a*x^2 + b*x + c

    Nilai a menjadi koefisien kelengkungan parabola.
    Ini adalah adaptasi berbasis landmark, bukan replikasi penuh
    metode segmentasi-grid pada jurnal rujukan.
    """

    if lebar_mulut <= 1e-9:
        return np.nan

    sudut_kiri = p[61]
    sudut_kanan = p[291]

    vektor_x = sudut_kanan - sudut_kiri
    panjang_sumbu = np.linalg.norm(vektor_x)

    if panjang_sumbu <= 1e-9:
        return np.nan

    sumbu_x = vektor_x / panjang_sumbu
    sumbu_y = np.array([-sumbu_x[1], sumbu_x[0]])

    titik_tengah = (sudut_kiri + sudut_kanan) / 2

    koordinat_x = []
    koordinat_y = []

    for indeks in indeks_kontur:
        relatif = p[indeks] - titik_tengah

        x_lokal = np.dot(relatif, sumbu_x) / lebar_mulut
        y_lokal = np.dot(relatif, sumbu_y) / lebar_mulut

        koordinat_x.append(x_lokal)
        koordinat_y.append(y_lokal)

    koordinat_x = np.asarray(koordinat_x, dtype=float)
    koordinat_y = np.asarray(koordinat_y, dtype=float)

    if (
        len(koordinat_x) < 3
        or not np.all(np.isfinite(koordinat_x))
        or not np.all(np.isfinite(koordinat_y))
        or np.ptp(koordinat_x) <= 1e-9
    ):
        return np.nan

    try:
        koefisien = np.polyfit(koordinat_x, koordinat_y, 2)
        a = float(koefisien[0])
    except (ValueError, np.linalg.LinAlgError):
        return np.nan

    return a


def ekstraksi(landmarks, lebar, tinggi):

    p = np.array([
        [t.x * lebar, t.y * tinggi]
        for t in landmarks
    ], dtype=float)

    if not np.all(np.isfinite(p)):
        return None

    # -------------------------------------------------
    # A. EAR (Eye Aspect Ratio)
    # -------------------------------------------------

    ear_kiri = hitung_ear(
        p, [33, 160, 158, 133, 153, 144]
    )

    ear_kanan = hitung_ear(
        p, [362, 385, 387, 263, 373, 380]
    )

    nilai_ear = [
        x for x in [ear_kiri, ear_kanan]
        if np.isfinite(x)
    ]

    ear = np.mean(nilai_ear) if nilai_ear else np.nan

    # -------------------------------------------------
    # B. MAR (Mouth Aspect Ratio)
    # -------------------------------------------------

    tinggi_mulut = np.mean([
        jarak(p[13], p[14]),
        jarak(p[82], p[87]),
        jarak(p[312], p[317])
    ])

    lebar_dalam = jarak(p[78], p[308])

    mar = (
        tinggi_mulut / lebar_dalam
        if lebar_dalam > 1e-9
        else np.nan
    )

    # -------------------------------------------------
    # C. MOUTH WIDTH RATIO
    # -------------------------------------------------

    lebar_luar = jarak(p[61], p[291])
    lebar_wajah = jarak(p[234], p[454])

    mwr = (
        lebar_luar / lebar_wajah
        if lebar_wajah > 1e-9
        else np.nan
    )

    # -------------------------------------------------
    # D. MOUTH CORNER SLOPE
    # -------------------------------------------------

    # Titik tengah bagian dalam bibir
    titik_tengah_mulut = (p[13] + p[14]) / 2

    # Rata-rata posisi vertikal kedua sudut mulut
    rata_rata_y_sudut = (
        p[61][1] + p[291][1]
    ) / 2

    # Mengukur ketinggian sudut bibir relatif
    # terhadap titik tengah mulut.
    #
    # Koordinat gambar:
    # - Nilai positif: sudut bibir relatif lebih tinggi.
    # - Nilai mendekati nol: relatif sejajar.
    # - Nilai negatif: sudut bibir relatif lebih rendah.

    mcs = (
        (
            titik_tengah_mulut[1] - rata_rata_y_sudut
        ) / lebar_luar
        if lebar_luar > 1e-9
        else np.nan
    )

    # -------------------------------------------------
    # E. GEOMETRI PARABOLA KONTUR BIBIR
    # -------------------------------------------------

    # Urutan titik mengikuti kontur bibir bagian luar.
    # Upper lip: dari sudut kiri, melewati bibir atas, ke sudut kanan.
    indeks_bibir_atas = [
        61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291
    ]

    # Lower lip: dari sudut kiri, melewati bibir bawah, ke sudut kanan.
    indeks_bibir_bawah = [
        61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291
    ]

    koefisien_atas = hitung_koefisien_parabola_bibir(
        p, indeks_bibir_atas, lebar_luar
    )

    koefisien_bawah = hitung_koefisien_parabola_bibir(
        p, indeks_bibir_bawah, lebar_luar
    )

    selisih_kelengkungan = np.nan
    if np.isfinite(koefisien_atas) and np.isfinite(koefisien_bawah):
        selisih_kelengkungan = abs(koefisien_atas - koefisien_bawah)

    # -------------------------------------------------
    # F. HASIL SELURUH FITUR
    # -------------------------------------------------

    hasil = {
        "EAR": float(ear),
        "MAR": float(mar),
        "Mouth_Width_Ratio": float(mwr),
        "Mouth_Corner_Slope": float(mcs),
        "Upper_Lip_Parabola_A": float(koefisien_atas),
        "Lower_Lip_Parabola_A": float(koefisien_bawah),
        "Lip_Parabola_Curvature_Difference": float(selisih_kelengkungan)
    }

    if not all(np.isfinite(v) for v in hasil.values()):
        return None

    return hasil


# =====================================================
# 6. FUNGSI VISUALISASI
# =====================================================

def buat_visualisasi(gambar_asli, landmarks, data, nama_foto):

    gambar = gambar_asli.copy()

    tinggi_asli, lebar_asli = gambar.shape[:2]

    # Batasi ukuran gambar agar hasil tidak terlalu besar
    skala = min(
        1.0,
        850 / max(lebar_asli, tinggi_asli)
    )

    if skala < 1.0:

        gambar = cv2.resize(
            gambar,
            None,
            fx=skala,
            fy=skala,
            interpolation=cv2.INTER_AREA
        )

    tinggi, lebar = gambar.shape[:2]

    # -------------------------------------------------
    # FUNGSI KOORDINAT DAN GAMBAR
    # -------------------------------------------------

    def titik(indeks):

        landmark = landmarks[indeks]

        x = int(landmark.x * lebar)
        y = int(landmark.y * tinggi)

        return (x, y)

    def garis(p1, p2, warna, ketebalan=2):

        cv2.line(
            gambar,
            p1,
            p2,
            warna,
            ketebalan,
            cv2.LINE_AA
        )

    def lingkaran(posisi, warna=PUTIH, radius=4):

        cv2.circle(
            gambar,
            posisi,
            radius,
            warna,
            -1,
            cv2.LINE_AA
        )

    # -------------------------------------------------
    # A. LANDMARK SELURUH WAJAH
    # -------------------------------------------------

    for landmark in landmarks:

        x = int(landmark.x * lebar)
        y = int(landmark.y * tinggi)

        if 0 <= x < lebar and 0 <= y < tinggi:

            lingkaran((x, y), HIJAU, 2)

    # -------------------------------------------------
    # B. PENGUKURAN EAR
    # -------------------------------------------------

    mata_kiri = [33, 160, 158, 133, 153, 144]
    mata_kanan = [362, 385, 387, 263, 373, 380]

    for indeks in [mata_kiri, mata_kanan]:

        a, b, c, d, e, f = [
            titik(i) for i in indeks
        ]

        # Garis horizontal
        garis(a, d, BIRU, 2)

        # Garis vertikal
        garis(b, f, KUNING, 2)
        garis(c, e, KUNING, 2)

        for posisi in [a, b, c, d, e, f]:
            lingkaran(posisi, PUTIH, 4)

    # -------------------------------------------------
    # C. PENGUKURAN MAR
    # -------------------------------------------------

    pasangan_mar = [
        (13, 14),
        (82, 87),
        (312, 317)
    ]

    for i, j in pasangan_mar:

        p1 = titik(i)
        p2 = titik(j)

        garis(p1, p2, MERAH, 2)

        lingkaran(p1)
        lingkaran(p2)

    # Lebar bagian dalam mulut
    p1 = titik(78)
    p2 = titik(308)

    garis(p1, p2, MERAH, 2)

    # -------------------------------------------------
    # D. MOUTH WIDTH RATIO
    # -------------------------------------------------

    # Lebar luar mulut
    mulut_kiri = titik(61)
    mulut_kanan = titik(291)

    garis(
        mulut_kiri,
        mulut_kanan,
        BIRU,
        3
    )

    # Lebar wajah
    wajah_kiri = titik(234)
    wajah_kanan = titik(454)

    garis(
        wajah_kiri,
        wajah_kanan,
        KUNING,
        2
    )

    # -------------------------------------------------
    # E. MOUTH CORNER SLOPE
    # -------------------------------------------------

    sudut_kiri = titik(61)
    sudut_kanan = titik(291)

    tengah_atas = titik(13)
    tengah_bawah = titik(14)

    # Titik tengah antara landmark 13 dan 14
    titik_tengah = (
        (
            tengah_atas[0] + tengah_bawah[0]
        ) // 2,
        (
            tengah_atas[1] + tengah_bawah[1]
        ) // 2
    )

    # Garis dari titik tengah mulut ke kedua sudut
    garis(titik_tengah, sudut_kiri, UNGU, 2)
    garis(titik_tengah, sudut_kanan, UNGU, 2)

    lingkaran(titik_tengah, UNGU, 5)
    lingkaran(sudut_kiri, UNGU, 5)
    lingkaran(sudut_kanan, UNGU, 5)

    # -------------------------------------------------
    # F. VISUALISASI KONTUR PARABOLA BIBIR
    # -------------------------------------------------

    kontur_atas = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291]
    kontur_bawah = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291]

    for daftar_indeks, warna_kontur in [
        (kontur_atas, KUNING),
        (kontur_bawah, UNGU)
    ]:
        titik_kontur = [titik(i) for i in daftar_indeks]

        for posisi in titik_kontur:
            lingkaran(posisi, warna_kontur, 3)

        for i in range(len(titik_kontur) - 1):
            garis(
                titik_kontur[i],
                titik_kontur[i + 1],
                warna_kontur,
                2
            )

    # -------------------------------------------------
    # G. PANEL INFORMASI
    # -------------------------------------------------

    panel_lebar = 360

    # Pastikan panel cukup tinggi untuk seluruh teks
    panel_tinggi = max(tinggi, 850)

    # Tambahkan area bawah jika gambar terlalu pendek
    if tinggi < panel_tinggi:

        gambar = cv2.copyMakeBorder(
            gambar,
            0,
            panel_tinggi - tinggi,
            0,
            0,
            cv2.BORDER_CONSTANT,
            value=HITAM
        )

    panel = np.full(
        (panel_tinggi, panel_lebar, 3),
        HITAM,
        dtype=np.uint8
    )

    def teks(konten, x, y, warna=PUTIH, ukuran=0.65):

        cv2.putText(
            panel,
            str(konten),
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            ukuran,
            warna,
            2,
            cv2.LINE_AA
        )

    teks(
        "EKSTRAKSI FITUR WAJAH",
        15, 35, KUNING, 0.65
    )

    cv2.line(
        panel,
        (15, 55),
        (panel_lebar - 15, 55),
        ABU,
        1
    )

    teks(f"Foto  : {nama_foto}", 15, 90)
    teks(f"Label : {data['label_manual']}", 15, 125)

    cv2.line(
        panel,
        (15, 150),
        (panel_lebar - 15, 150),
        ABU,
        1
    )

    teks("NILAI FITUR", 15, 185, KUNING)

    teks(
        f"EAR : {data['EAR']:.6f}",
        15, 225, BIRU
    )

    teks(
        f"MAR : {data['MAR']:.6f}",
        15, 265, MERAH
    )

    teks(
        "MOUTH WIDTH RATIO",
        15, 305, KUNING, 0.58
    )

    teks(
        f"{data['Mouth_Width_Ratio']:.6f}",
        15, 340, KUNING
    )

    teks(
        "MOUTH CORNER SLOPE",
        15, 380, UNGU, 0.55
    )

    teks(
        f"{data['Mouth_Corner_Slope']:.6f}",
        15, 415, UNGU
    )

    cv2.line(
        panel,
        (15, 445),
        (panel_lebar - 15, 445),
        ABU,
        1
    )

    teks("FITUR PARABOLA BIBIR", 15, 480, KUNING, 0.58)

    teks(
        f"Upper lip A: {data['Upper_Lip_Parabola_A']:.6f}",
        15, 520, KUNING, 0.48
    )

    teks(
        f"Lower lip A: {data['Lower_Lip_Parabola_A']:.6f}",
        15, 555, UNGU, 0.48
    )

    teks(
        f"Selisih A: {data['Lip_Parabola_Curvature_Difference']:.6f}",
        15, 590, PUTIH, 0.46
    )

    cv2.line(
        panel,
        (15, 615),
        (panel_lebar - 15, 615),
        ABU,
        1
    )

    teks("KETERANGAN WARNA", 15, 650, PUTIH)

    teks(
        "Hijau  : Landmark wajah",
        15, 685, HIJAU, 0.48
    )

    teks(
        "Biru   : Garis EAR / mulut",
        15, 715, BIRU, 0.48
    )

    teks(
        "Merah  : Pengukuran MAR",
        15, 745, MERAH, 0.48
    )

    teks(
        "Kuning : Kontur bibir atas",
        15, 775, KUNING, 0.48
    )

    teks(
        "Ungu   : Kontur bibir bawah",
        15, 805, UNGU, 0.48
    )

    teks(
        "Status: Berhasil",
        15, panel_tinggi - 15, HIJAU
    )

    # -------------------------------------------------
    # GABUNGKAN FOTO DAN PANEL
    # -------------------------------------------------

    hasil_gambar = np.hstack((gambar, panel))

    output = FOLDER_VISUALISASI / nama_foto

    sukses = cv2.imwrite(
        str(output),
        hasil_gambar,
        [cv2.IMWRITE_JPEG_QUALITY, 85]
    )

    return sukses


# =====================================================
# 7. PROSES EKSTRAKSI DAN VISUALISASI
# =====================================================

hasil = []

jumlah_visualisasi = 0
gagal_visualisasi = 0

print("=" * 55)
print("EKSTRAKSI DAN VISUALISASI FITUR WAJAH")
print("EKSPERIMEN E - 7 FITUR (GEOMETRI PARABOLA BIBIR)")
print("=" * 55)

print(f"Total foto: {len(daftar_foto)}\n")

with FaceLandmarker.create_from_options(options) as landmarker:

    for nomor, foto in enumerate(daftar_foto, start=1):

        data = {
            "nama_foto": foto.name,
            "label_manual": label_manual[foto.name],
            "status": "",
            "EAR": np.nan,
            "MAR": np.nan,
            "Mouth_Width_Ratio": np.nan,
            "Mouth_Corner_Slope": np.nan,
            "Upper_Lip_Parabola_A": np.nan,
            "Lower_Lip_Parabola_A": np.nan,
            "Lip_Parabola_Curvature_Difference": np.nan
        }

        gambar = cv2.imread(str(foto))

        if gambar is None:

            data["status"] = "Gagal dibaca"

        else:

            tinggi, lebar = gambar.shape[:2]

            rgb = cv2.cvtColor(
                gambar,
                cv2.COLOR_BGR2RGB
            )

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb
            )

            deteksi = landmarker.detect(mp_image)

            if not deteksi.face_landmarks:

                data["status"] = "Wajah tidak terdeteksi"

            else:

                landmarks = deteksi.face_landmarks[0]

                fitur = ekstraksi(
                    landmarks,
                    lebar,
                    tinggi
                )

                if fitur is None:

                    data["status"] = "Fitur tidak valid"

                else:

                    data.update(fitur)
                    data["status"] = "Berhasil"

                    # Buat visualisasi dari deteksi yang sama
                    sukses = buat_visualisasi(
                        gambar,
                        landmarks,
                        data,
                        foto.name
                    )

                    if sukses:
                        jumlah_visualisasi += 1
                    else:
                        gagal_visualisasi += 1

        hasil.append(data)

        print(
            f"[{nomor}/{len(daftar_foto)}] "
            f"{foto.name}: {data['status']}"
        )


# =====================================================
# 8. MENYIMPAN HASIL EKSTRAKSI
# =====================================================

df = pd.DataFrame(hasil)

df.to_csv(
    OUTPUT_CSV,
    index=False,
    sep=";",
    encoding="utf-8-sig"
)


# =====================================================
# 9. LAPORAN
# =====================================================

berhasil = (df["status"] == "Berhasil").sum()

print("\n" + "=" * 55)
print("HASIL EKSTRAKSI")
print("=" * 55)

print(f"Total foto          : {len(df)}")
print(f"Berhasil            : {berhasil}")
print(f"Tidak berhasil      : {len(df) - berhasil}")

print(f"Visualisasi berhasil: {jumlah_visualisasi}")
print(f"Visualisasi gagal   : {gagal_visualisasi}")

print(f"\nFile CSV            : {OUTPUT_CSV}")
print(f"Folder visualisasi  : {FOLDER_VISUALISASI}")

print("\nJumlah berdasarkan label:")
print(df["label_manual"].value_counts())

print("\nRingkasan fitur:")
print(
    df.loc[df["status"] == "Berhasil", FITUR]
    .describe()
    .round(6)
)

print("\nJumlah nilai kosong pada fitur:")
print(
    df.loc[df["status"] == "Berhasil", FITUR]
    .isna()
    .sum()
)

print("\nEkstraksi dan visualisasi selesai.")