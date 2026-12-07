"""
Pengujian stabilitas K-Means E1 untuk penelitian ekspresi wajah.

Cara menjalankan:
1. Simpan file ini di folder utama proyek:
   D:\Penelitian_Ekspresi_wajah
2. Pastikan file CSV tersedia di:
   D:\Penelitian_Ekspresi_wajah\hasil_ekstraksi\fitur_wajah_eksperimen_e.csv
3. Buka terminal pada folder utama proyek, lalu jalankan:
   python uji_stabilitas_e1.py

Skrip ini hanya membaca CSV sumber dan membuat folder keluaran baru.
Tidak mengubah CSV sumber maupun hasil eksperimen E1 yang sudah ada.
"""

from pathlib import Path
from itertools import combinations
import sys

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score


# ============================================================
# KONFIGURASI PENELITIAN E1
# ============================================================

FITUR_E1 = [
    "EAR",
    "Mouth_Corner_Slope",
    "Upper_Lip_Parabola_A",
]

JUMLAH_CLUSTER = 2
N_INIT = 20
MAX_ITER = 300
RANDOM_STATES = range(30)  # random_state 0 sampai 29
RANDOM_STATE_ACUAN = 42    # konfigurasi eksperimen E1 utama


def cari_file_dataset(folder_proyek: Path) -> Path:
    """Mencari CSV sumber pada lokasi proyek yang telah ditentukan."""
    kandidat = [
        folder_proyek / "hasil_ekstraksi" / "fitur_wajah_eksperimen_e.csv",
        folder_proyek / "fitur_wajah_eksperimen_e.csv",
    ]

    for path in kandidat:
        if path.is_file():
            return path

    print("ERROR: File fitur_wajah_eksperimen_e.csv tidak ditemukan.")
    print("Letakkan file pada folder hasil_ekstraksi di dalam folder proyek.")
    sys.exit(1)


def main():
    folder_proyek = Path(__file__).resolve().parent
    file_csv = cari_file_dataset(folder_proyek)

    folder_output = (
        folder_proyek
        / "hasil_kmeans_eksperimen_e"
        / "uji_stabilitas_e1"
    )
    folder_output.mkdir(parents=True, exist_ok=True)

    # CSV sumber menggunakan titik koma sebagai pemisah kolom.
    df = pd.read_csv(file_csv, sep=";", encoding="utf-8-sig")

    kolom_wajib = ["nama_foto", "label_manual", "status"] + FITUR_E1
    kolom_hilang = [kolom for kolom in kolom_wajib if kolom not in df.columns]

    if kolom_hilang:
        print("ERROR: Kolom berikut tidak ditemukan:", ", ".join(kolom_hilang))
        sys.exit(1)

    # Gunakan hanya data dengan ekstraksi berhasil.
    df = df.loc[df["status"].astype(str).str.strip().str.lower() == "berhasil"].copy()

    if df.empty:
        print("ERROR: Tidak ada data dengan status ekstraksi 'Berhasil'.")
        sys.exit(1)

    # Pastikan fitur numerik dan tidak memiliki nilai kosong.
    for kolom in FITUR_E1:
        df[kolom] = pd.to_numeric(df[kolom], errors="coerce")

    if df[FITUR_E1].isna().any().any():
        print("ERROR: Terdapat nilai kosong/non-numerik pada fitur E1.")
        print(df[FITUR_E1].isna().sum())
        sys.exit(1)

    # StandardScaler di-fit satu kali pada seluruh dataset,
    # sama seperti alur eksperimen clustering E1.
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df[FITUR_E1])

    hasil_cluster = {}
    baris_ringkasan = []

    print("=" * 66)
    print("PENGUJIAN STABILITAS K-MEANS E1")
    print("=" * 66)
    print(f"File sumber       : {file_csv}")
    print(f"Jumlah data       : {len(df)}")
    print(f"Fitur             : {', '.join(FITUR_E1)}")
    print(f"Jumlah cluster    : {JUMLAH_CLUSTER}")
    print(f"n_init            : {N_INIT}")
    print(f"max_iter          : {MAX_ITER}")
    print(f"Random state      : 0 sampai 29 ({len(RANDOM_STATES)} pengujian)")
    print("-" * 66)

    for random_state in RANDOM_STATES:
        model = KMeans(
            n_clusters=JUMLAH_CLUSTER,
            random_state=random_state,
            n_init=N_INIT,
            max_iter=MAX_ITER,
        )

        cluster = model.fit_predict(X_scaled)
        hasil_cluster[random_state] = cluster

        jumlah_cluster_0 = int(np.sum(cluster == 0))
        jumlah_cluster_1 = int(np.sum(cluster == 1))
        ari_manual = adjusted_rand_score(df["label_manual"], cluster)
        silhouette = silhouette_score(X_scaled, cluster)

        baris_ringkasan.append({
            "random_state": random_state,
            "jumlah_data": len(df),
            "cluster_0": jumlah_cluster_0,
            "cluster_1": jumlah_cluster_1,
            "silhouette_score": silhouette,
            "ari_terhadap_label_manual": ari_manual,
            "inertia": model.inertia_,
            "jumlah_iterasi": model.n_iter_,
        })

        print(
            f"random_state={random_state:02d} | "
            f"Cluster 0={jumlah_cluster_0:3d} | "
            f"Cluster 1={jumlah_cluster_1:3d} | "
            f"ARI manual={ari_manual:.6f}"
        )

    # Pairwise ARI untuk seluruh pasangan pengujian.
    # Ada 30 x 29 / 2 = 435 pasangan.
    matriks_pairwise = np.zeros((len(RANDOM_STATES), len(RANDOM_STATES)))
    pasangan_ari = []

    for i, j in combinations(RANDOM_STATES, 2):
        nilai_ari = adjusted_rand_score(
            hasil_cluster[i],
            hasil_cluster[j],
        )
        matriks_pairwise[i, j] = nilai_ari
        matriks_pairwise[j, i] = nilai_ari
        pasangan_ari.append(nilai_ari)

    np.fill_diagonal(matriks_pairwise, 1.0)

    ringkasan = pd.DataFrame(baris_ringkasan)
    pairwise_df = pd.DataFrame(
        matriks_pairwise,
        index=[f"rs_{i:02d}" for i in RANDOM_STATES],
        columns=[f"rs_{i:02d}" for i in RANDOM_STATES],
    )
    pairwise_df.index.name = "random_state"

    # Simpan label cluster setiap foto untuk setiap random_state.
    assignments = pd.DataFrame({
        "nama_foto": df["nama_foto"].astype(str).to_numpy(),
        "label_manual": df["label_manual"].astype(str).to_numpy(),
    })
    for random_state in RANDOM_STATES:
        assignments[f"cluster_rs_{random_state:02d}"] = hasil_cluster[random_state]

    # Pengujian utama E1 memakai random_state=42.
    model_acuan = KMeans(
        n_clusters=JUMLAH_CLUSTER,
        random_state=RANDOM_STATE_ACUAN,
        n_init=N_INIT,
        max_iter=MAX_ITER,
    )
    cluster_acuan = model_acuan.fit_predict(X_scaled)

    # Cocokkan hasil random_state=0..29 dengan partisi acuan.
    ari_ke_acuan = [
        adjusted_rand_score(cluster_acuan, hasil_cluster[rs])
        for rs in RANDOM_STATES
    ]

    # Nilai ARI=1 berarti partisi sama, meskipun nomor label cluster
    # dapat tertukar (misalnya Cluster 0 dan Cluster 1 bertukar nama).
    semua_partisi_sama = all(np.isclose(nilai, 1.0) for nilai in ari_ke_acuan)
    pairwise_min = float(np.min(pasangan_ari))
    pairwise_max = float(np.max(pasangan_ari))
    pairwise_rata = float(np.mean(pasangan_ari))

    ringkasan.to_csv(
        folder_output / "ringkasan_uji_stabilitas_e1.csv",
        index=False,
        float_format="%.12f",
        encoding="utf-8-sig",
    )
    pairwise_df.to_csv(
        folder_output / "matriks_pairwise_ari_e1.csv",
        float_format="%.12f",
        encoding="utf-8-sig",
    )
    assignments.to_csv(
        folder_output / "hasil_cluster_30_random_state_e1.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # Simpan ringkasan teks yang mudah dibaca dan dapat dijadikan dokumentasi.
    laporan = [
        "HASIL PENGUJIAN STABILITAS K-MEANS E1",
        "=" * 48,
        f"File sumber: {file_csv}",
        f"Jumlah data berhasil: {len(df)}",
        f"Fitur: {', '.join(FITUR_E1)}",
        f"K: {JUMLAH_CLUSTER}",
        f"n_init: {N_INIT}",
        f"max_iter: {MAX_ITER}",
        "Random state yang diuji: 0-29",
        f"Jumlah pengujian: {len(RANDOM_STATES)}",
        f"Jumlah pasangan pairwise: {len(pasangan_ari)}",
        f"Pairwise ARI minimum: {pairwise_min:.6f}",
        f"Pairwise ARI maksimum: {pairwise_max:.6f}",
        f"Pairwise ARI rata-rata: {pairwise_rata:.6f}",
        f"Partisi semua pengujian sama dengan acuan random_state=42: {semua_partisi_sama}",
        f"ARI E1 terhadap label manual (random_state=42): "
        f"{adjusted_rand_score(df['label_manual'], cluster_acuan):.6f}",
        f"Silhouette Score E1 (random_state=42): "
        f"{silhouette_score(X_scaled, cluster_acuan):.6f}",
        f"Inertia E1 (random_state=42): {model_acuan.inertia_:.6f}",
        "",
        "Catatan: ARI=1 menunjukkan partisi sama; nomor cluster dapat tertukar.",
        "Label cluster 0 dan 1 adalah identitas algoritmik, bukan nama ekspresi.",
    ]
    (folder_output / "laporan_uji_stabilitas_e1.txt").write_text(
        "\n".join(laporan),
        encoding="utf-8",
    )

    print("-" * 66)
    print("RINGKASAN PENGUJIAN")
    print(f"Jumlah pasangan yang dibandingkan : {len(pasangan_ari)}")
    print(f"Pairwise ARI minimum              : {pairwise_min:.6f}")
    print(f"Pairwise ARI maksimum             : {pairwise_max:.6f}")
    print(f"Pairwise ARI rata-rata            : {pairwise_rata:.6f}")
    print(f"Partisi identik dengan acuan rs=42: {semua_partisi_sama}")
    print(
        "ARI terhadap label manual (rs=42): "
        f"{adjusted_rand_score(df['label_manual'], cluster_acuan):.6f}"
    )
    print(
        "Silhouette Score (rs=42)         : "
        f"{silhouette_score(X_scaled, cluster_acuan):.6f}"
    )
    print(f"Inertia (rs=42)                  : {model_acuan.inertia_:.6f}")
    print("-" * 66)
    print("File hasil disimpan di:")
    print(folder_output)
    print("File sumber dan hasil eksperimen utama tidak diubah.")
    print("=" * 66)


if __name__ == "__main__":
    main()
