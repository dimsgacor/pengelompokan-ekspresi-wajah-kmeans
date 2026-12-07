import os
import shutil
import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score


# =====================================================
# 1. KONFIGURASI
# =====================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

FILE_DATASET = os.path.join(
    BASE_DIR,
    "hasil_ekstraksi",
    "fitur_wajah_eksperimen_e.csv"
)

FOLDER_DATASET = os.path.join(BASE_DIR, "dataset_foto")

FOLDER_OUTPUT = os.path.join(
    BASE_DIR,
    "hasil_kmeans_eksperimen_e"
)

KOMBINASI = {
    "E1_EAR_MCS_UPPER": [
        "EAR",
        "Mouth_Corner_Slope",
        "Upper_Lip_Parabola_A"
    ],
    "E2_EAR_MCS_LOWER": [
        "EAR",
        "Mouth_Corner_Slope",
        "Lower_Lip_Parabola_A"
    ],
    "E3_EAR_MCS_UPPER_LOWER": [
        "EAR",
        "Mouth_Corner_Slope",
        "Upper_Lip_Parabola_A",
        "Lower_Lip_Parabola_A"
    ]
}

PARAMETER_KMEANS = {
    "n_clusters": 2,
    "random_state": 42,
    "n_init": 20,
    "max_iter": 300
}


# =====================================================
# 2. VALIDASI DATASET
# =====================================================

print("=" * 65)
print("EKSPERIMEN E - K-MEANS KOMBINASI FITUR PARABOLA")
print("=" * 65)

if not os.path.isfile(FILE_DATASET):
    raise SystemExit(
        f"File dataset tidak ditemukan:\n{FILE_DATASET}"
    )

if not os.path.isdir(FOLDER_DATASET):
    raise SystemExit(
        f"Folder dataset foto tidak ditemukan:\n{FOLDER_DATASET}"
    )

# CSV eksperimen E menggunakan pemisah titik koma.
df = pd.read_csv(FILE_DATASET, sep=";")

print("\nJumlah data:", len(df))
print("Kolom:", df.columns.tolist())

if len(df) != 168:
    raise ValueError(
        f"Jumlah data seharusnya 168, tetapi ditemukan {len(df)}."
    )

kolom_wajib = [
    "nama_foto",
    "label_manual",
    "status",
    "EAR",
    "Mouth_Corner_Slope",
    "Upper_Lip_Parabola_A",
    "Lower_Lip_Parabola_A"
]

for kolom in kolom_wajib:
    if kolom not in df.columns:
        raise ValueError(f"Kolom wajib tidak ditemukan: {kolom}")

df = df[df["status"] == "Berhasil"].copy()

if len(df) != 168:
    raise ValueError(
        f"Jumlah data berstatus Berhasil bukan 168, ditemukan {len(df)}."
    )

if df["nama_foto"].duplicated().any():
    raise ValueError("Terdapat nama foto duplikat dalam dataset.")

if not df["label_manual"].isin(["Netral", "Senang"]).all():
    raise ValueError("Terdapat label manual yang tidak dikenali.")

print("\nDistribusi label manual:")
print(df["label_manual"].value_counts())


# =====================================================
# 3. PROSES E1, E2, DAN E3
# =====================================================

hasil_ringkasan = []

for nama_percobaan, fitur in KOMBINASI.items():

    print("\n" + "=" * 65)
    print("PERCOBAAN:", nama_percobaan)
    print("=" * 65)
    print("Fitur:", fitur)

    # Pastikan nilai fitur numerik dan valid.
    X_asli = df[fitur].apply(
        pd.to_numeric,
        errors="coerce"
    ).to_numpy(dtype=float)

    if not np.isfinite(X_asli).all():
        raise ValueError(
            f"Ada nilai kosong atau tidak valid pada {nama_percobaan}."
        )

    # Standardisasi dilakukan terpisah untuk setiap kombinasi.
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_asli)

    model = KMeans(**PARAMETER_KMEANS)
    cluster = model.fit_predict(X_scaled)

    df_hasil = df.copy()
    df_hasil["cluster"] = cluster

    silhouette = silhouette_score(X_scaled, cluster)
    ari = adjusted_rand_score(
        df_hasil["label_manual"],
        df_hasil["cluster"]
    )

    tabel = pd.crosstab(
        df_hasil["cluster"],
        df_hasil["label_manual"]
    ).reindex(
        index=[0, 1],
        columns=["Netral", "Senang"],
        fill_value=0
    )

    print("\nJumlah anggota cluster:")
    print(df_hasil["cluster"].value_counts().sort_index())

    print("\nTabel cluster dan label manual:")
    print(tabel)

    print("\nSilhouette Score:", f"{silhouette:.6f}")
    print("ARI:", f"{ari:.6f}")
    print("Inertia:", f"{model.inertia_:.6f}")
    print("Iterasi:", model.n_iter_)

    print("\nCentroid dalam skala standar:")
    print(
        pd.DataFrame(
            model.cluster_centers_,
            columns=fitur
        ).round(6)
    )

    # -------------------------------------------------
    # SIMPAN CSV DAN HASIL SCALING
    # -------------------------------------------------

    folder_percobaan = os.path.join(
        FOLDER_OUTPUT,
        nama_percobaan
    )

    os.makedirs(folder_percobaan, exist_ok=True)

    file_hasil = os.path.join(
        folder_percobaan,
        f"hasil_{nama_percobaan}.csv"
    )

    df_hasil.to_csv(
        file_hasil,
        index=False,
        sep=";",
        encoding="utf-8-sig"
    )

    df_scaled = pd.DataFrame(
        X_scaled,
        columns=[f"{kolom}_scaled" for kolom in fitur]
    )

    df_scaled.insert(0, "nama_foto", df["nama_foto"].values)
    df_scaled["cluster"] = cluster

    file_scaled = os.path.join(
        folder_percobaan,
        f"data_standardisasi_{nama_percobaan}.csv"
    )

    df_scaled.to_csv(
        file_scaled,
        index=False,
        sep=";",
        encoding="utf-8-sig"
    )

    # -------------------------------------------------
    # SALIN FOTO KE FOLDER CLUSTER
    # -------------------------------------------------

    for nomor_cluster in [0, 1]:

        folder_cluster = os.path.join(
            folder_percobaan,
            f"cluster_{nomor_cluster}"
        )

        os.makedirs(folder_cluster, exist_ok=True)

        # Hapus hanya file gambar hasil run sebelumnya.
        for nama_file in os.listdir(folder_cluster):
            path_lama = os.path.join(folder_cluster, nama_file)

            if os.path.isfile(path_lama) and nama_file.lower().endswith(
                (".jpg", ".jpeg", ".png")
            ):
                os.remove(path_lama)

        data_cluster = df_hasil[
            df_hasil["cluster"] == nomor_cluster
        ]

        berhasil = 0
        gagal = 0

        for _, baris in data_cluster.iterrows():

            nama_foto = str(baris["nama_foto"])

            sumber = os.path.join(
                FOLDER_DATASET,
                nama_foto
            )

            tujuan = os.path.join(
                folder_cluster,
                nama_foto
            )

            if os.path.isfile(sumber):
                shutil.copy2(sumber, tujuan)
                berhasil += 1
            else:
                gagal += 1
                print("Foto tidak ditemukan:", nama_foto)

        print(
            f"Cluster {nomor_cluster}: "
            f"{berhasil} foto disalin, {gagal} gagal"
        )

    # -------------------------------------------------
    # SIMPAN RINGKASAN PERCOBAAN
    # -------------------------------------------------

    hasil_ringkasan.append({
        "Percobaan": nama_percobaan,
        "Fitur": " + ".join(fitur),
        "Jumlah_Fitur": len(fitur),
        "Cluster_0": int((cluster == 0).sum()),
        "Cluster_1": int((cluster == 1).sum()),
        "Silhouette_Score": silhouette,
        "ARI": ari,
        "Inertia": model.inertia_,
        "Iterasi": model.n_iter_
    })


# =====================================================
# 4. SIMPAN PERBANDINGAN E1-E3
# =====================================================

df_ringkasan = pd.DataFrame(hasil_ringkasan)

df_ringkasan = df_ringkasan.sort_values(
    by="ARI",
    ascending=False
).reset_index(drop=True)

file_ringkasan = os.path.join(
    FOLDER_OUTPUT,
    "perbandingan_eksperimen_e.csv"
)

df_ringkasan.to_csv(
    file_ringkasan,
    index=False,
    sep=";",
    encoding="utf-8-sig"
)

print("\n" + "=" * 65)
print("RINGKASAN PERBANDINGAN EKSPERIMEN E")
print("=" * 65)

print(df_ringkasan.to_string(index=False))

print("\nFile ringkasan:")
print(file_ringkasan)

print("\nSELURUH EKSPERIMEN E1-E3 SELESAI!")