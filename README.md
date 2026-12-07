# Pengelompokan Pola Ekspresi Wajah Menggunakan K-Means Clustering

## Deskripsi
Proyek ini merupakan implementasi Machine Learning untuk mengelompokkan pola ekspresi wajah anak laki-laki usia 10–15 tahun menggunakan algoritma K-Means Clustering.

Dataset yang digunakan terdiri dari 168 foto wajah dengan dua ekspresi, yaitu senang dan netral.

## Tools yang Digunakan
- Python
- OpenCV
- MediaPipe
- Pandas
- NumPy
- Scikit-learn

## Proses Pengerjaan
1. Melakukan validasi dataset.
2. Melakukan ekstraksi fitur wajah menggunakan MediaPipe.
3. Melakukan standardisasi data.
4. Melakukan clustering menggunakan K-Means.
5. Membandingkan tiga kombinasi fitur (E1, E2, dan E3).
6. Melakukan pengujian stabilitas pada eksperimen E1.

## Hasil Eksperimen

| Eksperimen | Silhouette Score | ARI |
|---|---:|---:|
| E1 | 0.489907 | 0.692666 |
| E2 | 0.512274 | 0.336951 |
| E3 | 0.472568 | 0.380019 |

Berdasarkan hasil pengujian, E1 memperoleh nilai ARI tertinggi sebesar 0.692666.

Pengujian stabilitas E1 menggunakan 30 random state menghasilkan Pairwise ARI rata-rata sebesar 1.000000.

## Struktur File
- `validasi_dataset.py` – Validasi dataset.
- `ekstraksi_fitur_eksperimen_e.py` – Ekstraksi fitur wajah.
- `eksperimen_e_kmeans.py` – Proses clustering E1, E2, dan E3.
- `uji_stabilitas_e1.py` – Pengujian stabilitas E1.
- `dokumentasi/` – Bukti hasil eksekusi program.

## Catatan
Dataset foto dan data individual tidak disertakan dalam repository untuk menjaga privasi subjek penelitian.
