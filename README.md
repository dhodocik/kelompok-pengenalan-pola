# Deteksi Kualitas dan Kesegaran Produk Pangan Berbasis Citra RGB dan Spektrum Warna Menggunakan Color Histogram dan KNN

**Mata Kuliah:** Pengenalan Pola (SK5C) — S1 Sistem Komputer, Universitas Sriwijaya  
**Dosen Pengampu:** Dr. Huda Ubaya, S.T., M.T.

## Anggota Kelompok
* **Dzaki Eka Perdana** (09011282429096) — Manajemen Data & `praproses.py`
* **Nauval Dutta Muhammad** (09011282429082) — Model KNN, Baseline, & Evaluasi
* **Kgs. M. Ridho Pasha** (09011282429083) — `layanan.py`, `pemantauan.py`, GUI, & Adaptasi
* **Fandri Ahmad Alfaridzi** (09011282429114) — Uji Roundtrip/Latensi, Analisis Galat, & Laporan

## Ringkasan Proyek
Sistem klasifikasi tingkat kesegaran produk pangan ke dalam 3 kelas (**Segar**, **Kurang Segar**, dan **Busuk**) dengan tahapan:
1. **Praproses:** Penyeragaman ukuran citra menjadi $128 \times 128$ piksel menggunakan interpolasi `BILINEAR`.
2. **Ekstraksi Fitur:** Perhitungan histogram warna ternormalisasi pada ruang warna **RGB** dan **HSV** (masing-masing 32 bin per kanal, total **192 fitur**).
3. **Klasifikasi:** Standardisasi fitur (`StandardScaler`) dilanjutkan dengan algoritma **K-Nearest Neighbors (KNN)** (akurasi uji mencapai **87,76%**).
4. **Pemantauan Sistem:** Pengukuran latensi inferensi ($< 50\text{ ms}$) serta deteksi pergeseran pencahayaan (*covariate shift*) berbasis skor-Z kanal Value (HSV).

## Sumber Dataset
Dataset menggunakan **AgriFreshNET Freshness and Shelf-Life Image Dataset** (Mendeley Data, DOI: `10.17632/42m5tb7yv9.1`, Lisensi CC BY 4.0) pada 4 komoditas buah (pisang, jeruk, nanas, pepaya).  
*Catatan: Folder `dataset/` tidak diunggah ke repositori ini karena ukuran berkas gambar yang besar.*

## Cara Menjalankan Aplikasi

1. **Unduh (Clone / Download ZIP) repositori ini** ke komputer lokal.
2. **Instal pustaka Python yang dibutuhkan:**
   ```bash
   pip install numpy pillow scikit-learn joblib opencv-python pandas
