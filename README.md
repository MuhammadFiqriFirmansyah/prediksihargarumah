<div align="center">

# 🏡 Prediksi Nilai Rumah dengan ANN

### Project Kecerdasan Buatan · TIF701 · Topik 7

Eksperimen regresi menggunakan Artificial Neural Network pada dataset California Housing.

![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/ML-scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![Status](https://img.shields.io/badge/status-project%20akademik-6C63FF)

</div>

---

## ✨ Tentang proyek

Proyek ini melatih model **Artificial Neural Network (ANN)** untuk memperkirakan
median nilai rumah berdasarkan karakteristik wilayah di California. Model
dibangun dengan `MLPRegressor` dari scikit-learn dan dibandingkan dengan baseline
prediksi rata-rata.

> **Penting:** dataset berisi median nilai rumah **per blok sensus di California**,
> bukan harga rumah individual, bukan harga pasar terkini, dan bukan data properti
> di Indonesia.

## 📊 Hasil eksperimen

Hasil berikut berasal dari eksekusi dengan seed `42`. Angka dapat sedikit berbeda
jika versi pustaka atau lingkungan eksperimen berubah.

| Evaluasi | Model | MAE | RMSE | R² |
|---|---|---:|---:|---:|
| Validation | ANN (128, 64) + scaling | $35,583.02 | $53,183.59 | 0.7886 |
| Test | ANN (128, 64) + scaling | **$34,178.83** | **$50,769.75** | **0.8033** |
| Test | Baseline rata-rata | $90,409.56 | $114,477.45 | ≈ 0.0000 |

MAE dan RMSE ditampilkan dalam USD. **R² bukan persentase akurasi**: nilai 0.8033
berarti model menjelaskan sekitar 80% variasi target pada pembagian test ini,
bukan jaminan bahwa setiap prediksi tepat 80%.

## 🧠 Yang dikerjakan

- Membagi data secara deterministik menjadi **70% training, 15% validation,
  dan 15% testing**.
- Membandingkan tiga konfigurasi ANN:
  - 64 neuron tanpa normalisasi;
  - 64 neuron dengan `StandardScaler`;
  - 128 dan 64 neuron dengan `StandardScaler`.
- Memilih konfigurasi menggunakan **validation**; test set hanya digunakan untuk
  evaluasi akhir.
- Melaporkan MAE, RMSE, dan R² serta menyimpan grafik dan prediksi.
- Menyediakan demo prediksi interaktif dan generator laporan PDF.

Model terpilih menggunakan dua hidden layer `(128, 64)`, aktivasi ReLU,
optimizer Adam, dan loss squared error.

## 🗂️ Dataset

Dataset California Housing diambil melalui `fetch_california_housing` dari
scikit-learn. Isinya **20.640 sampel** dengan **8 fitur numerik** dan target
median nilai rumah dalam satuan USD 100.000. Nilai target tertinggi yang tercatat
sekitar USD 500.001 karena data memiliki batas atas sekitar USD 500.000.

**Sumber dataset:** [unduh arsip California Housing](https://ndownloader.figshare.com/files/5976036)
atau baca [dokumentasi `fetch_california_housing`](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_california_housing.html).
Program memakai API scikit-learn tersebut, yang mengunduh dan menyimpan dataset
secara otomatis saat pertama kali dijalankan; arsip mentah tidak perlu disalin
ke repository.

## 🚀 Mulai cepat — Windows PowerShell

### Persyaratan

- Python **3.10 atau lebih baru**
- Koneksi internet untuk unduhan dataset pada eksekusi pertama

### 1. Buat environment dan pasang dependensi

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. Latih dan evaluasi model

```powershell
.\.venv\Scripts\python.exe train.py
```

Training menyimpan model, metrik, ringkasan dataset, prediksi test, dan grafik
ke folder `outputs/`.

### 3. Coba prediksi interaktif

Pastikan langkah training sudah selesai, lalu jalankan:

```powershell
.\.venv\Scripts\python.exe predict.py
```

Masukkan nama kota di California, misalnya `Los Angeles`, kemudian isi:

| Fitur | Satuan / keterangan |
|---|---|
| Pendapatan median | Kelipatan USD 10.000 |
| Umur median rumah | Tahun |
| Rata-rata jumlah kamar | Per rumah tangga |
| Rata-rata jumlah kamar tidur | Per rumah tangga |
| Populasi | Wilayah/blok sensus |
| Rata-rata penghuni | Per rumah tangga |
| Latitude dan longitude | Diisi otomatis dari perkiraan titik kota |

Pencarian koordinat menggunakan OpenStreetMap Nominatim dan membutuhkan
koneksi internet. Koordinat pusat/perkiraan kota bukan pengganti data blok sensus.

### 4. Buat laporan PDF (opsional)

Setelah menjalankan training:

```powershell
.\.venv\Scripts\python.exe generate_report.py
```

PDF dibuat di folder utama proyek. Lengkapi placeholder identitas, NIM, dosen,
tahun akademik, dan kontribusi anggota sebelum digunakan; periksa juga isinya
terhadap ketentuan tugas.

## 📁 Struktur proyek

```text
.
├── train.py             # Training, pemilihan model, dan evaluasi
├── predict.py           # Demo prediksi interaktif
├── generate_report.py   # Pembuatan laporan PDF
├── requirements.txt     # Dependensi Python
├── README.md            # Panduan proyek
└── outputs/             # Hasil eksperimen: model, metrik, CSV, dan grafik
```

Folder `outputs/` berisi hasil run contoh dengan seed `42`. Jalankan ulang
`train.py` untuk menghasilkan kembali artefak eksperimen.

## ⚠️ Batasan penggunaan

- Target adalah **median historis tingkat blok sensus**, bukan harga transaksi
  rumah individual atau harga pasar saat ini.
- Data dibatasi pada California dan memiliki batas atas target sekitar
  USD 500.000.
- Pembagian data acak belum menguji kemampuan model pada wilayah geografis baru.
- Input di luar rentang data pelatihan dapat menghasilkan prediksi yang tidak
  masuk akal, termasuk nilai negatif.
- Demo hanya untuk pembelajaran; **jangan gunakan hasil sebagai penilaian
  properti atau nasihat finansial**.

Nama kota yang diketik pada demo dikirim ke layanan Nominatim untuk pencarian
koordinat. Fitur numerik yang dimasukkan digunakan secara lokal oleh model.

## 📚 Sumber

- [Dokumentasi dataset California Housing — scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_california_housing.html)
- Pace, R. K. & Barry, R. (1997). *Sparse Spatial Autoregressions*.
  [Statistics & Probability Letters, 33(3), 291–297](https://doi.org/10.1016/S0167-7152(96)00140-X).
- [Dokumentasi MLPRegressor — scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.neural_network.MLPRegressor.html)
- [Nominatim Search API — OpenStreetMap](https://nominatim.org/release-docs/latest/api/Search/)

Data California Housing didistribusikan dengan atribusi dan lisensi CC BY 4.0
sebagaimana dicatat dalam dokumentasi scikit-learn. Atribusi geocoding:
© OpenStreetMap contributors.
