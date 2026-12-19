# UAS A17 • Segmentasi pelanggan Online Retail II

**IF A pagi · IF2116 Pembelajaran Mesin · ASIK**

| Nama | NIM |
|---|---|
| Nurihsan Febrianto | 231111759 |
| Ryan Rafly Tanjung | 231111350 |
| Muhammad Alfisyahrin | 231112853 |

## Tujuan dan hasil

Mengelompokkan pelanggan menurut waktu sejak transaksi terakhir, jumlah faktur, dan nilai pembelian untuk memilih tindakan pemasaran. Model K-Means dengan empat segmen dan 20 inisialisasi mencapai Silhouette holdout 0,3760 dalam pengujian lokal. Sebanyak 1.112 dari 5.852 pelanggan menyumbang 71,49% nilai pembelian.

![Kontribusi segmen](outputs/shares.png)

[Laporan akhir](laporan/A17_Presentation_Report.pdf) · [Laporan M2–M7](laporan/) · [Notebook hasil lokal](A17_M2_M7.ipynb) · [Uji ulang Google Colab](A17_Colab.ipynb) · [Hasil eksperimen](outputs/)

## Panduan penilaian

[Laporan UTS](laporan/A17_M1_UTS.pdf) · [Presentasi 10 slide](laporan/Presentasi_A17.pdf) · [Repository awal](https://github.com/NurihsanFebrianto/A17-Segmentasi_Produk)

| Tahap | Pertanyaan | Bukti |
|---|---|---|
| [M2](laporan/A17_M2.pdf) | Apakah pembelahan biner memperbaiki pemisahan segmen? | [Perbandingan model](outputs/M2.csv) |
| [M3](laporan/A17_M3.pdf) | Apakah fitur tambahan atau pengurangan fitur membantu? | [Lima skenario](outputs/M3.csv) |
| [M4](laporan/A17_M4.pdf) | Apa pengaruh keanggotaan lunak Fuzzy C-Means? | [Hasil FCM](outputs/M4.csv) |
| [M5](laporan/A17_M5.pdf) | Pelanggan mana yang berada di batas segmen? | [Diagnosis](outputs/diagnosis.csv) · [Uji sensitivitas](outputs/stress.csv) |
| [M6](laporan/A17_M6.pdf) | Konfigurasi mana yang stabil pada lima fold? | [36 kombinasi](outputs/grid.csv) · [Pemilihan akhir](outputs/choice.csv) |
| [M7](laporan/A17_M7.pdf) | Apakah hasil bertahan pada pelanggan dan periode lain? | [Holdout](outputs/final.csv) · [Transisi](outputs/transition.csv) |

### Membaca hasil

| Segmen | Pelanggan | Median hari sejak belanja | Median faktur | Porsi nilai belanja |
|---|---:|---:|---:|---:|
| Bernilai tinggi | 1.112 | 15 | 13 | 71,49% |
| Berisiko | 1.455 | 157 | 5 | 18,51% |
| Aktif sesekali | 1.240 | 24 | 3 | 5,88% |
| Pasif | 2.045 | 401 | 1 | 4,12% |

Pada M3, fitur R dan M menghasilkan Silhouette 0,3818 dalam dua dimensi. Ketika kedua pembagian dinilai di ruang RFM yang sama, skor RM turun menjadi 0,3327 dan RFM mencapai 0,3650. Frekuensi dipertahankan agar pola pembelian berulang tetap terlihat.

Pada M6, toleransi 0,001 ditetapkan setelah melihat hasil validasi. Di antara konfigurasi dalam rentang ini, pilihan mengikuti ARI antar-seed tertinggi. Sebanyak 1.492 dari 2.721 pelanggan yang muncul di kedua periode berpindah segmen. Perbarui segmen sebelum kampanye. Dampak terhadap laba belum diuji.

## Pengujian di Colab

Hasil yang disertakan berasal dari eksekusi lokal. Untuk validasi independen, buka A17_Colab.ipynb di runtime CPU Google Colab yang baru dan jalankan semua sel. Notebook mandiri ini memasang dependensi terpisah, memeriksa hash Excel, menghitung ulang dari awal, dan menyimpan ringkasan di A17_validasi.json. Jika unduhan dataset terhalang, unggah online_retail_II.xlsx ke /content sebelum menjalankan ulang.

Kelompok ASIK, Universitas Mikroskil. Kelanjutan [proyek UTS](https://github.com/NurihsanFebrianto/A17-Segmentasi_Produk). Seluruh jalur berikut relatif terhadap folder ini.

## Menjalankan eksperimen
Gunakan Python 3.12 dan lingkungan virtual bersih. Dari folder UAS-A17, jalankan perintah secara berurutan.
```bash
python -m pip install -r requirements.txt
python prepare.py
python experiment.py
python stability.py
python tambahan.py
python plots.py
python verify.py
```
stability.py menjalankan final.py lalu menyimpan ARI sepuluh pasangan subsampel dan lima fold ke stability_final.csv. Nilai SD untuk konfirmasi akhir menggunakan simpangan baku sampel.

prepare.py membaca online_retail_II.xlsx atau mengunduh salinan Kaggle. Jika unduhan gagal, unduh [UCI](https://archive.ics.uci.edu/dataset/502/online+retail+ii), ekstrak Excel ke direktori ini dan ulangi langkah pertama setelah instalasi. Untuk mode offline mulai dari experiment.py dengan tiga panel customers.csv, early.csv dan late.csv dalam outputs. Cadangkan outputs bila ingin mempertahankan waktu pengukuran awal. Alternatif mandiri di Jupyter atau Colab adalah A17_M2_M7.ipynb. Gunakan Run all. Sel instalasi opsional, jalankan sebelum mengimpor paket. Kode notebook memuat tahap utama dalam satu file. Jalankan ulang di sesi bersih dan periksa tabel akhir. Tidak perlu GPU.

## Kamus berkas hasil
- Audit M1. audit.csv dan manifest.json berisi jumlah baris serta hash berkas Excel. Sumber Chen, D. (2012), Online Retail II, DOI 10.24432/C5CG6D, CC BY 4.0. Salinan adilhabib/online-retail-data-clustering. Tiga panel pelanggan merupakan agregasi dari data tersebut. Dataset mentah tidak dibundel.
- M2–M4. M2.csv sampai M4.csv menyimpan perbandingan. Akhiran pairs berisi sepuluh ulangan ARI. Berkas per kasus memuat median menurut nomor cluster mentah. KM berarti K-Means, BK Bisecting K-Means dan FCM Fuzzy C-Means. param adalah n_init untuk KM/BK atau m untuk FCM. common menilai label pada RFM, vs4 mengukur ARI terhadap acuan. SD subsampel adalah simpangan baku populasi atas sepuluh ulangan.
- M3. stats.csv dan spearman.csv memakai pelanggan latih. Urutan fitur mengikuti kolom features. R hari sejak transaksi terakhir, F jumlah faktur, M nilai pembelian GBP, U produk unik, B rata-rata keranjang, V rasio retur, T hari sejak transaksi pertama, Q porsi belanja Oktober–Desember.
- M5. diagnosis.csv, segments5.csv, stress.csv dan sweep.csv. Nomor mentah 0, 1, 2, 3 berturut-turut berarti pasif, bernilai tinggi, aktif sesekali, berisiko. confidence adalah derajat keanggotaan maksimum FCM. Jangan menyamakannya dengan probabilitas churn.
- M6. folds.csv memuat 180 baris, grid.csv memuat 36 kombinasi terurut berdasarkan kelayakan dan Silhouette. SD validasi memakai simpangan baku sampel. choice.csv mencatat hasil setelah menerapkan toleransi 0,001. Waktu fit dalam detik bergantung mesin.
- M7. model.joblib berisi pipeline, urutan fitur dan remap. members.csv memuat label tiap pelanggan serta Silhouette dalam split masing-masing. profile.csv, eta.csv dan final.csv merangkum hasil. temporal.csv, period.csv dan transition.csv merupakan pengujian terpisah. Pelanggan yang tidak berbelanja di salah satu periode tidak masuk matriks transisi. Grafik PNG dapat diregenerasi dengan plots.py.
- Laporan individual memakai kutipan halaman dengan nomor lokal dan rujukan ke laporan induk untuk pelacakan. Setiap PDF dapat dibaca terpisah. Laporan dan narasi berisi angka dari eksekusi yang disertakan, tidak berubah otomatis ketika dataset berganti.

## Contoh pemberian segmen
Gunakan hanya berkas model yang tepercaya dengan versi pustaka yang sama.
```python
import joblib, pandas as pd
bundle = joblib.load("outputs/model.joblib")
df = pd.DataFrame([{"R":20,"F":12,"M":4500.0}])
label = bundle["pipeline"].predict(df[bundle["features"]])[0]
print(bundle["remap"][label])
```
Repositori memuat NIM dan ID pelanggan. Periksa visibilitas sebelum membagikan data. Repository M1 belum diubah oleh paket ini.

## Presentasi dan diskusi

[Slide PDF](laporan/Presentasi_A17.pdf)

Mulai dari tujuan bisnis dan unit pelanggan. Tunjukkan perubahan jumlah baris setelah pembersihan lalu jelaskan mengapa RFM dipertahankan. Bandingkan metode memakai data latih. Jelaskan mengapa dua segmen terlalu umum untuk tindakan bisnis dan mengapa 20 inisialisasi dipilih meski satu inisialisasi unggul tipis dalam Silhouette. Sebutkan bahwa toleransi 0,001 diputuskan setelah melihat validasi. Akhiri dengan perbedaan antara kestabilan terhadap sampel dan perubahan perilaku antarperiode, lalu usulkan uji kampanye dengan kelompok kontrol.

## Lampiran evaluasi lanjutan

[Ringkasan model](MODEL_CARD.md) · [Alternatif](outputs/alternatif.csv) · [Profil K](outputs/profil_k.csv) · [Posterior GMM](outputs/posterior.csv)

Jalankan tambahan.py setelah experiment.py untuk mengulang eksplorasi latih. Tiga belas alternatif ini terpisah dari 36 konfigurasi dengan validasi silang. Gunakan grid.csv sebagai sumber waktu referensi Tabel 13. Eksekusi baru menimpa durasi sesuai mesin yang digunakan. Untuk R dan T, waktu acuan tepat satu hari sesudah transaksi penjualan sah terakhir, 10 Desember 2011 pukul 12.50. Selisih dihitung dalam hari penuh.

Kode dan laporan UAS disimpan terpisah dari repositori kelompok UTS. Jika diintegrasikan ke M1, pertahankan berkas lama dan letakkan folder ini di bawah UAS-A17/. Jalankan perintah dari folder tersebut.
