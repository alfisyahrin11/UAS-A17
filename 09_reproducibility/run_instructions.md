# Menjalankan eksperimen A17

Gunakan Python 3.12. Dari direktori proyek, siapkan lingkungan baru.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python 04_src/evaluation.py --verify-only
```

Di Windows PowerShell gunakan `.venv\Scripts\Activate.ps1` sebagai pengganti baris source. Muat joblib hanya dari sumber tepercaya. Jangan gunakan opsi Python -O karena akan menonaktifkan assert.

## Pelatihan dari awal

Gunakan salinan kerja karena pelatihan memperbarui tabel, model dan grafik. Jika ingin memulai dari XLSX, jalankan `python 04_src/data_preprocessing.py` lebih dulu. Jika berkas belum ada, modul mengunduh arsip Kaggle. Lihat [petunjuk data](../02_data/README.md) untuk opsi manual. Jika memakai panel tersimpan, langsung jalankan perintah berikut.

```bash
python 04_src/models.py
python 04_src/evaluation.py
python 04_src/visualization.py
```

Modul models menguji baseline, kandidat, fitur, gangguan dan tuning. Modul evaluation memilih model dari grid, menghitung evaluasi serta memverifikasi label, stabilitas dan konsistensi tabel. Modul visualization memperbarui enam PNG. Konfigurasi JSON mencatat parameter tetap dalam kode. Mengedit JSON saja tidak mengubah eksperimen.

## Notebook

Untuk eksplorasi interaktif, pasang `python -m pip install jupyterlab` lalu jalankan `python -m jupyterlab`. Buka 01–09 berurutan. Notebook menggunakan panel dan tabel tersimpan. Aktifkan ulang=True di 07 atau 09 untuk menjalankan kembali tahap tersebut. Notebook 03 menunjukkan kode pembersihan. Eksekusi tahap mentah menggunakan modul CLI.

## Google Colab

[Buka notebook mandiri](https://colab.research.google.com/github/alfisyahrin11/UAS-A17/blob/main/09_reproducibility/A17_Colab.ipynb) dan jalankan semua sel di runtime CPU baru. Notebook memasang dependensi terisolasi, memproses Excel dan mengekspor JSON serta ZIP. Pada notebook mandiri, outputs adalah folder sementara. Pembanding ID memakai commit 13d2c10 agar acuan lama tetap bisa dibaca setelah restrukturisasi. Akses jaringan ke GitHub publik diperlukan.

Pada 20 Desember 2026, eksekusi Colab menghasilkan 5.852 kecocokan. Pada 25 Desember, modul terstruktur diuji secara lokal dari panel tersimpan. Perhitungan ulang ini tidak mengunduh ulang Excel. Laporan PDF adalah ringkasan statis.
