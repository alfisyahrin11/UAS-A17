# A17 · Segmentasi pelanggan Online Retail II

**ASIK · IF A pagi · IF2116 Pembelajaran Mesin · Universitas Mikroskil**

| Anggota | NIM |
|---|---|
| Nurihsan Febrianto | 231111759 |
| Ryan Rafly Tanjung | 231111350 |
| Muhammad Alfisyahrin | 231112853 |

[Laporan akhir 13 bagian](reports/final_report/A17_Laporan_Akhir.pdf) · [Jalankan di Google Colab](https://colab.research.google.com/github/alfisyahrin11/UAS-A17/blob/main/reproducibility/A17_Colab.ipynb) · [Cara reproduksi](reproducibility/run_instructions.md) · [Dokumen UTS](docs/A17_M1_UTS.pdf)

## Hasil utama

Dari 776.579 baris penjualan sah, K-Means membentuk empat segmen berdasarkan RFM. Sebanyak 1.112 dari 5.852 pelanggan menyumbang 71,49% nilai belanja bruto. Silhouette holdout mencapai 0,3760. Hanya 45,17% pelanggan bersama yang mempertahankan segmen antarperiode, sehingga label perlu diperbarui sebelum kampanye.

![Proporsi pelanggan dan nilai penjualan](results/figures/shares.png)

## Milestone dan bukti

| Tahap | Fokus | Hasil |
|---|---|---|
| [M2](reports/M2/) | Baseline dan kandidat | [Tabel](experiments/candidate_models/M2.csv) |
| [M3](reports/M3/) | Rekayasa dan pemilihan fitur | [Tabel](experiments/feature_experiments/M3.csv) |
| [M4](reports/M4/) | Keanggotaan lunak | [Tabel](experiments/candidate_models/M4.csv) |
| [M5](reports/M5/) | Diagnosis dan sensitivitas | [Tabel](results/error_analysis/diagnosis.csv) |
| [M6](reports/M6/) | Validasi silang dan tuning | [Tabel](experiments/hyperparameter_tuning/grid.csv) |
| [M7](reports/M7/) | Evaluasi dan interpretasi | [Tabel](results/evaluation/final.csv) |

## Alur kerja

1. Pelajari [tujuan](docs/project_overview.md), [pertanyaan](docs/problem_formulation.md), [dataset](data/README.md) dan [referensi](docs/references.md).
2. Ikuti [sembilan notebook](notebooks/) atau jalankan [enam modul](src/) dari root proyek.
3. Periksa [eksperimen](experiments/), [tabel](results/tables/), [grafik](results/figures/), [evaluasi](results/evaluation/) dan [kasus batas](results/error_analysis/).
4. Pelajari [kartu model](models/final_model/MODEL_CARD.md) dan [konfigurasi](models/model_config.json). Gunakan remap sebelum membaca nomor segmen.

## Verifikasi cepat

Dengan Python 3.12 di lingkungan virtual baru dan salinan tepercaya, jalankan

```bash
python -m pip install -r requirements.txt
python -m src.evaluation --verify-only
```

Pengujian Colab 20 Desember 2026 dan eksekusi lokal setelah reorganisasi menghasilkan pembagian data dan label identik untuk 5.852 pelanggan. [Konfigurasi eksperimen](reproducibility/experiment_config.json) · [Seed](reproducibility/random_state.md) · [Lingkungan](reproducibility/environment.txt).

Sumber data [Chen, Online Retail II, UCI](https://doi.org/10.24432/C5CG6D), lisensi CC BY 4.0. Kelompok ASIK membersihkan transaksi dan membentuk agregat pelanggan.
