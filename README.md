# A17 · Segmentasi pelanggan Online Retail II

**ASIK · IF A pagi · IF2116 Pembelajaran Mesin · Universitas Mikroskil**

[Laporan UAS · 35 halaman](08_reports/07_final_report/Laporan_UAS_A17.pdf) · [Jalankan di Google Colab](https://colab.research.google.com/github/alfisyahrin11/UAS-A17/blob/main/09_reproducibility/A17_Colab.ipynb) · [Cara reproduksi](09_reproducibility/run_instructions.md) · [Dokumen UTS](01_docs/A17_M1_UTS.pdf)

## Struktur repositori

[README.md](README.md) · [requirements.txt](requirements.txt) · [.gitignore](.gitignore)

**01 · [docs/](01_docs/)**  
[project_overview.md](01_docs/project_overview.md) · [problem_formulation.md](01_docs/problem_formulation.md) · [dataset_description.md](01_docs/dataset_description.md) · [references.md](01_docs/references.md) · [A17_M1_UTS.pdf](01_docs/A17_M1_UTS.pdf)

**02 · [data/](02_data/)**  
[README.md](02_data/README.md) · [raw/](02_data/01_raw) · [processed/](02_data/02_processed) · [external/](02_data/03_external)

**03 · [notebooks/](03_notebooks/)**  
[01_data_understanding.ipynb](03_notebooks/01_data_understanding.ipynb) · [02_eda.ipynb](03_notebooks/02_eda.ipynb) · [03_preprocessing.ipynb](03_notebooks/03_preprocessing.ipynb) · [04_baseline_model.ipynb](03_notebooks/04_baseline_model.ipynb) · [05_candidate_models.ipynb](03_notebooks/05_candidate_models.ipynb) · [06_advanced_experiments.ipynb](03_notebooks/06_advanced_experiments.ipynb) · [07_hyperparameter_tuning.ipynb](03_notebooks/07_hyperparameter_tuning.ipynb) · [08_model_comparison.ipynb](03_notebooks/08_model_comparison.ipynb) · [09_final_model_evaluation.ipynb](03_notebooks/09_final_model_evaluation.ipynb)

**04 · [src/](04_src/)**  
[data_preprocessing.py](04_src/data_preprocessing.py) · [feature_engineering.py](04_src/feature_engineering.py) · [feature_selection.py](04_src/feature_selection.py) · [models.py](04_src/models.py) · [evaluation.py](04_src/evaluation.py) · [visualization.py](04_src/visualization.py)

**05 · [experiments/](05_experiments/)**  
[baseline/](05_experiments/01_baseline) · [candidate_models/](05_experiments/02_candidate_models) · [feature_experiments/](05_experiments/03_feature_experiments) · [hyperparameter_tuning/](05_experiments/04_hyperparameter_tuning) · [model_comparison/](05_experiments/05_model_comparison)

**06 · [results/](06_results/)**  
[figures/](06_results/01_figures) · [tables/](06_results/02_tables) · [evaluation/](06_results/03_evaluation) · [error_analysis/](06_results/04_error_analysis) · [evaluation/](06_results/evaluation)

**07 · [models/](07_models/)**  
[final_model/](07_models/final_model) · [model_config.json](07_models/model_config.json)

**08 · [reports/](08_reports/)**  
[M2/](08_reports/01_M2) · [M3/](08_reports/02_M3) · [M4/](08_reports/03_M4) · [M5/](08_reports/04_M5) · [M6/](08_reports/05_M6) · [M7/](08_reports/06_M7) · [final_report/](08_reports/07_final_report)

**09 · [reproducibility/](09_reproducibility/)**  
[environment.txt](09_reproducibility/environment.txt) · [random_state.md](09_reproducibility/random_state.md) · [experiment_config.json](09_reproducibility/experiment_config.json) · [run_instructions.md](09_reproducibility/run_instructions.md) · [A17_Colab.ipynb](09_reproducibility/A17_Colab.ipynb)

## Anggota kelompok

| Anggota | NIM |
|---|---|
| Nurihsan Febrianto | 231111759 |
| Ryan Rafly Tanjung | 231111350 |
| Muhammad Alfisyahrin | 231112853 |

## Hasil utama

Dari 776.579 baris penjualan sah, K-Means membentuk empat segmen berdasarkan RFM. Sebanyak 1.112 dari 5.852 pelanggan menyumbang 71,49% nilai belanja bruto. Silhouette holdout mencapai 0,3760. Hanya 45,17% pelanggan bersama yang mempertahankan segmen antarperiode, sehingga label perlu diperbarui sebelum kampanye.

![Proporsi pelanggan dan nilai penjualan](06_results/01_figures/shares.png)

## Milestone dan bukti

| Tahap | Fokus | Hasil |
|---|---|---|
| [M2](08_reports/01_M2/) | Baseline dan kandidat | [Tabel](05_experiments/02_candidate_models/M2.csv) |
| [M3](08_reports/02_M3/) | Rekayasa dan pemilihan fitur | [Tabel](05_experiments/03_feature_experiments/M3.csv) |
| [M4](08_reports/03_M4/) | Keanggotaan lunak | [Tabel](05_experiments/02_candidate_models/M4.csv) |
| [M5](08_reports/04_M5/) | Diagnosis dan sensitivitas | [Tabel](06_results/04_error_analysis/diagnosis.csv) |
| [M6](08_reports/05_M6/) | Validasi silang dan tuning | [Tabel](05_experiments/04_hyperparameter_tuning/grid.csv) |
| [M7](08_reports/06_M7/) | Evaluasi dan interpretasi | [Tabel](06_results/03_evaluation/final.csv) |

## Alur kerja

1. Pelajari [tujuan](01_docs/project_overview.md), [pertanyaan](01_docs/problem_formulation.md), [dataset](02_data/README.md) dan [referensi](01_docs/references.md).
2. Ikuti [sembilan notebook](03_notebooks/) atau jalankan [enam modul](04_src/) dari root proyek.
3. Periksa [eksperimen](05_experiments/), [tabel](06_results/02_tables/), [grafik](06_results/01_figures/), [evaluasi](06_results/03_evaluation/) dan [kasus batas](06_results/04_error_analysis/).
4. Pelajari [kartu model](07_models/final_model/MODEL_CARD.md) dan [konfigurasi](07_models/model_config.json). Gunakan remap sebelum membaca nomor segmen.

## Verifikasi cepat

Dengan Python 3.12 di lingkungan virtual baru dan salinan tepercaya, jalankan

```bash
python -m pip install -r requirements.txt
python 04_src/evaluation.py --verify-only
```

Pengujian Colab 20 Desember 2026 dan eksekusi lokal setelah reorganisasi menghasilkan pembagian data dan label identik untuk 5.852 pelanggan. [Konfigurasi eksperimen](09_reproducibility/experiment_config.json) · [Seed](09_reproducibility/random_state.md) · [Lingkungan](09_reproducibility/environment.txt).

Sumber data [Chen, Online Retail II, UCI](https://doi.org/10.24432/C5CG6D), lisensi CC BY 4.0. Kelompok ASIK membersihkan transaksi dan membentuk agregat pelanggan.
