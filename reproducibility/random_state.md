# Keacakan dan pengulangan

- Pemisahan pelanggan 80/20 dan lima fold menggunakan 42 dengan pengacakan. Pertahankan urutan CustomerID dalam panel.
- K-Means dan Bisecting K-Means memakai k-means++ dan seed 42. Untuk ARI antar-seed, fit kedua memakai 43 pada fold yang sama.
- Fuzzy C-Means diawali pusat K-Means. Pangkat 1,6 atau 2,0, toleransi 1e-6 dan batas 2.000 iterasi.
- Stabilitas memakai default_rng(42) untuk sepuluh pasangan subsampel 80% tanpa pengembalian. ARI dihitung pada irisan. Stress test memakai seed 0–9. Satu thread digunakan untuk komputasi numerik model.
- Urutan label akhir mengikuti median M latih dari terbesar. Label pada diagnosis M5 masih nomor internal, jadi jangan menggabungkannya dengan nomor segmen akhir tanpa pemetaan.
- Durasi dapat berubah. Verifikasi memeriksa SHA-256 pasangan split dan segmen menurut ID, bukan kesamaan biner file model.
