# Kartu model A17 · ASIK · IF A pagi

## Tujuan dan populasi

Segmentasi deskriptif pelanggan Online Retail II yang memiliki ID dan penjualan sah selama 1 Desember 2009 sampai 9 Desember 2011. Analisis berlaku untuk kelompok pelanggan teramati. Data didominasi Inggris Raya.

## Masukan dan keluaran

R adalah jumlah hari penuh sejak transaksi terakhir sampai 10 Desember 2011 pukul 12.50. F menghitung faktur unik, M adalah penjualan bruto GBP. Gunakan urutan R, F, M, rentang pengamatan sebanding dan nilai nonnegatif. Pipeline melakukan log1p dan StandardScaler lalu K-Means dengan K=4, k-means++, 20 inisialisasi dan seed 42. Terapkan remap dalam model.joblib untuk label 0 bernilai tinggi, 1 berisiko, 2 aktif sesekali, 3 pasif. Nomor mentah dapat berbeda antarpercobaan.

## Kinerja dan batas

4.681 pelanggan latih dan 1.171 holdout. Silhouette 0,3650 dan 0,3760. DB 0,9391 dan 0,9296. ARI subsampel 0,950 dan ARI lintas waktu 0,106. Holdout telah diperiksa pada UTS. Label dapat berubah dan tidak memprediksi churn. Tinjau kasus batas, ukur pergeseran profil dan uji kampanye dengan kontrol acak sebelum keputusan berbiaya tinggi. Persetujuan pengguna bisnis masih terbuka.

## Penutupan rencana UTS

Fitur kategori produk ditunda karena tabel mentah tidak memiliki taksonomi kategori tervalidasi. U menghitung keragaman kode produk. T dan Q mengukur panjang riwayat dan musim. Uji tambahan hanya pada data latih, tanpa pemilihan ulang berdasarkan holdout.

- GMM menguji empat tipe kovarians. Model spherical memberi Silhouette tertinggi 0,357. Posterior maksimum di bawah 0,8 ditemukan pada 45,3% kasus Silhouette negatif K-Means acuan dan 24,6% kasus lain. Ambang ini eksploratif.
- Hierarchical menguji Ward, average dan complete. Average mencapai 0,317. DBSCAN memakai min_samples 6 dan 10 dengan kuantil jarak tetangga 85%, 90% dan 95% termasuk titik sendiri. Skor tertinggi 0,277 mengecualikan noise dan mencakup 97,16% data. Dua metode ini tidak memiliki predict bawaan untuk pelanggan baru.
- Pada 20 inisialisasi, kelompok berbelanja tertinggi K=3, 4 dan 5 berisi 934, 892 dan 389 pelanggan latih dengan median 13, 13 dan 23 faktur. K=3 menyatukan pola menengah, K=5 memecah pembeli aktif lebih jauh. Lihat profil_k.csv untuk seluruh median dan proporsi.
