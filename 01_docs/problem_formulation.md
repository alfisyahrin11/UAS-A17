# Masalah dan tujuan

Tim pemasaran perlu membedakan pelanggan rutin, pembeli sesekali dan pelanggan yang lama tidak kembali. Tujuannya membentuk profil yang dapat ditindaklanjuti dari riwayat pembelian ber-ID.

1. Fitur dan algoritma apa yang memisahkan perilaku dengan baik pada ruang RFM yang sama?
2. Berapa segmen yang berguna dan stabil saat sampel atau seed berubah?
3. Seberapa konsisten hasil pada pelanggan holdout dan periode lain?

Tanpa label kebenaran, gunakan Silhouette, DB, CH dan ARI. Pilih konfigurasi dengan ARI antar-seed ≥ 0,80 dan proporsi minimum ≥ 1%. Setelah meninjau validasi, tim memakai toleransi 0,001 dari Silhouette terbaik dan memilih ARI tertinggi dalam rentang itu. Konfirmasi manfaat bisnis memerlukan uji kampanye terkontrol.
