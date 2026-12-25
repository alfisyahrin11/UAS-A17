# Online Retail II

Periode 1 Desember 2009 sampai 9 Desember 2011. Dua lembar transaksi memuat 1.067.371 baris. Kolom asli adalah Invoice, StockCode, Description, Quantity, InvoiceDate, Price, Customer ID dan Country. Sebanyak 981.330 baris berasal dari Inggris Raya dan 243.007 baris tidak memiliki Customer ID. Lihat [audit](../06_results/02_tables/audit.csv).

## Kamus panel

| Kolom | Definisi |
|---|---|
| CustomerID | Kunci pelanggan unik setelah normalisasi |
| R | Hari penuh sejak belanja terakhir hingga satu hari setelah penjualan sah terakhir panel |
| F | Jumlah faktur penjualan unik |
| M | Jumlah Quantity × Price dalam GBP, sebelum retur |
| U | Banyaknya kode produk unik |
| T | Umur riwayat dari transaksi pertama hingga waktu acuan |
| B | M dibagi F |
| V | Nilai absolut retur dibagi M, dibatasi antara 0 dan 1 |
| Q | Proporsi M pada Oktober hingga Desember |

Fitur akhir R, F dan M ditransformasi log1p dan distandardisasi pada data latih. Statistik deskriptif [latih](../06_results/02_tables/stats.csv) memakai 4.681 pelanggan.
