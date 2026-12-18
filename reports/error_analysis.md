# Mengapa Old dan Ripe tertukar?

Sepuluh dari sebelas prediksi yang keliru terjadi antara Old dan Ripe, masing-masing lima ke arah sebaliknya. Satu Ripe diprediksi Unripe. Periksa [seluruh prediksi](val/predictions.csv) dan [nilai fitur diagnostik](diagnostics.csv) untuk menelusuri gambar.

| Aktual → prediksi | Jumlah | Median luas mask | Median proporsi hue merah | Median tekstur lokal |
|---|---:|---:|---:|---:|
| Old → Old | 216 | 42,19% | 0,837 | 3,771 |
| Old → Ripe | 5 | 10,78% | 0,612 | 6,311 |
| Ripe → Ripe | 212 | 48,09% | 0,452 | 3,709 |
| Ripe → Old | 5 | 9,75% | 0,696 | 7,360 |

Pada kedua arah kesalahan, objek biasanya lebih kecil daripada pada prediksi benar. Di galeri, beberapa buah tampak oranye dengan pantulan terang dan sebagian mask kehilangan bagian kulit. Setelah resize, detail kecil pada kulit menjadi lebih sulit dibedakan. Perbedaan median adalah petunjuk untuk diuji dengan foto berpasangan dari buah yang sama pada jarak berbeda. Lima kasus per arah belum cukup untuk menyimpulkan sebab.

## Foto yang ditolak

Dari 11 penolakan, 8 berlabel Unripe, 2 Ripe dan 1 Old. Lima mask terlalu kecil, satu foto gagal pada bentuk atau warna, dan lima foto melampaui ambang jarak fitur. Beberapa foto terlihat sangat kecil atau buram. Jika aplikasi menolak foto, coba ambil ulang lebih dekat, gunakan cahaya merata, dan sisakan sedikit latar sederhana.

## Galeri

Setiap pasangan memperlihatkan foto setelah resize dan mask asli. Angka di judul menunjukkan luas mask. Panah menghubungkan label dataset dengan keputusan aplikasi.

![Sebelas kesalahan dan sebelas penolakan](errors.png)