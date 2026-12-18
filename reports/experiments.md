# Eksperimen dan evaluasi

## Perbandingan terkontrol

Setiap percobaan menggunakan lima fold StratifiedGroupKFold yang sama dengan seed 42. Skor adalah F1-macro pada foto asli. Semua percobaan kecuali baris terakhir menggunakan foto latih asli tanpa augmentasi. SVM memakai bobot seimbang, C = 1, gamma = scale jika berlaku, dan StandardScaler yang dilatih di tiap fold. Tabel menunjukkan rata-rata dan simpangan baku antar-fold.

| Percobaan | Rerata | Simpangan baku |
|---|---:|---:|
| Kelas mayoritas | 0,1780 | 0,0001 |
| HSV, RBF | 0,9419 | 0,0051 |
| GLCM, RBF | 0,7049 | 0,0070 |
| HSV + GLCM, RBF | 0,9524 | 0,0034 |
| HSV + GLCM, linear | 0,9368 | 0,0052 |
| HSV + GLCM, polinomial derajat 3 | 0,9197 | 0,0032 |
| Fitur seluruh bingkai, RBF | 0,9647 | 0,0067 |
| Tambahan enam fitur permukaan, RBF | 0,9596 | 0,0042 |
| HSV + GLCM, RBF dengan augmentasi | 0,9559 | 0,0047 |

Lihat [hasil per fold](experiments.csv) dan [pencarian parameter](grid.csv). Fitur permukaan mengukur proporsi hue merah dan hijau, rerata dan persentil 90 respons absolut Laplacian, proporsi respons di atas 15, dan simpangan baku lokal 5×5. Ketajaman tepi hanya proksi tekstur dan kerutan.

Ekstraksi dari seluruh bingkai memberikan skor tertinggi pada parameter tetap. Dalam perbandingan ini semua gambar melewati pemeriksaan objek yang sama. Hanya area ekstraksi fitur yang berbeda. Latar belakang dapat membawa informasi tentang sesi pengambilan foto. Model aplikasi tetap memakai 59 fitur area objek sesuai tujuan awal. Perbandingan ini belum menetapkan kombinasi terbaik di semua kondisi.

![Distribusi kelas, PCA dan histogram warna](eda.png)

![Ringkasan GLCM per kelas](glcm.png)

## Sebelum dan sesudah mengganti kernel

SVM linear digunakan sebagai acuan sebelum memakai RBF. Parameter C tetap 1. RBF memakai gamma = scale. Kedua model dilatih tanpa augmentasi dan dinilai pada pembagian kelompok yang sama. Skor berikut merupakan rata-rata lima fold, dengan selisih dihitung sebelum pembulatan.

| Metrik | Linear | RBF | Selisih (poin persentase) |
|---|---:|---:|---:|
| Akurasi | 93,20% | 94,90% | +1,70 |
| Presisi makro | 93,75% | 95,31% | +1,57 |
| Recall makro | 93,66% | 95,26% | +1,60 |
| F1-macro | 93,68% | 95,24% | +1,56 |

Pada 5.456 prediksi lintas fold, jumlah kesalahan turun dari 371 ke 278. Kekeliruan antara Old dan Ripe turun dari 352 menjadi 260. RBF tidak memperbaiki semua jenis kesalahan. Foto Ripe yang dianggap Unripe naik dari 7 ke 12. Rincian tiap fold dan kedua matriks tersedia di bagian `kernels` dalam [metrik](metrics.json).

## Pelatihan aplikasi

Gambar diperkecil menjadi 128 × 128. Satu varian acak dicoba per foto latih, diikuti denoising NLM, segmentasi Otsu pada saturasi dengan ambang kecerahan, operasi morfologi, dan pemilihan komponen terbesar. Terdapat 41 fitur HSV dan 18 fitur GLCM. GLCM menggunakan 32 level termasuk latar, empat arah dan jarak 1, 2, 3 piksel.

Sembilan kombinasi C dan gamma diuji pada lima fold. Kombinasi C = 100 dan gamma = scale mencapai F1-macro CV 0,9772 ± 0,0023 sebelum kalibrasi. Model akhir merata-ratakan probabilitas lima estimator yang dikalibrasi dengan sigmoid pada fold asli masing-masing. Penyaring jarak menggunakan ambang 6,4529 dari persentil ke-99 jarak tetangga terdekat sesama foto asli latih terstandardisasi. Validasi eksternal terhadap train disimpan terpisah dari proses CV.

## Kinerja versi aplikasi pada val

| Kondisi | Diterima / 619 | Ditolak | Akurasi diterima | F1-macro diterima | Benar / seluruh foto |
|---|---:|---:|---:|---:|---:|
| [Asli](val/summary.json) | 608 | 11 | 98,19% | 0,9830 | 96,45% |
| [Redup](redup/summary.json) | 577 | 42 | 85,27% | 0,8641 | 79,48% |
| [Terang](terang/summary.json) | 595 | 24 | 93,45% | 0,9387 | 89,82% |
| [Latar diubah](latar/summary.json) | 584 | 35 | 94,52% | 0,9495 | 89,18% |

Simulasi meredupkan kanal dengan faktor 0,65, menerangkan dengan faktor 1,20 dan offset 12, atau mengganti bagian di luar mask awal dengan BGR (205, 175, 155). Setiap kondisi diproses ulang terpisah. Cahaya redup memberi penurunan terbesar. Uji ini memakai foto yang sama dan tidak menggantikan pengumpulan foto ponsel independen.

Pada kondisi asli, 597 benar, 11 salah dan 11 ditolak. Cakupan mencapai 98,22%. Log loss 0,0764 dan Brier multikelas 0,0343 dihitung pada foto diterima. Lihat [laporan per kelas](classification_report.txt), [metadata](metrics.json) dan [analisis kesalahan](error_analysis.md).

![Matriks kebingungan pada 608 foto yang diterima](confusion_matrix.png)

## Batas interpretasi

Sebelum penyaring jarak ditambahkan, 601 dari 619 foto benar dan 6 ditolak. Pemeriksaan bentuk dan warna saja menolak 16 dari 23 gambar non-tomat bawaan scikit-image. Penyaring tambahan menolak [23 dari 23 contoh](non_tomat/predictions.csv) dengan konsekuensi empat prediksi benar ikut tertolak. Gambar non-tomat ini sudah dilihat saat pengembangan. Hasilnya tidak menjamin semua objek asing akan terdeteksi. Val juga sudah digunakan untuk membandingkan versi aplikasi sehingga angka ini adalah hasil validasi pengembangan. Pengujian akhir yang independen membutuhkan foto baru.