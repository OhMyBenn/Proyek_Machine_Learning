# Identifikasi kematangan tomat dengan SVM

Aplikasi lokal ini mengklasifikasikan satu tomat per foto sebagai **Unripe** (belum matang), **Ripe** (matang), atau **Old** (terlalu matang). Model menggunakan SVM kernel RBF, 41 fitur warna HSV, dan 18 fitur tekstur GLCM. Foto di luar pola yang dikenal dapat ditolak.

**Hasil validasi pengembangan**

Dari 619 foto, model memprediksi 597 dengan benar, salah pada 11 dan menolak 11. Akurasi pada 608 foto yang diterima sebesar **98,19%** dengan F1-macro **0,9830**. Jika semua foto dihitung, **96,45%** mendapat prediksi benar. Hasil belum diverifikasi pada kumpulan foto ponsel independen.

[Audit data](reports/data_audit.md) · [Perbandingan model](reports/experiments.md) · [Galeri kesalahan](reports/error_analysis.md) · [Metrik JSON](reports/metrics.json)

## Jalankan aplikasi

Gunakan Python 3.12 dan buka terminal di folder proyek. Lingkungan lokal yang digunakan untuk melatih model memakai Python 3.12.8. Paket lokal menyertakan model dalam folder `outputs`. Jika mengambil kode lewat Git saja, jalankan pelatihan dahulu. Muat hanya berkas joblib dari sumber tepercaya.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.lock.txt
.\.venv\Scripts\python.exe app.py
```

Buka [aplikasi lokal](http://127.0.0.1:5000). Pada komputer dengan dependensi yang sudah terpasang, cukup jalankan `python app.py`. Perintah selanjutnya mengasumsikan Python yang digunakan sudah memiliki dependensi. Untuk Linux atau macOS gunakan `.venv/bin/python`.

- **Identifikasi** menerima 1–20 foto per pilihan, masing-masing maksimal 8 MB dan 25 megapiksel. Pilih JPEG, JFIF, PNG, BMP atau WebP. Pengiriman berlangsung satu per satu. Foto satu buah dari dekat dengan cahaya merata, latar polos dan sedikit ruang di tepi. Tombol kamera memerlukan izin browser dan localhost atau HTTPS.
- Pilih nama foto untuk melihat prediksi, skor kelas, mask, histogram HSV dan GLCM. Grafik menyorot label hasil keputusan model. Skor relatif tanpa kalibrasi hanya membantu membandingkan kelas. Estimasi probabilitas satu foto berbeda dari akurasi pada sekumpulan foto berlabel.
- **Evaluasi** menunjukkan data dari model yang aktif, termasuk cakupan, matriks kebingungan, presisi, recall dan F1. Gunakan variabel lingkungan `MODEL_PATH` untuk memilih model lain. Mulai ulang server setelah mengganti model.
- **Riwayat** menyimpan maksimal 100 catatan berupa nama file, waktu, hasil dan skor di penyimpanan lokal browser. Aplikasi tidak mengarsipkan foto unggahan. Unduh CSV atau pilih **Cetak / PDF** dan pilih simpan sebagai PDF di dialog cetak. Hapus riwayat bila memakai komputer bersama.

## Membandingkan SVM linear dan RBF

Buka **Evaluasi** untuk melihat skor sebelum dan sesudah mengganti kernel. SVM linear menjadi acuan. Kedua model memakai 5.456 foto asli, 59 fitur dan lima fold yang sama. Rerata akurasi naik dari 93,20% ke 94,90%. Buka bagian matriks kebingungan untuk melihat kelas yang tertukar dan F1 per fold.

Di **Identifikasi**, setiap foto yang diterima juga menampilkan dua label pembanding. Keduanya dihitung oleh SVM dengan C = 1 yang dilatih pada seluruh foto asli latih tanpa augmentasi. Model utama tetap RBF dengan parameter terpilih dan kalibrasi, sehingga labelnya dapat berbeda. Perbandingan otomatis dibuat saat melatih model baru. Jika memakai berkas model lama tanpa pembanding, kedua bagian perbandingan tidak muncul.

## Reproduksi pelatihan

Data berasal dari [enalis/tomatoes-dataset v4](https://www.kaggle.com/datasets/enalis/tomatoes-dataset/versions/4). Nama kelas mengikuti folder. Damaged dikecualikan karena kerusakan tidak menunjuk satu tingkat kematangan. Skrip memeriksa SHA-256 serta hubungan foto serupa sebelum ekstraksi dan augmentasi. Dataset asli tidak dihapus.

```powershell
$data = "$HOME\.cache\kagglehub\datasets\enalis\tomatoes-dataset\versions\4"
python scripts/audit_tomat.py --data_dir $data --out_dir outputs/run
python train.py --data_dir $data --out_dir outputs/run --experiments --probability --n_jobs 6
python analysis.py --data_dir $data --out_dir outputs/run --stress
python predict.py foto.jpg --model outputs/run/svm_tomato.joblib
```

Jika dataset belum ada, jalankan `python train.py --probability --experiments` untuk mengunduh lewat KaggleHub. Bila diperlukan, gunakan autentikasi Kaggle di luar repo. Gunakan `--out_dir` baru untuk menjaga hasil sebelumnya. Default penulisan adalah `outputs/` dan berkas dengan nama sama akan diperbarui. `reports/` berisi hasil yang disalin dari pelatihan yang dilaporkan dan tidak berubah saat menjalankan ulang.

Alur cepat untuk memeriksa kode tanpa mengganti model aplikasi dapat dijalankan dengan `python train.py --max_per_class 20 --denoise gaussian --out_dir outputs/cek`. Pembatasan memilih contoh awal dari urutan audit dan tidak sesuai untuk pelaporan performa.

| Program | Fungsi |
|---|---|
| [audit.py](audit.py) | Manifest, kelompok foto, duplikat dan pemisahan train, val, test. Jika hanya ada data train atau tanpa split, pemisahan acak menggunakan kelompok. |
| [prepare.py](prepare.py) | Audit, pemeriksaan objek dan ekstraksi fitur latih ke train.npz. |
| [experiments.py](experiments.py) | EDA dan perbandingan fitur, kernel, segmentasi dan augmentasi dari train.npz. |
| [train.py](train.py) | Menjalankan persiapan, pencarian 9 kombinasi pada 5 fold, kalibrasi opsional, evaluasi, dan penyimpanan model. |
| [inference.py](inference.py) | Pemeriksaan bentuk, warna, luas, detail dan jarak fitur serta keputusan yang sama untuk web, CLI, dan evaluasi. |
| [analysis.py](analysis.py) | Galeri prediksi salah dan penolakan, diagnostik permukaan, contoh preprocessing, simulasi cahaya dan latar. |
| [evaluate.py](evaluate.py) | Evaluasi data eksternal yang disimpan terpisah. |
| [EDA](notebooks/01_EDA.ipynb) dan [eksperimen](notebooks/02_Eksperimen.ipynb) | Notebook untuk meninjau laporan. Gunakan Jupyter atau dukungan notebook editor pilihan Anda dengan kernel Python proyek. |

Parameter pelatihan lengkap tersedia lewat `python train.py --help`. Konfigurasi yang disertakan menggunakan ukuran 128, NLM, satu percobaan augmentasi per foto, seed 42 dan bobot kelas seimbang. Augmentasi hanya masuk sisi latih setiap fold. Parameter terbaik C = 100 dan gamma = scale. Model terkalibrasi memakai lima estimator. Validasi bawaan tidak digabung dengan test jika kedua folder ada.

## Uji foto ponsel independen

Kumpulkan foto dengan label yang ditentukan tanpa melihat prediksi model. Gunakan buah dan sesi baru. Susun per kondisi, lalu per kelas, misalnya `data/ponsel/redup/Ripe/foto01.jpg`. Gunakan folder Old, Ripe, Unripe dan NonTomat untuk objek lain. Pisahkan kondisi dengan nama seperti redup, terang, atau latar_ramai. Jalankan sekali per kondisi.

```powershell
python evaluate.py --data_dir data/ponsel/redup --out_dir outputs/ponsel/redup
```

Periksa `external/summary.json` dan `external/predictions.csv` di dalam folder keluaran. Jumlah objek asing dan penolakan objek asing dilaporkan terpisah. Bandingkan cakupan dan jumlah benar dari semua foto tomat. Hindari memakai ulang data uji untuk memilih parameter. Simulasi pada laporan menunjukkan kelemahan saat redup. Buah lain dengan tampilan serupa masih bisa lolos.

## Pengujian

```powershell
python -m unittest discover -v
node --check static/app.js
```

Tes sintetis meliputi pemisahan data, pemeriksaan fitur, kalibrasi, validasi input dan respons API. Node hanya diperlukan untuk pemeriksaan sintaks JavaScript. [Workflow CI](.github/workflows/tests.yml) disiapkan untuk menjalankan pengujian tanpa dataset Kaggle.