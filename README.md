# Identifikasi Tingkat Kematangan Tomat Menggunakan Metode SVM

Klasifikasi tingkat kematangan tomat dari citra dengan **SVM kernel RBF**, fitur **HSV** (warna) dan **GLCM** (tekstur).
Dataset: [enalis/tomatoes-dataset](https://www.kaggle.com/datasets/enalis/tomatoes-dataset) (sudah berlabel; label diambil dari nama folder).

## Kelas dan pembagian data

Dataset aslinya punya 4 kelas; yang dipakai **3 kelas** (kelas `Damaged` dikecualikan, lihat `--classes`).
Pembagian memakai split bawaan dataset (folder `train` dan `validation`):

| Kelas     | Train    | Validation |
| --------- | -------- | ---------- |
| Old       | 1992     | 222        |
| Ripe      | 1975     | 220        |
| Unripe    | 1585     | 177        |
| **Total** | **5552** | **619**    |

Total 6171 citra. Saat training, program mencetak tabel jumlah per kelas per split; cocokkan dengan tabel di atas.
Data validation dipakai sebagai data uji akhir (tanpa augmentasi), sedangkan pemilihan parameter `C` dan `gamma` dilakukan dengan cross-validation di dalam data train.

## Alur

```
split bawaan: train / validation
train     : resize -> augmentasi -> denoising -> segmentasi/masking -> HSV + GLCM -> StandardScaler -> SVM RBF
validation: resize ->               denoising -> segmentasi/masking -> HSV + GLCM -> prediksi
```

| Tahap      | Metode (file `preprocessing.py`)                                                                                                                              |
| ---------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Resize     | 128x128, `INTER_AREA` (ubah dengan `--img_size`)                                                                                                              |
| Augmentasi | flip, rotasi ±30°, zoom, brightness/contrast kecil, noise gaussian. **Hanya data latih**, dilakukan setelah split agar tidak ada kebocoran ke data uji        |
| Denoising  | Non-Local Means (opsi: `bilateral`, `median`, `gaussian`)                                                                                                     |
| Segmentasi | Otsu pada kanal Saturation -> morfologi (open/close) -> komponen terhubung terbesar -> isi lubang -> masking latar jadi hitam. Jika gagal, dipakai mask penuh |

**Fitur (`features.py`)**, dihitung hanya pada piksel tomat (di dalam mask):

- HSV: mean, std, skewness tiap kanal + histogram (H 16 bin, S 8, V 8) -> 41 fitur
- GLCM (32 level, jarak 1/2/3, arah 0/45/90/135 dirata-rata): contrast, dissimilarity, homogeneity, energy, correlation, ASM -> 18 fitur
- Total 59 fitur

**Model:** `StandardScaler` + `SVC(kernel="rbf", class_weight="balanced")`, GridSearch `C` x `gamma` dengan `StratifiedGroupKFold` (5 fold, dikelompokkan per citra asli supaya varian augmentasi tidak bocor antar fold), skor F1-macro.

## Cara pakai

```bash
pip install -r requirements.txt

# unduh otomatis dari Kaggle lalu latih
python train.py

# atau pakai dataset yang sudah diunduh manual
python train.py --data_dir /path/ke/tomatoes-dataset

# uji cepat dengan sebagian data
python train.py --max_per_class 100 --n_aug 1
```

Opsi: `--probability`, `--classes` (default `Old Ripe Unripe`), `--img_size`, `--n_aug`, `--denoise`, `--max_per_class` (per kelas per split), `--test_size` (hanya jika tidak ada folder train/validation), `--n_jobs`, `--out_dir`.

Prediksi citra baru:

```bash
python predict.py foto.jpg --model outputs/svm_tomato.joblib
```

## Web frontend

Antarmuka web sederhana (Flask) untuk mengidentifikasi tomat dari gambar yang diunggah.

```bash
pip install -r requirements.txt
python train.py --probability        # latih model; --probability agar akurasi per gambar berupa probabilitas
python app.py                        # buka http://127.0.0.1:5000
```

Alur: unggah gambar -> resize -> denoising -> segmentasi/masking -> HSV + GLCM -> SVM RBF.
Halaman hasil menampilkan:

- **Hasil identifikasi** (Old / Ripe / Unripe),
- **Akurasi identifikasi (%)**: probabilitas kelas hasil prediksi untuk gambar tersebut,
- skor tiap kelas, gambar tiap tahap proses (resize, denoising, mask, segmentasi),
- akurasi model pada data validation (dari `outputs/metrics.json`), area tomat terdeteksi, dan waktu proses.

Catatan:

- Tanpa `--probability`, model tetap berjalan, tetapi persentase yang tampil hanya perkiraan relatif antar kelas (softmax dari `decision_function`), bukan probabilitas sebenarnya.
- Model dibaca dari `outputs/svm_tomato.joblib`; lokasi lain bisa diatur lewat variabel lingkungan `MODEL_PATH`.
- Gambar diproses di memori dan tidak disimpan. Batas ukuran 8 MB. Server dijalankan di `127.0.0.1` (hanya komputer sendiri); opsi `--host` dan `--port` tersedia.
- Istilah tampilan tiap kelas (mis. Old = "Terlalu matang / tua") dapat diubah di `CLASS_INFO` pada `app.py`.

## Keluaran (`outputs/`)

- `svm_tomato.joblib` - model + metadata
- `metrics.json`, `classification_report.txt`
- `confusion_matrix.png`
- `contoh_preprocessing.png` - visual tiap tahap preprocessing (periksa apakah segmentasi sudah baik)

## Catatan

- Label = nama folder kelas; nama folder split (`train`, `validation`, dst.) dikenali otomatis dan tidak dianggap kelas. Nama kelas dicocokkan tanpa membedakan huruf besar/kecil.
- Jika folder train/validation tidak ditemukan, program memakai split acak stratified (`--test_size`).
- Jika `contoh_preprocessing.png` menunjukkan segmentasi kurang tepat (mis. latar ikut terambil), parameter threshold dapat disesuaikan di fungsi `segment()`.
