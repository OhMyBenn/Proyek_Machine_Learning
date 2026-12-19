# Notebook klasifikasi kematangan tomat

## Pilih cara menjalankan

| Tujuan | Berkas | Saat memilih Run All |
|---|---|---|
| Presentasi dan prediksi cepat | [03_Proyek_Lengkap.ipynb](03_Proyek_Lengkap.ipynb) | Membaca model aktif, menguji pemisahan data dan menampilkan hasil. |
| Memindahkan seluruh kode sebagai satu notebook | [Tomat_Mandiri.ipynb](Tomat_Mandiri.ipynb) | Membuat direktori kerja baru dan melatih model dari awal. |
| Meninjau hasil di browser | [Notebook_Tomat.html](Notebook_Tomat.html) | Buka langsung tanpa kernel Python. |

Dua notebook awal tetap tersedia. Keduanya dibuat untuk laporan lama. Gunakan notebook 03 untuk membaca hasil model proyek yang aktif. Folder `aset` memuat foto contoh dan hasil uji kondisi yang dibuat ulang untuk model ini. Dataset penuh disimpan terpisah.

## Menyiapkan Python di PC

Gunakan Python 3.12. Jalankan perintah berikut dari direktori proyek yang memuat `train.py`. Perintah pertama membuat lingkungan khusus notebook. Bila sudah memilikinya, mulai dari baris kedua.

```powershell
python -m venv .venv-notebook
.\.venv-notebook\Scripts\python.exe -m pip install -r notebooks\requirements-notebook.txt
.\.venv-notebook\Scripts\python.exe -m jupyter lab notebooks\03_Proyek_Lengkap.ipynb
```

Di VS Code, buka direktori proyek, pasang ekstensi Python dan Jupyter, kemudian gunakan **Select Kernel** dan pilih Python dari `.venv-notebook`. Jika memakai kernel Python yang sudah menjalankan aplikasi, cukup pastikan IPython dan ipykernel tersedia. Gunakan versi scikit-learn yang sesuai dengan model. Versi pengujian model ini tercatat di `requirements.lock.txt`.

## Menjalankan notebook utama

1. Ekstrak ZIP sebelum membuka notebook. Biarkan struktur folder proyek tetap utuh.
2. Pilih **Restart Kernel and Run All**. Mode awal `demo` tidak mengubah model aktif. Notebook menggunakan enam gambar di folder aset apabila data Kaggle tidak ada.
3. Untuk memprediksi gambar sendiri, ubah `FOTO` di sel konfigurasi menjadi `Path(r"C:\Foto\tomat.jpg")`. Anda juga dapat menjalankan `prediksi(Path(r"C:\Foto\tomat.jpg"))` di sel baru setelah bagian 13.
4. Untuk menjalankan web Flask di PC, aktifkan `JALANKAN_WEB = True`, lalu jalankan bagian server. Buka alamat lokal yang dicetak di sel. Hentikan dengan `hentikan_web()`. Jika port 5000 sedang digunakan, ganti `PORT`.
5. Untuk menguji program, aktifkan `JALANKAN_TES = True`. Tes memerlukan modul dalam folder tests. Pengujian sintaks JavaScript memakai Node.js bila tersedia.

## Melatih model

- Mode `cepat` menggunakan hingga 20 foto per kelas pada tiap split dan denoising Gaussian. Gunakan hanya untuk pemeriksaan program.
- Mode `latih` menjalankan audit, ekstraksi HSV dan GLCM, eksperimen, GridSearchCV, validasi, perbandingan gambar dan akurasi serta analisis kesalahan. Pilih `KALIBRASI = True` untuk probabilitas terkalibrasi. Waktu pelatihan akan bertambah.
- Bila perlu, ubah `DATA_DIR` ke direktori [Tomatoes Dataset v4](https://www.kaggle.com/datasets/enalis/tomatoes-dataset/versions/4) yang berisi folder kelas. Nilai `None` memakai cache lokal atau mengunduh dataset jika diperlukan. Koneksi dan akses Kaggle mungkin dibutuhkan. Hindari menaruh token di notebook.
- Semua hasil pelatihan baru masuk ke `outputs/notebook/` dengan nama unik. Untuk melihat hasil tersebut, gunakan web pada bagian 14 di sesi kernel yang sama.
- Versi mandiri menulis kode proyek dengan `%%writefile` ke folder unik `tomat_...` di direktori awal kernel. Gunakan kernel baru agar tidak ada modul lama tersimpan di memori. Buka sel yang terlipat untuk melihat kode penuh. Bila dipindahkan sendiri, notebook ini membutuhkan dependensi Python serta dataset untuk pelatihan, tanpa membutuhkan berkas sumber proyek lainnya.
- Gambar perbandingan menggunakan skala sensitivitas relatif per panel. Tunjukkan juga angka validasi silang saat membandingkan metode. Foto contoh dipilih untuk ilustrasi.

## Acuan hasil

Model aktif saat paket dibuat menghasilkan 595 prediksi benar, 13 salah dan 11 penolakan dari 619 foto validasi. Akurasi pada 608 foto yang diterima adalah 97,86%. Model memakai skor relatif. Catatan lama yang menyebut 98,19% berasal dari proses pelatihan lain dengan kalibrasi. Saat hasil pelatihan berbeda, ikuti metrik model yang dipilih oleh notebook.

