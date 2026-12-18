# Audit data dan pencegahan kebocoran

Sumber yang diperiksa ialah [Tomatoes Dataset versi 4](https://www.kaggle.com/datasets/enalis/tomatoes-dataset/versions/4). Kelas mengikuti nama folder. Dua berkas JFIF Unripe kini terbaca, masing-masing satu di train dan val. Kolom akhir menghitung citra asli sebelum augmentasi.

| Kelas | Train mentah | Val | Train setelah audit | Train lolos pemeriksaan objek |
|---|---:|---:|---:|---:|
| Old | 1.992 | 222 | 1.991 | 1.987 |
| Ripe | 1.975 | 220 | 1.964 | 1.961 |
| Unripe | 1.585 | 177 | 1.547 | 1.508 |
| Total | 5.552 | 619 | 5.502 | 5.456 |

## Cara memilih gambar

1. [Manifest](manifest.csv) memuat jalur relatif, label, split, SHA-256, kelompok dan keputusan. Audit tidak mengubah foto sumber. Jika dua berkas identik memiliki label berbeda, pelatihan berhenti untuk pemeriksaan.
2. SHA-256 menemukan 22 pasangan identik di train serta 6 pasangan antara train dan val. Pemeriksaan visual otomatis juga menemukan 95 pasangan mirip di train dan 20 pasangan mirip lintas split. [Daftar pasangan](pairs.csv) memisahkan keduanya.
3. Foto mirip memiliki jarak Hamming paling banyak 6 pada hash DCT 64 bit serta rata-rata selisih absolut kanal warna di bawah 5 pada skala 0–255 dan dimensi sama. Hubungan ini bersifat transitif untuk pengelompokan. Dua foto yang terhubung melalui foto ketiga masuk kelompok yang sama.
4. Jika kelompok melintasi split, pertahankan anggota di split dengan prioritas tertinggi, berurutan test, val, train. Di dalam split, gunakan satu berkas per SHA-256. Sebanyak 28 foto latih tersisih karena kelompok lintas split dan 22 karena duplikasi internal. Jumlah pasangan tidak sama dengan jumlah berkas tersisih. Seluruh 619 foto validasi dipertahankan.
5. [Pemeriksaan objek](rejected_train.csv) menolak 46 gambar asli latih. Dari 5.456 sisanya, sebanyak 5.428 varian augmentasi lolos. Totalnya 10.884 baris pelatihan. Identitas kelompok dipertahankan saat validasi silang.

Tidak ada kelompok maupun SHA-256 yang melintasi split pada manifest terpilih. Kedekatan visual tetap merupakan perkiraan. Foto hasil rotasi, pemotongan, atau buah yang sama dari sudut lain bisa terlewat. ID buah dan sesi pengambilan gambar tidak tersedia di manifest sumber.

## Kebijakan kelas

Label operasional mengacu pada folder dataset. Unripe berarti belum matang, Ripe berarti matang dan Old berarti terlalu matang. Damaged menunjukkan kerusakan yang dapat terjadi pada lebih dari satu tahap kematangan, sehingga dikecualikan untuk tugas tiga kelas ini. Klasifikasi tidak menilai keamanan pangan. Contoh di bawah menunjukkan satu foto per kelas dan tahap pemrosesannya.

![Contoh kelas dan preprocessing](contoh_preprocessing.png)