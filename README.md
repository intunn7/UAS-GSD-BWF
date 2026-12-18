# Prediksi Pemenang Ganda Bulu Tangkis BWF dengan Graf

Proyek UAS ini mencoba memprediksi siapa yang menang di pertandingan ganda bulu tangkis (ganda putra, ganda putri, dan ganda campuran) dari data pertandingan BWF tahun 2018 sampai 2025. Selain model biasa seperti Elo dan regresi logistik, saya juga memakai GraphSAGE, yaitu jenis graph neural network. Idenya, pemain dijadikan simpul graf, lalu riwayat menang-kalah dan riwayat berpasangan dijadikan sisi.

Semua kode dan analisisnya ada di satu notebook: `badminton_Graf.ipynb`.

## Isi folder

```
UAS-GSD-BWF/
├── badminton_Graf.ipynb         notebook utama (pembersihan, model, evaluasi)
├── badminton_project/
│   └── data.py                  fungsi bantu untuk baca dan rapikan data
├── matches.csv                  data pertandingan utama (dipakai untuk 2022-2025)
├── archive-3/                   data ganda lama 2018-2021 (md.csv, wd.csv, xd.csv)
└── requirements-project.txt     daftar library
```

## Data

Dataset akhir terdiri atas 20.316 pertandingan ganda BWF, 3.440 pemain, dan 4.229 kombinasi pasangan per nomor. Nomor pertandingan yang dianalisis meliputi ganda putra (MD), ganda putri (WD), dan ganda campuran (XD). Satu baris data merepresentasikan satu pertandingan dengan dua pemain pada setiap tim. Target prediksi adalah peluang Tim 1 menang, dengan label 1 jika Tim 1 menang dan 0 jika Tim 2 menang.

**Tabel 1. Data Latih**

| Sumber data |  Latih | Validasi |   Uji |  Total |
| ----------- | -----: | -------: | ----: | -----: |
| matches.csv |  7.798 |    2.149 | 4.129 | 14.076 |
| md.csv      |  2.288 |        0 |     0 |  2.288 |
| wd.csv      |  1.839 |        0 |     0 |  1.839 |
| xd.csv      |  2.113 |        0 |     0 |  2.113 |
| Total       | 14.038 |    2.149 | 4.129 | 20.316 |

Penelitian berfokus pada pertandingan ganda BWF periode 2022-2025, dengan tambahan riwayat arsip 2018-2021 untuk pelatihan. Pada graf temporal, pemain menjadi simpul, sedangkan sisi menunjukkan riwayat bermain satu tim (PARTNER_WITH), menang (BEAT), dan kalah (LOST_TO). Graf dibentuk pada awal setiap kuartal dari pertandingan dalam 24 bulan sebelumnya, dengan bobot lebih besar untuk laga yang lebih baru.

`archive-3/` adalah dataset BWF World Tour hasil scraping dari situs resmi BWF (README dan lisensinya ada di folder itu).

Ada satu masalah di data arsip: nama pemain pertama tim 2 tercatat dua kali, jadi susunan pasangannya rusak. Di notebook, pasangan ini saya pulihkan dengan mencocokkannya ke `matches.csv` (tanggal, nomor, pemenang, dan skor harus sama). Kalau cocoknya tidak unik, barisnya saya buang. Dari 8.182 baris arsip, 6.240 laga yang bisa dipakai.

Pembersihan lain yang dilakukan: nama pemain dirapikan, duplikat dibuang (termasuk laga yang sama tapi posisi tim tertukar), dan skor dibaca per gim.

## Cara kerja singkat

1. Data digabung dan dibersihkan. Totalnya 20.316 laga.
2. Data dibagi berdasarkan waktu, bukan acak, supaya mirip situasi memprediksi laga yang belum terjadi:
   - latih: arsip 2018-2021 dan 2022 sampai Juni 2024 (14.038 laga)
   - validasi: Juli sampai Desember 2024 (2.149 laga)
   - uji: 2025 (4.129 laga)
3. Tiap kuartal dibuat satu graf dari laga sebelumnya (jendela 24 bulan, laga yang lebih lama bobotnya lebih kecil). Ada tiga jenis sisi: `BEAT`, `LOST_TO`, dan `PARTNER_WITH`.
4. Tiap pemain punya fitur seperti rating Elo, win rate, hasil 10 laga terakhir, dan jumlah laga.
5. Ada beberapa model yang dibandingkan, lalu dievaluasi di data 2025.

Ada juga tes kebocoran data di notebook. Tes ini mengecek bahwa fitur dan sisi graf tidak memakai informasi dari tanggal setelah laga yang diprediksi.

## Model yang dibandingkan

- Baseline win rate pemain
- Elo per nomor (rating tim adalah rata-rata dua pemain)
- Regresi logistik dengan fitur pemain dan konteks laga
- GraphSAGE (penuh, dan versi tanpa sisi `PARTNER_WITH`)
- Stacking GraphSAGE + Elo

## Hasil di data uji 2025

| Model                        | Log-loss (lebih kecil lebih baik) | Akurasi |    AUC |
| ---------------------------- | --------------------------------: | ------: | -----: |
| Elo                          |                            0,5236 |  73,19% | 0,8145 |
| Regresi logistik             |                            0,5085 |  74,11% | 0,8258 |
| GraphSAGE penuh              |                            0,5139 |  74,67% | 0,8295 |
| GraphSAGE tanpa PARTNER_WITH |                            0,5194 |  73,99% | 0,8239 |
| Stacking GraphSAGE + Elo     |                            0,4937 |  75,47% | 0,8364 |

Stacking paling bagus, tapi selisihnya dengan model lain tidak besar. GraphSAGE sendiri tidak jauh lebih baik dari regresi logistik. Di notebook ada bootstrap dan uji McNemar untuk melihat apakah selisih ini cukup meyakinkan atau cuma kebetulan.

Bagian akhir notebook juga berisi analisis tambahan: sinergi pasangan baru, calon pasangan ganda putra Indonesia, dan visualisasi graf pemain Indonesia.

## Cara menjalankan

1. Pasang library:
   ```
   pip install -r requirements-project.txt
   ```
2. Buka `badminton_Graf.ipynb` dengan Jupyter, taruh di folder yang sama dengan `matches.csv` dan `archive-3/`. Kalau data ada di tempat lain, set variabel lingkungan `GSD_DATA_DIR` ke folder itu.
3. Jalankan semua sel dari atas ke bawah. Pelatihan GraphSAGE dengan 3 seed lebih cepat kalau ada GPU, tapi CPU juga bisa.

Notebook akan membuat folder `processed/` berisi tabel bersih, prediksi, metrik, dan bobot model.

## Catatan dan keterbatasan

- Kode asosiasi pemain (negara) berasal dari data arsip 2018-2021, jadi untuk laga yang lebih baru itu hanya perkiraan. Pemain yang tidak ketemu diberi `UNKNOWN`.
- Parameter graf (`TAU` dan `WINDOW_MONTHS`) tidak disetel, hanya memakai nilai awal.
- Evaluasi 2025 berjalan berurutan, jadi hasil laga yang sudah selesai ikut dipakai untuk laga berikutnya.
- Analisis sinergi pasangan bersifat deskriptif, belum bisa dibilang sebab-akibat.
