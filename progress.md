# Progres Final Project Data Mining Kelompok 1

**Topik:** Analisis sentimen tiga kelas dan analisis topik ulasan aplikasi Gojek berbahasa Indonesia dengan ensemble learning
**Status per:** 15 Desember 2026
**Metrik utama:** macro-F1. Semua pemilihan memakai data validasi (`val`). Data uji (`test`) dipakai satu kali di Skenario S6 untuk evaluasi akhir, setelah pilihan model dikunci.

## 1. Ringkasan

| Tahap | PJ | Status | Hasil utama (val) |
|---|---|---|---|
| 00 Tahap Bersama dan baseline S0 | Dapunta | Selesai, dibekukan | macro-F1 0,5743 |
| S1 Kualitas label | Dapunta | Selesai, anotasi lengkap 5 anggota | macro-F1 0,6159 (confident learning), Fleiss' kappa 0,8571 |
| S2 Preprocessing dan imbalance | Naufal | Selesai dijalankan | macro-F1 0,6414 (normalisasi + class weight) |
| S3 Representasi fitur | Rynofaldi | Selesai dijalankan | macro-F1 0,5803 (IndoBERT), setara TF-IDF |
| S4 Analisis topik | Zikri | Selesai dijalankan | NMF K = 5, coherence C_v 0,599, diversity 0,96 |
| S5 Algoritma dan tuning | Fakhri | Selesai dijalankan | macro-F1 0,6322 (Logistic Regression tuned) |
| S6 Ensemble dan evaluasi akhir | Dapunta | Selesai dijalankan | macro-F1 0,6428 (soft voting berbobot); test 0,6391, model tunggal terbaik 0,6350, S0 0,5806 |

## 2. Desain eksperimen

Pengerjaan berbentuk bintang, bukan rantai. Tahap Bersama membekukan data, split, preprocessing standar, dan baseline. Skenario S1 sampai S5 berangkat dari titik yang sama dan masing-masing hanya mengubah satu faktor, sehingga pengaruh setiap faktor dapat diukur secara terpisah dan setara. Skenario S6 menggabungkan konfigurasi terbaik dari setiap skenario, lalu mengevaluasinya satu kali pada data uji.

```
00 Tahap Bersama  ->  S1  S2  S3  S4  S5 (paralel, satu faktor per skenario)  ->  S6 Ensemble + evaluasi test
   (dibekukan)
```

Semua skenario memakai kontrak bersama `common.py`: seed 42, split yang sama, fungsi evaluasi yang sama, dan format hasil yang sama di folder `results/`. Semua notebook dijalankan di Kaggle.

## 3. Tahap Bersama (00)

- **Data:** 225.002 ulasan Play Store dari dataset Kaggle *Gojek App Reviews Bahasa Indonesia*.
- **Label dari rating:** bintang 1 dan 2 negatif, bintang 3 netral, bintang 4 dan 5 positif.
- **Pembersihan:** ulasan tanpa teks dihapus, dan teks yang sama persis digabung (deduplikasi) agar teks yang sama tidak muncul di data latih dan data uji sekaligus. Hasilnya 134.606 teks unik. Teks duplikat yang ratingnya berbeda kelas diberi label suara terbanyak.
- **Preprocessing standar:** pembersihan teks, normalisasi kata tidak baku, penghapusan stopword (kata negasi dipertahankan), dan stemming Sastrawi.
- **Split stratified 70/15/15:** train 94.224, val 20.191, test 20.191.
- **Baseline S0:** TF-IDF (unigram dan bigram) dengan Logistic Regression. Hasilnya macro-F1 0,5743 dan akurasi 0,8324. F1 kelas netral hanya 0,0123, karena kelas netral hanya sekitar 6% dari data dan hampir tidak pernah ditebak.

Temuan utama Tahap Bersama yang menjadi dasar skenario: kelas sangat tidak seimbang, label dari rating berisik, dan kelas netral paling sulit dikenali.

## 4. Hasil per skenario

### S1 Kualitas label (Dapunta)

Pertanyaannya adalah seberapa sering rating tidak sesuai dengan isi ulasan, dan bagaimana pengaruhnya terhadap model.

- **Anotasi manual:** 100 ulasan dari data uji (34 berlabel rating negatif, 33 netral, 33 positif) dinilai oleh lima anggota secara terpisah, hanya dari teksnya. Kelima anggota sudah menilai seluruh 100 ulasan.
- **Kesepakatan antaranotator:** Fleiss' kappa 0,8571 (hampir sempurna) dari lima anotator. Kesepakatan terendah ada pada kelas netral (kappa per kelas 0,6778, dibanding 0,8503 untuk negatif dan 0,9542 untuk positif). Sebanyak 83 dari 100 ulasan disepakati oleh kelima anotator, dan tidak ada ulasan dengan suara seimbang.
- **Kesesuaian rating dengan penilaian manusia:** Cohen's kappa 0,5032 (sedang). Label rating sama dengan label manusia pada 67% ulasan. Ketidaksesuaian terbesar ada pada ulasan bintang 3: 26 dari 33 ulasan (78,8%) dinilai manusia bukan netral, dan 21 di antaranya justru berisi keluhan. Ketidaksesuaian pada label rating positif 18,2% dan negatif 2,9%.
- **Panjang teks:** baseline lebih buruk pada ulasan pendek (maksimal 3 kata), dengan macro-F1 0,5387 dibanding 0,5700 pada ulasan panjang.
- **Perlakuan:** *confident learning* (Northcutt dkk., 2021) mendeteksi ulasan di data latih yang labelnya kemungkinan tidak sesuai isi, lalu baseline yang sama dilatih ulang tanpa ulasan tersebut. Macro-F1 naik dari 0,5743 menjadi **0,6159**, dan F1 netral naik dari 0,0123 menjadi 0,1449. Sebagai kontrol, membuang data dengan jumlah dan kelas yang sama secara acak justru menghasilkan 0,5710, sehingga kenaikan berasal dari kualitas label yang dibuang, bukan dari berkurangnya data.

### S2 Preprocessing dan imbalance (Naufal)

Empat varian preprocessing dikombinasikan dengan empat penanganan imbalance (tanpa penanganan, class weight, random undersampling, dan random oversampling), sehingga ada 16 kombinasi dengan classifier yang sama.

- Kombinasi terbaik adalah **normalisasi + class weight**, dengan macro-F1 0,6414 dan recall netral 0,3535 (baseline 0,0064).
- Penanganan imbalance jauh lebih berpengaruh daripada preprocessing. Rata-rata rentang macro-F1 karena imbalance adalah 0,0575, sedangkan karena preprocessing hanya 0,0087.
- Preprocessing yang lebih ringan (tanpa stopword removal dan stemming) sedikit lebih baik daripada preprocessing standar.

### S3 Representasi fitur (Rynofaldi)

TF-IDF, FastText (rata-rata vektor kata), dan embedding IndoBERT tanpa fine-tuning dibandingkan dengan classifier yang sama.

- Macro-F1: IndoBERT 0,5803, TF-IDF 0,5747, FastText 0,5494.
- Uji bootstrap menunjukkan IndoBERT tidak lebih baik secara bermakna daripada TF-IDF pada teks yang sama. FastText lebih buruk secara bermakna.
- IndoBERT sekitar 80 kali lebih lambat saat inferensi dan membutuhkan GPU, sehingga TF-IDF tetap dipilih untuk aplikasi.

### S4 Analisis topik (Zikri)

LDA dan NMF dibandingkan pada kosakata yang sama dengan 5 sampai 30 topik, dilatih pada seluruh ulasan unik dengan minimal 5 kata (96.201 ulasan dari train, val, dan test; label sentimen tidak dipakai saat membentuk topik), dan dinilai dengan coherence C_v serta topic diversity. Stopword khusus topik berisi 27 kata ("padahal" dan "malah" ditambahkan, "aplikasinya" dihapus karena sudah ter-stem).

- NMF lebih koheren daripada LDA pada setiap jumlah topik (C_v 0,565 sampai 0,599, dibanding LDA 0,469 sampai 0,533).
- Terpilih **NMF dengan 5 topik** (C_v 0,599, diversity 0,96), yaitu varian dengan C_v tertinggi di antara varian yang diversity-nya minimal 0,7. Perbandingan kata kunci dan contoh ulasan NMF K = 10, NMF K = 15, dan LDA K = 5 mendukung pilihan ini. Uji stabilitas pada sepuluh subsampel 90% memberi C_v 0,593 ± 0,005 dan kemiripan Jaccard topik 0,836.
- Sentimen per topik (label rating):

| Topik | Porsi ulasan | % negatif | % positif |
|---|---|---|---|
| GoPay, akun, dan gangguan aplikasi | 34,6% | 68,5 | 22,7 |
| Driver dan proses pemesanan | 17,4% | 62,9 | 27,9 |
| Harga, biaya, dan promo | 18,8% | 52,5 | 38,2 |
| Apresiasi kemudahan dan pelayanan | 20,4% | 14,8 | 80,9 |
| Manfaat untuk kebutuhan sehari-hari | 8,7% | 8,1 | 89,8 |

- Keluhan terbesar ada pada GoPay, akun, dan gangguan aplikasi, dan porsinya naik dari 31,7% (kuartal IV 2021) menjadi 39,2% (kuartal IV 2023). Apresiasi tertinggi ada pada manfaat untuk kebutuhan sehari-hari.

### S5 Algoritma dan tuning (Fakhri)

Naive Bayes, Logistic Regression, dan Linear SVM dibandingkan pada input TF-IDF yang sama, masing-masing dengan parameter default dan hasil tuning (30 percobaan).

| Model | Default | Tuned |
|---|---|---|
| Naive Bayes | 0,5689 | 0,5866 |
| Logistic Regression | 0,5746 | **0,6322** |
| Linear SVM | 0,5834 | 0,6219 |

Tuning memilih `class_weight="balanced"` untuk Logistic Regression dan SVM, sejalan dengan temuan S2 bahwa penanganan imbalance adalah faktor terbesar.

## 5. Temuan sementara

1. **Kelas netral adalah masalah utama.** Semua model tanpa penanganan khusus hampir tidak pernah menebak kelas netral.
2. **Dua penyebabnya sudah teridentifikasi dan terukur.** Penyebab pertama adalah ketidakseimbangan kelas (S2 dan S5: class weight menaikkan macro-F1 hingga sekitar 0,64). Penyebab kedua adalah label rating yang tidak sesuai isi, terutama pada bintang 3 (S1: anotasi manusia dan confident learning menaikkan macro-F1 menjadi 0,6159).
3. **Representasi yang lebih berat belum memberi keuntungan.** Embedding IndoBERT tanpa fine-tuning setara dengan TF-IDF, tetapi jauh lebih lambat.
4. **Menggabungkan semua temuan terbaik tidak otomatis memberi hasil terbaik.** Di S6, gabungan normalisasi, confident learning, dan bobot seimbang (0,6396) berada di bawah normalisasi dan bobot seimbang saja (0,6421), karena confident learning dan bobot seimbang sama-sama memperbaiki kelas netral.
5. **Ensemble unggul tipis, tetapi tidak bermakna.** Ensemble terbaik (soft voting berbobot) lebih tinggi daripada model tunggal terbaik di `val` (+0,0007) dan di `test` (+0,0043), tetapi selang kepercayaan 95% bootstrap selisihnya memuat 0. Keduanya jauh lebih baik daripada S0 di `test` (sekitar +0,055 sampai +0,059).

## 6. Langkah berikutnya

1. Model final dipakai di prototipe Streamlit, termasuk uji ke ulasan aplikasi sejenis.
2. Laporan disusun.

## 7. Catatan metodologi

- Semua pemilihan konfigurasi memakai `val`. Data `test` hanya dibuka di S1 untuk membaca teks yang dianotasi, tanpa melatih atau memilih model, dan di S6 satu kali untuk evaluasi akhir setelah pilihan dikunci.
- Karena konfigurasi terbaik di S2 dan S5 dipilih dan dilaporkan pada `val` yang sama, angka terbaiknya sedikit optimistis. Karena itu angka akhir proyek adalah hasil S6 pada `test`.
- Model final dipilih dengan aturan yang ditulis di notebook S6 dan dikunci sebelum `test` dibuka, yaitu ensemble dengan macro-F1 `val` tertinggi. Model final yang juga dipakai di Streamlit adalah soft voting berbobot (macro-F1 `test` 0,6391). Selisihnya terhadap model tunggal terbaik (Logistic Regression, `test` 0,6350) tidak bermakna secara statistik di `val` maupun `test`. Karena itu model final dilaporkan setara dengan model tunggal terbaik, bukan lebih baik.
- Seluruh kode, data beku, dan hasil tersedia di repositori GitHub kelompok dan notebook Kaggle masing-masing skenario.
