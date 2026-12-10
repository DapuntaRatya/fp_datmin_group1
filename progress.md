# Progres Final Project Data Mining Kelompok 1

**Topik:** Analisis sentimen tiga kelas dan analisis topik ulasan aplikasi Gojek berbahasa Indonesia dengan ensemble learning
**Status per:** 10 Desember 2026
**Metrik utama:** macro-F1 pada data validasi (`val`). Data uji (`test`) belum dipakai untuk mengevaluasi model mana pun dan baru akan dipakai satu kali di Skenario S6.

## 1. Ringkasan

| Tahap | PJ | Status | Hasil utama (val) |
|---|---|---|---|
| 00 Tahap Bersama dan baseline S0 | Dapunta | Selesai, dibekukan | macro-F1 0,5743 |
| S1 Kualitas label | Dapunta | Model selesai, anotasi 3 dari 5 anggota | macro-F1 0,6159 (confident learning) |
| S2 Preprocessing dan imbalance | Naufal | Selesai dijalankan | macro-F1 0,6414 (normalisasi + class weight) |
| S3 Representasi fitur | Rynofaldi | Selesai dijalankan | macro-F1 0,5803 (IndoBERT), setara TF-IDF |
| S4 Analisis topik | Zikri | Belum dimulai | |
| S5 Algoritma dan tuning | Fakhri | Selesai dijalankan | macro-F1 0,6322 (Logistic Regression tuned) |
| S6 Ensemble dan evaluasi akhir | Dapunta | Menunggu S1 sampai S5 | |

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

- **Anotasi manual:** 100 ulasan dari data uji (34 berlabel rating negatif, 33 netral, 33 positif) dinilai oleh lima anggota secara terpisah, hanya dari teksnya. Saat ini tiga anggota sudah menilai seluruh ulasan dan satu anggota menilai sebagian.
- **Kesepakatan antaranotator:** Fleiss' kappa 0,8841 (hampir sempurna) dari tiga anotator yang lengkap. Kesepakatan terendah ada pada kelas netral (kappa per kelas 0,6987).
- **Kesesuaian rating dengan penilaian manusia:** Cohen's kappa 0,5240 (sedang). Label rating sama dengan label manusia pada 68,4% ulasan. Ketidaksesuaian terbesar ada pada ulasan bintang 3: sekitar tiga perempat ulasan berbintang 3 dinilai manusia sebagai keluhan atau pujian, bukan netral.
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
- IndoBERT sekitar 77 kali lebih lambat saat inferensi dan membutuhkan GPU, sehingga TF-IDF tetap dipilih untuk aplikasi.

### S4 Analisis topik (Zikri)

Belum dimulai. Rencananya LDA dibandingkan dengan NMF pada kosakata yang sama dengan 5 sampai 30 topik, dinilai dengan topic coherence, lalu dilanjutkan dengan analisis sentimen per topik.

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
4. Karena kedua penyebab di atas berbeda sifatnya, keduanya dapat digabung di S6.

## 6. Langkah berikutnya

1. Dua anggota menyelesaikan anotasi, lalu S1 dijalankan ulang untuk angka kappa final.
2. S4 dikerjakan.
3. S6 menggabungkan konfigurasi terbaik (preprocessing ringan, class weight, pembersihan label, dan model hasil tuning) dalam voting dan stacking, lalu mengevaluasi model final satu kali pada data uji, termasuk pada 100 ulasan berlabel manusia.
4. Model final dipakai di prototipe Streamlit, termasuk uji ke ulasan aplikasi sejenis.
5. Laporan disusun.

## 7. Catatan metodologi

- Semua pemilihan konfigurasi memakai `val`. Data `test` hanya dibuka di S1 untuk membaca teks yang dianotasi, tanpa melatih atau memilih model.
- Karena konfigurasi terbaik di S2 dan S5 dipilih dan dilaporkan pada `val` yang sama, angka terbaiknya sedikit optimistis. Karena itu angka akhir proyek adalah hasil S6 pada `test`.
- Seluruh kode, data beku, dan hasil tersedia di repositori GitHub kelompok dan notebook Kaggle masing-masing skenario.
