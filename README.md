# FP Data Mining Kelompok 1: Sentimen dan Topik Ulasan Gojek

Klasifikasi sentimen 3 kelas (negatif, netral, positif dari rating) dan analisis topik pada ulasan Gojek berbahasa Indonesia, dengan ensemble learning. Rancangan lengkap: `docs/rancangan_fp_datmin.docx`.

## Alur kerja (bintang, bukan rantai)

```
00_tahap_bersama  ──►  S1 S2 S3 S4 S5 (paralel, masing-masing mandiri)  ──►  S6_ensemble + evaluasi test + laporan
   (dibekukan)              tiap skenario menulis results/S{n}.json            membaca folder results/
```

| Notebook | Isi | PJ | Kaggle |
|---|---|---|---|
| `00_tahap_bersama.ipynb` | dedup, label, preprocessing standar, split beku, baseline (S0) | Dapunta Adyapaksi Ratyanasja | lokal saja |
| `S1_kualitas_label.ipynb` | anotasi manual 100 ulasan oleh 5 anggota, kappa, pendek vs panjang | Dapunta Adyapaksi Ratyanasja | CPU |
| `S2_preprocessing_imbalance.ipynb` | varian preprocessing x imbalance | Naufal Dariskarim | CPU |
| `S3_fitur.ipynb` | TF-IDF vs FastText vs embedding IndoBERT | Rynofaldi Damario Dzaki | GPU T4 |
| `S4_topik.ipynb` | LDA vs NMF, k 5 sampai 30, sentimen per topik | Syah Amin Zikri | CPU |
| `S5_algoritma_tuning.ipynb` | NB vs LR vs SVM, default vs tuned | Fakhri Abraar Wiryadisastra | CPU |
| `S6_ensemble.ipynb` | voting, stacking, RF, LightGBM, evaluasi akhir test | Dapunta Adyapaksi Ratyanasja | CPU |

## Struktur

```
common.py        kontrak bersama: path, SEED, label, load data + split, preprocessing, evaluasi, simpan hasil
data/raw/        CSV Kaggle asli (tidak di-commit)
data/external/   kamus slang colloquial-indonesian-lexicon.csv
data/clean.csv   hasil Tahap Bersama (beku, di-commit)
data/split.csv   id -> train/val/test (beku, di-commit)
results/         S{n}.json dan S{n}_pred.csv (di-commit)
models/          model dan cache embedding (tidak di-commit, bisa dibuat ulang)
kaggle/          skrip penyiapan dataset dan notebook Kaggle
tests/           uji kontrak common.py
```

## Aturan main

1. **Tahap Bersama selesai dulu dan dibekukan.** `data/clean.csv`, `data/split.csv`, dan konstanta di `common.py` tidak diubah tanpa kesepakatan.
2. **Satu notebook satu pemilik.** Anggota lain tidak mengedit notebook orang lain.
3. **Semua lewat `common.py`.** Data dengan `C.load_data(split)`, metrik dengan `C.evaluate`, hasil dengan `C.save_result` / `C.save_predictions`. Metrik utama `macro_f1`.
4. **Test set terkunci.** Pemilihan varian dan tuning di `val`. `C.load_data("test")` akan error kecuali `allow_test=True`, yang hanya dipakai di evaluasi akhir S6 (dan sampel anotasi S1).
5. **Branch + pull request**, minimal satu reviewer sebelum merge ke `main`. Perubahan `common.py` wajib lolos `python -m pytest tests -q`.

## Kontrak `results/S{n}.json`

```json
{"scenario": "S5", "updated": "2026-12-09T10:00:00",
 "variants": [{"variant": "lr_tuned", "split": "val", "params": {"C": 3.2},
               "metrics": {"macro_f1": 0.61, "accuracy": 0.84, "per_class": {"netral": {"precision": 0, "recall": 0, "f1": 0, "support": 0}}, "confusion_matrix": [[0]]},
               "notes": "", "trials": 30}]}
```
`S{n}_pred.csv`: `id, variant, split, y_pred[, p_negatif, p_netral, p_positif]`. Menyimpan ulang varian yang sama akan menimpa, bukan menduplikasi. Rekap semua skenario: `C.load_results()`.

## Setup lokal

Python 3.10. Data mentah: unduh dari Kaggle `ucupsedaya/gojek-app-reviews-bahasa-indonesia` ke `data/raw/`. Kamus slang: unduh `colloquial-indonesian-lexicon.csv` dari repo GitHub `nasalsabila/kamus-alay` ke `data/external/`.

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt   # S3 lokal: requirements-gpu.txt
python -m pytest tests -q
```

## Menjalankan di Kaggle (GPU)

Kaggle tidak punya "workspace tim" untuk notebook biasa. Polanya: satu **dataset publik bersama** + satu **notebook publik per skenario**, dibagikan ke anggota sebagai collaborator. Setiap akun memakai kuota GPU mingguannya sendiri.

1. Setelah Tahap Bersama selesai di lokal: `python kaggle/prepare.py <username>` menyiapkan `build/kaggle/dataset/` (common.py, clean.csv, split.csv, kamus, results) dan `build/kaggle/kernels/<skenario>/` (notebook + `kernel-metadata.json`, GPU hanya untuk S3).
2. Unggah dataset sebagai publik: `kaggle datasets create -p build/kaggle/dataset --public`. Dataset dan notebook proyek ini wajib publik. Bagikan ke anggota lewat menu **Share** di halaman dataset.
3. Unggah notebook: `kaggle kernels push --no-run -p build/kaggle/kernels/<skenario>` (`--no-run` = simpan tanpa menjalankan, hemat kuota). Tambahkan PJ skenario sebagai collaborator **Can edit** lewat **Share**.
4. Di Kaggle, aktifkan **Internet** (untuk `pip install` dan unduh model) dan accelerator sesuai tabel. Notebook otomatis menemukan `common.py` di `/kaggle/input` dan menulis keluaran ke `/kaggle/working/results`.
5. Selesai menjalankan: unduh `results/S{n}.json` (dan `_pred.csv`) dari tab Output, salin ke `results/` di repo, lalu PR. Agar S6 bisa membaca hasil skenario lain di Kaggle, perbarui dataset: `python kaggle/prepare.py <username>` lalu `kaggle datasets version -p build/kaggle/dataset -m "hasil S2-S5"`.

CLI Kaggle >= 1.8 butuh Python >= 3.11, jadi dipasang terpisah dari venv proyek (3.10): `py -3.12 -m venv %USERPROFILE%\.kaggle\cli-venv` lalu `%USERPROFILE%\.kaggle\cli-venv\Scripts\pip install kaggle six`. Autentikasi CLI: buat token di kaggle.com/settings/api (API Tokens, awalan `KGAT_`), simpan isinya di `%USERPROFILE%\.kaggle\access_token`. Token milik masing-masing anggota, jangan di-commit atau dikirim lewat chat. Akun wajib verifikasi nomor HP agar notebook bisa memakai GPU dan Internet.
