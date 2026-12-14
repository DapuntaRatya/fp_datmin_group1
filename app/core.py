"""Logika aplikasi: memuat model, memprediksi sentimen dan topik, membaca hasil eksperimen, dan mengambil ulasan Play Store.

Tidak ada kode tampilan di sini, sehingga semua fungsi bisa diuji tanpa Streamlit.
"""
import json
import sys
import warnings
from datetime import timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import common as C  # noqa: E402

# Model dilatih di Kaggle dengan scikit-learn 1.6.1. Prediksinya sudah dicek sama di 1.7.2, jadi peringatan versi disembunyikan.
warnings.filterwarnings("ignore", message="Trying to unpickle estimator")

MODEL_SENTIMEN = "S6_final"
MODEL_TOPIK = "S4_topic_model"
NAMA_MODEL = "Ensemble soft voting berbobot (NB + LR)"
APP_ID_GOJEK = "com.gojek.app"
BAHASA, NEGARA = "id", "id"
MAKS_BARIS_BATCH = 2000          # batas ulasan per analisis batch agar aplikasi tetap responsif
MAKS_SCRAPING = 500              # batas ulasan per pengambilan dari Play Store
CACHE_SCRAPING_DETIK = 3600      # hasil scraping disimpan satu jam
WIB = timezone(timedelta(hours=7))  # waktu ulasan ditampilkan dalam WIB di mana pun server berjalan
AMBANG_KONTRIBUSI = 0.15         # kata disorot bila kontribusinya minimal 15% dari kata terkuat
N_KATA_KUNCI_TAMPIL = 6


def muat_sentimen():
    bundel = C.load_model(MODEL_SENTIMEN)
    voting = bundel["pipeline"].steps[-1][1]
    bobot = dict(zip(voting.named_estimators_, voting.weights))
    return {**bundel, "vectorizer": bundel["pipeline"].steps[0][1], "lr": voting.named_estimators_["lr"], "bobot": bobot}


def muat_topik():
    bundel = C.load_model(MODEL_TOPIK)
    tabel = pd.read_csv(C.SHARED_RESULTS_DIR / "S4_topics.csv")
    bundel["kata_kunci"] = tabel.set_index("topic")["kata_kunci"].to_dict()
    bundel["tabel"] = tabel
    return bundel


def rentang_data_latih():
    at = pd.read_csv(C.CLEAN_CSV, usecols=["at"], parse_dates=["at"])["at"]
    return at.min(), at.max()


# ---------------------------------------------------------------- prediksi
def tahapan_preprocessing(teks, sentimen):
    """Teks pada setiap tahap, untuk ditampilkan apa adanya kepada pengguna."""
    bersih = C.clean_text(teks)
    return {
        "bersih": bersih,
        "untuk_sentimen": C.preprocess(teks, **sentimen["preprocess_kwargs"]),
        "untuk_topik": C.preprocess(teks, **C.PREPROCESS_STD),
    }


def prediksi_sentimen(teks_list, sentimen):
    siap = [C.preprocess(t, **sentimen["preprocess_kwargs"]) for t in teks_list]
    proba = sentimen["pipeline"].predict_proba(siap)
    label = np.array(sentimen["labels"])[proba.argmax(1)]
    return label, proba


def prediksi_topik(teks_list, topik):
    """Topik dominan NMF, seperti S4. Teks di bawah C.MIN_WORDS_TOPIC kata (dihitung pada teks asli, sama dengan
    korpus S4) atau tanpa satu pun kosakata model diberi -1."""
    siap = [C.preprocess(t, **C.PREPROCESS_STD) for t in teks_list]
    hitung = topik["vectorizer"].transform(siap)
    bobot = topik["model"].transform(topik["tfidf"].transform(hitung))
    hasil = bobot.argmax(1)
    cukup = np.array([len(str(t).split()) >= C.MIN_WORDS_TOPIC for t in teks_list]) & (np.asarray(hitung.sum(1)).ravel() > 0)
    return np.where(cukup, hasil, -1), bobot, siap


def kontribusi_kata(teks_sentimen, sentimen):
    """Kontribusi setiap kata terhadap tiap kelas menurut komponen Logistic Regression.

    Kontribusi kata j ke kelas k adalah nilai TF-IDF kata itu dikali koefisien kelas k, dikurangi rata-rata ketiga kelas.
    Hanya unigram yang ditampilkan, karena sorotan dipasang per kata.
    """
    vec, lr = sentimen["vectorizer"], sentimen["lr"]
    x = vec.transform([teks_sentimen])
    vocab = vec.vocabulary_
    hasil = []
    for kata in teks_sentimen.split():
        j = vocab.get(kata)
        if j is None or x[0, j] == 0:
            hasil.append((kata, None, 0.0))
            continue
        c = x[0, j] * lr.coef_[:, j]
        c = c - c.mean()
        k = int(c.argmax())
        hasil.append((kata, sentimen["labels"][k], float(c[k])))
    terkuat = max((s for _, _, s in hasil), default=0.0)
    return [(kata, kelas if terkuat > 0 and s >= AMBANG_KONTRIBUSI * terkuat else None, s / terkuat if terkuat > 0 else 0.0)
            for kata, kelas, s in hasil]


def analisis_batch(df, kolom_teks, sentimen, topik):
    data = df.copy()
    data[kolom_teks] = data[kolom_teks].fillna("").astype(str)
    data = data[data[kolom_teks].str.strip() != ""].head(MAKS_BARIS_BATCH).reset_index(drop=True)
    label, proba = prediksi_sentimen(data[kolom_teks].tolist(), sentimen)
    id_topik, _, _ = prediksi_topik(data[kolom_teks].tolist(), topik)
    data["sentimen"] = label
    for i, kelas in enumerate(sentimen["labels"]):
        data[f"p_{kelas}"] = proba[:, i].round(C.DECIMALS)
    data["topik"] = [topik["names"][t] if t >= 0 else "Terlalu pendek untuk topik" for t in id_topik]
    return data


# ---------------------------------------------------------------- Play Store
def ambil_ulasan_play_store(jumlah, app_id=APP_ID_GOJEK):
    from google_play_scraper import Sort, reviews
    hasil, _ = reviews(app_id, lang=BAHASA, country=NEGARA, sort=Sort.NEWEST, count=min(jumlah, MAKS_SCRAPING))
    if not hasil:
        return pd.DataFrame(columns=["content", "score", "at"])
    df = pd.DataFrame(hasil)[["content", "score", "at", "reviewCreatedVersion"]]
    # Pustaka scraper memberi waktu lokal server tanpa zona waktu; ubah ke WIB agar sama di laptop dan di cloud.
    df["at"] = [h["at"].astimezone(WIB).replace(tzinfo=None) if h.get("at") else None for h in hasil]
    return df.rename(columns={"reviewCreatedVersion": "versi_aplikasi"})


def label_rating(score):
    return pd.Series(score).map(C.SCORE_TO_LABEL)


# ---------------------------------------------------------------- hasil eksperimen
def baca_hasil():
    """Semua varian di results/S*.json sebagai tabel datar."""
    baris = []
    for path in sorted(C.SHARED_RESULTS_DIR.glob("S*.json")):
        doc = json.loads(path.read_text(encoding="utf-8"))
        for v in doc["variants"]:
            m = v["metrics"]
            baris.append({"skenario": doc["scenario"], "varian": v["variant"], "split": v["split"], "macro_f1": m.get("macro_f1"),
                          "akurasi": m.get("accuracy"), **{f"f1_{k}": m.get("per_class", {}).get(k, {}).get("f1") for k in C.LABELS},
                          "confusion_matrix": m.get("confusion_matrix"), "params": v.get("params", {}), "n_train": v.get("n_train"),
                          "fit_seconds": v.get("fit_seconds"), "infer_ms_per_doc": v.get("infer_ms_per_doc"), "metrik": m})
    return pd.DataFrame(baris)


def path_gambar(nama):
    path = C.SHARED_RESULTS_DIR / "figures" / nama
    return path if path.exists() else None
