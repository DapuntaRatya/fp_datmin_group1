"""Kontrak bersama FP Data Mining Kelompok 1.

Semua notebook WAJIB memakai konstanta dan fungsi di file ini agar hasil antarskenario bisa dibandingkan.
Perubahan file ini hanya lewat pull request yang disetujui kelompok, karena memengaruhi semua skenario.
"""
from __future__ import annotations

import json
import random
import re
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split

# ---------------------------------------------------------------- path (lokal vs Kaggle)
# Lokal: struktur repo. Kaggle: common.py dan file data ada datar di dataset bersama (/kaggle/input/...),
# sedangkan keluaran ditulis ke /kaggle/working lalu diunduh dan di-commit ke repo oleh pemilik skenario.
KAGGLE_INPUT, KAGGLE_WORKING = Path("/kaggle/input"), Path("/kaggle/working")
ON_KAGGLE = KAGGLE_INPUT.exists()
ROOT = Path(__file__).resolve().parent
RAW_NAME, SLANG_NAME = "GojekAppReviewV4.0.0-V4.9.3_Cleaned.csv", "colloquial-indonesian-lexicon.csv"
if ON_KAGGLE:
    DATA_DIR = SHARED_RESULTS_DIR = ROOT
    MODELS_DIR, RESULTS_DIR = KAGGLE_WORKING / "models", KAGGLE_WORKING / "results"
    RAW_CSV = next(KAGGLE_INPUT.rglob(RAW_NAME), DATA_DIR / RAW_NAME)
    SLANG_CSV = DATA_DIR / SLANG_NAME
else:
    DATA_DIR, MODELS_DIR, RESULTS_DIR = ROOT / "data", ROOT / "models", ROOT / "results"
    SHARED_RESULTS_DIR = RESULTS_DIR
    RAW_CSV, SLANG_CSV = DATA_DIR / "raw" / RAW_NAME, DATA_DIR / "external" / SLANG_NAME
CLEAN_CSV, SPLIT_CSV = DATA_DIR / "clean.csv", DATA_DIR / "split.csv"
STEM_CACHE_CSV = DATA_DIR / "stem_cache.csv"  # kata -> kata dasar, dibuat di Tahap Bersama
ANNOT_DIR = (KAGGLE_WORKING if ON_KAGGLE else DATA_DIR) / "annotation"  # /kaggle/input read-only
KAGGLE_PACKAGES = {"Sastrawi": "Sastrawi", "imblearn": "imbalanced-learn", "gensim": "gensim", "lightgbm": "lightgbm"}  # modul: nama pip

# ---------------------------------------------------------------- konstanta eksperimen
SEED = 42
LABELS = ["negatif", "netral", "positif"]
SCORE_TO_LABEL = {1: "negatif", 2: "negatif", 3: "netral", 4: "positif", 5: "positif"}
TRAIN_SIZE, VAL_SIZE, TEST_SIZE = 0.70, 0.15, 0.15
SPLITS = ("train", "val", "test")
SCENARIOS = ("S0", "S1", "S2", "S3", "S4", "S5", "S6", "S7")  # S0 = baseline Tahap Bersama
PRIMARY_METRIC = "macro_f1"
MIN_WORDS_TOPIC = 5  # analisis topik hanya untuk ulasan dengan minimal sekian kata
TUNING_TRIALS = 30  # budget tuning yang sama untuk semua model (S5)
DECIMALS = 4
REPEAT_MIN = 3  # karakter berulang >= sekian kali dipadatkan jadi satu ("bagusss" -> "bagus")
NEGATIONS = frozenset({"tidak", "tak", "gak", "ga", "nggak", "enggak", "engga", "gk", "tdk", "bukan", "belum", "blm", "jangan", "jgn", "kurang"})
PREPROCESS_MIN = dict(normalize=True, remove_stop=False, stem=False)  # untuk IndoBERT/embedding
PREPROCESS_STD = dict(normalize=True, remove_stop=True, stem=True)  # standar: model klasik, LDA/NMF
TEXT_MIN, TEXT_STD = "text_min", "text_std"  # nama kolom hasil preprocessing di clean.csv
BASELINE_TFIDF = dict(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
BASELINE_LR = dict(max_iter=1000, random_state=SEED)


def setup_env(packages: dict = KAGGLE_PACKAGES) -> None:
    """Di Kaggle: pasang paket yang belum ada (Internet harus ON). Lokal: pakai requirements.txt. Lalu buat folder keluaran."""
    import importlib.util, subprocess, sys
    missing = [pip for mod, pip in packages.items() if importlib.util.find_spec(mod) is None]
    if missing and ON_KAGGLE:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing], check=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True); RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int = SEED) -> None:
    random.seed(seed); np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


# ---------------------------------------------------------------- data mentah dan deduplikasi
def load_raw() -> pd.DataFrame:
    return pd.read_csv(RAW_CSV, parse_dates=["at"])


def dedup_key(text: pd.Series) -> pd.Series:
    """Kunci deduplikasi: huruf kecil dan spasi dirapikan."""
    return text.fillna("").astype(str).str.lower().str.split().str.join(" ")


def deduplicate(raw: pd.DataFrame) -> pd.DataFrame:
    """Satu baris per teks unik (content = kunci dedup). Label = suara terbanyak; jika seri, label dari median rating (dibulatkan ke atas).
    at dan appVersion diambil dari ulasan paling awal."""
    df = raw.assign(key=dedup_key(raw["content"]), label=raw["score"].map(SCORE_TO_LABEL))
    df = df[df["key"] != ""]
    counts = pd.crosstab(df["key"], df["label"]).reindex(columns=LABELS, fill_value=0)
    top = counts.max(axis=1)
    tie = counts.eq(top, axis=0).sum(axis=1) > 1
    median_label = np.floor(df.groupby("key")["score"].median() + 0.5).astype(int).map(SCORE_TO_LABEL)
    first = df.sort_values("at").groupby("key")[["at", "appVersion"]].first()
    out = first.assign(content=first.index, label=counts.idxmax(axis=1).where(~tie, median_label), n_dup=counts.sum(axis=1), label_agree=(top / counts.sum(axis=1)).round(DECIMALS), score_mean=df.groupby("key")["score"].mean().round(DECIMALS))
    out = out.sort_index().reset_index()
    out.insert(0, "id", np.arange(len(out)))
    return out.assign(n_words=out["key"].str.split().str.len()).drop(columns="key")


# ---------------------------------------------------------------- preprocessing
_URL, _NON_ALPHA = re.compile(r"https?://\S+|www\.\S+"), re.compile(r"[^a-z\s]")
_REPEAT = re.compile(r"([a-z])\1{%d,}" % (REPEAT_MIN - 1))


def clean_text(text: str) -> str:
    text = _URL.sub(" ", str(text).lower())
    return " ".join(_REPEAT.sub(r"\1", _NON_ALPHA.sub(" ", text)).split())


@lru_cache(maxsize=1)
def load_slang_dict() -> dict:
    if not SLANG_CSV.exists():
        raise FileNotFoundError(f"Kamus slang belum ada di {SLANG_CSV}. Unduh colloquial-indonesian-lexicon.csv (lihat README).")
    lex = pd.read_csv(SLANG_CSV)
    return dict(zip(lex["slang"].astype(str), lex["formal"].astype(str)))


@lru_cache(maxsize=1)
def load_stopwords() -> frozenset:
    from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
    return frozenset(StopWordRemoverFactory().get_stop_words()) - NEGATIONS


_STEM_CACHE: dict = {}


def _load_stem_cache() -> None:
    if not _STEM_CACHE and STEM_CACHE_CSV.exists():
        cache = pd.read_csv(STEM_CACHE_CSV, keep_default_na=False, dtype=str)
        _STEM_CACHE.update(zip(cache["word"], cache["stem"]))


def stem_word(word: str) -> str:
    _load_stem_cache()
    if word not in _STEM_CACHE:
        _STEM_CACHE[word] = _stemmer().stem(word)
    return _STEM_CACHE[word]


def _stem_batch(words: list) -> list:
    return [_stemmer().stem(w) for w in words]


def warm_stem_cache(texts, n_jobs: int = -1, chunk: int = 2000) -> int:
    """Stem semua kata unik secara paralel sebelum preprocess (Sastrawi ~20 ms/kata). Mengembalikan jumlah kata baru."""
    from joblib import Parallel, delayed
    _load_stem_cache()
    slang, stop = load_slang_dict(), load_stopwords()
    words = sorted({w for t in texts for x in clean_text(t).split() for w in slang.get(x, x).split() if w not in stop} - _STEM_CACHE.keys())
    batches = [words[i:i + chunk] for i in range(0, len(words), chunk)]
    for batch, stems in zip(batches, Parallel(n_jobs=n_jobs)(delayed(_stem_batch)(b) for b in batches)):
        _STEM_CACHE.update(zip(batch, stems))
    return len(words)


def save_stem_cache() -> Path:
    pd.DataFrame(sorted(_STEM_CACHE.items()), columns=["word", "stem"]).to_csv(STEM_CACHE_CSV, index=False)
    return STEM_CACHE_CSV


@lru_cache(maxsize=1)
def _stemmer():
    from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
    return StemmerFactory().create_stemmer()


def preprocess(text: str, normalize: bool = True, remove_stop: bool = True, stem: bool = True, slang: dict | None = None) -> str:
    """Pipeline preprocessing yang bisa diatur per langkah (dipakai S2). Default = PREPROCESS_STD."""
    tokens = clean_text(text).split()
    if normalize:
        slang = load_slang_dict() if slang is None else slang
        tokens = [w for t in tokens for w in slang.get(t, t).split()]
    if remove_stop:
        stop = load_stopwords()
        tokens = [t for t in tokens if t not in stop]
    return " ".join(stem_word(t) if stem else t for t in tokens)


# ---------------------------------------------------------------- split dan pemuatan data beku
def make_split(df: pd.DataFrame) -> pd.DataFrame:
    """Split stratified 70/15/15 dengan SEED. Hanya dipanggil sekali di Tahap Bersama."""
    train, rest = train_test_split(df[["id", "label"]], train_size=TRAIN_SIZE, stratify=df["label"], random_state=SEED)
    val, test = train_test_split(rest, test_size=TEST_SIZE / (VAL_SIZE + TEST_SIZE), stratify=rest["label"], random_state=SEED)
    parts = [part.assign(split=name) for part, name in zip((train, val, test), SPLITS)]
    return pd.concat(parts)[["id", "split"]].sort_values("id").reset_index(drop=True)


def load_data(split: str | None = None, allow_test: bool = False, topic_only: bool = False) -> pd.DataFrame:
    """Muat data beku. split=None memuat train+val (+test jika allow_test). Test hanya dibuka untuk evaluasi akhir."""
    if split is not None and split not in SPLITS:
        raise ValueError(f"split harus salah satu dari {SPLITS}")
    if split == "test" and not allow_test:
        raise PermissionError("Test set hanya untuk evaluasi akhir. Panggil dengan allow_test=True secara sadar.")
    df = pd.read_csv(CLEAN_CSV, keep_default_na=False, parse_dates=["at"]).merge(pd.read_csv(SPLIT_CSV), on="id", validate="one_to_one")
    keep = [split] if split else [s for s in SPLITS if allow_test or s != "test"]
    df = df[df["split"].isin(keep)]
    return (df[df["n_words"] >= MIN_WORDS_TOPIC] if topic_only else df).reset_index(drop=True)


def make_baseline(**lr_override):
    """Baseline beku: TF-IDF + Logistic Regression tanpa penanganan imbalance. Skenario lain mengubah satu faktor saja."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    return make_pipeline(TfidfVectorizer(**BASELINE_TFIDF), LogisticRegression(**{**BASELINE_LR, **lr_override}))


# ---------------------------------------------------------------- evaluasi seragam
def evaluate(y_true, y_pred) -> dict:
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=LABELS, zero_division=0)
    per_class = {lab: {"precision": round(float(p[i]), DECIMALS), "recall": round(float(r[i]), DECIMALS), "f1": round(float(f[i]), DECIMALS), "support": int(s[i])} for i, lab in enumerate(LABELS)}
    return {"macro_f1": round(float(f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)), DECIMALS), "accuracy": round(float(accuracy_score(y_true, y_pred)), DECIMALS), "per_class": per_class, "confusion_matrix": confusion_matrix(y_true, y_pred, labels=LABELS).tolist()}


# ---------------------------------------------------------------- kontrak output results/
def _check_scenario(scenario: str) -> None:
    if scenario not in SCENARIOS:
        raise ValueError(f"scenario harus salah satu dari {SCENARIOS}")


def _read_path(name: str) -> Path:
    """Baca dari keluaran sendiri dulu, lalu dari hasil bersama (di Kaggle: dataset bersama)."""
    own = RESULTS_DIR / name
    return own if own.exists() else SHARED_RESULTS_DIR / name


def save_result(scenario: str, variant: str, metrics: dict, split: str = "val", params: dict | None = None, notes: str = "", **extra) -> Path:
    """Simpan/timpa satu varian ke results/{scenario}.json. Kunci unik = (variant, split).
    extra opsional, misal fit_seconds, infer_ms_per_doc, n_features."""
    _check_scenario(scenario)
    path, src = RESULTS_DIR / f"{scenario}.json", _read_path(f"{scenario}.json")
    doc = json.loads(src.read_text(encoding="utf-8")) if src.exists() else {"scenario": scenario, "variants": []}
    row = {"variant": variant, "split": split, "params": params or {}, "metrics": metrics, "notes": notes, **extra}
    doc["variants"] = [v for v in doc["variants"] if (v["variant"], v["split"]) != (variant, split)] + [row]
    doc["updated"] = datetime.now().isoformat(timespec="seconds")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o)), encoding="utf-8")
    return path


def load_results(scenarios=SCENARIOS) -> pd.DataFrame:
    """Gabungkan results/*.json menjadi satu tabel datar (dipakai S6 dan laporan)."""
    rows = []
    for sc in scenarios:
        path = _read_path(f"{sc}.json")
        for v in json.loads(path.read_text(encoding="utf-8"))["variants"] if path.exists() else []:
            m = v["metrics"]
            rows.append({"scenario": sc, "variant": v["variant"], "split": v["split"], "macro_f1": m.get("macro_f1"), "accuracy": m.get("accuracy"), **{f"f1_{lab}": m.get("per_class", {}).get(lab, {}).get("f1") for lab in LABELS}, "params": v["params"]})
    return pd.DataFrame(rows)


def best_variant(scenario: str, split: str = "val") -> pd.Series:
    res = load_results([scenario])
    return res[res["split"] == split].sort_values(PRIMARY_METRIC, ascending=False).iloc[0]


def save_predictions(scenario: str, variant: str, ids, y_pred, split: str = "val", proba=None) -> Path:
    """Simpan/timpa prediksi ke results/{scenario}_pred.csv (format panjang). proba berurutan sesuai LABELS."""
    _check_scenario(scenario)
    path, src = RESULTS_DIR / f"{scenario}_pred.csv", _read_path(f"{scenario}_pred.csv")
    new = pd.DataFrame({"id": np.asarray(ids), "variant": variant, "split": split, "y_pred": np.asarray(y_pred)})
    if proba is not None:
        new[[f"p_{lab}" for lab in LABELS]] = np.round(np.asarray(proba), DECIMALS)
    if src.exists():
        old = pd.read_csv(src)
        new = pd.concat([old[~((old["variant"] == variant) & (old["split"] == split))], new], ignore_index=True)
    new.to_csv(path, index=False)
    return path


def load_predictions(scenario: str) -> pd.DataFrame:
    return pd.read_csv(_read_path(f"{scenario}_pred.csv"))


# ---------------------------------------------------------------- model
def save_model(obj, name: str) -> Path:
    import joblib
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    path = MODELS_DIR / f"{name}.joblib"
    joblib.dump(obj, path)
    return path


def load_model(name: str):
    import joblib
    return joblib.load(MODELS_DIR / f"{name}.joblib")
