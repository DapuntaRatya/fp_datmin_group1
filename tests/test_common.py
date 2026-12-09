"""Uji kontrak common.py. Jalankan: python -m pytest tests -q"""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common as C

N_PER_LABEL = 40


@pytest.fixture
def raw():
    rows = [("A", "Mantap", 5, "2022-01-02", "4.1"), ("B", "mantap ", 5, "2022-01-01", "4.0"), ("C", "agak kecewa", 2, "2022-01-01", "4.0"), ("D", "Agak  kecewa", 4, "2022-01-03", "4.0"), ("E", "", 1, "2022-01-01", "4.0"), ("F", None, 1, "2022-01-01", "4.0"), ("G", "biasa saja", 3, "2022-01-01", "4.0")]
    return pd.DataFrame(rows, columns=["userName", "content", "score", "at", "appVersion"]).assign(at=lambda d: pd.to_datetime(d["at"]))


def test_deduplicate(raw):
    out = C.deduplicate(raw).set_index("content")
    assert len(out) == 3 and out["id"].is_unique
    assert out.loc["mantap", "n_dup"] == 2 and out.loc["mantap", "appVersion"] == "4.0"  # baris paling awal dipakai
    assert out.loc["agak kecewa", "label"] == "netral" and out.loc["agak kecewa", "label_agree"] == 0.5  # seri -> median rating 3


def test_make_split_stratified_and_disjoint():
    df = pd.DataFrame({"id": range(N_PER_LABEL * len(C.LABELS)), "label": C.LABELS * N_PER_LABEL})
    sp = C.make_split(df)
    assert sp["id"].is_unique and set(sp["split"]) == set(C.SPLITS)
    ratio = sp["split"].value_counts(normalize=True)
    assert ratio["train"] == pytest.approx(C.TRAIN_SIZE, abs=0.02)
    assert sp.equals(C.make_split(df))  # deterministik


def test_clean_text():
    assert C.clean_text("Bagusss BANGET!!! https://x.co 100%") == "bagus banget"


def test_preprocess_keeps_negation():
    pytest.importorskip("Sastrawi")
    out = C.preprocess("gk bagus dan lambat", slang={"gk": "tidak"})
    assert "tidak" in out.split() and "dan" not in out.split()


def test_evaluate():
    m = C.evaluate(["negatif", "netral", "positif"], ["negatif", "positif", "positif"])
    assert m["accuracy"] == pytest.approx(2 / 3, abs=1e-3) and m["per_class"]["netral"]["f1"] == 0
    assert m["confusion_matrix"][1] == [0, 0, 1]


def test_results_contract(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "RESULTS_DIR", tmp_path); monkeypatch.setattr(C, "SHARED_RESULTS_DIR", tmp_path)
    m = C.evaluate(["negatif", "positif"], ["negatif", "positif"])
    C.save_result("S5", "lr_default", m)
    C.save_result("S5", "lr_default", m, notes="ditimpa")
    C.save_result("S5", "lr_default", m, split="test")
    res = C.load_results(["S5"])
    assert len(res) == 2 and C.best_variant("S5")["variant"] == "lr_default"
    C.save_predictions("S5", "lr_default", [0, 1], ["negatif", "positif"], proba=[[0.9, 0.05, 0.05], [0.1, 0.1, 0.8]])
    C.save_predictions("S5", "lr_default", [0, 1], ["negatif", "negatif"])
    pred = C.load_predictions("S5")
    assert len(pred) == 2 and list(pred["y_pred"]) == ["negatif", "negatif"]
    with pytest.raises(ValueError):
        C.save_result("S9", "x", m)
