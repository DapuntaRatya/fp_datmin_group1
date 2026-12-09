"""Siapkan folder unggahan Kaggle (tidak mengunggah apa pun).

Pakai: python kaggle/prepare.py <username_kaggle_pemilik>
Hasil di build/kaggle/:
  dataset/          common.py + data beku + results (datar), untuk `kaggle datasets create/version`
  kernels/<nama>/   notebook + kernel-metadata.json per skenario, untuk `kaggle kernels push`
"""
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import common as C

OUT = ROOT / "build" / "kaggle"
DATASET_SLUG = "fp-datmin-kelompok1"
DATASET_OWNER = "dapuntaxd"  # pemilik dataset bersama; kernel anggota lain tetap memakai id ini
SOURCE_DATASET = "ucupsedaya/gojek-app-reviews-bahasa-indonesia"
GPU_NOTEBOOKS = {"S3_fitur.ipynb"}  # hanya skenario yang butuh GPU, hemat kuota
GPU_SHAPE = "NvidiaTeslaT4"


def build_dataset(user: str) -> Path:
    out = OUT / "dataset"
    shutil.rmtree(out, ignore_errors=True); out.mkdir(parents=True)
    files = [ROOT / "common.py", C.CLEAN_CSV, C.SPLIT_CSV, C.SLANG_CSV, C.STEM_CACHE_CSV, *sorted(C.RESULTS_DIR.glob("S*.json")), *sorted(C.RESULTS_DIR.glob("S*_pred.csv"))]
    missing = [f for f in files if not f.exists()]
    if missing:
        print("PERINGATAN, belum ada (jalankan 00_tahap_bersama dulu):", *missing, sep="\n  ")
    for f in files:
        if f.exists():
            shutil.copy2(f, out / f.name)
    meta = {"title": DATASET_SLUG, "id": f"{user}/{DATASET_SLUG}", "licenses": [{"name": "other"}]}
    (out / "dataset-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return out


def build_kernels(user: str) -> list[Path]:
    outs = []
    for nb in sorted(ROOT.glob("*.ipynb")):  # 00 di Kaggle hanya memverifikasi data beku
        slug = f"fp-datmin-{nb.stem.lower().replace('_', '-')}"
        out = OUT / "kernels" / slug
        shutil.rmtree(out, ignore_errors=True); out.mkdir(parents=True)
        shutil.copy2(nb, out / nb.name)
        gpu = nb.name in GPU_NOTEBOOKS
        meta = {"id": f"{user}/{slug}", "title": slug, "code_file": nb.name, "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": gpu, "enable_internet": True, "dataset_sources": [f"{DATASET_OWNER}/{DATASET_SLUG}", SOURCE_DATASET], "competition_sources": [], "kernel_sources": []}
        if gpu:
            meta["machine_shape"] = GPU_SHAPE
        (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        outs.append(out)
    return outs


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    user = sys.argv[1]
    ds = build_dataset(user)
    ks = build_kernels(user)
    print(f"\nDataset   : {ds}\n  pertama kali : kaggle datasets create -p \"{ds}\"\n  pembaruan    : kaggle datasets version -p \"{ds}\" -m \"pesan\"")
    print("Notebook  :", *(f'kaggle kernels push --no-run -p "{k}"' for k in ks), sep="\n  ")
