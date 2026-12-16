import pandas as pd
import streamlit as st

import common as C
import core
import tampilan as T

NAMA_SKENARIO = {"S0": "Baseline", "S1": "Kualitas label", "S2": "Preprocessing dan imbalance", "S3": "Representasi fitur",
                 "S5": "Algoritma dan tuning", "S6": "Gabungan dan ensemble"}
NAMA_MODEL = {"s0_baseline": "Baseline S0 (TF-IDF + LR)", "single_lr": "Model tunggal terbaik (LR)",
              "final_soft_voting_berbobot": "Model final (soft voting berbobot)"}
AKHIRAN_MANUAL = "_label_manual"


@st.cache_data(show_spinner=False)
def hasil():
    return core.baca_hasil()


@st.cache_data(show_spinner=False)
def topik():
    return core.muat_topik()["tabel"]


def gambar(nama, keterangan):
    path = core.path_gambar(nama)
    if path:
        st.image(str(path), caption=keterangan, width="stretch")


h = hasil()
s6 = h[h["skenario"] == "S6"]
uji = s6[s6["split"] == "test"].set_index("varian")
final = uji.loc["final_soft_voting_berbobot"]

T.judul("Hasil eksperimen",
        f"Ringkasan skenario S0 sampai S6. Model final adalah {core.NAMA_MODEL[0].lower() + core.NAMA_MODEL[1:]} dengan macro-F1 "
        f"{T.angka(final['macro_f1'], 4)} pada data test.")

perjalanan, faktorial, kandidat, akhir, tab_topik = st.tabs(
    ["Perjalanan skor", "Faktorial S6", "Kandidat ensemble", "Hasil test", "Topik"])

with perjalanan:
    val = h[(h["split"] == "val") & h["macro_f1"].notna() & h["skenario"].isin(list(NAMA_SKENARIO))]
    terbaik = val.loc[val.groupby("skenario")["macro_f1"].idxmax()]
    tabel = pd.DataFrame({"Skenario": terbaik["skenario"] + " " + terbaik["skenario"].map(NAMA_SKENARIO),
                          "Varian terbaik": terbaik["varian"].str.replace("kandidat|", "", regex=False),
                          "Macro-F1 val": terbaik["macro_f1"]})
    st.dataframe(tabel, hide_index=True, width="stretch",
                 column_config={"Macro-F1 val": st.column_config.NumberColumn(format="%.4f")})
    T.catatan("Setiap skenario dibandingkan dengan baseline pada data validasi. S4 tidak tercantum karena menilai topik "
              "dengan coherence, bukan macro-F1. Data test hanya dibuka sekali, di S6.")
    gambar("S6_perjalanan.png", "Perjalanan macro-F1 dari baseline sampai model final")

with faktorial:
    fak = s6[s6["varian"].str.startswith("gabungan|")].copy()
    bagian = fak["varian"].str.removeprefix("gabungan|").str.split("|", expand=True)
    for i, nama in enumerate(["Preprocessing", "Confident learning", "Bobot kelas"]):
        fak[nama] = bagian[i].str.split("=").str[1]
    st.dataframe(fak.sort_values("macro_f1", ascending=False)[["Preprocessing", "Confident learning", "Bobot kelas", "macro_f1"]],
                 hide_index=True, width="stretch",
                 column_config={"macro_f1": st.column_config.NumberColumn("Macro-F1 val", format="%.4f")})
    T.catatan("Delapan kombinasi dari tiga keputusan terbaik S1, S2, dan S5. Menggabungkan semua pilihan terbaik tidak otomatis "
              "menghasilkan skor tertinggi.")
    gambar("S6_faktorial.png", "Macro-F1 validasi untuk setiap kombinasi")

with kandidat:
    kan = s6[s6["varian"].str.startswith("kandidat|")].copy()
    kan["Konfigurasi"] = kan["varian"].str.contains(r"\|cl=cl\|").map({True: "dengan CL", False: "tanpa CL"})
    kan["Model"] = kan["varian"].str.split("|").str[-1].str.replace("_", " ")
    pivot = kan.pivot_table(index="Model", columns="Konfigurasi", values="macro_f1").sort_values("dengan CL", ascending=False)
    st.dataframe(pivot, width="stretch", column_config={k: st.column_config.NumberColumn(format="%.4f") for k in pivot})
    T.catatan("Macro-F1 validasi tiap kandidat pada dua konfigurasi terbaik faktorial. Model final dipilih dengan aturan yang "
              "dikunci sebelum test dibuka: ensemble dengan macro-F1 validasi tertinggi.")
    gambar("S6_kandidat_val.png", "Kandidat model tunggal dan ensemble pada data validasi")

with akhir:
    utama = uji.loc[list(NAMA_MODEL)]
    tabel = pd.DataFrame({"Model": [NAMA_MODEL[v] for v in utama.index], "Macro-F1": utama["macro_f1"].values,
                          "Akurasi": utama["akurasi"].values, **{f"F1 {T.NAMA_KELAS[k].lower()}": utama[f"f1_{k}"].values for k in C.LABELS},
                          "Macro-F1 label manusia": [uji.loc[v + AKHIRAN_MANUAL, "macro_f1"] for v in utama.index]})
    st.dataframe(tabel, hide_index=True, width="stretch",
                 column_config={k: st.column_config.NumberColumn(format="%.4f") for k in tabel.columns if k != "Model"})
    n_test = int(sum(map(sum, final["confusion_matrix"])))
    T.catatan(f"Data test berisi {n_test:,} ulasan.".replace(",", ".") + " Model final unggul tipis atas model tunggal terbaik, "
              "tetapi selisihnya tidak signifikan menurut bootstrap, sehingga keduanya dilaporkan setara. Keduanya jelas lebih "
              "baik dari baseline. Kolom terakhir memakai 100 ulasan yang dilabeli manusia.")
    gambar("S6_test_ci.png", "Macro-F1 test dengan selang kepercayaan 95%")
    gambar("S6_test_confusion.png", "Confusion matrix pada data test")

with tab_topik:
    tp = topik()
    st.dataframe(tp.rename(columns={"nama": "Topik", "kata_kunci": "Kata kunci", "n": "Ulasan", "pct_negatif": "% negatif",
                                    "pct_netral": "% netral", "pct_positif": "% positif"}).drop(columns="topic"),
                 hide_index=True, width="stretch")
    T.catatan(f"{len(tp)} topik NMF dari skenario S4, dihitung pada seluruh ulasan unik (train, val, dan test) dengan minimal "
              f"{C.MIN_WORDS_TOPIC} kata.")
    gambar("S4_sentimen_per_topik.png", "Komposisi sentimen pada setiap topik")
