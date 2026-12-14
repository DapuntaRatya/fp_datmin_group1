import altair as alt
import pandas as pd
import streamlit as st
from sklearn.metrics import f1_score

import common as C
import core
import tampilan as T

KOLOM_TEKS = ["content", "ulasan", "review", "text", "teks", "komentar"]
KOLOM_RATING = ["score", "rating", "bintang"]
KOLOM_TANGGAL = ["at", "tanggal", "date", "waktu"]
JUMLAH_AWAL, JUMLAH_MIN, LANGKAH = 100, 20, 20
BATAS_PER_JAM_HARI, BATAS_PER_HARI_HARI = 3, 90  # rentang (hari) yang menentukan satuan waktu grafik tren
N_CONTOH = 10
LEBAR_LABEL_TOPIK = 150  # piksel; label topik panjang dipotong agar batang tetap terbaca di ponsel
LEBAR_GRAFIK, LEBAR_BATANG_MIN, LEBAR_BATANG_MAKS = 700, 4, 28  # piksel, agar batang tren tidak terlalu tipis
TANPA_TOPIK = "Terlalu pendek untuk topik"

T.judul("Analisis batch dan scraping",
        "Analisis banyak ulasan sekaligus dari file CSV, atau ambil ulasan terbaru Gojek langsung dari Google Play.")


# Cache dipasang langsung pada fungsi inti agar perubahan kodenya otomatis membatalkan hasil lama.
ambil = st.cache_data(ttl=core.CACHE_SCRAPING_DETIK, show_spinner=False)(core.ambil_ulasan_play_store)


def tebak(kolom, calon):
    rendah = {k.lower(): k for k in kolom}
    return next((rendah[c] for c in calon if c in rendah), None)


sumber = st.segmented_control("Sumber ulasan", ["Ambil dari Google Play", "Unggah CSV"], default="Ambil dari Google Play")

if sumber == "Unggah CSV":
    berkas = st.file_uploader("File CSV dengan satu kolom berisi teks ulasan", type="csv")
    if berkas is None:
        st.info(f"Unggah file CSV. Kolom tanggal dan rating bintang bersifat opsional. Paling banyak {core.MAKS_BARIS_BATCH:,} baris "
                "pertama yang dianalisis.".replace(",", "."))
        st.stop()
    try:
        mentah = pd.read_csv(berkas)
    except (UnicodeDecodeError, pd.errors.ParserError) as e:
        st.error(f"File tidak bisa dibaca sebagai CSV ({e}). Simpan ulang sebagai CSV UTF-8 dengan pemisah koma.")
        st.stop()
    kolom = list(mentah.columns)
    k1, k2, k3 = st.columns(3)
    kol_teks = k1.selectbox("Kolom teks", kolom, index=kolom.index(tebak(kolom, KOLOM_TEKS) or kolom[0]))
    opsi = ["(tidak ada)"] + kolom
    kol_rating = k2.selectbox("Kolom rating 1 sampai 5", opsi, index=opsi.index(tebak(kolom, KOLOM_RATING) or "(tidak ada)"))
    kol_tanggal = k3.selectbox("Kolom tanggal", opsi, index=opsi.index(tebak(kolom, KOLOM_TANGGAL) or "(tidak ada)"))
    kol_rating = None if kol_rating == "(tidak ada)" else kol_rating
    kol_tanggal = None if kol_tanggal == "(tidak ada)" else kol_tanggal
    asal = berkas.name
else:
    with st.form("form_scraping", border=False):
        jumlah = st.number_input(f"Jumlah ulasan terbaru (maksimal {core.MAKS_SCRAPING})", JUMLAH_MIN, core.MAKS_SCRAPING,
                                 JUMLAH_AWAL, LANGKAH)
        diminta = st.form_submit_button("Ambil ulasan", type="primary")
    if diminta:
        with st.spinner("Mengambil ulasan dari Google Play"):
            try:
                st.session_state.scraping = ambil(int(jumlah))
            except Exception as e:  # pustaka scraper melempar berbagai jenis galat jaringan
                st.error("Ulasan tidak bisa diambil dari Google Play. Periksa koneksi internet, lalu coba lagi. "
                         f"Rincian: {type(e).__name__}: {e}")
                st.stop()
    if "scraping" not in st.session_state:
        st.info(f"Pilih jumlah ulasan, lalu Ambil ulasan. Hasilnya disimpan selama {core.CACHE_SCRAPING_DETIK // 60} menit.")
        st.stop()
    mentah = st.session_state.scraping
    if mentah.empty:
        st.warning("Google Play tidak mengembalikan ulasan. Coba lagi beberapa saat lagi.")
        st.stop()
    kol_teks, kol_rating, kol_tanggal = "content", "score", "at"
    asal = f"Google Play ({core.APP_ID_GOJEK})"

if len(mentah) > core.MAKS_BARIS_BATCH:
    st.warning(f"File berisi {len(mentah):,} baris. Hanya {core.MAKS_BARIS_BATCH:,} baris pertama yang dianalisis.".replace(",", "."))

with st.spinner("Memprediksi sentimen dan topik"):
    hasil = core.analisis_batch(mentah, kol_teks, T.model_sentimen(), T.model_topik())
if hasil.empty:
    st.warning(f"Kolom {kol_teks} tidak berisi teks. Pilih kolom lain.")
    st.stop()
hasil["Sentimen"] = hasil["sentimen"].map(T.NAMA_KELAS)
hasil["keyakinan"] = hasil[[f"p_{k}" for k in C.LABELS]].max(axis=1)

_, akhir_latih = T.rentang_latih()
ada_tanggal = kol_tanggal is not None and pd.to_datetime(hasil[kol_tanggal], errors="coerce").notna().any()
if ada_tanggal:
    hasil["waktu"] = pd.to_datetime(hasil[kol_tanggal], errors="coerce")
    hasil["setelah_data_latih"] = hasil["waktu"] > akhir_latih

# ---------------------------------------------------------------- ringkasan
porsi = hasil["sentimen"].value_counts(normalize=True).reindex(C.LABELS, fill_value=0)
pasangan = [("ulasan dianalisis", f"{len(hasil):,}".replace(",", "."))] + [(f"{T.NAMA_KELAS[k].lower()}", T.persen(porsi[k])) for k in C.LABELS]
if ada_tanggal:
    pasangan.append(("terbit setelah data latih", f"{int(hasil['setelah_data_latih'].sum()):,}".replace(",", ".")))
st.subheader(f"Hasil dari {asal}")
T.ringkas(pasangan)
if ada_tanggal and hasil["setelah_data_latih"].any():
    T.catatan(f"Data latih berakhir {T.tanggal(akhir_latih)}. Ulasan yang terbit sesudahnya belum pernah dilihat model, "
              "sehingga hasilnya menggambarkan kinerja model pada ulasan baru.")

# ---------------------------------------------------------------- sentimen per topik
st.subheader("Sentimen per topik")
bertopik = hasil[hasil["topik"] != TANPA_TOPIK]
if bertopik.empty:
    T.catatan(f"Tidak ada ulasan dengan minimal {C.MIN_WORDS_TOPIC} kata, jadi topik tidak bisa ditentukan.")
else:
    hitung = bertopik.groupby(["topik", "Sentimen"]).size().rename("jumlah").reset_index()
    urutan = (bertopik.assign(neg=bertopik["sentimen"] == "negatif").groupby("topik")["neg"].mean()
              .sort_values(ascending=False).index.tolist())
    batang = alt.Chart(hitung).mark_bar(height={"band": 0.62}).encode(
        y=alt.Y("topik:N", sort=urutan, title=None, axis=alt.Axis(labelLimit=LEBAR_LABEL_TOPIK)),
        x=alt.X("jumlah:Q", stack="normalize", title="Porsi ulasan", axis=alt.Axis(format="%")),
        color=alt.Color("Sentimen:N", scale=T.skala_kelas()),
        order=alt.Order("urut:Q"),
        tooltip=["topik", "Sentimen", "jumlah"],
    ).transform_calculate(urut="indexof(['Negatif','Netral','Positif'], datum.Sentimen)").properties(height=46 * len(urutan) + 40)
    st.altair_chart(T.grafik(batang), width="stretch")
    n_pendek = int((hasil["topik"] == TANPA_TOPIK).sum())
    T.catatan(f"Topik diurutkan dari porsi negatif terbesar. {n_pendek} ulasan dengan kurang dari {C.MIN_WORDS_TOPIC} kata "
              "tidak diberi topik.")

# ---------------------------------------------------------------- tren
if ada_tanggal:
    st.subheader("Sentimen per waktu")
    rentang = (hasil["waktu"].max() - hasil["waktu"].min()).days
    satuan, format_waktu, nama_satuan = (("h", "%d-%m %H.00", "jam") if rentang < BATAS_PER_JAM_HARI
                                         else ("D", "%d-%m-%Y", "hari") if rentang < BATAS_PER_HARI_HARI else ("MS", "%m-%Y", "bulan"))
    tren = (hasil.dropna(subset=["waktu"]).assign(periode=lambda d: d["waktu"].dt.floor(satuan) if satuan != "MS"
                                                    else d["waktu"].dt.to_period("M").dt.start_time)
            .groupby(["periode", "Sentimen"]).size().rename("jumlah").reset_index())
    lebar = max(LEBAR_BATANG_MIN, min(LEBAR_BATANG_MAKS, LEBAR_GRAFIK // max(1, tren["periode"].nunique())))
    garis = alt.Chart(tren).mark_bar(size=lebar).encode(
        x=alt.X("periode:T", title=f"Waktu terbit (per {nama_satuan})", axis=alt.Axis(format=format_waktu, labelAngle=0)),
        y=alt.Y("jumlah:Q", title="Jumlah ulasan"),
        color=alt.Color("Sentimen:N", scale=T.skala_kelas()),
        order=alt.Order("urut:Q"),
        tooltip=[alt.Tooltip("periode:T", format=format_waktu, title="Periode"), "Sentimen", "jumlah"],
    ).transform_calculate(urut="indexof(['Negatif','Netral','Positif'], datum.Sentimen)").properties(height=260)
    st.altair_chart(T.grafik(garis), width="stretch")

# ---------------------------------------------------------------- kesesuaian dengan rating
if kol_rating is not None:
    rating = pd.to_numeric(hasil[kol_rating], errors="coerce")
    label_rating = core.label_rating(rating.where(rating.isin(list(C.SCORE_TO_LABEL))))
    ada = label_rating.notna()
    if ada.any():
        st.subheader("Kesesuaian dengan rating bintang")
        f1 = f1_score(label_rating[ada], hasil.loc[ada, "sentimen"], labels=C.LABELS, average="macro", zero_division=0)
        sama = (label_rating[ada] == hasil.loc[ada, "sentimen"]).mean()
        T.ringkas([("macro-F1 terhadap label rating", T.angka(f1, 4)), ("prediksi sama dengan label rating", T.persen(sama))])
        silang = pd.crosstab(label_rating[ada].map(T.NAMA_KELAS).rename("Label dari rating"),
                             hasil.loc[ada, "Sentimen"].rename("Prediksi model")).reindex(
            index=list(T.NAMA_KELAS.values()), columns=list(T.NAMA_KELAS.values()), fill_value=0)
        st.dataframe(silang, width="content")
        T.catatan("Angka ini informasi tambahan, bukan evaluasi resmi. Label dari rating berisik: skenario S1 menemukan "
                  "rating sering tidak sejalan dengan isi ulasan, terutama rating 3. Bintang 1 dan 2 dianggap negatif, "
                  "3 netral, 4 dan 5 positif, sama dengan pelabelan data latih.")

# ---------------------------------------------------------------- contoh ulasan
st.subheader("Contoh ulasan")
f1_, f2_ = st.columns(2)
pilih_topik = f1_.selectbox("Topik", ["Semua topik"] + sorted(hasil["topik"].unique()))
pilih_sentimen = f2_.selectbox("Sentimen", ["Semua sentimen"] + list(T.NAMA_KELAS.values()))
contoh = hasil
if pilih_topik != "Semua topik":
    contoh = contoh[contoh["topik"] == pilih_topik]
if pilih_sentimen != "Semua sentimen":
    contoh = contoh[contoh["Sentimen"] == pilih_sentimen]
kolom_tampil = [kol_teks, "Sentimen", "keyakinan", "topik"] + ([kol_rating] if kol_rating else [])
if contoh.empty:
    T.catatan("Tidak ada ulasan untuk pilihan ini. Ganti topik atau sentimen.")
else:
    st.dataframe(contoh.sort_values("keyakinan", ascending=False)[kolom_tampil].head(N_CONTOH), hide_index=True,
                 width="stretch",
                 column_config={kol_teks: st.column_config.TextColumn("Ulasan", width="large"),
                                "keyakinan": st.column_config.NumberColumn("Keyakinan", format="%.2f"),
                                "topik": "Topik", "score": "Rating"})
    T.catatan(f"Menampilkan {min(N_CONTOH, len(contoh))} dari {len(contoh)} ulasan, diurutkan dari keyakinan tertinggi.")

unduh = hasil.drop(columns=["Sentimen"])
st.download_button("Unduh hasil (CSV)", unduh.to_csv(index=False).encode("utf-8"), "hasil_analisis_ulasan.csv", "text/csv")
