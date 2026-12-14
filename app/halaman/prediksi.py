import streamlit as st

import common as C
import core
import tampilan as T

CONTOH = {
    "Driver ramah, aplikasi error": "drivernya ramah tapi aplikasinya sering error pas mau bayar pakai gopay",
    "Saldo GoPay hilang": "saldo gopay saya hilang setelah update, sudah lapor ke cs tapi belum ada jawaban",
    "Biasa saja": "biasa aja sih, kadang lancar kadang lemot, ongkir juga lumayan",
    "Puas": "mantap, drivernya cepat sampai dan sopan, sangat membantu buat ke kantor",
}

T.judul("Prediksi sentimen dan topik",
        "Tempel satu ulasan aplikasi Gojek. Model menentukan sentimennya, menandai kata yang paling berpengaruh, "
        "dan mencari topik keluhan atau pujian yang paling dekat.")

if "ulasan" not in st.session_state:
    st.session_state.ulasan = next(iter(CONTOH.values()))


def pakai_contoh():
    pilihan = st.session_state.contoh
    if pilihan:
        st.session_state.ulasan = CONTOH[pilihan]


st.pills("Coba contoh", list(CONTOH), key="contoh", on_change=pakai_contoh)
with st.form("form_prediksi", border=False):
    st.text_area("Ulasan", key="ulasan", height=110, max_chars=2000, placeholder="Contoh: drivernya lama banget datangnya")
    st.form_submit_button("Analisis ulasan", type="primary")

teks = st.session_state.ulasan.strip()
if not teks:
    st.info("Tulis atau tempel sebuah ulasan, lalu pilih Analisis ulasan.")
    st.stop()

sentimen, topik = T.model_sentimen(), T.model_topik()
tahap = core.tahapan_preprocessing(teks, sentimen)
if not tahap["untuk_sentimen"]:
    st.warning("Ulasan ini tidak berisi huruf yang bisa dibaca model. Tulis ulasan dalam kalimat biasa.")
    st.stop()

label, proba = core.prediksi_sentimen([teks], sentimen)
id_topik, _, _ = core.prediksi_topik([teks], topik)

st.subheader("Yang dibaca model")
T.bacaan(core.kontribusi_kata(tahap["untuk_sentimen"], sentimen))
T.vonis(label[0], proba[0], sentimen["labels"])

t = int(id_topik[0])
if t >= 0:
    T.topik(topik["names"][t], topik["kata_kunci"][t])
elif len(teks.split()) < C.MIN_WORDS_TOPIC:
    T.topik(None, alasan=f"Ulasan terlalu pendek. Topik hanya ditentukan untuk ulasan dengan minimal {C.MIN_WORDS_TOPIC} kata, "
                         "sama seperti korpus analisis topik.")
else:
    T.topik(None, alasan="Tidak ada kata dalam ulasan ini yang dikenal model topik.")

with st.expander("Tahapan preprocessing"):
    st.table({
        "Tahap": ["1. Teks asli", "2. Dibersihkan", "3. Masukan model sentimen", "4. Masukan model topik"],
        "Hasil": [teks, tahap["bersih"], tahap["untuk_sentimen"], tahap["untuk_topik"] or "(kosong)"],
        "Yang dilakukan": ["", "huruf kecil; URL, angka, tanda baca, dan huruf berulang dibuang",
                           "kata tidak baku dinormalisasi dengan kamus slang", "normalisasi, stopword dibuang, lalu stemming"],
    })

T.catatan(f"Sentimen diprediksi oleh {core.NAMA_MODEL} dengan bobot NB {T.angka(sentimen['bobot']['nb'], 1)} dan "
          f"LR {T.angka(sentimen['bobot']['lr'], 1)}. Garis bawah dihitung dari komponen Logistic Regression, yaitu nilai TF-IDF "
          "kata dikali koefisien kelasnya, sehingga menjadi gambaran pengaruh kata dan bukan penjelasan lengkap model. "
          f"Topik berasal dari model NMF dengan {len(topik['names'])} topik pada skenario S4.")
