"""Aplikasi analisis ulasan Gojek. Jalankan dari akar repo: streamlit run app/streamlit_app.py"""
import streamlit as st

import core
import tampilan as T

st.set_page_config(page_title="Analisis Ulasan Gojek", layout="wide")
T.pasang_gaya()


halaman = st.navigation([
    st.Page("halaman/prediksi.py", title="Prediksi ulasan", default=True),
    st.Page("halaman/batch.py", title="Analisis batch dan scraping"),
    st.Page("halaman/eksperimen.py", title="Hasil eksperimen"),
])

awal, akhir = T.rentang_latih()
with st.sidebar:
    st.html(f'<div class="sisi-judul">Analisis Ulasan Gojek</div><div class="sisi-info">Model: {core.NAMA_MODEL}.<br>'
            f'Dilatih dengan ulasan Gojek di Google Play dari {T.bulan(awal)} sampai {T.bulan(akhir)}.</div>')

halaman.run()
