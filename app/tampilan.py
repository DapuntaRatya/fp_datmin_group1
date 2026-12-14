"""Gaya visual, format angka, dan potongan HTML yang dipakai semua halaman."""
import html

import altair as alt
import streamlit as st

import core

TINTA = "#18222F"
KERTAS = "#F5F7F6"
GARIS = "#D9DEDC"
REDUP = "#5B6573"
WARNA_KELAS = {"negatif": "#B4372E", "netral": "#7A8290", "positif": "#1E7F4F"}
NAMA_KELAS = {"negatif": "Negatif", "netral": "Netral", "positif": "Positif"}
FONT = "Plus Jakarta Sans"
JEDA_KATA_MS = 35        # jeda kemunculan antarkata saat hasil ditampilkan
MAKS_KATA_BERJEDA = 40   # kata setelah ini muncul bersamaan agar ulasan panjang tidak menunggu lama
JEDA_BATANG_MS = 120
ALFA_MIN, ALFA_MAKS = 0x55, 0xFF  # ketebalan warna garis bawah untuk kata lemah sampai terkuat

CSS = f"""
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
:root {{
  --tinta: {TINTA}; --kertas: {KERTAS}; --garis: {GARIS}; --redup: {REDUP};
  --neg: {WARNA_KELAS['negatif']}; --net: {WARNA_KELAS['netral']}; --pos: {WARNA_KELAS['positif']};
}}
html, body, [class*="st-"]:not([data-testid="stIconMaterial"]), .stMarkdown, .stTextArea textarea, button, input, select {{
  font-family: '{FONT}', system-ui, sans-serif;
}}
[data-testid="stIconMaterial"] {{ font-family: "Material Symbols Rounded" !important; }}
.block-container {{ max-width: 1080px; padding-top: 2.5rem; }}
h1 {{ font-weight: 800; letter-spacing: -0.02em; line-height: 1.1; color: var(--tinta); }}
h2, h3 {{ font-weight: 700; letter-spacing: -0.01em; color: var(--tinta); }}
.pengantar {{ color: var(--redup); font-size: 1.05rem; line-height: 1.6; max-width: 62ch; margin: -0.4rem 0 1.4rem; }}
.catatan {{ color: var(--redup); font-size: 0.86rem; line-height: 1.55; max-width: 70ch; }}
.angka {{ font-variant-numeric: tabular-nums; }}

/* Bacaan ulasan: elemen utama halaman prediksi */
.bacaan {{ font-size: clamp(1.35rem, 1.05rem + 1.3vw, 2.05rem); line-height: 1.75; font-weight: 600;
  color: var(--tinta); letter-spacing: -0.01em; margin: 0.4rem 0 0.6rem; max-width: 40ch; overflow-wrap: anywhere; }}
.kata {{ display: inline-block; margin-right: 0.28em; animation: muncul 0.45s ease-out both;
  animation-delay: calc(var(--i) * {JEDA_KATA_MS}ms); }}
.kata.berarti {{ text-decoration: underline; text-decoration-thickness: 0.15em; text-underline-offset: 0.24em; }}
.kata.diam {{ color: #8C95A1; font-weight: 500; }}
.legenda {{ display: flex; flex-wrap: wrap; gap: 0.4rem 1.2rem; color: var(--redup); font-size: 0.85rem; margin-bottom: 2rem; }}
.legenda .garis::before {{ content: ""; display: inline-block; width: 1.4em; height: 0.18em; margin-right: 0.45em;
  vertical-align: middle; background: var(--c); }}

.vonis {{ display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1.25fr); gap: 2.5rem; align-items: start;
  border-top: 2px solid var(--tinta); padding-top: 1.2rem; }}
.vonis .kelas {{ font-size: clamp(2.2rem, 1.6rem + 2.4vw, 3.4rem); font-weight: 800; letter-spacing: -0.03em; line-height: 1; }}
.vonis .sub {{ color: var(--redup); margin-top: 0.5rem; font-size: 0.95rem; }}
.batang {{ display: grid; grid-template-columns: 4.6rem minmax(0, 1fr) 3.2rem; align-items: center; gap: 0.75rem; margin: 0.35rem 0; font-size: 0.95rem; }}
.batang .jalur {{ height: 0.7rem; background: #E7EBE9; border-radius: 2px; overflow: hidden; }}
.batang .isi {{ height: 100%; width: var(--w); background: var(--c); transform-origin: left;
  animation: tumbuh 0.7s cubic-bezier(.2,.7,.2,1) both; animation-delay: var(--d); }}
.batang .nilai {{ text-align: right; font-variant-numeric: tabular-nums; }}

.topik {{ margin-top: 2rem; padding: 1rem 0 0; border-top: 1px solid var(--garis); }}
.topik .nama {{ font-size: 1.25rem; font-weight: 700; color: var(--tinta); }}
.topik .kunci {{ color: var(--redup); font-size: 0.92rem; margin-top: 0.25rem; }}

.ringkas {{ display: flex; flex-wrap: wrap; gap: 0.5rem 2.2rem; margin: 0.6rem 0 1.4rem; }}
.ringkas div {{ font-size: 0.9rem; color: var(--redup); }}
.ringkas b {{ display: block; font-size: 1.6rem; color: var(--tinta); font-weight: 700; font-variant-numeric: tabular-nums; }}

section[data-testid="stSidebar"] {{ background: #EDF1EF; border-right: 1px solid var(--garis); }}
[data-testid="stSidebarContent"] {{ display: flex; flex-direction: column; }}
[data-testid="stSidebarHeader"] {{ order: -2; }}
[data-testid="stSidebarUserContent"] {{ order: -1; padding-bottom: 0.5rem; }}
.sisi-judul {{ font-weight: 800; font-size: 1.15rem; color: var(--tinta); letter-spacing: -0.01em; }}
.sisi-info {{ color: var(--redup); font-size: 0.82rem; line-height: 1.55; margin-top: 0.4rem; }}
.stButton button[kind="primary"], .stFormSubmitButton button {{ background: var(--tinta); border-color: var(--tinta); font-weight: 600; }}
.stButton button[kind="primary"]:hover, .stFormSubmitButton button:hover {{ background: #2A3748; border-color: #2A3748; }}
button:focus-visible, textarea:focus-visible, input:focus-visible, a:focus-visible {{ outline: 3px solid #2457C5 !important; outline-offset: 2px; }}

@keyframes muncul {{ from {{ opacity: 0; transform: translateY(0.3em); }} to {{ opacity: 1; transform: none; }} }}
@keyframes tumbuh {{ from {{ transform: scaleX(0); }} to {{ transform: scaleX(1); }} }}
@media (max-width: 640px) {{
  .block-container {{ padding: 1.5rem 1rem 3rem; }}
  .vonis {{ grid-template-columns: 1fr; gap: 1.4rem; }}
  .bacaan {{ line-height: 1.65; }}
}}
@media (prefers-reduced-motion: reduce) {{ .kata, .batang .isi {{ animation: none !important; }} }}
"""


BULAN = ["Januari", "Februari", "Maret", "April", "Mei", "Juni", "Juli", "Agustus", "September", "Oktober", "November", "Desember"]

model_sentimen = st.cache_resource(show_spinner="Memuat model sentimen")(core.muat_sentimen)
model_topik = st.cache_resource(show_spinner="Memuat model topik")(core.muat_topik)
rentang_latih = st.cache_data(show_spinner=False)(core.rentang_data_latih)


def bulan(ts):
    return f"{BULAN[ts.month - 1]} {ts.year}"


def tanggal(ts):
    return f"{ts.day} {bulan(ts)}"


def pasang_gaya():
    st.html(f"<style>{CSS}</style>")


def angka(x, desimal=2):
    """Format desimal Indonesia: koma sebagai pemisah desimal."""
    return f"{x:,.{desimal}f}".replace(",", "_").replace(".", ",").replace("_", ".")


def persen(x, desimal=1):
    return f"{angka(x * 100, desimal)}%"


def judul(teks, pengantar=None):
    st.title(teks)
    if pengantar:
        st.html(f'<p class="pengantar">{pengantar}</p>')


def catatan(teks):
    st.html(f'<p class="catatan">{teks}</p>')


def bacaan(kontribusi):
    """Ulasan yang dibaca model; tiap kata digarisbawahi dengan warna kelas yang paling ia dorong."""
    potongan = []
    for i, (kata, kelas, kekuatan) in enumerate(kontribusi):
        jeda = min(i, MAKS_KATA_BERJEDA)
        if kelas is None:
            potongan.append(f'<span class="kata diam" style="--i:{jeda}">{html.escape(kata)}</span>')
            continue
        alfa = round(ALFA_MIN + (ALFA_MAKS - ALFA_MIN) * kekuatan)
        warna = f"{WARNA_KELAS[kelas]}{alfa:02x}"
        potongan.append(f'<span class="kata berarti" style="--i:{jeda};text-decoration-color:{warna}" '
                        f'title="Mendorong ke {NAMA_KELAS[kelas].lower()}">{html.escape(kata)}</span>')
    legenda = "".join(f'<span class="garis" style="--c:{WARNA_KELAS[k]}">mendorong ke {NAMA_KELAS[k].lower()}</span>' for k in WARNA_KELAS)
    st.html(f'<p class="bacaan" aria-label="Ulasan yang dibaca model">{"".join(potongan)}</p><div class="legenda">{legenda}'
            f'<span>kata abu-abu tidak berpengaruh atau tidak dikenal model</span></div>')


def vonis(label, proba, labels):
    batang = "".join(
        f'<div class="batang"><span>{NAMA_KELAS[k]}</span><div class="jalur"><div class="isi" style="--w:{p * 100:.1f}%;'
        f'--c:{WARNA_KELAS[k]};--d:{i * JEDA_BATANG_MS}ms"></div></div><span class="nilai">{angka(p)}</span></div>'
        for i, (k, p) in enumerate(zip(labels, proba)))
    keyakinan = max(proba)
    st.html(f'<div class="vonis"><div><div class="kelas" style="color:{WARNA_KELAS[label]}">{NAMA_KELAS[label]}</div>'
            f'<div class="sub">Keyakinan model {angka(keyakinan)}, yaitu probabilitas kelas tertinggi.</div></div>'
            f'<div role="img" aria-label="Probabilitas tiap kelas">{batang}</div></div>')


def topik(nama, kata_kunci=None, alasan=None):
    if nama is None:
        st.html(f'<div class="topik"><div class="kunci">Topik terdekat</div><div class="nama">Belum bisa ditentukan</div>'
                f'<div class="kunci">{alasan}</div></div>')
        return
    st.html(f'<div class="topik"><div class="kunci">Topik terdekat</div><div class="nama">{html.escape(nama)}</div>'
            f'<div class="kunci">Kata kunci topik: {html.escape(kata_kunci)}</div></div>')


def ringkas(pasangan):
    isi = "".join(f"<div><b>{nilai}</b>{label}</div>" for label, nilai in pasangan)
    st.html(f'<div class="ringkas">{isi}</div>')


def skala_kelas():
    return alt.Scale(domain=[NAMA_KELAS[k] for k in WARNA_KELAS], range=list(WARNA_KELAS.values()))


def grafik(chart):
    """Gaya Altair yang seragam untuk semua grafik."""
    return (chart.configure(font=FONT).configure_view(stroke=None)
            .configure_axis(labelColor=REDUP, titleColor=REDUP, gridColor="#E7EBE9", domainColor=GARIS, labelFontSize=12,
                            titleFontSize=12, titleFontWeight=500)
            .configure_legend(labelColor=TINTA, titleColor=REDUP, orient="top", title=None, labelFontSize=12))
