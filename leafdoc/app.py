# -*- coding: utf-8 -*-
"""Cek Daun: pengenal penyakit daun dengan aturan terima, tinjau, tolak.
Final Project Pembelajaran Mesin, Informatika (Sains Data), Universitas Muhammadiyah Malang."""
import base64, hashlib, html, io, json, os, time
from urllib.parse import quote
import altair as alt
import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

import info_kelas as K
import latar
import model as M

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.environ.get('LEAF_RES', os.path.join(HERE, 'results'))
AS = os.path.join(HERE, 'assets')

# ---------------------------------------------------------------- palet
INK, G1, G2, LINE, PAPER = '#14302B', '#4F6560', '#A7B8B1', '#DCE7DF', '#FBF8EF'
BL, AC, GR, YL = '#12805C', '#FF6B57', '#7BC043', '#F4D03F'
ZC = {'ok': '#2E8B4A', 'review': '#D08A0F', 'reject': '#D64541'}
ZS = {'ok': '#EAF7EC', 'review': '#FFF4D6', 'reject': '#FDE9E7'}
ZL = {'ok': 'Zona OK', 'review': 'Zona tinjau', 'reject': 'Zona tolak'}
SC = {'s1': 'S1 Asli', 's3': 'S3 + latar', 's4': 'S4 + adaptasi'}
BANDS = {'sky': '#E3F5D3', 'white': '#FBF8EF', 'mint': '#D9F0E6', 'night': '#0F2F2A', 'sand': '#FFE9C9'}
NAV = ['Periksa', 'Cara kerja', 'Uji coba', 'Evaluasi', 'Tentang']

st.set_page_config(page_title='Cek Daun', page_icon='🍃', layout='wide', initial_sidebar_state='collapsed')


def svg_uri(svg):
    return 'data:image/svg+xml;utf8,' + quote(svg, safe='')


def wave_uri(color):
    return svg_uri(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1440 80" preserveAspectRatio="none"><path d="M0 80 L1440 6 L1440 80 Z" fill="{color}"/></svg>')


def scatter_uri():
    """Daun, titik, dan awan kecil sebagai latar hero."""
    leaf = '<path d="M0 -14 C12 -8 14 8 0 16 C-14 8 -12 -8 0 -14Z" fill="#8AD35F" opacity=".55"/><path d="M0 -10 L0 12" stroke="#fff" stroke-width="1.6" opacity=".7"/>'
    pts = [(70, 90, 20), (210, 40, -30), (340, 150, 40), (520, 60, 10), (700, 120, -20), (860, 50, 35), (1010, 140, -35), (1130, 70, 15),
           (130, 300, -10), (300, 380, 30), (470, 330, -40), (640, 420, 20), (800, 350, -15), (990, 410, 45), (1120, 330, -25), (60, 480, 25),
           (230, 540, -35), (560, 520, 10), (900, 530, -20), (1150, 520, 30)]
    g = ''.join(f'<g transform="translate({x} {y}) rotate({r}) scale(.9)">{leaf}</g>' for x, y, r in pts)
    dots = ''.join(f'<circle cx="{x}" cy="{y}" r="{r}" fill="#fff" opacity=".8"/>' for x, y, r in [(150, 190, 4), (420, 220, 3), (760, 230, 5), (1060, 220, 4), (980, 300, 3), (380, 470, 4), (700, 560, 3)])
    cloud = lambda x, y, s: f'<g transform="translate({x} {y}) scale({s})" fill="#fff" opacity=".9"><ellipse cx="0" cy="0" rx="46" ry="22"/><ellipse cx="-26" cy="8" rx="34" ry="18"/><ellipse cx="30" cy="8" rx="38" ry="18"/><ellipse cx="6" cy="-14" rx="26" ry="20"/></g>'
    return svg_uri(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 600" preserveAspectRatio="xMidYMid slice">{cloud(120, 120, 1.1)}{cloud(1080, 90, 1.3)}{cloud(1010, 470, .9)}{g}{dots}</svg>')


CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=Sora:wght@600;700;800&display=swap');
html, body, .stApp, [data-testid="stAppViewContainer"], button, input, textarea, select { font-family:'Plus Jakarta Sans', system-ui, sans-serif !important; }
.h1, .h2, .brand, .vd-name, .vd-conf, .big, .zc h4, h1, h2, h3, h4 { font-family:'Sora', 'Plus Jakarta Sans', system-ui, sans-serif !important; }
.stApp { background:__PAPER__; color:__INK__; overflow-x:hidden; }
[data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stDecoration"], #MainMenu, footer { display:none !important; }
[data-testid="stMainBlockContainer"] { max-width:none !important; padding:0 !important; }
[data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] { gap:0; }
p, li { line-height:1.6; font-weight:600; }
h1,h2,h3,h4 { color:__INK__; font-weight:800; letter-spacing:-.01em; }
/* pita warna penuh lebar */
[class*="st-key-b_"] { position:relative; padding:2.4rem max(1.25rem, calc((100% - 1120px)/2)) 5.6rem; }
[class*="st-key-b_"][class*="_none_"] { padding-bottom:2.6rem; }
__BANDS__
[class*="st-key-b_sky_"] { background-image:radial-gradient(circle at 88% 8%, rgba(182,224,74,.55) 0, transparent 38%), radial-gradient(circle at 6% 92%, rgba(93,187,149,.35) 0, transparent 40%); }
/* bilah atas */
.st-key-topbar { background:rgba(251,248,239,.82); backdrop-filter:blur(12px); padding:.6rem max(1.25rem, calc((100% - 1120px)/2)); border-bottom:1px solid __LINE__; position:sticky; top:0; z-index:60; }
.brand { display:flex; align-items:center; gap:.55rem; font-weight:800; font-size:28px; letter-spacing:-.02em; line-height:1; }
.brand b { color:#12805C; } .brand i { font-style:normal; color:__AC__; }
.st-key-topbar [data-testid^="stBaseButton-segmented_control"] { font-size:13px !important; letter-spacing:.04em; text-transform:uppercase; padding:.4rem .95rem !important; }
.st-key-topbar [data-testid="stBaseButton-segmented_controlActive"] { background:__BL__ !important; color:#fff !important; border-color:__BL__ !important; box-shadow:0 6px 14px rgba(18,128,92,.35) !important; }
.st-key-topbar [data-testid="stBaseButton-segmented_controlActive"] p { color:#fff !important; }
.st-key-nav { display:flex; justify-content:flex-end; }
/* teks */
.eyebrow { display:inline-block; background:rgba(255,255,255,.75); border:1px solid rgba(20,48,43,.12); border-radius:999px; padding:.2rem .85rem; font-size:12.5px; font-weight:800; letter-spacing:.06em; text-transform:uppercase; color:__G1__; margin-bottom:1rem; }
.h1 { font-size:clamp(34px,4.6vw,54px); line-height:1.07; font-weight:800; letter-spacing:-.02em; margin:0 0 .9rem 0; color:__INK__; }
.h1 em { font-style:normal; color:__AC__; }
.h2 { font-size:clamp(28px,3.4vw,40px); line-height:1.12; font-weight:800; letter-spacing:-.015em; margin:0 0 .8rem 0; }
.lede { font-size:19px; color:__G1__; max-width:36em; margin:0 0 1.4rem 0; }
.label { font-size:13px; font-weight:800; letter-spacing:.06em; text-transform:uppercase; color:__G1__; margin:0 0 .55rem 0; }
.small { font-size:14.5px; color:__G1__; }
.rule { border:0; border-top:2px solid __LINE__; margin:1.6rem 0; }
.note { background:#F1FAF4; border:1px solid __LINE__; border-radius:18px; padding:.8rem 1.1rem; color:__G1__; font-size:15.5px; margin:1rem 0; }
.card { background:#fff; border:1px solid __LINE__; border-radius:28px; padding:1.3rem 1.5rem; box-shadow:0 16px 36px rgba(20,48,43,.10); }
.pill { display:inline-block; border-radius:999px; padding:.15rem .75rem; font-weight:800; font-size:13px; background:#fff; border:2px solid __LINE__; }
/* pemindai */
.scan { max-width:430px; margin:0 auto; }
.scan-frame { border-radius:40px; box-shadow:0 30px 60px rgba(15,47,42,.28); transform:rotate(-2deg); }
.scan-frame svg { width:100%; height:auto; display:block; }
.scan-chip { display:flex; flex-wrap:wrap; align-items:center; gap:.2rem .6rem; background:#fff; border-radius:22px; padding:.75rem 1.1rem; margin:-1.4rem 0 0 1.2rem; position:relative; box-shadow:0 14px 30px rgba(15,47,42,.16); border-left:7px solid var(--c); }
.scan-chip i { width:11px; height:11px; border-radius:50%; background:var(--c); box-shadow:0 0 0 5px color-mix(in srgb, var(--c) 22%, transparent); }
.scan-chip b { font-size:15px; font-weight:800; color:var(--c); letter-spacing:.02em; }
.scan-chip span { flex-basis:100%; font-size:14.5px; font-weight:600; color:__G1__; line-height:1.35; }
/* kotak input */
.st-key-inbox { background:#fff; border:1px solid #fff; border-radius:30px; padding:1.2rem 1.4rem 1.4rem; box-shadow:0 24px 50px rgba(18,128,92,.18); }
/* chip dan tombol */
[data-testid="stButtonGroup"] { gap:.5rem; flex-wrap:wrap; }
[data-testid^="stBaseButton-segmented_control"] { border-radius:999px !important; border:1px solid __LINE__ !important; background:#fff !important; color:__INK__ !important; font-weight:700 !important; padding:.35rem 1rem !important; box-shadow:0 2px 6px rgba(20,48,43,.06); min-height:2.5rem; }
[data-testid^="stBaseButton-segmented_control"] p { font-weight:800 !important; }
[data-testid="stBaseButton-segmented_controlActive"] { background:#DDF3E8 !important; border-color:__BL__ !important; color:#0B5E43 !important; box-shadow:none !important; }
.stButton > button, .stDownloadButton > button { border-radius:999px; border:0; background:linear-gradient(135deg,#12805C,#2BAA7B); color:#fff; font-weight:700; padding:.5rem 1.4rem; box-shadow:0 8px 18px rgba(18,128,92,.30); transition:transform .12s, box-shadow .12s; }
.stButton > button p, .stDownloadButton > button p { color:#fff !important; font-weight:700; }
.stButton > button:hover, .stDownloadButton > button:hover { transform:translateY(-2px); color:#fff; border:0; box-shadow:0 12px 24px rgba(18,128,92,.38); }
.stButton > button:active { transform:translateY(1px); }
[data-testid="stFileUploader"] section { background:#F1FAF4; border:2px dashed #5DBB95; border-radius:22px; }
[data-testid="stFileUploader"] section button { border-radius:999px; font-weight:800; }
[data-testid="stImage"] img { border-radius:20px; }
[data-testid="stExpander"] { border:1px solid __LINE__; border-radius:20px; background:#fff; }
[data-testid="stExpander"] summary p { font-weight:800; }
[data-testid="stAlert"] { border-radius:18px; }
[data-testid="stDataFrame"] { border-radius:16px; overflow:hidden; }
/* keputusan */
.vd { background:var(--zs); border:2px solid var(--zc); border-radius:28px; padding:1.3rem 1.5rem 1.3rem; box-shadow:0 16px 36px rgba(20,48,43,.10); }
.vd-top { display:flex; justify-content:space-between; align-items:center; }
.vd-tag { display:inline-flex; align-items:center; gap:.45rem; background:var(--zc); color:#fff; border-radius:999px; padding:.2rem .85rem .2rem .5rem; font-size:13px; font-weight:800; letter-spacing:.05em; text-transform:uppercase; }
.vd-tag svg { width:20px; height:20px; }
.vd-conf { font-size:42px; font-weight:800; letter-spacing:-.03em; font-variant-numeric:tabular-nums; line-height:1; color:var(--zc); }
.vd-name { font-size:30px; font-weight:800; letter-spacing:-.02em; margin:.5rem 0 1.1rem 0; line-height:1.1; }
.meter { position:relative; display:flex; height:14px; border-radius:999px; overflow:visible; background:#fff; border:2px solid #fff; }
.meter .seg { height:100%; }
.meter .rj { background:#F2A9A3; border-radius:999px 0 0 999px; } .meter .rv { background:#F6D77E; } .meter .ok { background:#9FD7AA; border-radius:0 999px 999px 0; }
.meter .dot { position:absolute; top:-7px; width:8px; height:28px; background:__INK__; transform:translateX(-4px); border-radius:6px; border:2px solid #fff; box-sizing:content-box; }
.meter-l { position:relative; height:24px; font-size:12.5px; font-weight:800; color:__G1__; font-variant-numeric:tabular-nums; margin-top:.5rem; }
.meter-l span { position:absolute; transform:translateX(-50%); white-space:nowrap; }
.vd-adv { margin:.7rem 0 0 0; font-size:16.5px; font-weight:700; }
.vd-stat { margin:.5rem 0 0 0; font-size:14px; color:__G1__; }
/* kualitas foto */
.q { display:grid; grid-template-columns:1fr; gap:.4rem; margin-top:.4rem; }
.q div.r { display:flex; justify-content:space-between; align-items:center; gap:1rem; padding:.5rem .9rem; background:#fff; border:2px solid __LINE__; border-radius:14px; font-size:14.5px; }
.q .k { font-weight:800; } .q .v { color:__G1__; text-align:right; font-weight:700; }
.q .bad { border-color:#F2B8B3; background:#FFF6F5; } .q .bad .v { color:__ZR__; font-weight:800; } .q .good .v { color:__ZO__; }
/* angka besar */
.big { font-size:46px; font-weight:800; letter-spacing:-.03em; line-height:1; font-variant-numeric:tabular-nums; color:__BL__; }
.big.ac { color:__AC__; }
.bigl { font-size:14.5px; color:__G1__; margin-top:.35rem; font-weight:700; }
/* tabel tukar latar */
.sw { display:grid; grid-template-columns:96px repeat(7, minmax(0,1fr)); gap:8px; align-items:stretch; font-size:12.5px; }
.sw .h { font-weight:800; color:__G1__; align-self:center; }
.sw img { width:100%; border-radius:12px; display:block; }
.sw .c { padding:.4rem .5rem; background:#fff; border:2px solid __LINE__; border-left:6px solid var(--zc); border-radius:12px; line-height:1.25; font-variant-numeric:tabular-nums; }
.sw .c b { display:block; font-size:12.5px; }
.sw .cap { text-align:center; color:__G1__; font-size:12px; font-weight:700; }
/* galeri */
.gc { font-size:13.5px; line-height:1.35; margin:.35rem 0 1rem 0; font-weight:700; }
.gc b { font-weight:800; } .gc .m { color:__G1__; }
/* kartu zona */
.zc { background:#fff; border:1px solid __LINE__; border-top:6px solid var(--zc); border-radius:24px; padding:1.2rem 1.3rem; box-shadow:0 16px 36px rgba(20,48,43,.10); height:100%; }
.zc .ic { width:54px; height:54px; border-radius:18px; background:var(--zs); display:flex; align-items:center; justify-content:center; margin-bottom:.7rem; }
.zc .ic svg { width:32px; height:32px; }
.zc h4 { margin:0 0 .3rem 0; font-size:21px; color:var(--zc); }
.zc p { margin:0; font-size:15.5px; color:__G1__; }
.zc .th { font-size:13px; font-weight:800; letter-spacing:.05em; text-transform:uppercase; color:__INK__; margin-bottom:.4rem; }
.zrow { display:grid; grid-template-columns:repeat(3, minmax(0,1fr)); gap:1.2rem; }
@media (max-width:760px) { .zrow { grid-template-columns:1fr; } .sw { min-width:820px; } }
/* cara kerja */
.pair { display:grid; grid-template-columns:1fr 1fr; gap:1rem; }
.polar { background:#fff; border:1px solid __LINE__; border-radius:22px; padding:.6rem .6rem .8rem; box-shadow:0 10px 24px rgba(20,48,43,.08); text-align:center; }
.polar img { width:100%; aspect-ratio:1/1; object-fit:cover; border-radius:14px; display:block; }
.polar span { display:block; font-weight:800; margin-top:.5rem; font-size:14.5px; }
.polar small { color:__G1__; font-weight:700; }
.steps { display:flex; flex-direction:column; gap:.7rem; }
.step { display:grid; grid-template-columns:44px 1fr 64px; gap:.8rem; align-items:center; }
.step .n { width:44px; height:44px; border-radius:14px; background:var(--c); color:#fff; font-weight:800; display:flex; align-items:center; justify-content:center; font-size:15px; }
.step .t { font-weight:800; font-size:15.5px; } .step .t small { display:block; color:__G1__; font-weight:700; font-size:13px; }
.step .bar { height:12px; background:#E4EFE8; border-radius:999px; margin-top:.35rem; overflow:hidden; } .step .bar i { display:block; height:100%; background:var(--c); border-radius:999px; }
.step .v { font-weight:800; text-align:right; font-variant-numeric:tabular-nums; font-size:17px; }
.dark-card { background:rgba(255,255,255,.07); border:1px solid rgba(255,255,255,.18); border-radius:26px; padding:1.3rem 1.5rem; }
.on-dark .h2 { color:#fff; } .on-dark .h2 em { font-style:normal; color:__YL__; } .on-dark p { color:#CDE8DC; font-size:18px; }
.on-dark .meter { background:rgba(255,255,255,.15); border-color:rgba(255,255,255,.15); }
.on-dark .meter-l, .dark-card .meter-l { color:#CDE8DC; }
.footer { color:#CDE8DC; font-size:14.5px; font-weight:700; }
.footer a { color:__YL__; }
</style>
"""


def band_css():
    out = []
    for bg, hexbg in BANDS.items():
        for nxt in list(BANDS) + ['none']:
            sel = f'[class*="st-key-b_{bg}_{nxt}_"]'
            out.append(f'{sel} {{ background:{hexbg}; }}')
            if nxt != 'none':
                out.append(f'{sel}::after {{ content:""; position:absolute; left:0; right:0; bottom:-1px; height:56px; background:url("{wave_uri(BANDS[nxt])}") center bottom/100% 100% no-repeat; pointer-events:none; }}')
    return '\n'.join(out)


_css = CSS.replace('__BANDS__', band_css())
for k, v in dict(PAPER=PAPER, INK=INK, G1=G1, LINE=LINE, AC=AC, BL=BL, YL=YL, ZR=ZC['reject'], ZO=ZC['ok']).items():
    _css = _css.replace(f'__{k}__', v)
st.markdown(_css, unsafe_allow_html=True)

_band_n = [0]


def band(bg, nxt=None):
    _band_n[0] += 1
    return st.container(key=f'b_{bg}_{nxt or "none"}_{_band_n[0]}')


# ---------------------------------------------------------------- data
@st.cache_resource(show_spinner=False)
def load_models():
    out = {}
    for s in ('s4', 's3', 's1'):
        p = os.path.join(RES, f'model_m3_{s}.pt')
        if os.path.exists(p):
            out[s] = M.load_checkpoint(p)
    return out


@st.cache_data(show_spinner=False)
def load_assets():
    a = dict(meta=None, ev=None, gal=[], lab=[])
    p = os.path.join(AS, 'meta.json')
    if os.path.exists(p):
        a['meta'] = json.load(open(p, encoding='utf-8'))
    p = os.path.join(AS, 'eval.npz')
    if os.path.exists(p):
        z = np.load(p)
        a['ev'] = {k: z[k] for k in z.files}
    for name in ('gallery', 'lab'):
        p = os.path.join(AS, f'{name}.json')
        if os.path.exists(p):
            a['gal' if name == 'gallery' else 'lab'] = json.load(open(p, encoding='utf-8'))
    return a


models = load_models()
if 's4' not in models:
    st.error('Berkas model belum ada. Jalankan train_final.py lalu taruh model_m3_s4.pt di folder results.')
    st.stop()
model, ck = models['s4']
classes = ck['classes']
A = load_assets()
META = A['meta']
if META:
    M.QUAL_THRESH.update(META['quality']['th'])
ZSTAT = (ck.get('metrics') or {}).get('zones', {})


def pct(x, d=0):
    return f'{x * 100:.{d}f}%'.replace('.', ',')


def num(x, d=3):
    return f'{x:.{d}f}'.replace('.', ',')


def b64(img, fmt='PNG'):
    ok, buf = cv2.imencode('.png' if fmt == 'PNG' else '.jpg', cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    return base64.b64encode(buf.tobytes()).decode()


@st.cache_data(show_spinner=False)
def img_uri(path, w=360):
    try:
        im = ImageOps.exif_transpose(Image.open(path)).convert('RGB')
        im.thumbnail((w, w))
        buf = io.BytesIO()
        im.save(buf, 'JPEG', quality=86)
        return 'data:image/jpeg;base64,' + base64.b64encode(buf.getvalue()).decode()
    except Exception:
        return ''


# ---------------------------------------------------------------- gaya grafik
CH = '#12805C'
CHS = ['#BFE3D2', '#5DBB95', CH]


def style(ch, h=None):
    ch = ch.configure(background='transparent', font='Plus Jakarta Sans')
    ch = ch.configure_view(stroke=None)
    ch = ch.configure_bar(cornerRadiusEnd=6)
    ch = ch.configure_axis(labelColor=G1, titleColor=G1, labelFontSize=12.5, titleFontSize=12.5, titleFontWeight='bold', labelFontWeight=600,
                           gridColor=LINE, domainColor=G2, tickColor=G2)
    ch = ch.configure_legend(labelColor=G1, titleColor=G1, labelFontSize=12.5, titleFontSize=12.5, orient='top', symbolType='circle')
    return ch


def show(ch, key=None):
    st.altair_chart(style(ch), theme=None, width='stretch', key=key)


# ---------------------------------------------------------------- ikon dan maskot
ICON = {
    'ok': '<svg viewBox="0 0 24 24" fill="none"><circle cx="12" cy="12" r="11" fill="#fff" opacity=".25"/><path d="M6.5 12.5l3.6 3.6 7.4-8" stroke="#fff" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/></svg>',
    'review': '<svg viewBox="0 0 24 24" fill="none"><circle cx="12" cy="12" r="11" fill="#fff" opacity=".25"/><path d="M3.5 12s3.2-5.5 8.5-5.5S20.5 12 20.5 12 17.300 17.500 12 17.500 3.500 12 3.500 12z" stroke="#fff" stroke-width="2.2" stroke-linejoin="round"/><circle cx="12" cy="12" r="2.6" fill="#fff"/></svg>',
    'reject': '<svg viewBox="0 0 24 24" fill="none"><circle cx="12" cy="12" r="11" fill="#fff" opacity=".25"/><path d="M7.500 7.500l9 9M16.500 7.500l-9 9" stroke="#fff" stroke-width="3" stroke-linecap="round"/></svg>',
}
ICON_BIG = {z: s.replace('#fff', ZC[z]).replace('opacity=".25"', 'opacity=".18"') for z, s in ICON.items()}


def leaf_logo(px=40):
    return (f'<svg width="{px}" height="{px}" viewBox="0 0 48 48"><path d="M22 6 C36 10 42 22 38 32 C35 40 28 42 22 42 C16 42 9 40 6 32 C2 22 8 10 22 6Z" fill="#4DBA55"/>'
            '<path d="M22 12 L22 38" stroke="#fff" stroke-width="2.2" stroke-linecap="round" opacity=".8"/><path d="M22 22 L30 17 M22 29 L14 24" stroke="#fff" stroke-width="2" stroke-linecap="round" opacity=".7"/>'
            '<circle cx="33" cy="31" r="9" fill="#DDF0FF" fill-opacity=".85" stroke="#2F5D8A" stroke-width="3.2"/><path d="M39.500 37.500 L45 43" stroke="#8B5A2B" stroke-width="4.500" stroke-linecap="round"/></svg>')


def mascot_html(mood='hi', text='Siap memindai. Unggah satu foto daun.'):
    """Ilustrasi pemindai daun: daun dalam bingkai bidik, garis pindai bergerak, dan lencana status."""
    col = {'hi': '#12805C', 'ok': ZC['ok'], 'review': ZC['review'], 'reject': ZC['reject']}[mood]
    label = {'hi': 'Siap memindai', 'ok': 'Zona OK', 'review': 'Zona tinjau', 'reject': 'Zona tolak'}[mood]
    svg = """<svg viewBox="0 0 400 400" xmlns="http://www.w3.org/2000/svg">
<defs><linearGradient id="lf" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#9BDB6A"/><stop offset="1" stop-color="#1E9A62"/></linearGradient>
<linearGradient id="sc" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#fff" stop-opacity="0"/><stop offset=".5" stop-color="#fff" stop-opacity=".95"/><stop offset="1" stop-color="#fff" stop-opacity="0"/></linearGradient>
<clipPath id="cp"><rect x="40" y="40" width="320" height="320" rx="36"/></clipPath></defs>
<rect x="40" y="40" width="320" height="320" rx="36" fill="#0F2F2A"/>
<g clip-path="url(#cp)">
<circle cx="330" cy="70" r="120" fill="#16473E"/><circle cx="70" cy="360" r="110" fill="#123B33"/>
<g transform="rotate(-24 200 205)">
<path d="M200 62 C292 104 318 196 286 262 C262 312 226 336 200 348 C174 336 138 312 114 262 C82 196 108 104 200 62Z" fill="url(#lf)"/>
<path d="M200 70 L200 350" stroke="#E9FBD8" stroke-width="7" stroke-linecap="round" opacity=".75"/>
<path d="M200 130 L252 104 M200 170 L266 138 M200 214 L272 180 M200 130 L148 104 M200 170 L134 138 M200 214 L128 180 M200 258 L252 232 M200 258 L148 232" stroke="#E9FBD8" stroke-width="4" stroke-linecap="round" opacity=".5"/>
<circle cx="238" cy="196" r="22" fill="#B7791F" opacity=".9"/><circle cx="238" cy="196" r="31" fill="none" stroke="#F4D03F" stroke-width="5" opacity=".9"/>
<circle cx="158" cy="236" r="14" fill="#B7791F" opacity=".9"/><circle cx="158" cy="236" r="21" fill="none" stroke="#F4D03F" stroke-width="4" opacity=".9"/>
<circle cx="222" cy="272" r="9" fill="#8A4B12" opacity=".85"/>
</g>
<rect x="40" y="0" width="320" height="70" fill="url(#sc)" opacity=".55"><animateTransform attributeName="transform" type="translate" values="0 20; 0 300; 0 20" dur="3.6s" repeatCount="indefinite"/></rect>
</g>
<g stroke="COL" stroke-width="9" stroke-linecap="round" fill="none"><path d="M40 92 V76 Q40 40 76 40 H92"/><path d="M308 40 H324 Q360 40 360 76 V92"/><path d="M360 308 V324 Q360 360 324 360 H308"/><path d="M92 360 H76 Q40 360 40 324 V308"/></g>
</svg>""".replace('COL', col if mood != 'hi' else '#B6E04A')
    return (f'<div class="scan"><div class="scan-frame">{svg}</div>'
            f'<div class="scan-chip" style="--c:{col}"><i></i><b>{label}</b><span>{html.escape(text)}</span></div></div>')


# ---------------------------------------------------------------- komponen
def verdict_html(z, name, conf):
    sub = ''
    if z == 'reject':
        sub = f'<div class="small" style="margin:-.7rem 0 1rem 0">Dugaan terlemah model: {html.escape(name)}</div>'
        name = 'Belum bisa dipastikan'
    zl, zh = ck['t_reject'], ck['t_ok']
    adv = {'ok': 'Model cukup yakin. Cocokkan dengan gejala di daun sebelum bertindak.',
           'review': 'Dugaan ini belum kuat. Minta ahli atau penyuluh memeriksa langsung sebelum mengambil tindakan.',
           'reject': 'Keyakinan terlalu rendah untuk dipercaya. Foto ulang dengan cahaya merata, atau minta ahli memeriksa.'}[z]
    zs = ZSTAT.get(z) or {}
    stat = ''
    if zs.get('cover') is not None and zs.get('error') is not None:
        stat = f'<p class="vd-stat">Pada uji lapangan terkunci, zona ini berisi {pct(zs["cover"])} foto dan salah {pct(zs["error"])} di antaranya.</p>'
    return f"""
<div class="vd" style="--zc:{ZC[z]};--zs:{ZS[z]}">
  <div class="vd-top"><span class="vd-tag">{ICON[z]}{ZL[z]}</span><span class="vd-conf">{pct(conf)}</span></div>
  <div class="vd-name">{html.escape(name)}</div>{sub}
  <div class="meter"><div class="seg rj" style="width:{zl * 100}%"></div><div class="seg rv" style="width:{(zh - zl) * 100}%"></div><div class="seg ok" style="width:{(1 - zh) * 100}%"></div>
    <div class="dot" style="left:{conf * 100}%"></div></div>
  <div class="meter-l"><span style="left:0%;transform:none">0%</span><span style="left:{zl * 100}%">{pct(zl)}</span><span style="left:{zh * 100}%">{pct(zh)}</span><span style="left:100%;transform:translateX(-100%)">100%</span></div>
  <p class="vd-adv">{adv}</p>{stat}
</div>"""


def quality_html(q):
    f = M.quality_flags(q)
    rows = [
        ('Ketajaman', 'Buram, fokuskan lalu foto ulang' if f['sharp'] else 'Tajam', f['sharp']),
        ('Cahaya', 'Terlalu gelap, cari cahaya lebih terang' if f['dark'] else ('Banyak area terlalu terang' if f['over'] else 'Cukup merata'), f['dark'] or f['over']),
        ('Ukuran daun', f'Daun hanya mengisi {pct(q["leaf"])} bingkai, dekatkan kamera' if f['leaf'] else f'Daun mengisi sekitar {pct(q["leaf"])} bingkai', f['leaf']),
    ]
    if q['res'] is not None:
        rows.append(('Resolusi', f'{q["res"]} px, rendah' if f['res'] else f'{q["res"]} px', f['res']))
    body = ''.join(f'<div class="r {"bad" if bad else "good"}"><span class="k">{k}</span><span class="v">{v}</span></div>' for k, v, bad in rows)
    n = sum(bool(x) for x in f.values())
    head = 'Foto layak diproses.' if n == 0 else f'{n} hal perlu diperhatikan sebelum percaya hasilnya.'
    return f'<div class="label" style="margin-top:1rem">Pemeriksaan foto</div><p style="margin:0 0 .3rem 0;font-weight:800">{head}</p><div class="q">{body}</div>', n


def class_info(name):
    it = K.INFO.get(name)
    if not it:
        return
    st.markdown(f'**{name}**')
    st.write(it['gejala'])
    if it.get('umum'):
        st.caption('Ringkasan gejala umum, belum dicocokkan dengan sumber tertentu.')
    if it.get('tindakan'):
        st.write(it['tindakan'])
    if it['src']:
        st.caption('Sumber: ' + ' · '.join(f'[{K.SUMBER[s][0]}]({K.SUMBER[s][1]})' for s in it['src']))
    st.caption('Informasi umum untuk membantu pengamatan, bukan diagnosis.')


def grad_overlay(sq, cls):
    return M.gradcam(model, sq, cls)


def perturb(sq, bright=0, rot=0, blur=0.0):
    x = sq.astype(np.float32)
    if rot:
        x = cv2.warpAffine(x, cv2.getRotationMatrix2D((sq.shape[1] / 2, sq.shape[0] / 2), rot, 1.0), (sq.shape[1], sq.shape[0]),
                           flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    if blur > 0:
        x = cv2.GaussianBlur(x, (0, 0), blur)
    return np.clip(x * (1 + bright / 100.0), 0, 255).astype(np.uint8)


@st.cache_data(show_spinner=False)
def sweep(sq_bytes, base_cls):
    sq = np.frombuffer(sq_bytes, np.uint8).reshape(112, 112, 3)
    axes = {'Kecerahan (%)': ('bright', list(range(-60, 61, 10))), 'Rotasi (derajat)': ('rot', list(range(-45, 46, 15))),
            'Blur (sigma, piksel)': ('blur', [0, .5, 1, 1.5, 2, 3, 4, 5])}
    rows = []
    for title, (kw, vals) in axes.items():
        pr = M.predict_batch(model, ck, [perturb(sq, **{kw: v}) for v in vals])
        for v, p in zip(vals, pr):
            rows.append(dict(faktor=title, nilai=float(v), konf=float(p[base_cls]), tetap=bool(p.argmax() == base_cls), top=float(p.max())))
    return pd.DataFrame(rows)


@st.cache_data(show_spinner=False)
def swap_eval(img_bytes, which):
    im = np.frombuffer(img_bytes, np.uint8).reshape(112, 112, 3)
    r = latar.swap_backgrounds(im, seed=3)
    if r is None:
        return None
    imgs = [im] + [x for x, _ in r]
    names = ['Asli'] + [n for _, n in r]
    res = {}
    for s in which:
        m, c = models[s]
        pr = M.predict_batch(m, c, imgs)
        res[s] = [(int(p.argmax()), float(p.max())) for p in pr]
    return imgs, names, res


def read_image(src):
    img = ImageOps.exif_transpose(Image.open(src)).convert('RGB')
    arr = np.array(img)
    return arr


def zone_cards():
    zl, zh = ck['t_reject'], ck['t_ok']
    spec = {'ok': (f'Keyakinan {pct(zh)} ke atas', 'Hasil boleh dipakai sebagai petunjuk awal. Tetap cocokkan dengan gejala di daun.'),
            'review': (f'Keyakinan {pct(zl)} sampai {pct(zh)}', 'Dugaan belum kuat. Minta penyuluh atau ahli melihat daunnya langsung.'),
            'reject': (f'Keyakinan di bawah {pct(zl)}', 'Model memilih tidak menjawab. Foto ulang atau minta ahli memeriksa.')}
    cards = []
    for z in ('ok', 'review', 'reject'):
        zs = ZSTAT.get(z) or {}
        stat = f'<p style="margin-top:.6rem;font-size:14px"><b>{pct(zs["cover"])}</b> foto uji masuk sini, <b>{pct(zs["error"])}</b> di antaranya salah.</p>' if zs.get('cover') is not None and zs.get('error') is not None else ''
        cards.append(f'<div class="zc" style="--zc:{ZC[z]};--zs:{ZS[z]}"><div class="ic">{ICON_BIG[z]}</div><h4>{ZL[z]}</h4><div class="th">{spec[z][0]}</div><p>{spec[z][1]}</p>{stat}</div>')
    return '<div class="zrow">' + ''.join(cards) + '</div>'


def page_head(eyebrow, title, lede):
    st.markdown(f'<div class="eyebrow">{eyebrow}</div><h1 class="h1">{title}</h1><p class="lede">{lede}</p>', unsafe_allow_html=True)


def footer():
    with band('night'):
        st.markdown(f'<div class="footer"><div class="brand" style="color:#fff;font-size:24px;margin-bottom:.6rem">{leaf_logo(34)}<span>cek daun</span></div>'
                    'Muhammad Ega Faiz Fadlillah dan Tengku Rabbani Fitra Jayakaton · Informatika (Sains Data), Universitas Muhammadiyah Malang · Dosen pengampu Dr. Ir. Agus Eko Minarno · Mata kuliah Pembelajaran Mesin, 2026<br>'
                    'Kode: <a href="https://github.com/egafaiz/LeafML" target="_blank">github.com/egafaiz/LeafML</a> · '
                    'Capsule: <a href="https://doi.org/10.24433/CO.1614422.v1" target="_blank">doi.org/10.24433/CO.1614422.v1</a></div>', unsafe_allow_html=True)


# ---------------------------------------------------------------- bilah atas dan navigasi
st.session_state.setdefault('nav', 'Periksa')
if '_goto' in st.session_state:
    st.session_state['nav'] = st.session_state.pop('_goto')
with st.container(key='topbar'):
    tc1, tc2 = st.columns([3, 7], vertical_alignment='center')
    tc1.markdown(f'<div class="brand">{leaf_logo(40)}<span><b>cek</b> <i>daun</i></span></div>', unsafe_allow_html=True)
    with tc2:
        with st.container(key='nav_wrap'):
            page = st.segmented_control('Menu', NAV, key='nav', label_visibility='collapsed') or 'Periksa'

# ================================================================ PERIKSA
if page == 'Periksa':
    with band('sky', 'white'):
        hl, hr = st.columns([5, 6], gap='large', vertical_alignment='center')
        with hl:
            mascot_ph = st.empty()
            mascot_ph.markdown(mascot_html('hi'), unsafe_allow_html=True)
        with hr:
            st.markdown('<div class="eyebrow">Final Project · Pembelajaran Mesin · UMM</div>'
                        '<h1 class="h1">Pengenal penyakit daun yang tahu kapan harus <em>ragu</em></h1>'
                        '<p class="lede">Unggah satu foto daun. Hasilnya datang dengan tingkat keyakinan dan zona keputusan: terima, tinjau, atau tolak.</p>', unsafe_allow_html=True)
            with st.container(key='inbox'):
                st.markdown('<div class="label">Pilih foto daun</div>', unsafe_allow_html=True)
                sumber = st.segmented_control('Sumber foto', ['Unggah', 'Kamera', 'Contoh'], default='Unggah', label_visibility='collapsed', key='sumber') or 'Unggah'
                raw, nm = None, None
                if sumber == 'Unggah':
                    up = st.file_uploader('Foto satu daun (JPG atau PNG)', type=['jpg', 'jpeg', 'png'], label_visibility='collapsed')
                    if up is not None:
                        raw, nm = up.getvalue(), up.name
                elif sumber == 'Kamera':
                    cam = st.camera_input('Arahkan kamera ke satu daun', label_visibility='collapsed')
                    if cam is not None:
                        raw, nm = cam.getvalue(), 'kamera.jpg'
                else:
                    ex = sorted(f for f in os.listdir(os.path.join(HERE, 'contoh')) if f.lower().endswith(('.jpg', '.png')))
                    lab = {'zona_ok': 'Zona OK', 'zona_review': 'Zona tinjau', 'zona_reject': 'Zona tolak'}
                    pick = st.radio('Contoh foto lapangan', ex, format_func=lambda f: next((v for k, v in lab.items() if f.startswith(k)), f) + ' · ' + f.rsplit('.', 1)[0].split('_', 2)[-1].replace('_', ' '), label_visibility='collapsed', key='contoh_pick')
                    raw, nm = open(os.path.join(HERE, 'contoh', pick), 'rb').read(), pick
                if raw is not None:
                    iid = hashlib.md5(raw).hexdigest()[:12]
                    if st.session_state.get('cur', {}).get('id') != iid:
                        arr = read_image(io.BytesIO(raw))
                        sq = M.square(arr)
                        st.session_state['cur'] = dict(id=iid, name=nm, sq=sq, hw=arr.shape[:2], preview=cv2.resize(arr, (min(arr.shape[1], 640), int(arr.shape[0] * min(arr.shape[1], 640) / arr.shape[1]))))
                st.caption('Foto yang daunnya memenuhi bingkai dan tidak buram memberi hasil terbaik.')
    cur = st.session_state.get('cur')

    with band('white', 'mint'):
        if not cur:
            st.markdown(f'<div class="vd" style="--zc:{G2};--zs:#F4F8FB"><div class="vd-top"><span class="vd-tag" style="background:{G2}">Menunggu foto</span></div>'
                        f'<div class="vd-name">Belum ada foto daun</div><p class="vd-adv" style="color:{G1}">Hasil akan muncul di sini: dugaan penyakit, keyakinan model, dan zona keputusannya. Pilih Contoh di kotak atas untuk melihat tiga zona.</p></div>', unsafe_allow_html=True)
        else:
            left, right = st.columns([5, 6], gap='large')
            sq = cur['sq']
            probs = M.predict(model, ck, sq)
            order = np.argsort(-probs)[:3]
            top, conf = int(order[0]), float(probs[order[0]])
            z = M.zone(conf, ck)
            mood = {'ok': ('ok', 'Cukup yakin. Cocokkan dengan gejala di daun.'), 'review': ('review', 'Masih ragu. Minta ahli memeriksa langsung.'),
                    'reject': ('reject', 'Belum bisa dipastikan. Foto ulang atau tanya ahli.')}[z]
            mascot_ph.markdown(mascot_html(*mood), unsafe_allow_html=True)
            with left:
                st.markdown('<div class="label">Foto kamu</div>', unsafe_allow_html=True)
                st.image(cur['preview'], caption=cur['name'], width='stretch')
                qtxt, nq = quality_html(M.quality(cur['sq'], cur['hw']))
                st.markdown(qtxt, unsafe_allow_html=True)
            with right:
                mode = st.segmented_control('Tampilan', ['Sederhana', 'Teknis'], default='Sederhana', key='mode') or 'Sederhana'
                st.markdown(verdict_html(z, classes[top], conf), unsafe_allow_html=True)
                st.write('')
                if mode == 'Teknis':
                    c1, c2 = st.columns(2)
                    c1.image(sq, caption='Masukan model, 112 px', width='stretch')
                    c2.image(grad_overlay(sq, top), caption='Grad-CAM: bagian yang diperhatikan', width='stretch')
                    d = pd.DataFrame({'kelas': [classes[int(i)] for i in order], 'keyakinan': [float(probs[i]) for i in order]})
                    ch = alt.Chart(d).mark_bar(color=CH, size=16).encode(
                        y=alt.Y('kelas:N', sort=None, title=None, axis=alt.Axis(labelLimit=240)),
                        x=alt.X('keyakinan:Q', scale=alt.Scale(domain=[0, 1]), title='keyakinan', axis=alt.Axis(format='%')),
                        tooltip=['kelas', alt.Tooltip('keyakinan:Q', format='.1%')]).properties(height=110)
                    st.markdown('<div class="label">Tiga dugaan teratas</div>', unsafe_allow_html=True)
                    show(ch, 'top3')
                    other = [(SC[s], models[s]) for s in ('s1', 's3') if s in models]
                    if other:
                        st.markdown('<div class="label">Model lain pada foto yang sama</div>', unsafe_allow_html=True)
                        rows = [dict(skenario=SC['s4'] + ' (aplikasi)', dugaan=classes[top], keyakinan=pct(conf))]
                        for nm_, (m_, c_) in other:
                            p_ = M.predict(m_, c_, sq)
                            rows.append(dict(skenario=nm_, dugaan=classes[int(p_.argmax())], keyakinan=pct(float(p_.max()))))
                        st.dataframe(pd.DataFrame(rows), hide_index=True, width='stretch')
                    st.caption(f'Suhu kalibrasi {num(ck["temperature"], 2)} · ambang OK {pct(ck["t_ok"])} · ambang tolak {pct(ck["t_reject"])}')
                with st.expander('Gejala dan langkah aman untuk dugaan ini', expanded=(mode == 'Sederhana' and z != 'reject')):
                    class_info(classes[top])
                # koreksi pengguna
                st.markdown('<div class="label" style="margin-top:1.2rem">Apakah dugaan ini benar?</div>', unsafe_allow_html=True)
                log = st.session_state.setdefault('log', {})
                iid = cur['id']

                def simpan(benar, kelas_benar):
                    log[iid] = dict(waktu=time.strftime('%Y-%m-%d %H:%M:%S'), berkas=cur['name'], dugaan=classes[top], keyakinan=round(conf, 4), zona=z,
                                    dugaan_benar=benar, kelas_benar=kelas_benar)

                b1, b2, _ = st.columns([2, 2, 3])
                if b1.button('Benar', key=f'ya_{iid}'):
                    simpan(True, classes[top])
                if b2.button('Salah', key=f'tdk_{iid}'):
                    st.session_state[f'salah_{iid}'] = True
                if st.session_state.get(f'salah_{iid}'):
                    kb = st.selectbox('Kelas yang benar', classes + ['Bukan salah satu kelas ini'], index=None, placeholder='Pilih kelas', key=f'k_{iid}')
                    if st.button('Simpan koreksi', key=f's_{iid}', disabled=kb is None):
                        simpan(False, kb)
                if iid in log:
                    st.success('Tercatat: ' + ('dugaan benar.' if log[iid]['dugaan_benar'] else f'kelas yang benar {log[iid]["kelas_benar"]}.'))
                if log:
                    st.download_button(f'Unduh catatan koreksi ({len(log)} foto, CSV)', pd.DataFrame(log.values()).to_csv(index=False).encode('utf-8'), 'koreksi_foto_lapangan.csv', 'text/csv')
                    st.caption('Catatan hanya hidup selama sesi ini. Unduh sebelum menutup halaman, lalu gabungkan dengan fotonya sebagai bahan data lapangan berikutnya.')

    with band('mint', 'night'):
        st.markdown('<div class="eyebrow">Cara membaca hasil</div><h2 class="h2">Tiga zona, tiga sikap</h2>'
                    '<p class="lede" style="margin-bottom:1.6rem">Setiap hasil jatuh ke salah satu zona menurut keyakinan model. Zona menentukan seberapa jauh hasil boleh dipercaya.</p>', unsafe_allow_html=True)
        st.markdown(zone_cards(), unsafe_allow_html=True)
    footer()

# ================================================================ CARA KERJA
elif page == 'Cara kerja':
    with band('sky', 'white'):
        page_head('Cara kerja', 'Dari meja <em>lab</em> ke kebun', 'Tiga hal yang perlu diketahui tentang model ini: dari mana ia belajar, bagaimana ia dilatih, dan kapan ia memilih diam.')
    lab0 = A['lab'][0] if A['lab'] else None
    ex_ok = [f for f in sorted(os.listdir(os.path.join(HERE, 'contoh'))) if f.startswith('zona_ok')]
    with band('white', 'mint'):
        c1, c2 = st.columns([6, 5], gap='large', vertical_alignment='center')
        with c1:
            lab_img = img_uri(os.path.join(AS, 'lab', lab0['file'])) if lab0 else ''
            fld_img = img_uri(os.path.join(HERE, 'contoh', ex_ok[0])) if ex_ok else ''
            st.markdown(f'<div class="card"><div class="pair"><div class="polar"><img src="{lab_img}"/><span>Foto laboratorium</span><small>latar polos, cahaya rata</small></div>'
                        f'<div class="polar"><img src="{fld_img}"/><span>Foto lapangan</span><small>latar ramai, cahaya acak</small></div></div>'
                        f'<div style="display:flex;gap:2rem;margin-top:1.1rem"><div><div class="big">0,93</div><div class="bigl">macro-F1 di foto lab (model S1, seed 42)</div></div>'
                        f'<div><div class="big ac">0,08</div><div class="bigl">macro-F1 di foto lapangan (model S1, seed 42)</div></div></div></div>', unsafe_allow_html=True)
        with c2:
            st.markdown('<h2 class="h2" style="color:#12805C">belajar di meja lab, diuji di kebun</h2><p class="lede">Model dilatih dari foto PlantVillage yang berlatar polos, lalu diuji pada foto PlantDoc dari lapangan. Skornya jatuh jauh, dan itulah masalah yang diteliti di sini.</p>', unsafe_allow_html=True)
    with band('mint', 'night'):
        c1, c2 = st.columns([5, 6], gap='large', vertical_alignment='center')
        with c1:
            st.markdown('<h2 class="h2" style="color:#12805C">empat cara latihan, satu yang paling berhasil</h2><p class="lede">Augmentasi dan latar buatan hanya menaikkan skor sedikit. Lompatan besar baru terjadi ketika model melihat foto lapangan sungguhan.</p>', unsafe_allow_html=True)
        with c2:
            rows = [('S1', 'Foto laboratorium apa adanya', .101, BL), ('S2', 'Augmentasi standar', .147, '#5DBB95'), ('S3', 'Augmentasi + latar buatan', .178, GR), ('S4', 'Adaptasi dengan foto lapangan', .455, AC)]
            st.markdown('<div class="card"><div class="label">macro-F1 uji lapangan, M3, rata-rata 3 seed</div><div class="steps">' + ''.join(
                f'<div class="step" style="--c:{c}"><div class="n">{k}</div><div class="t">{t}<div class="bar"><i style="width:{v / .5 * 100:.0f}%"></i></div></div><div class="v">{num(v)}</div></div>' for k, t, v, c in rows) + '</div></div>', unsafe_allow_html=True)
    with band('night', 'sand'):
        c1, c2 = st.columns([5, 6], gap='large', vertical_alignment='center')
        with c1:
            zl, zh = ck['t_reject'], ck['t_ok']
            st.markdown(f'<div class="dark-card"><div class="label" style="color:#CDE8DC">Skala keyakinan model</div>'
                        f'<div class="meter" style="margin-top:2.2rem"><div class="seg rj" style="width:{zl * 100}%"></div><div class="seg rv" style="width:{(zh - zl) * 100}%"></div><div class="seg ok" style="width:{(1 - zh) * 100}%"></div></div>'
                        f'<div class="meter-l"><span style="left:0%;transform:none">0%</span><span style="left:{zl * 100}%">{pct(zl)}</span><span style="left:{zh * 100}%">{pct(zh)}</span><span style="left:100%;transform:translateX(-100%)">100%</span></div>'
                        f'<div style="display:flex;justify-content:space-between;font-weight:800;font-size:14px;margin-top:.2rem"><span style="color:#F2A9A3">tolak</span><span style="color:#F6D77E">tinjau</span><span style="color:#9FD7AA">terima</span></div></div>', unsafe_allow_html=True)
        with c2:
            st.markdown('<div class="on-dark"><h2 class="h2">model yang tahu kapan <em>harus ragu</em></h2><p>Angka keyakinan dikalibrasi dengan temperature scaling, lalu dibagi tiga zona. Foto yang keyakinannya rendah tidak dipaksa menjadi jawaban: diserahkan ke ahli.</p></div>', unsafe_allow_html=True)
    with band('sand', 'night'):
        c1, c2 = st.columns([5, 4], vertical_alignment='center')
        with c1:
            st.markdown('<h2 class="h2">Sekarang coba dengan fotomu</h2><p class="lede" style="margin:0">Unggah satu foto daun, atau pakai contoh yang sudah disiapkan.</p>', unsafe_allow_html=True)
        with c2:
            if st.button('Periksa daun sekarang', key='cta'):
                st.session_state['_goto'] = 'Periksa'
                st.rerun()
    footer()

# ================================================================ UJI COBA
elif page == 'Uji coba':
    with band('sky', 'white'):
        page_head('Uji coba', 'Bikin model <em>goyah</em>', 'Ubah foto, tukar latarnya, lalu lihat kapan model berubah pikiran. Dari sini kelihatan model membaca daunnya atau hanya mengingat latar.')
        sub = st.segmented_control('Uji', ['Uji ketahanan', 'Tukar latar'], default='Uji ketahanan', key='uji', label_visibility='collapsed') or 'Uji ketahanan'
    with band('white', 'night'):
        if sub == 'Uji ketahanan':
            cur = st.session_state.get('cur')
            st.markdown('<div class="label">Seberapa mudah model goyah?</div>', unsafe_allow_html=True)
            st.write('Geser kecerahan, rotasi, dan blur pada foto yang sedang aktif. Keyakinan dan zonanya berubah langsung, dan grafik di bawah menunjukkan titik mulai goyahnya.')
            if not cur:
                st.info('Pilih foto dulu di halaman Periksa. Pilihan Contoh paling cepat.')
            else:
                sq = cur['sq']
                base = M.predict(model, ck, sq)
                bc = int(base.argmax())
                c1, c2, c3 = st.columns(3)
                br = c1.slider('Kecerahan (%)', -60, 60, 0, 5)
                ro = c2.slider('Rotasi (derajat)', -45, 45, 0, 5)
                bl = c3.slider('Blur (sigma)', 0.0, 5.0, 0.0, 0.5)
                x = perturb(sq, br, ro, bl)
                p = M.predict(model, ck, x)
                t, cf = int(p.argmax()), float(p.max())
                zz = M.zone(cf, ck)
                a, b = st.columns([2, 3], gap='large')
                with a:
                    st.image(np.concatenate([sq, x], 1), caption='Asli (kiri) dan setelah diubah (kanan)', width='stretch')
                with b:
                    st.markdown(verdict_html(zz, classes[t], cf), unsafe_allow_html=True)
                    if t != bc:
                        st.markdown(f'<div class="note">Dugaan berubah dari <b>{html.escape(classes[bc])}</b> ke <b>{html.escape(classes[t])}</b> hanya karena perubahan tampilan foto.</div>', unsafe_allow_html=True)
                sw = sweep(sq.tobytes(), bc)
                st.markdown(f'<div class="label" style="margin-top:1.4rem">Keyakinan pada kelas awal ({html.escape(classes[bc])}) sepanjang tiap perubahan</div>', unsafe_allow_html=True)
                cols = st.columns(3)
                cur_vals = {'Kecerahan (%)': br, 'Rotasi (derajat)': ro, 'Blur (sigma, piksel)': bl}
                for col, (title, g) in zip(cols, sw.groupby('faktor', sort=False)):
                    g = g.assign(status=np.where(g.tetap, 'dugaan tetap', 'dugaan berubah'))
                    base_ch = alt.Chart(g).encode(x=alt.X('nilai:Q', title=title))
                    line = base_ch.mark_line(color=G2, strokeWidth=3).encode(y=alt.Y('konf:Q', scale=alt.Scale(domain=[0, 1]), title='keyakinan', axis=alt.Axis(format='%')))
                    pts = base_ch.mark_point(filled=True, size=90, opacity=1).encode(
                        y='konf:Q', color=alt.Color('status:N', scale=alt.Scale(domain=['dugaan tetap', 'dugaan berubah'], range=[CH, AC]), legend=alt.Legend(title=None)),
                        tooltip=['nilai', alt.Tooltip('konf:Q', format='.1%'), 'status'])
                    rules = alt.Chart(pd.DataFrame({'y': [ck['t_ok'], ck['t_reject']]})).mark_rule(strokeDash=[4, 4], color=G2).encode(y='y:Q')
                    now = alt.Chart(pd.DataFrame({'x': [float(cur_vals[title])]})).mark_rule(color=INK, strokeWidth=2).encode(x='x:Q')
                    with col:
                        show((line + pts + rules + now).properties(height=210), f'sw_{title}')
                st.caption('Garis putus-putus: ambang tolak dan ambang OK. Garis tegak: posisi slider sekarang. Hanya satu faktor diubah per grafik, faktor lain tetap netral.')
        else:
            st.markdown('<div class="label">Apakah model membaca daunnya, atau latarnya?</div>', unsafe_allow_html=True)
            st.write('Foto laboratorium selalu berlatar polos, sehingga model yang dilatih hanya dari foto itu bisa belajar jalan pintas: mengenali latar, bukan daun. Di sini daun yang sama ditempel pada enam latar berbeda dan ketiga model diuji.')
            if META and META.get('swap'):
                cA, cB, cC = st.columns(3)
                for col, s in zip((cA, cB, cC), ('s1', 's3', 's4')):
                    col.markdown(f'<div class="big{" ac" if s == "s1" else ""}">{pct(META["swap"][s])}</div><div class="bigl">{SC[s]}: benar setelah latar diganti, rata-rata {META["swap_n"]} foto laboratorium × 6 latar (asli: {pct(META["swap_orig"][s])})</div>', unsafe_allow_html=True)
                st.write('')
            st.markdown('<hr class="rule">', unsafe_allow_html=True)
            opts = [d['label'] for d in A['lab']] + ['Foto saya (butuh latar polos)']
            pilih = st.selectbox('Foto yang dipakai', opts, label_visibility='collapsed')
            im, truth = None, None
            if pilih.startswith('Foto saya'):
                st.caption('Pemisahan daun memakai warna latar sebagai acuan, jadi hanya masuk akal untuk foto berlatar polos. Pada foto lapangan, periksa dulu apakah daun pada gambar di bawah terpotong rapi sebelum membaca angkanya.')
                if st.session_state.get('cur'):
                    im = st.session_state['cur']['sq']
                else:
                    st.info('Belum ada foto aktif. Pilih salah satu foto laboratorium di daftar, atau unggah foto daun berlatar polos di halaman Periksa.')
            else:
                d = next(x for x in A['lab'] if x['label'] == pilih)
                im = cv2.cvtColor(cv2.imread(os.path.join(AS, 'lab', d['file'])), cv2.COLOR_BGR2RGB)
                truth = classes.index(d['label'])
            if im is not None:
                which = [s for s in ('s1', 's3', 's4') if s in models]
                r = swap_eval(np.ascontiguousarray(im).tobytes(), tuple(which))
                if r is None:
                    st.warning('Daun pada foto ini tidak bisa dipisahkan dari latarnya. Pemisahan hanya bekerja pada latar polos seperti foto laboratorium.')
                else:
                    imgs_, names, res = r
                    cells = ['<div></div>'] + [f'<div class="cap"><img src="data:image/png;base64,{b64(i)}"/>{n}</div>' for i, n in zip(imgs_, names)]
                    tally = {}
                    for s in which:
                        ref = truth if truth is not None else res[s][0][0]
                        cells.append(f'<div class="h">{SC[s]}</div>')
                        good = 0
                        for k, (pc, pf) in enumerate(res[s]):
                            ok_ = pc == ref
                            if k > 0:
                                good += ok_
                            cells.append(f'<div class="c" style="--zc:{ZC["ok"] if ok_ else ZC["reject"]}"><b>{html.escape(classes[pc])}</b>{pct(pf)}</div>')
                        tally[s] = good
                    st.markdown('<div style="overflow-x:auto"><div class="sw" style="min-width:820px">' + ''.join(cells) + '</div></div>', unsafe_allow_html=True)
                    ket = 'sesuai kelas sebenarnya' if truth is not None else 'sama dengan dugaan pada foto asli'
                    st.markdown('<div class="note">' + ' · '.join(f'<b>{SC[s]}</b> {tally[s]} dari 6 latar {ket}' for s in which) + '</div>', unsafe_allow_html=True)
                    st.caption('Garis hijau: dugaan ' + ket + '. Garis merah: berbeda. Latar dibuat secara prosedural dari program yang sama dengan yang dipakai untuk melatih skenario S3, jadi S3 dan S4 pernah melihat jenis latar seperti ini. Bukan bukti ketahanan di lapangan nyata. S4 lebih rendah pada foto laboratorium karena setelah adaptasi ke foto lapangan ia melupakan sebagian kemampuan di domain asal (di laporan, macro-F1 laboratorium M3 turun dari 0,918 ke 0,692).')
    footer()

# ================================================================ EVALUASI
elif page == 'Evaluasi':
    with band('sky', 'white'):
        page_head('Evaluasi', 'Angka yang <em>jujur</em>', 'Semua hasil di sini dihitung pada uji lapangan yang terkunci. Ambang dan suhu kalibrasi dipilih dari data validasi, bukan dari data uji.')
        sec = st.segmented_control('Bagian', ['Skenario', 'Ambang keputusan', 'Kalibrasi', 'Per kelas', 'Galeri kesalahan', 'Jurnal acuan'], default='Skenario', key='riset', label_visibility='collapsed') or 'Skenario'
    with band('white', 'night'):
        EV = A['ev']
        if sec == 'Skenario':
            st.markdown('<div class="label">Macro-F1 pada uji lapangan PlantDoc, rata-rata 3 seed (laporan)</div>', unsafe_allow_html=True)
            sk = ['S1 Asli', 'S2 Augmentasi', 'S3 + Latar', 'S4 + Adaptasi']
            d = pd.DataFrame([dict(model=m, skenario=s, f1=v) for m, vs in {'M1 CNN kecil': [.048, .065, .083, .178], 'M2 ResNet18 beku': [.118, .129, .161, .414], 'M3 ResNet18 fine-tune': [.101, .147, .178, .455]}.items() for s, v in zip(sk, vs)])
            ch = alt.Chart(d).mark_bar().encode(
                x=alt.X('skenario:N', sort=sk, title=None, axis=alt.Axis(labelAngle=0)), xOffset=alt.XOffset('model:N', sort=['M1 CNN kecil', 'M2 ResNet18 beku', 'M3 ResNet18 fine-tune']),
                y=alt.Y('f1:Q', title='macro-F1', scale=alt.Scale(domain=[0, .5])),
                color=alt.Color('model:N', scale=alt.Scale(domain=['M1 CNN kecil', 'M2 ResNet18 beku', 'M3 ResNet18 fine-tune'], range=CHS), legend=alt.Legend(title=None)),
                tooltip=['model', 'skenario', alt.Tooltip('f1:Q', format='.3f')]).properties(height=320)
            show(ch, 'sk')
            st.markdown('<div class="note">Augmentasi dan rekomposisi latar hanya menaikkan skor sedikit. Lonjakan besar baru datang di S4, ketika model melihat foto lapangan. Kesenjangan domain tidak bisa ditutup hanya dengan memperumit data laboratorium.</div>', unsafe_allow_html=True)
            l, r_ = st.columns(2, gap='large')
            with l:
                st.markdown('<div class="label">Berapa foto lapangan yang dibutuhkan? (M3)</div>', unsafe_allow_html=True)
                fr = pd.DataFrame(dict(porsi=['0% (S3)', '10%', '25%', '50%', '100%'], f1=[.178, .258, .310, .386, .455]))
                c2 = alt.Chart(fr).mark_line(color=G2, strokeWidth=3, point=alt.OverlayMarkDef(color=CH, size=110, filled=True)).encode(
                    x=alt.X('porsi:N', sort=None, title='porsi kolam foto lapangan yang dipakai', axis=alt.Axis(labelAngle=0)), y=alt.Y('f1:Q', title='macro-F1', scale=alt.Scale(domain=[0, .5])), tooltip=['porsi', alt.Tooltip('f1:Q', format='.3f')]).properties(height=240)
                show(c2, 'fr')
                st.caption('Tanpa foto laboratorium sama sekali (hanya foto lapangan), macro-F1 M3 mencapai 0,425. Foto laboratorium menambah sekitar 0,03.')
            with r_:
                st.markdown('<div class="label">Model yang berjalan di aplikasi ini</div>', unsafe_allow_html=True)
                if META:
                    for s in ('s1', 's3', 's4'):
                        if s in META['f1']:
                            st.markdown(f'<div class="q"><div class="r good"><span class="k">{SC[s]}</span><span class="v" style="font-weight:800;color:{INK}">{num(META["f1"][s])}</span></div></div>', unsafe_allow_html=True)
                st.caption('Satu seed (42), hanya M3, masukan 112 px. Angka ini tidak sama dengan rata-rata 3 seed di laporan, tetapi urutan S1 < S3 < S4 sama.')
        elif sec == 'Ambang keputusan':
            if EV is None:
                st.info('Aset evaluasi belum ada. Jalankan make_assets.py.')
            else:
                st.markdown('<div class="label">Geser ambang, lihat harga yang dibayar</div>', unsafe_allow_html=True)
                st.write('Makin tinggi ambang, makin sedikit foto yang diterima, tetapi yang diterima makin jarang salah. Ini disebut trade-off cakupan dan galat.')
                P4 = EV['p_s4'].astype(np.float32); y = EV['y'].astype(int)
                conf_, wrong_ = P4.max(1), P4.argmax(1) != y
                t = st.slider('Ambang keyakinan untuk menerima hasil', 0.05, 0.95, float(round(ck['t_ok'], 2)), 0.01)
                acc_ = conf_ >= t
                c1, c2, c3 = st.columns(3)
                c1.markdown(f'<div class="big">{pct(acc_.mean())}</div><div class="bigl">foto diterima ({int(acc_.sum())} dari {len(y)})</div>', unsafe_allow_html=True)
                c2.markdown(f'<div class="big ac">{pct(wrong_[acc_].mean()) if acc_.any() else "–"}</div><div class="bigl">dari yang diterima, salah</div>', unsafe_allow_html=True)
                c3.markdown(f'<div class="big">{pct(wrong_[~acc_].mean()) if (~acc_).any() else "–"}</div><div class="bigl">dari yang ditolak, sebenarnya salah</div>', unsafe_allow_html=True)
                st.write('')
                grid = np.round(np.arange(0.05, 0.96, 0.01), 2)
                rows = []
                for g in grid:
                    m_ = conf_ >= g
                    rows.append(dict(ambang=float(g), seri='foto diterima', nilai=float(m_.mean())))
                    rows.append(dict(ambang=float(g), seri='galat di antara yang diterima', nilai=float(wrong_[m_].mean()) if m_.sum() >= 10 else np.nan))
                dd = pd.DataFrame(rows)
                ln = alt.Chart(dd).mark_line(strokeWidth=3.2).encode(x=alt.X('ambang:Q', axis=alt.Axis(format='%'), title='ambang keyakinan'), y=alt.Y('nilai:Q', axis=alt.Axis(format='%'), title=None, scale=alt.Scale(domain=[0, 1])),
                                                                  color=alt.Color('seri:N', scale=alt.Scale(domain=['foto diterima', 'galat di antara yang diterima'], range=[CH, AC]), legend=alt.Legend(title=None)))
                rl = alt.Chart(pd.DataFrame({'x': [t]})).mark_rule(color=INK, strokeWidth=2).encode(x='x:Q')
                sh = alt.Chart(pd.DataFrame({'x': [ck['t_reject'], ck['t_ok']]})).mark_rule(color=G2, strokeDash=[4, 4]).encode(x='x:Q')
                show((ln + rl + sh).properties(height=300), 'thr')
                st.caption(f'Garis putus-putus: ambang tolak ({pct(ck["t_reject"])}) dan OK ({pct(ck["t_ok"])}) yang dipilih dari data validasi, bukan dari data uji. Perhitungan di sini memakai {len(y)} foto uji lapangan yang terkunci.')
        elif sec == 'Kalibrasi':
            if EV is None:
                st.info('Aset evaluasi belum ada. Jalankan make_assets.py.')
            else:
                st.markdown('<div class="label">Apakah angka keyakinan bisa dipercaya?</div>', unsafe_allow_html=True)
                st.write('Model yang terkalibrasi baik: dari semua foto yang diberi keyakinan 70%, sekitar 70% benar. Titik di garis diagonal berarti jujur, di bawahnya berarti terlalu percaya diri.')
                lg = EV['logits_s4'].astype(np.float64); y = EV['y'].astype(int)

                def soft(z):
                    e = np.exp(z - z.max(1, keepdims=True)); return e / e.sum(1, keepdims=True)

                def bins(p):
                    c, ok = p.max(1), p.argmax(1) == y; e = np.linspace(0, 1, 11); rows = []; ece = 0.0
                    for i in range(10):
                        m_ = (c > e[i]) & (c <= e[i + 1]) if i else (c >= e[i]) & (c <= e[1])
                        if m_.sum():
                            rows.append(dict(konf=float(c[m_].mean()), akurasi=float(ok[m_].mean()), n=int(m_.sum()))); ece += m_.mean() * abs(ok[m_].mean() - c[m_].mean())
                    return pd.DataFrame(rows), float(ece)
                T = float(ck['temperature'])
                cols = st.columns(2, gap='large')
                for col, (ttl, p) in zip(cols, (('Sebelum kalibrasi (suhu 1,0)', soft(lg)), (f'Sesudah kalibrasi (suhu {num(T, 2)})', soft(lg / T)))):
                    d, ece = bins(p)
                    diag = alt.Chart(pd.DataFrame({'a': [0, 1], 'b': [0, 1]})).mark_line(color=G2, strokeDash=[4, 4]).encode(x='a:Q', y='b:Q')
                    pts = alt.Chart(d).mark_line(color=CH, strokeWidth=3, point=alt.OverlayMarkDef(color=AC, filled=True, size=90)).encode(
                        x=alt.X('konf:Q', scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format='%'), title='keyakinan rata-rata'), y=alt.Y('akurasi:Q', scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format='%'), title='akurasi sebenarnya'),
                        tooltip=[alt.Tooltip('konf:Q', format='.2f'), alt.Tooltip('akurasi:Q', format='.2f'), 'n'])
                    with col:
                        st.markdown(f'**{ttl}**')
                        show((diag + pts).properties(height=300, width='container'), 'cal_' + ttl[:6])
                        st.markdown(f'<div class="big">{num(ece)}</div><div class="bigl" style="margin-bottom:1.2rem">ECE (galat kalibrasi), makin kecil makin baik</div>', unsafe_allow_html=True)
                st.caption('Suhu dicari dari data validasi, sedangkan diagram dihitung pada data uji terkunci. Di laporan, ECE model M3 turun dari 0,228 ke 0,041 setelah S4 (rata-rata 3 seed); angka di sini untuk model aplikasi (seed 42).')
        elif sec == 'Per kelas':
            if META is None:
                st.info('Aset evaluasi belum ada. Jalankan make_assets.py.')
            else:
                st.markdown('<div class="label">Recall tiap kelas pada uji lapangan</div>', unsafe_allow_html=True)
                rows = []
                for c, nm in enumerate(classes):
                    if META['support'][c]:
                        rows.append(dict(kelas=nm, n=META['support'][c], S4=META['recall']['s4'][c], S1=META['recall']['s1'][c] if 's1' in META['recall'] else None, tomat='Tomat' if nm.startswith('Tomato') else 'Lainnya'))
                d = pd.DataFrame(rows).sort_values('S4', ascending=False)
                order_ = d.kelas.tolist()
                bars = alt.Chart(d).mark_bar(size=14).encode(y=alt.Y('kelas:N', sort=order_, title=None, axis=alt.Axis(labelLimit=220)), x=alt.X('S4:Q', title='recall model aplikasi (S4)', scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format='%')),
                                                              color=alt.Color('tomat:N', scale=alt.Scale(domain=['Lainnya', 'Tomat'], range=[CH, AC]), legend=alt.Legend(title=None)), tooltip=['kelas', 'n', alt.Tooltip('S4:Q', format='.0%')])
                ticks = alt.Chart(d.dropna(subset=['S1'])).mark_tick(color=INK, thickness=3, size=18).encode(y=alt.Y('kelas:N', sort=order_), x='S1:Q', tooltip=['kelas', alt.Tooltip('S1:Q', format='.0%')])
                show((bars + ticks).properties(height=26 * len(d) + 30), 'pc')
                st.caption('Batang: model aplikasi (S4). Garis tegak gelap: recall S1 (tanpa foto lapangan) sebagai pembanding. S1 cenderung menebak segelintir kelas yang sama, jadi recall tinggi di satu atau dua kelas tidak berarti S1 baik. Kelas dengan sedikit foto uji, lihat angka n saat kursor di atas batang, bisa bergeser banyak oleh satu foto.')
                if META.get('tomato_err') is not None:
                    st.markdown(f'<div class="note">Galat pada kelas tomat {pct(META["tomato_err"])}, pada kelas lain {pct(META["other_err"])}. Tomat punya delapan kelas dan beberapa gejalanya sering mirip.</div>', unsafe_allow_html=True)
        elif sec == 'Galeri kesalahan':
            st.markdown('<div class="label">Kesalahan yang paling berbahaya: salah tetapi yakin</div>', unsafe_allow_html=True)
            st.write('Ini foto uji lapangan yang ditebak salah dengan keyakinan tertinggi. Kesalahan seperti ini yang lolos ke zona OK, dan alasan mengapa aplikasi tetap menyarankan pemeriksaan ahli.')
            G = A['gal']
            if not G:
                st.info('Galeri belum ada. Jalankan make_assets.py.')
            else:
                filt = st.segmented_control('Filter', ['Semua', 'Tomat saja'], default='Semua', key='gf', label_visibility='collapsed') or 'Semua'
                wrong = [g for g in G if g['kind'] == 'salah' and (filt == 'Semua' or g['true'].startswith('Tomato') or g['pred'].startswith('Tomato'))]
                n_show = len(wrong) if st.toggle(f'Tampilkan semua {len(wrong)}', value=False) else min(8, len(wrong))
                cols = st.columns(4, gap='medium')
                for i, g in enumerate(wrong[:n_show]):
                    with cols[i % 4]:
                        st.image(os.path.join(AS, 'gallery', g['file']), width='stretch')
                        st.markdown(f'<div class="gc"><b>{html.escape(g["true"])}</b><br><span class="m">ditebak</span> {html.escape(g["pred"])}<br><span style="color:{ZC["reject"]};font-weight:800">{pct(g["conf"])} yakin</span></div>', unsafe_allow_html=True)
                if META and META.get('pairs'):
                    st.markdown('<hr class="rule"><div class="label">Pasangan kelas yang paling sering tertukar</div>', unsafe_allow_html=True)
                    d = pd.DataFrame(META['pairs']); d['pasangan'] = d.true + '  →  ' + d.pred
                    ch = alt.Chart(d).mark_bar(color=CH, size=16).encode(y=alt.Y('pasangan:N', sort=None, title=None, axis=alt.Axis(labelLimit=340)), x=alt.X('n:Q', title='jumlah foto uji', axis=alt.Axis(tickMinStep=1, format='d')), tooltip=['pasangan', 'n']).properties(height=30 * len(d) + 20)
                    show(ch, 'pairs')
                    st.caption('Format: kelas sebenarnya → tebakan model.')
                ok_ = [g for g in G if g['kind'] == 'benar']
                if ok_:
                    with st.expander('Pembanding: contoh yang benar dan yakin'):
                        cols = st.columns(4, gap='medium')
                        for i, g in enumerate(ok_):
                            with cols[i % 4]:
                                st.image(os.path.join(AS, 'gallery', g['file']), width='stretch')
                                st.markdown(f'<div class="gc"><b>{html.escape(g["true"])}</b><br><span style="color:{ZC["ok"]};font-weight:800">{pct(g["conf"])} yakin</span></div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="label">Konteks: jurnal acuan</div>', unsafe_allow_html=True)
            d = pd.DataFrame([dict(sumber='Xiang dkk. (2026), ResNet-50, 21 kelas', f1=.2853, k='a'), dict(sumber='Penelitian ini, M3 S4, 27 kelas', f1=.455, k='b')])
            ch = alt.Chart(d).mark_bar(size=38).encode(y=alt.Y('sumber:N', sort=None, title=None, axis=alt.Axis(labelLimit=320)), x=alt.X('f1:Q', title='macro-F1 pada uji lapangan', scale=alt.Scale(domain=[0, .6])),
                                                       color=alt.Color('k:N', scale=alt.Scale(domain=['a', 'b'], range=[G2, CH]), legend=None), tooltip=['sumber', alt.Tooltip('f1:Q', format='.3f')]).properties(height=130)
            show(ch, 'xiang')
            st.markdown('<div class="note">Dua angka ini tidak setara langsung. Jumlah kelas, arsitektur, ukuran masukan, dan cara membagi data berbeda. Penelitian ini juga memakai sebagian foto lapangan untuk adaptasi, sedangkan tujuan utamanya adalah membandingkan skenario pelatihan, bukan memecahkan rekor skor.</div>', unsafe_allow_html=True)
            st.caption('Xiang dkk., Frontiers in Plant Science, 2026. Detail perbandingan dan batasannya ada di Bab Pembahasan laporan.')
    footer()

# ================================================================ TENTANG
else:
    with band('sky', 'white'):
        page_head('Tentang', 'Model, data, dan <em>batasannya</em>', 'Apa yang ada di balik aplikasi ini, dan apa yang tidak boleh dibaca darinya.')
    with band('white', 'night'):
        a, b = st.columns([3, 2], gap='large')
        with a:
            st.markdown('<div class="label">Model</div>', unsafe_allow_html=True)
            st.write('ResNet18 yang layer terakhir dan kepalanya dilatih (fine-tuning parsial), masukan 112 px, 27 kelas pada 14 jenis tanaman. Pelatihan awal memakai foto laboratorium PlantVillage dengan augmentasi dan rekomposisi latar, lalu diadaptasi dengan foto lapangan PlantDoc. Keyakinan dikalibrasi dengan temperature scaling.')
            mt = ck.get('metrics', {})
            if mt:
                st.write(f'Model aplikasi (seed 42): macro-F1 uji lapangan terkunci **{num(mt["pd_macro_f1"])}**, akurasi **{pct(mt["pd_acc"], 1)}**. Macro-F1 uji laboratorium setelah adaptasi **{num(mt["pv_macro_f1"])}**.')
            st.markdown('<div class="label" style="margin-top:1.4rem">Batasan</div>', unsafe_allow_html=True)
            QF = pct(META['quality']['err_flag']) if META else '-'
            QO = pct(META['quality']['err_ok']) if META else '-'
            st.markdown(f'- Hasilnya bukan diagnosis. Keputusan akhir tetap di tangan ahli atau penyuluh.\n- Model hanya mengenal 27 kelas. Penyakit lain tetap akan dipaksa masuk ke salah satunya, itulah gunanya zona tolak.\n- Dilatih di CPU dengan subsampel PlantVillage dan foto 112 px, jadi detail halus hilang.\n- Tomat paling sering salah. Skor lapangan masih jauh dari skor laboratorium.\n- Pemeriksa kualitas foto adalah heuristik sederhana untuk membantu pengguna memotret ulang. Pada uji lapangan terkunci, penandanya belum terbukti meramalkan kesalahan model (galat foto bertanda {QF}, foto lain {QO}).\n- Foto uji PlantDoc berasal dari web dan tidak mewakili semua kondisi lapangan di Indonesia.')
            st.markdown('<div class="label" style="margin-top:1.4rem">Data</div>', unsafe_allow_html=True)
            st.markdown('- PlantVillage: Hughes dan Salathé (2015), foto laboratorium berlatar polos.\n- PlantDoc: Singh dkk. (2020, CoDS-COMAD), foto lapangan dari web, lisensi CC BY 4.0.')
        with b:
            with st.container(key='kelas_card'):
                st.markdown('<div class="label">Ringkasan gejala per kelas</div>', unsafe_allow_html=True)
                pilih_k = st.selectbox('Kelas', classes, label_visibility='collapsed')
                class_info(pilih_k)
                with st.expander('Semua sumber ringkasan gejala'):
                    for k, (nm_, url) in K.SUMBER.items():
                        st.markdown(f'- [{nm_}]({url})')
    footer()
