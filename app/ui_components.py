"""Komponen visual dan gaya antarmuka bertema 'Kertas EKG' untuk aplikasi Streamlit.

Seluruh visual dibuat secara inline (HTML/CSS/Canvas/SVG) tanpa berkas gambar eksternal.
Hanya Google Fonts (Bricolage Grotesque dan Public Sans) yang dimuat dari luar.
Seluruh animasi menghormati preferensi sistem `prefers-reduced-motion: reduce`.
"""

import html as html_lib
import json
import re
from typing import Any, Dict, List, Optional

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

# Palet warna resmi tema 'Kertas EKG'
PALETTE = {
    "bg": "#F6F3F2",
    "ink": "#1B1F3B",
    "ekg_red": "#D62839",
    "teal": "#0F6B7A",
    "ekg_paper": "#FFE8E4",
    "divider": "#E3DAD8",
    "muted": "#6B6470",
    "surface": "#FFFFFF",
}


def inject_ekg_theme_css() -> None:
    """Menyuntikkan Google Fonts, tema terang kertas EKG, topbar, dan gaya komponen Streamlit."""
    css = f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:wght@600;700;800&family=Public+Sans:ital,wght@0,400;0,500;0,600;0,700;1,400&display=swap');

    :root {{
        --ekg-bg: {PALETTE["bg"]};
        --ekg-ink: {PALETTE["ink"]};
        --ekg-red: {PALETTE["ekg_red"]};
        --ekg-teal: {PALETTE["teal"]};
        --ekg-paper: {PALETTE["ekg_paper"]};
        --ekg-divider: {PALETTE["divider"]};
        --ekg-muted: {PALETTE["muted"]};
        --ekg-surface: {PALETTE["surface"]};
    }}

    /* Sembunyikan sidebar sepenuhnya & rapikan chrome bawaan Streamlit */
    [data-testid="stSidebar"],
    [data-testid="stSidebarCollapsedControl"],
    [data-testid="collapsedControl"] {{
        display: none !important;
    }}
    header[data-testid="stHeader"] {{
        background: transparent !important;
        height: 0.4rem !important;
    }}
    #MainMenu, footer {{
        visibility: hidden !important;
        height: 0 !important;
    }}

    /* Latar belakang halaman terang dan tipografi dasar */
    html, body, [data-testid="stAppViewContainer"], .stApp {{
        background-color: var(--ekg-bg) !important;
        color: var(--ekg-ink) !important;
        font-family: 'Public Sans', -apple-system, BlinkMacSystemFont, sans-serif !important;
    }}

    .block-container {{
        max-width: 1140px !important;
        padding-top: 1.2rem !important;
        padding-bottom: 2.5rem !important;
        padding-left: 2rem !important;
        padding-right: 2rem !important;
    }}

    /* Tipografi judul: Bricolage Grotesque dengan letter-spacing negatif tipis */
    h1, h2, h3, .ekg-h1, .ekg-h2, .ekg-h3 {{
        font-family: 'Bricolage Grotesque', 'Public Sans', sans-serif !important;
        color: var(--ekg-ink) !important;
        letter-spacing: -0.028em !important;
        line-height: 1.12 !important;
    }}
    .ekg-h1 {{
        font-size: clamp(2.1rem, 3.6vw, 3.05rem);
        font-weight: 800;
        margin: 0.4rem 0 0.85rem 0;
        max-width: 24ch;
    }}
    .ekg-h2 {{
        font-size: clamp(1.45rem, 2.3vw, 1.9rem);
        font-weight: 700;
        margin: 0 0 0.5rem 0;
    }}
    .ekg-h3 {{
        font-size: 1.15rem;
        font-weight: 700;
        margin: 0 0 0.35rem 0;
    }}

    /* Panjang baris isi < 80 karakter untuk keterbacaan optimal */
    .ekg-lead {{
        font-size: 1.05rem;
        line-height: 1.65;
        color: var(--ekg-muted);
        max-width: 68ch;
        margin: 0 0 1.4rem 0;
    }}
    .ekg-prose {{
        font-size: 0.98rem;
        line-height: 1.68;
        color: var(--ekg-ink);
        max-width: 72ch;
    }}
    .ekg-muted {{
        color: var(--ekg-muted);
        font-size: 0.9rem;
        line-height: 1.55;
        max-width: 72ch;
    }}

    /* Bilah navigasi atas (topbar) */
    .ekg-topbar-wrap {{
        border-bottom: 1px solid var(--ekg-divider);
        padding-bottom: 0.55rem;
        margin-bottom: 1.4rem;
    }}
    .ekg-brand {{
        display: inline-flex;
        align-items: center;
        gap: 0.45rem;
        font-family: 'Bricolage Grotesque', sans-serif;
        font-weight: 800;
        font-size: 1.08rem;
        letter-spacing: -0.025em;
        color: var(--ekg-ink);
        white-space: nowrap;
    }}
    .ekg-brand-sub {{
        font-family: 'Public Sans', sans-serif;
        font-weight: 500;
        font-size: 0.78rem;
        color: var(--ekg-muted);
        margin-left: 0.2rem;
    }}
    @media (max-width: 1060px) {{
        .ekg-brand-sub {{
            display: none !important;
        }}
    }}

    /* Penyesuaian ukuran tombol pill khusus di bilah atas agar tidak pernah terpotong elipsis */
    [class*="st-key-topbar_nav_"] button {{
        padding: 0.36rem 0.55rem !important;
        font-size: 0.85rem !important;
        min-height: 2.15rem !important;
        white-space: nowrap !important;
    }}
    [class*="st-key-topbar_nav_"] button p {{
        white-space: nowrap !important;
        overflow: visible !important;
        text-overflow: clip !important;
    }}

    /* Transisi halus hanya saat berganti halaman */
    @keyframes ekgPageSwap {{
        from {{ opacity: 0.01; transform: translateY(4px); }}
        to {{ opacity: 1; transform: translateY(0); }}
    }}
    .ekg-page-body {{
        animation: ekgPageSwap 220ms ease-out;
    }}

    /* Tombol berbentuk pill (radius penuh) dengan respon hover/active */
    div.stButton > button,
    div.stFormSubmitButton > button {{
        border-radius: 999px !important;
        font-family: 'Public Sans', sans-serif !important;
        font-weight: 600 !important;
        font-size: 0.92rem !important;
        padding: 0.48rem 1.25rem !important;
        transition: background-color 160ms ease, color 160ms ease, border-color 160ms ease, transform 120ms ease !important;
    }}
    div.stButton > button:active,
    div.stFormSubmitButton > button:active {{
        transform: scale(0.985) !important;
    }}

    /* Tombol primer merah EKG */
    div.stButton > button[kind="primary"],
    div.stFormSubmitButton > button[kind="primary"] {{
        background-color: var(--ekg-red) !important;
        color: #FFFFFF !important;
        border: 1px solid var(--ekg-red) !important;
    }}
    div.stButton > button[kind="primary"]:hover,
    div.stFormSubmitButton > button[kind="primary"]:hover {{
        background-color: #B71F2E !important;
        border-color: #B71F2E !important;
    }}

    /* Tombol sekunder outline tinta */
    div.stButton > button[kind="secondary"] {{
        background-color: transparent !important;
        color: var(--ekg-ink) !important;
        border: 1px solid var(--ekg-divider) !important;
    }}
    div.stButton > button[kind="secondary"]:hover {{
        background-color: #EDE6E4 !important;
        border-color: var(--ekg-ink) !important;
    }}

    /* Tombol navigasi topbar khusus di dalam container .ekg-nav-row */
    .ekg-nav-active > div.stButton > button {{
        background-color: var(--ekg-ink) !important;
        color: var(--ekg-bg) !important;
        border-color: var(--ekg-ink) !important;
    }}
    .ekg-nav-active > div.stButton > button:hover {{
        background-color: #2A3057 !important;
        border-color: #2A3057 !important;
    }}

    /* Input form: radius 10px (berbeda dari tombol pill & panel hero besar) */
    [data-baseweb="input"] > div,
    [data-baseweb="select"] > div,
    .stNumberInput > div > div {{
        border-radius: 10px !important;
        border-color: #D8CECC !important;
        background-color: #FFFFFF !important;
        color: var(--ekg-ink) !important;
    }}
    [data-baseweb="input"] > div:focus-within,
    [data-baseweb="select"] > div:focus-within {{
        border-color: var(--ekg-teal) !important;
        box-shadow: 0 0 0 2px rgba(15, 107, 122, 0.14) !important;
    }}

    /* Form container rapi tanpa bayangan abu-abu berat */
    [data-testid="stForm"] {{
        background-color: #FFFFFF !important;
        border: 1px solid var(--ekg-divider) !important;
        border-radius: 16px !important;
        padding: 1.5rem 1.5rem 1.25rem 1.5rem !important;
    }}

    /* Garis pemisah struktural */
    .ekg-rule {{
        border: 0;
        border-top: 1px solid var(--ekg-divider);
        margin: 2rem 0;
    }}

    /* Bagian daftar 4 institusi dengan bar proporsi (non-kartu, berbasis garis) */
    .ekg-inst-list {{
        border-top: 1px solid var(--ekg-divider);
        margin-top: 1rem;
    }}
    .ekg-inst-row {{
        display: grid;
        grid-template-columns: minmax(210px, 1.35fr) minmax(160px, 1.4fr) auto;
        align-items: center;
        gap: 1rem;
        padding: 0.9rem 0;
        border-bottom: 1px solid var(--ekg-divider);
    }}
    .ekg-inst-name {{
        font-weight: 600;
        color: var(--ekg-ink);
        font-size: 0.96rem;
    }}
    .ekg-inst-meta {{
        font-size: 0.84rem;
        color: var(--ekg-muted);
        margin-top: 0.12rem;
    }}
    .ekg-bar-track {{
        width: 100%;
        height: 10px;
        background-color: #EAE2E0;
        border-radius: 999px;
        overflow: hidden;
    }}
    .ekg-bar-fill {{
        height: 100%;
        border-radius: 999px;
    }}
    .ekg-inst-count {{
        font-family: 'Bricolage Grotesque', sans-serif;
        font-weight: 700;
        font-size: 0.98rem;
        color: var(--ekg-ink);
        text-align: right;
        white-space: nowrap;
    }}

    /* Langkah berurutan (1-4) pada bagian Cara kerja */
    .ekg-steps-grid {{
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 1.25rem;
        margin-top: 1.25rem;
        border-top: 1px solid var(--ekg-divider);
        padding-top: 1.25rem;
    }}
    @media (max-width: 860px) {{
        .ekg-steps-grid {{
            grid-template-columns: repeat(2, minmax(0, 1fr));
        }}
        .ekg-inst-row {{
            grid-template-columns: 1fr;
            gap: 0.45rem;
        }}
        .ekg-inst-count {{
            text-align: left;
        }}
    }}
    .ekg-step-num {{
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 26px;
        height: 26px;
        border-radius: 999px;
        background-color: var(--ekg-paper);
        color: var(--ekg-red);
        font-family: 'Bricolage Grotesque', sans-serif;
        font-weight: 800;
        font-size: 0.85rem;
        margin-bottom: 0.5rem;
    }}
    .ekg-step-title {{
        font-family: 'Bricolage Grotesque', sans-serif;
        font-weight: 700;
        font-size: 1rem;
        color: var(--ekg-ink);
        margin-bottom: 0.3rem;
    }}
    .ekg-step-desc {{
        font-size: 0.88rem;
        line-height: 1.55;
        color: var(--ekg-muted);
    }}

    /* Pita ringkasan metrik datar (garis pemisah, bukan kartu berbayangan) */
    .ekg-stat-strip {{
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
        gap: 1rem;
        border-top: 1px solid var(--ekg-divider);
        border-bottom: 1px solid var(--ekg-divider);
        padding: 1rem 0;
        margin: 1rem 0 1.25rem 0;
    }}
    .ekg-stat-label {{
        font-size: 0.82rem;
        color: var(--ekg-muted);
        margin-bottom: 0.2rem;
    }}
    .ekg-stat-value {{
        font-family: 'Bricolage Grotesque', sans-serif;
        font-weight: 800;
        font-size: 1.45rem;
        color: var(--ekg-ink);
        letter-spacing: -0.02em;
    }}
    .ekg-stat-sub {{
        font-size: 0.8rem;
        color: var(--ekg-teal);
        margin-top: 0.1rem;
    }}

    /* Kotak catatan editorial tipis (untuk info model / batas penggunaan) */
    .ekg-note-box {{
        background-color: #FFFFFF;
        border: 1px solid var(--ekg-divider);
        border-left: 3px solid var(--ekg-teal);
        border-radius: 10px;
        padding: 0.85rem 1.05rem;
        font-size: 0.9rem;
        line-height: 1.55;
        color: var(--ekg-ink);
        max-width: 76ch;
        margin: 0.6rem 0 1rem 0;
    }}
    .ekg-note-box.is-red {{
        border-left-color: var(--ekg-red);
        background-color: #FFF8F7;
    }}

    /* Dataframe & expander bersih */
    [data-testid="stDataFrame"] {{
        border: 1px solid var(--ekg-divider);
        border-radius: 12px;
        overflow: hidden;
    }}
    [data-testid="stExpander"] {{
        background-color: #FFFFFF !important;
        border: 1px solid var(--ekg-divider) !important;
        border-radius: 12px !important;
    }}

    /* Tombol menu aktif di bilah atas — diletakkan setelah gaya tombol sekunder agar selalu menang */
    div[class*="st-key-topbar_active_"] div.stButton > button[kind="secondary"],
    div[class*="st-key-topbar_active_"] button {{
        background-color: #1B1F3B !important;
        color: #F6F3F2 !important;
        border: 1px solid #1B1F3B !important;
        padding: 0.36rem 0.55rem !important;
        font-size: 0.85rem !important;
        min-height: 2.15rem !important;
        white-space: nowrap !important;
    }}
    div[class*="st-key-topbar_active_"] div.stButton > button[kind="secondary"]:hover,
    div[class*="st-key-topbar_active_"] button:hover {{
        background-color: #2A3057 !important;
        border-color: #2A3057 !important;
        color: #FFFFFF !important;
    }}
    div[class*="st-key-topbar_active_"] div.stButton > button[kind="secondary"] p,
    div[class*="st-key-topbar_active_"] button p,
    div[class*="st-key-topbar_active_"] button span {{
        color: #F6F3F2 !important;
        white-space: nowrap !important;
    }}

    /* Perataan teks paragraf rata kiri-kanan untuk halaman Tentang */
    .ekg-justify {{
        text-align: justify !important;
        text-justify: inter-word;
    }}

    /* Sembunyikan ikon anchor link bawaan Streamlit di samping judul */
    a.header-anchor,
    [data-testid="stHeaderActionElements"],
    .stMarkdown h1 a,
    .stMarkdown h2 a,
    .stMarkdown h3 a {{
        display: none !important;
    }}

    /* Sistem tabel terpadu, responsif, dan konsisten untuk SELURUH tabel aplikasi */
    [data-testid="stMarkdownContainer"] .ekg-table-block,
    .stMarkdown .ekg-table-block,
    .ekg-table-block {{
        width: 100%;
        margin: 0.75rem 0 1.5rem 0 !important;
        padding: 0 !important;
    }}
    [data-testid="stMarkdownContainer"] .ekg-table-title,
    .stMarkdown .ekg-table-title,
    .ekg-table-title {{
        font-family: 'Bricolage Grotesque', 'Public Sans', sans-serif !important;
        font-weight: 700 !important;
        font-size: 1.05rem !important;
        line-height: 1.35 !important;
        letter-spacing: -0.02em !important;
        color: var(--ekg-ink) !important;
        text-align: left !important;
        margin: 0 0 0.55rem 0 !important;
        padding: 0 !important;
    }}
    [data-testid="stMarkdownContainer"] .ekg-table-scroll,
    .stMarkdown .ekg-table-scroll,
    .ekg-table-scroll {{
        width: 100%;
        padding: 0 !important;
        margin: 0 !important;
        overflow-x: auto;
        overflow-y: visible;
        -webkit-overflow-scrolling: touch;
        background-color: #FFFFFF;
        border: 1px solid #D4C8C5;
        border-radius: 12px;
        box-shadow: 0 2px 8px rgba(27, 31, 59, 0.04);
        scrollbar-width: thin;
        scrollbar-color: #C9BDBA #F4EEEC;
    }}
    .ekg-table-scroll::-webkit-scrollbar {{
        height: 8px;
    }}
    .ekg-table-scroll::-webkit-scrollbar-track {{
        background: #F4EEEC;
        border-radius: 0 0 12px 12px;
    }}
    .ekg-table-scroll::-webkit-scrollbar-thumb {{
        background: #C9BDBA;
        border-radius: 999px;
    }}
    [data-testid="stMarkdownContainer"] table.ekg-table,
    .stMarkdown table.ekg-table,
    table.ekg-table {{
        display: table !important;
        width: 100% !important;
        min-width: 100%;
        border-collapse: separate !important;
        border-spacing: 0 !important;
        table-layout: auto !important;
        font-family: 'Public Sans', sans-serif !important;
        font-size: 0.855rem !important;
        line-height: 1.48 !important;
        color: var(--ekg-ink) !important;
        margin: 0 !important;
        padding: 0 !important;
        border: none !important;
    }}
    [data-testid="stMarkdownContainer"] table.ekg-table.is-wide,
    .stMarkdown table.ekg-table.is-wide,
    table.ekg-table.is-wide {{
        min-width: max-content !important;
    }}
    [data-testid="stMarkdownContainer"] table.ekg-table thead th,
    .stMarkdown table.ekg-table thead th,
    table.ekg-table thead th {{
        background-color: #1B1F3B !important;
        color: #F6F3F2 !important;
        font-family: 'Public Sans', sans-serif !important;
        font-weight: 600 !important;
        font-size: 0.82rem !important;
        line-height: 1.35 !important;
        letter-spacing: 0.01em !important;
        text-align: center !important;
        vertical-align: middle !important;
        padding: 0.78rem 0.95rem !important;
        border: none !important;
        border-bottom: 2px solid #D62839 !important;
        border-right: 1px solid rgba(246, 243, 242, 0.16) !important;
        white-space: nowrap !important;
    }}
    [data-testid="stMarkdownContainer"] table.ekg-table thead th:first-child,
    table.ekg-table thead th:first-child {{
        border-top-left-radius: 11px !important;
    }}
    [data-testid="stMarkdownContainer"] table.ekg-table thead th:last-child,
    table.ekg-table thead th:last-child {{
        border-right: none !important;
        border-top-right-radius: 11px !important;
    }}
    [data-testid="stMarkdownContainer"] table.ekg-table tbody td,
    .stMarkdown table.ekg-table tbody td,
    table.ekg-table tbody td {{
        font-family: 'Public Sans', sans-serif !important;
        font-size: 0.855rem !important;
        line-height: 1.48 !important;
        padding: 0.66rem 0.95rem !important;
        border: none !important;
        border-bottom: 1px solid #E3DAD8 !important;
        border-right: 1px solid #ECE4E2 !important;
        vertical-align: middle !important;
        color: var(--ekg-ink) !important;
    }}
    [data-testid="stMarkdownContainer"] table.ekg-table tbody td:last-child,
    table.ekg-table tbody td:last-child {{
        border-right: none !important;
    }}
    [data-testid="stMarkdownContainer"] table.ekg-table tbody tr:last-child td,
    table.ekg-table tbody tr:last-child td {{
        border-bottom: none !important;
    }}
    [data-testid="stMarkdownContainer"] table.ekg-table tbody tr:last-child td:first-child,
    table.ekg-table tbody tr:last-child td:first-child {{
        border-bottom-left-radius: 11px !important;
    }}
    [data-testid="stMarkdownContainer"] table.ekg-table tbody tr:last-child td:last-child,
    table.ekg-table tbody tr:last-child td:last-child {{
        border-bottom-right-radius: 11px !important;
    }}
    [data-testid="stMarkdownContainer"] table.ekg-table tbody tr:nth-child(odd) td,
    table.ekg-table tbody tr:nth-child(odd) td {{
        background-color: #FFFFFF !important;
    }}
    [data-testid="stMarkdownContainer"] table.ekg-table tbody tr:nth-child(even) td,
    table.ekg-table tbody tr:nth-child(even) td {{
        background-color: #F5EFED !important;
    }}
    [data-testid="stMarkdownContainer"] table.ekg-table tbody tr:hover td,
    table.ekg-table tbody tr:hover td {{
        background-color: #FFE8E4 !important;
    }}
    [data-testid="stMarkdownContainer"] table.ekg-table td.col-text,
    table.ekg-table td.col-text {{
        text-align: left !important;
        white-space: nowrap !important;
    }}
    [data-testid="stMarkdownContainer"] table.ekg-table td.col-wrap,
    table.ekg-table td.col-wrap {{
        text-align: left !important;
        white-space: normal !important;
        min-width: 240px;
        max-width: 340px;
    }}
    [data-testid="stMarkdownContainer"] table.ekg-table td.col-num,
    table.ekg-table td.col-num {{
        text-align: right !important;
        font-variant-numeric: tabular-nums !important;
        font-feature-settings: "tnum" 1 !important;
        font-weight: 500 !important;
        white-space: nowrap !important;
    }}
    /* Responsif tablet */
    @media (max-width: 992px) {{
        [data-testid="stMarkdownContainer"] table.ekg-table tbody td,
        table.ekg-table tbody td {{
            font-size: 0.82rem !important;
            padding: 0.56rem 0.78rem !important;
        }}
        [data-testid="stMarkdownContainer"] table.ekg-table thead th,
        table.ekg-table thead th {{
            font-size: 0.79rem !important;
            padding: 0.66rem 0.78rem !important;
        }}
    }}
    /* Responsif mobile */
    @media (max-width: 640px) {{
        [data-testid="stMarkdownContainer"] .ekg-table-title,
        .ekg-table-title {{
            font-size: 0.98rem !important;
        }}
        [data-testid="stMarkdownContainer"] table.ekg-table tbody td,
        table.ekg-table tbody td {{
            font-size: 0.78rem !important;
            padding: 0.48rem 0.62rem !important;
        }}
        [data-testid="stMarkdownContainer"] table.ekg-table thead th,
        table.ekg-table thead th {{
            font-size: 0.76rem !important;
            padding: 0.58rem 0.62rem !important;
        }}
    }}

    /* Footer satu baris kecil di semua halaman */
    .ekg-footer {{
        margin-top: 3rem;
        padding-top: 0.9rem;
        border-top: 1px solid var(--ekg-divider);
        font-size: 0.8rem;
        color: var(--ekg-muted);
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        gap: 0.5rem;
    }}
    .ekg-footer a {{
        color: var(--ekg-teal);
        text-decoration: none;
    }}
    .ekg-footer a:hover {{
        text-decoration: underline;
    }}

    /* Hormati prefers-reduced-motion */
    @media (prefers-reduced-motion: reduce) {{
        .ekg-page-body {{
            animation: none !important;
        }}
        div.stButton > button,
        div.stFormSubmitButton > button {{
            transition: none !important;
        }}
    }}
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)


def render_brand_html() -> str:
    """Logo minimal berupa garis pulsa EKG SVG tipis + nama singkat aplikasi."""
    return (
        '<div class="ekg-brand">'
        '<svg width="24" height="20" viewBox="0 0 24 20" fill="none" aria-hidden="true">'
        '<path d="M1 11 H6 L8.5 4 L12 16.5 L15 8.5 L17 11 H23" '
        'stroke="#D62839" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>'
        "</svg>"
        '<span>FedHeart</span>'
        '<span class="ekg-brand-sub">FedAvg · 4 RS</span>'
        "</div>"
    )


def render_ekg_hero_canvas() -> None:
    """Momen utama 1 (Beranda): Monitor EKG di canvas berlatar kertas EKG merah muda (#FFE8E4).

    Menampilkan 4 lajur detak jantung (1 per RS dengan parameter gelombang berbeda untuk
    melambangkan data non-IID) + 1 lajur merah 'Model global' yang dihitung sebagai
    rata-rata BERBOBOT jumlah sampel (303, 293, 123, 199; total 918) layaknya FedAvg.
    Trace bergulir ke kiri, muncul bertahap saat halaman dibuka, dan menghormati
    `prefers-reduced-motion`.
    """
    html = """
    <!DOCTYPE html>
    <html lang="id">
    <head>
      <meta charset="utf-8" />
      <link rel="preconnect" href="https://fonts.googleapis.com">
      <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
      <link href="https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:wght@700;800&family=Public+Sans:wght@400;500;600&display=swap" rel="stylesheet">
      <style>
        * { box-sizing: border-box; margin: 0; padding: 0; }
        body {
          background: transparent;
          font-family: 'Public Sans', sans-serif;
          color: #1B1F3B;
          overflow: hidden;
        }
        .hero-shell {
          background: #FFE8E4;
          border: 1px solid #EBC4BF;
          border-radius: 24px;
          padding: 18px 20px 14px 20px;
          box-shadow: 0 10px 28px rgba(27, 31, 59, 0.05);
        }
        .hero-top {
          display: flex;
          justify-content: space-between;
          align-items: baseline;
          flex-wrap: wrap;
          gap: 8px;
          margin-bottom: 10px;
        }
        .hero-title {
          font-family: 'Bricolage Grotesque', sans-serif;
          font-weight: 700;
          font-size: 15px;
          letter-spacing: -0.02em;
          color: #1B1F3B;
        }
        .hero-legend {
          display: flex;
          align-items: center;
          gap: 14px;
          font-size: 12px;
          color: #6B6470;
        }
        .dot {
          display: inline-block;
          width: 9px;
          height: 9px;
          border-radius: 999px;
          margin-right: 5px;
          vertical-align: middle;
        }
        .canvas-wrap {
          width: 100%;
          border-radius: 14px;
          overflow: hidden;
          border: 1px solid #E8B9B3;
          background: #FFE8E4;
        }
        canvas {
          display: block;
          width: 100%;
          height: 360px;
        }
        .hero-caption {
          margin-top: 9px;
          font-size: 11.5px;
          color: #6B6470;
          display: flex;
          justify-content: space-between;
          flex-wrap: wrap;
          gap: 6px;
        }
      </style>
    </head>
    <body>
      <div class="hero-shell">
        <div class="hero-top">
          <div class="hero-title">Monitor agregasi FedAvg lintas empat institusi medis</div>
          <div class="hero-legend">
            <span><span class="dot" style="background:#0F6B7A;"></span>Lajur lokal tiap RS (non-IID)</span>
            <span><span class="dot" style="background:#D62839;"></span>Model global (rata-rata berbobot n<sub>k</sub>)</span>
          </div>
        </div>
        <div class="canvas-wrap">
          <canvas id="ekgCanvas" aria-label="Ilustrasi monitor EKG empat rumah sakit dan model global FedAvg"></canvas>
        </div>
        <div class="hero-caption">
          <span>Catatan: Gelombang di atas adalah ilustrasi konseptual agregasi bobot FedAvg pada data non-IID, bukan sinyal EKG pasien nyata.</span>
          <span id="motionStatus">Kecepatan gulir: 25 mm/dtk (ilustratif)</span>
        </div>
      </div>

      <script>
      (function () {
        const canvas = document.getElementById("ekgCanvas");
        const ctx = canvas.getContext("2d");
        const statusEl = document.getElementById("motionStatus");
        const reducedMotion = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
        if (reducedMotion) {
          statusEl.textContent = "Mode statis (mengikuti pengaturan reduced-motion)";
        }

        // Parameter visual 4 rumah sakit (sedikit berbeda untuk melambangkan data non-IID)
        const clients = [
          { name: "Cleveland Clinic",      n: 303, period: 1.00, rAmp: 0.96, sDepth: -0.22, stShift:  0.00, tAmp: 0.28, pAmp: 0.13, qrsW: 0.022 },
          { name: "Hungarian (Budapest)",  n: 293, period: 0.88, rAmp: 0.84, sDepth: -0.18, stShift:  0.04, tAmp: 0.24, pAmp: 0.15, qrsW: 0.020 },
          { name: "Zurich (Switzerland)",  n: 123, period: 1.14, rAmp: 0.78, sDepth: -0.34, stShift: -0.18, tAmp: 0.14, pAmp: 0.10, qrsW: 0.029 },
          { name: "VA Long Beach",         n: 199, period: 1.08, rAmp: 0.74, sDepth: -0.28, stShift: -0.10, tAmp: 0.18, pAmp: 0.11, qrsW: 0.026 }
        ];

        // Hitung parameter Model Global secara nyata sebagai rata-rata BERBOBOT jumlah sampel (FedAvg)
        const totalN = clients.reduce((acc, c) => acc + c.n, 0);
        const weightedAvg = (key) => clients.reduce((acc, c) => acc + (c.n / totalN) * c[key], 0);
        const globalTrace = {
          name: "Model global (FedAvg)",
          n: totalN,
          period:  weightedAvg("period"),
          rAmp:    weightedAvg("rAmp"),
          sDepth:  weightedAvg("sDepth"),
          stShift: weightedAvg("stShift"),
          tAmp:    weightedAvg("tAmp"),
          pAmp:    weightedAvg("pAmp"),
          qrsW:    weightedAvg("qrsW"),
          isGlobal: true
        };
        const lanes = [...clients, globalTrace];

        function gauss(x, mu, sigma) {
          const z = (x - mu) / sigma;
          return Math.exp(-0.5 * z * z);
        }

        // Sintesis satu siklus gelombang P-QRS-T dari parameter lajur
        function ekgSample(tSec, cfg) {
          const phase = ((tSec % cfg.period) + cfg.period) % cfg.period / cfg.period;
          const p  = cfg.pAmp * gauss(phase, 0.18, 0.028);
          const q  = -0.12 * gauss(phase, 0.30, 0.011);
          const r  = cfg.rAmp * gauss(phase, 0.33, cfg.qrsW);
          const s  = cfg.sDepth * gauss(phase, 0.365, 0.014);
          const st = cfg.stShift * gauss(phase, 0.44, 0.045);
          const t  = cfg.tAmp * gauss(phase, 0.56, 0.048);
          return p + q + r + s + st + t;
        }

        function resizeCanvas() {
          const dpr = Math.min(window.devicePixelRatio || 1, 2);
          const cssW = canvas.clientWidth || 900;
          const cssH = 360;
          canvas.width = Math.round(cssW * dpr);
          canvas.height = Math.round(cssH * dpr);
          ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
          return { w: cssW, h: cssH };
        }

        function drawEkgGrid(w, h) {
          ctx.fillStyle = "#FFE8E4";
          ctx.fillRect(0, 0, w, h);

          // Grid kecil 1mm (12px) dan grid besar 5mm (60px)
          const minor = 12;
          const major = 60;

          ctx.beginPath();
          ctx.strokeStyle = "rgba(214, 40, 57, 0.11)";
          ctx.lineWidth = 0.7;
          for (let x = 0; x <= w; x += minor) {
            ctx.moveTo(x + 0.5, 0); ctx.lineTo(x + 0.5, h);
          }
          for (let y = 0; y <= h; y += minor) {
            ctx.moveTo(0, y + 0.5); ctx.lineTo(w, y + 0.5);
          }
          ctx.stroke();

          ctx.beginPath();
          ctx.strokeStyle = "rgba(214, 40, 57, 0.22)";
          ctx.lineWidth = 1.0;
          for (let x = 0; x <= w; x += major) {
            ctx.moveTo(x + 0.5, 0); ctx.lineTo(x + 0.5, h);
          }
          for (let y = 0; y <= h; y += major) {
            ctx.moveTo(0, y + 0.5); ctx.lineTo(w, y + 0.5);
          }
          ctx.stroke();
        }

        let startTs = null;
        function renderFrame(ts) {
          if (startTs === null) startTs = ts;
          const elapsed = reducedMotion ? 10.0 : (ts - startTs) / 1000.0;
          const { w, h } = resizeCanvas();
          drawEkgGrid(w, h);

          const labelColW = Math.min(205, Math.max(155, w * 0.22));
          const traceX0 = labelColW + 10;
          const traceW = Math.max(120, w - traceX0 - 14);
          const laneH = h / lanes.length;

          // Muncul bertahap saat halaman dibuka (1.2 detik), langsung 100% jika reduced-motion
          const revealProgress = reducedMotion ? 1.0 : Math.min(1.0, elapsed / 1.25);
          const activeTraceW = traceW * revealProgress;
          const pxPerSec = 105; // kecepatan gulir ke kiri

          lanes.forEach((lane, idx) => {
            const yTop = idx * laneH;
            const baseline = yTop + laneH * 0.64;
            const ampPx = laneH * (lane.isGlobal ? 0.54 : 0.48);

            // Sorotan tipis lembut pada lajur Model Global di baris terakhir
            if (lane.isGlobal) {
              ctx.fillStyle = "rgba(214, 40, 57, 0.065)";
              ctx.fillRect(0, yTop, w, laneH);
              ctx.beginPath();
              ctx.strokeStyle = "rgba(214, 40, 57, 0.35)";
              ctx.lineWidth = 1.2;
              ctx.moveTo(0, yTop + 0.5);
              ctx.lineTo(w, yTop + 0.5);
              ctx.stroke();
            } else if (idx > 0) {
              ctx.beginPath();
              ctx.strokeStyle = "rgba(27, 31, 59, 0.08)";
              ctx.lineWidth = 0.8;
              ctx.moveTo(0, yTop + 0.5);
              ctx.lineTo(w, yTop + 0.5);
              ctx.stroke();
            }

            // Label kiri tiap lajur (bersih dengan latar semi-transparan kertas EKG)
            ctx.fillStyle = "rgba(255, 232, 228, 0.88)";
            ctx.fillRect(6, yTop + 8, labelColW - 8, laneH - 16);

            ctx.font = lane.isGlobal
              ? "700 12.5px 'Bricolage Grotesque', sans-serif"
              : "600 12px 'Public Sans', sans-serif";
            ctx.fillStyle = lane.isGlobal ? "#D62839" : "#1B1F3B";
            ctx.fillText(lane.name, 14, yTop + laneH * 0.44);

            const weightPct = ((lane.n / totalN) * 100).toFixed(1);
            ctx.font = "500 10.8px 'Public Sans', sans-serif";
            ctx.fillStyle = lane.isGlobal ? "#9E1B28" : "#6B6470";
            const subText = lane.isGlobal
              ? `Bobot penuh (N = ${lane.n})`
              : `n = ${lane.n} · bobot ${weightPct}%`;
            ctx.fillText(subText, 14, yTop + laneH * 0.70);

            // Gambar gelombang EKG bergulir ke kiri
            ctx.beginPath();
            const stepPx = 2;
            const maxX = Math.floor(activeTraceW);
            for (let dx = 0; dx <= maxX; dx += stepPx) {
              const x = traceX0 + dx;
              const tAtX = elapsed + dx / pxPerSec;
              const y = baseline - ekgSample(tAtX, lane) * ampPx;
              if (dx === 0) ctx.moveTo(x, y);
              else ctx.lineTo(x, y);
            }
            ctx.strokeStyle = lane.isGlobal ? "#D62839" : "#0F6B7A";
            ctx.lineWidth = lane.isGlobal ? 2.5 : 1.75;
            ctx.lineJoin = "round";
            ctx.lineCap = "round";
            ctx.stroke();

            // Titik pena kecil di ujung kanan trace aktif
            if (!reducedMotion && maxX > 4) {
              const xEnd = traceX0 + maxX;
              const yEnd = baseline - ekgSample(elapsed + maxX / pxPerSec, lane) * ampPx;
              ctx.beginPath();
              ctx.arc(xEnd, yEnd, lane.isGlobal ? 3.5 : 2.6, 0, Math.PI * 2);
              ctx.fillStyle = lane.isGlobal ? "#D62839" : "#0F6B7A";
              ctx.fill();
            }
          });

          if (!reducedMotion) {
            window.requestAnimationFrame(renderFrame);
          }
        }

        window.requestAnimationFrame(renderFrame);
        window.addEventListener("resize", () => {
          if (reducedMotion) renderFrame(0);
        });
      })();
      </script>
    </body>
    </html>
    """
    components.html(html, height=498, scrolling=False)


def render_how_it_works_svg() -> None:
    """Momen utama 2 (Beranda — Cara kerja): Diagram SVG animasi alur FedAvg.

    Titik teal (#0F6B7A) bergerak dari 4 RS menuju server (bobot lokal),
    titik merah (#D62839) bergerak kembali ke 4 RS (model global),
    ikon jantung di server berdenyut halus, dan tiap RS mencantumkan jumlah pasien
    serta keterangan 'data tetap di sini'. Menghormati prefers-reduced-motion.
    """
    html = """
    <!DOCTYPE html>
    <html lang="id">
    <head>
      <meta charset="utf-8" />
      <link rel="preconnect" href="https://fonts.googleapis.com">
      <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
      <link href="https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:wght@700&family=Public+Sans:wght@400;500;600&display=swap" rel="stylesheet">
      <style>
        * { box-sizing: border-box; margin: 0; padding: 0; }
        body {
          background: transparent;
          font-family: 'Public Sans', sans-serif;
          overflow: hidden;
        }
        .diagram-box {
          background: #FFFFFF;
          border: 1px solid #E3DAD8;
          border-radius: 18px;
          padding: 14px 18px 12px 18px;
        }
        svg {
          width: 100%;
          height: auto;
          display: block;
        }
        .rs-title {
          font-family: 'Bricolage Grotesque', sans-serif;
          font-weight: 700;
          font-size: 13.5px;
          fill: #1B1F3B;
        }
        .rs-sub {
          font-family: 'Public Sans', sans-serif;
          font-weight: 500;
          font-size: 11px;
          fill: #6B6470;
        }
        .rs-stay {
          font-family: 'Public Sans', sans-serif;
          font-weight: 600;
          font-size: 10.5px;
          fill: #0F6B7A;
        }
        .srv-title {
          font-family: 'Bricolage Grotesque', sans-serif;
          font-weight: 700;
          font-size: 14.5px;
          fill: #1B1F3B;
        }
        .srv-sub {
          font-family: 'Public Sans', sans-serif;
          font-size: 11px;
          fill: #6B6470;
        }
        @keyframes heartBeat {
          0%, 100% { transform: scale(1); }
          18% { transform: scale(1.13); }
          32% { transform: scale(0.98); }
          48% { transform: scale(1.08); }
          66% { transform: scale(1); }
        }
        .heart-pulse {
          transform-box: fill-box;
          transform-origin: center;
          animation: heartBeat 2.2s ease-in-out infinite;
        }
        .legend-row {
          display: flex;
          justify-content: center;
          flex-wrap: wrap;
          gap: 20px;
          margin-top: 8px;
          padding-top: 8px;
          border-top: 1px solid #EFE8E6;
          font-size: 12px;
          color: #6B6470;
        }
        .pill-dot {
          display: inline-block;
          width: 9px;
          height: 9px;
          border-radius: 999px;
          margin-right: 6px;
          vertical-align: middle;
        }
        @media (prefers-reduced-motion: reduce) {
          .heart-pulse { animation: none !important; }
        }
      </style>
    </head>
    <body>
      <div class="diagram-box">
        <svg viewBox="0 0 920 330" role="img" aria-label="Diagram alur Federated Learning antara empat rumah sakit dan server FedAvg">
          <defs>
            <!-- Jalur dari 4 rumah sakit ke server (bobot lokal) -->
            <path id="up1" d="M 248 56  C 390 56,  450 130, 562 152" />
            <path id="up2" d="M 248 130 C 390 130, 455 152, 562 162" />
            <path id="up3" d="M 248 204 C 390 204, 455 178, 562 172" />
            <path id="up4" d="M 248 278 C 390 278, 450 202, 562 182" />

            <!-- Jalur kembali dari server ke 4 rumah sakit (model global) -->
            <path id="dn1" d="M 562 158 C 452 142, 392 70,  248 70" />
            <path id="dn2" d="M 562 168 C 456 162, 392 144, 248 144" />
            <path id="dn3" d="M 562 178 C 456 188, 392 218, 248 218" />
            <path id="dn4" d="M 562 188 C 452 214, 392 292, 248 292" />
          </defs>

          <!-- Garis jalur tetap -->
          <g fill="none" stroke="#E3DAD8" stroke-width="1.6">
            <use href="#up1" /><use href="#up2" /><use href="#up3" /><use href="#up4" />
          </g>
          <g fill="none" stroke="#F0D3D0" stroke-width="1.3" stroke-dasharray="4 4">
            <use href="#dn1" /><use href="#dn2" /><use href="#dn3" /><use href="#dn4" />
          </g>

          <!-- 4 Node Rumah Sakit (Kiri) -->
          <g transform="translate(18, 26)">
            <rect width="230" height="58" rx="12" fill="#F6F3F2" stroke="#D8CECC" stroke-width="1.2"/>
            <rect x="0" y="10" width="4" height="38" rx="2" fill="#0F6B7A"/>
            <text x="16" y="24" class="rs-title">Cleveland Clinic</text>
            <text x="16" y="40" class="rs-sub">303 pasien · 33,0% bobot</text>
            <text x="16" y="53" class="rs-stay">Data tetap di sini</text>
          </g>

          <g transform="translate(18, 100)">
            <rect width="230" height="58" rx="12" fill="#F6F3F2" stroke="#D8CECC" stroke-width="1.2"/>
            <rect x="0" y="10" width="4" height="38" rx="2" fill="#0F6B7A"/>
            <text x="16" y="24" class="rs-title">Hungarian (Budapest)</text>
            <text x="16" y="40" class="rs-sub">293 pasien · 31,9% bobot</text>
            <text x="16" y="53" class="rs-stay">Data tetap di sini</text>
          </g>

          <g transform="translate(18, 174)">
            <rect width="230" height="58" rx="12" fill="#F6F3F2" stroke="#D8CECC" stroke-width="1.2"/>
            <rect x="0" y="10" width="4" height="38" rx="2" fill="#0F6B7A"/>
            <text x="16" y="24" class="rs-title">Zurich (Switzerland)</text>
            <text x="16" y="40" class="rs-sub">123 pasien · 13,4% bobot</text>
            <text x="16" y="53" class="rs-stay">Data tetap di sini</text>
          </g>

          <g transform="translate(18, 248)">
            <rect width="230" height="58" rx="12" fill="#F6F3F2" stroke="#D8CECC" stroke-width="1.2"/>
            <rect x="0" y="10" width="4" height="38" rx="2" fill="#0F6B7A"/>
            <text x="16" y="24" class="rs-title">VA Long Beach</text>
            <text x="16" y="40" class="rs-sub">199 pasien · 21,7% bobot</text>
            <text x="16" y="53" class="rs-stay">Data tetap di sini</text>
          </g>

          <!-- Label jalur tengah -->
          <text x="405" y="28" text-anchor="middle" class="rs-stay">Bobot lokal (1.729 parameter)</text>
          <text x="405" y="318" text-anchor="middle" font-family="Public Sans, sans-serif" font-size="10.8" font-weight="600" fill="#D62839">Model global hasil rata-rata berbobot</text>

          <!-- Node Server Agregasi FedAvg (Kanan) -->
          <g transform="translate(566, 86)">
            <rect width="332" height="162" rx="20" fill="#FFE8E4" stroke="#E5B6B1" stroke-width="1.4"/>
            <!-- Lingkaran dan ikon jantung berdenyut -->
            <circle cx="64" cy="81" r="34" fill="#FFFFFF" stroke="#E5B6B1" stroke-width="1.2"/>
            <g class="heart-pulse">
              <path d="M 64 95 C 64 95, 45 83, 45 71 C 45 64.5, 50 60, 55.8 60 C 59.6 60, 62.6 62.1, 64 65 C 65.4 62.1, 68.4 60, 72.2 60 C 78 60, 83 64.5, 83 71 C 83 83, 64 95, 64 95 Z"
                    fill="#D62839" opacity="0.16" stroke="#D62839" stroke-width="2" stroke-linejoin="round"/>
              <path d="M 52 76 H 58 L 60.5 70 L 64 81 L 67 73 L 69 76 H 76"
                    fill="none" stroke="#D62839" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>
            </g>
            <text x="114" y="56" class="srv-title">Server agregasi FedAvg</text>
            <text x="114" y="77" class="srv-sub">Hanya menerima bobot model,</text>
            <text x="114" y="94" class="srv-sub">bukan baris rekam medis.</text>
            <rect x="114" y="109" width="194" height="32" rx="8" fill="#FFFFFF" stroke="#E5B6B1" stroke-width="1"/>
            <text x="126" y="129" font-family="Public Sans, sans-serif" font-size="11.2" font-weight="600" fill="#1B1F3B">w_global = Σ (n_k / 918) · w_k</text>
          </g>

          <!-- Titik animasi teal (RS -> Server) & merah (Server -> RS) -->
          <g id="animatedDots">
            <circle r="5.2" fill="#0F6B7A">
              <animateMotion dur="3.4s" repeatCount="indefinite" begin="0s"><mpath href="#up1"/></animateMotion>
            </circle>
            <circle r="5.2" fill="#0F6B7A">
              <animateMotion dur="3.4s" repeatCount="indefinite" begin="0.35s"><mpath href="#up2"/></animateMotion>
            </circle>
            <circle r="5.2" fill="#0F6B7A">
              <animateMotion dur="3.4s" repeatCount="indefinite" begin="0.7s"><mpath href="#up3"/></animateMotion>
            </circle>
            <circle r="5.2" fill="#0F6B7A">
              <animateMotion dur="3.4s" repeatCount="indefinite" begin="1.05s"><mpath href="#up4"/></animateMotion>
            </circle>

            <circle r="5.2" fill="#D62839">
              <animateMotion dur="3.4s" repeatCount="indefinite" begin="1.7s"><mpath href="#dn1"/></animateMotion>
            </circle>
            <circle r="5.2" fill="#D62839">
              <animateMotion dur="3.4s" repeatCount="indefinite" begin="2.05s"><mpath href="#dn2"/></animateMotion>
            </circle>
            <circle r="5.2" fill="#D62839">
              <animateMotion dur="3.4s" repeatCount="indefinite" begin="2.4s"><mpath href="#dn3"/></animateMotion>
            </circle>
            <circle r="5.2" fill="#D62839">
              <animateMotion dur="3.4s" repeatCount="indefinite" begin="2.75s"><mpath href="#dn4"/></animateMotion>
            </circle>
          </g>

          <!-- Fallback statis jika prefers-reduced-motion aktif -->
          <g id="staticDots" style="display:none;">
            <circle cx="402" cy="96"  r="5.2" fill="#0F6B7A"/>
            <circle cx="402" cy="142" r="5.2" fill="#0F6B7A"/>
            <circle cx="402" cy="190" r="5.2" fill="#0F6B7A"/>
            <circle cx="402" cy="236" r="5.2" fill="#0F6B7A"/>
            <circle cx="432" cy="116" r="5.2" fill="#D62839"/>
            <circle cx="432" cy="158" r="5.2" fill="#D62839"/>
            <circle cx="432" cy="198" r="5.2" fill="#D62839"/>
            <circle cx="432" cy="248" r="5.2" fill="#D62839"/>
          </g>
        </svg>

        <div class="legend-row">
          <span><span class="pill-dot" style="background:#0F6B7A;"></span>Titik teal: bobot lokal dikirim ke server</span>
          <span><span class="pill-dot" style="background:#D62839;"></span>Titik merah: model global dikirim balik ke tiap rumah sakit</span>
        </div>
      </div>

      <script>
        if (window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
          document.getElementById("animatedDots").style.display = "none";
          document.getElementById("staticDots").style.display = "block";
        }
      </script>
    </body>
    </html>
    """
    components.html(html, height=425, scrolling=False)


def render_ekg_probability_gauge(
    probability: float,
    predicted_label: int,
    risk_level: str,
    model_label: str,
    model_note: str,
    threshold: float = 0.5,
) -> None:
    """Visual hasil prediksi bergaya pita kertas EKG (SVG inline, tanpa emoji)."""
    pct = max(0.0, min(100.0, probability * 100.0))
    thresh_pct = threshold * 100.0
    is_pos = predicted_label == 1
    accent = PALETTE["ekg_red"] if is_pos else PALETTE["teal"]
    status_headline = (
        "Terindikasi risiko penyakit jantung (kelas 1)"
        if is_pos
        else "Tidak terindikasi penyakit jantung (kelas 0)"
    )

    # Koordinat pita 0..100 pada lebar 600px (x dari 24 ke 576)
    x0, x1 = 24.0, 576.0
    span = x1 - x0
    marker_x = x0 + (pct / 100.0) * span
    thresh_x = x0 + (thresh_pct / 100.0) * span

    html = f"""
    <div style="
        background:#FFFFFF;
        border:1px solid #E3DAD8;
        border-radius:18px;
        padding:1.35rem 1.5rem;
        margin-top:1.1rem;
    ">
      <div style="display:flex;justify-content:space-between;align-items:baseline;flex-wrap:wrap;gap:0.75rem;">
        <div>
          <div style="font-size:0.84rem;color:#6B6470;margin-bottom:0.2rem;">Hasil estimasi model</div>
          <div style="font-family:'Bricolage Grotesque',sans-serif;font-weight:800;font-size:1.35rem;letter-spacing:-0.025em;color:{accent};">
            {status_headline}
          </div>
        </div>
        <div style="text-align:right;">
          <div style="font-family:'Bricolage Grotesque',sans-serif;font-weight:800;font-size:2.1rem;letter-spacing:-0.03em;color:#1B1F3B;line-height:1;">
            {pct:.2f}%
          </div>
          <div style="font-size:0.84rem;color:#6B6470;margin-top:0.2rem;">Kategori risiko: <strong style="color:#1B1F3B;">{risk_level}</strong></div>
        </div>
      </div>

      <!-- Pita gauge bergaya kertas EKG -->
      <div style="margin:1.1rem 0 0.9rem 0;background:#FFE8E4;border:1px solid #EBC4BF;border-radius:12px;padding:10px 12px;">
        <svg viewBox="0 0 600 84" style="width:100%;height:auto;display:block;" role="img" aria-label="Pita probabilitas prediksi {pct:.2f} persen">
          <!-- Grid kertas EKG halus -->
          <g stroke="rgba(214,40,57,0.14)" stroke-width="0.8">
            <line x1="24" y1="20" x2="576" y2="20"/>
            <line x1="24" y1="44" x2="576" y2="44"/>
            <line x1="24" y1="68" x2="576" y2="68"/>
            <line x1="162" y1="8" x2="162" y2="74"/>
            <line x1="300" y1="8" x2="300" y2="74"/>
            <line x1="438" y1="8" x2="438" y2="74"/>
          </g>
          <!-- Rel dasar -->
          <rect x="{x0}" y="36" width="{span}" height="16" rx="8" fill="#FFFFFF" stroke="#E5B6B1" stroke-width="1"/>
          <!-- Zona aktif -->
          <rect x="{x0}" y="36" width="{max(6.0, marker_x - x0):.1f}" height="16" rx="8" fill="{accent}" opacity="0.86"/>
          <!-- Garis ambang klasifikasi 50% -->
          <line x1="{thresh_x:.1f}" y1="22" x2="{thresh_x:.1f}" y2="62" stroke="#1B1F3B" stroke-width="1.6" stroke-dasharray="3 3"/>
          <text x="{thresh_x:.1f}" y="17" text-anchor="middle" font-family="Public Sans, sans-serif" font-size="10.5" font-weight="600" fill="#1B1F3B">Ambang 50%</text>
          <!-- Penanda posisi pasien -->
          <circle cx="{marker_x:.1f}" cy="44" r="9" fill="#FFFFFF" stroke="{accent}" stroke-width="3"/>
          <!-- Label skala bawah -->
          <text x="{x0}" y="76" font-family="Public Sans, sans-serif" font-size="10.5" fill="#6B6470">0% (rendah)</text>
          <text x="{thresh_x:.1f}" y="76" text-anchor="middle" font-family="Public Sans, sans-serif" font-size="10.5" fill="#6B6470">50%</text>
          <text x="{x1}" y="76" text-anchor="end" font-family="Public Sans, sans-serif" font-size="10.5" fill="#6B6470">100% (tinggi)</text>
        </svg>
      </div>

      <div style="font-size:0.88rem;color:#6B6470;line-height:1.55;max-width:74ch;">
        <strong style="color:#1B1F3B;">Model yang digunakan:</strong> {model_label}. {model_note}
      </div>
    </div>
    """
    st.markdown(html, unsafe_allow_html=True)


def render_animated_convergence_chart(history_records: List[Dict[str, Any]]) -> None:
    """Kurva konvergensi interaktif (Canvas + tooltip hover + animasi tergambar saat simulasi selesai).

    Menampilkan panel kiri (Global Val Loss vs Local Train Loss) dan panel kanan
    (Global Val ROC-AUC & Global Val F1) dalam palet tema kertas EKG.
    """
    payload_json = json.dumps(history_records)
    html = f"""
    <!DOCTYPE html>
    <html lang="id">
    <head>
      <meta charset="utf-8" />
      <link rel="preconnect" href="https://fonts.googleapis.com">
      <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
      <link href="https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:wght@700&family=Public+Sans:wght@400;500;600&display=swap" rel="stylesheet">
      <style>
        * {{ box-sizing: border-box; margin: 0; padding: 0; }}
        body {{
          background: transparent;
          font-family: 'Public Sans', sans-serif;
          color: #1B1F3B;
          overflow: hidden;
        }}
        .grid-two {{
          display: grid;
          grid-template-columns: 1fr 1fr;
          gap: 14px;
        }}
        @media (max-width: 720px) {{
          .grid-two {{ grid-template-columns: 1fr; }}
        }}
        .panel {{
          background: #FFFFFF;
          border: 1px solid #E3DAD8;
          border-radius: 16px;
          padding: 14px 16px 12px 16px;
          position: relative;
        }}
        .panel-title {{
          font-family: 'Bricolage Grotesque', sans-serif;
          font-weight: 700;
          font-size: 14px;
          letter-spacing: -0.02em;
          margin-bottom: 6px;
        }}
        .legend {{
          display: flex;
          gap: 14px;
          font-size: 11.5px;
          color: #6B6470;
          margin-bottom: 8px;
          flex-wrap: wrap;
        }}
        .sw {{
          display: inline-block;
          width: 12px;
          height: 3px;
          border-radius: 2px;
          vertical-align: middle;
          margin-right: 5px;
        }}
        canvas {{
          width: 100%;
          height: 230px;
          display: block;
          cursor: crosshair;
        }}
        .tip {{
          font-size: 11.5px;
          color: #6B6470;
          margin-top: 6px;
          min-height: 18px;
        }}
      </style>
    </head>
    <body>
      <div class="grid-two">
        <div class="panel">
          <div class="panel-title">Konvergensi loss per ronde</div>
          <div class="legend">
            <span><span class="sw" style="background:#D62839;"></span>Global validation loss</span>
            <span><span class="sw" style="background:#0F6B7A;"></span>Rata-rata local train loss</span>
          </div>
          <canvas id="lossCanvas"></canvas>
          <div class="tip" id="lossTip">Arahkan kursor ke grafik untuk melihat nilai tiap ronde.</div>
        </div>
        <div class="panel">
          <div class="panel-title">Metrik validasi global per ronde</div>
          <div class="legend">
            <span><span class="sw" style="background:#D62839;"></span>Global val ROC-AUC</span>
            <span><span class="sw" style="background:#0F6B7A;"></span>Global val F1</span>
          </div>
          <canvas id="metCanvas"></canvas>
          <div class="tip" id="metTip">Arahkan kursor ke grafik untuk melihat nilai tiap ronde.</div>
        </div>
      </div>

      <script>
      (function () {{
        const data = {payload_json};
        const reduced = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

        function buildChart(canvasId, tipId, seriesList, yBounds) {{
          const canvas = document.getElementById(canvasId);
          const tip = document.getElementById(tipId);
          const ctx = canvas.getContext("2d");
          let hoverIdx = -1;
          let animStart = null;
          const animDur = reduced ? 0 : 750;

          function draw(progress) {{
            const dpr = Math.min(window.devicePixelRatio || 1, 2);
            const w = canvas.clientWidth || 440;
            const h = 230;
            canvas.width = Math.round(w * dpr);
            canvas.height = Math.round(h * dpr);
            ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

            const pad = {{ l: 42, r: 16, t: 12, b: 28 }};
            const pw = w - pad.l - pad.r;
            const ph = h - pad.t - pad.b;

            ctx.clearRect(0, 0, w, h);

            let minY = yBounds ? yBounds[0] : Infinity;
            let maxY = yBounds ? yBounds[1] : -Infinity;
            if (!yBounds) {{
              seriesList.forEach(s => data.forEach(d => {{
                const v = Number(d[s.key]);
                if (!Number.isNaN(v)) {{ minY = Math.min(minY, v); maxY = Math.max(maxY, v); }}
              }}));
              const m = (maxY - minY) * 0.14 || 0.05;
              minY = Math.max(0, minY - m);
              maxY = maxY + m;
            }}

            const xAt = (i) => data.length <= 1 ? pad.l + pw / 2 : pad.l + (i / (data.length - 1)) * pw;
            const yAt = (v) => pad.t + (1 - (v - minY) / (maxY - minY || 1)) * ph;

            // Grid horizontal tipis
            ctx.font = "500 10.5px 'Public Sans', sans-serif";
            ctx.fillStyle = "#6B6470";
            for (let g = 0; g <= 4; g++) {{
              const val = minY + (g / 4) * (maxY - minY);
              const y = yAt(val);
              ctx.beginPath();
              ctx.strokeStyle = "#EFE8E6";
              ctx.lineWidth = 1;
              ctx.moveTo(pad.l, y); ctx.lineTo(w - pad.r, y);
              ctx.stroke();
              ctx.fillText(val.toFixed(2), 4, y + 3.5);
            }}

            // Label sumbu X (ronde)
            const stepTick = Math.max(1, Math.ceil(data.length / 6));
            data.forEach((d, i) => {{
              if (i % stepTick === 0 || i === data.length - 1) {{
                const x = xAt(i);
                ctx.fillStyle = "#6B6470";
                ctx.textAlign = "center";
                ctx.fillText("R" + d.round, x, h - 8);
              }}
            }});
            ctx.textAlign = "left";

            // Clip animasi garis yang tergambar dari kiri ke kanan
            ctx.save();
            ctx.beginPath();
            ctx.rect(pad.l - 4, 0, (pw + 8) * progress, h);
            ctx.clip();

            seriesList.forEach(s => {{
              ctx.beginPath();
              data.forEach((d, i) => {{
                const x = xAt(i), y = yAt(Number(d[s.key]));
                if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
              }});
              ctx.strokeStyle = s.color;
              ctx.lineWidth = s.width || 2.2;
              if (s.dashed) ctx.setLineDash([5, 4]); else ctx.setLineDash([]);
              ctx.stroke();
              ctx.setLineDash([]);

              data.forEach((d, i) => {{
                const x = xAt(i), y = yAt(Number(d[s.key]));
                ctx.beginPath();
                ctx.arc(x, y, i === hoverIdx ? 4.6 : 2.8, 0, Math.PI * 2);
                ctx.fillStyle = s.color;
                ctx.fill();
              }});
            }});
            ctx.restore();

            // Garis panduan hover
            if (hoverIdx >= 0 && hoverIdx < data.length) {{
              const hx = xAt(hoverIdx);
              ctx.beginPath();
              ctx.strokeStyle = "rgba(27,31,59,0.28)";
              ctx.lineWidth = 1;
              ctx.setLineDash([3, 3]);
              ctx.moveTo(hx, pad.t); ctx.lineTo(hx, pad.t + ph);
              ctx.stroke();
              ctx.setLineDash([]);
            }}
          }}

          function animate(ts) {{
            if (animStart === null) animStart = ts;
            const prog = animDur === 0 ? 1 : Math.min(1, (ts - animStart) / animDur);
            draw(prog);
            if (prog < 1) requestAnimationFrame(animate);
          }}
          requestAnimationFrame(animate);

          canvas.addEventListener("mousemove", (e) => {{
            const rect = canvas.getBoundingClientRect();
            const mx = e.clientX - rect.left;
            const padL = 42, pw = rect.width - 58;
            const ratio = Math.max(0, Math.min(1, (mx - padL) / (pw || 1)));
            hoverIdx = Math.round(ratio * (data.length - 1));
            const row = data[hoverIdx];
            const parts = seriesList.map(s => `${{s.label}}: <strong>${{Number(row[s.key]).toFixed(4)}}</strong>`);
            tip.innerHTML = `Ronde ${{row.round}} — ` + parts.join(" · ");
            draw(1);
          }});
          canvas.addEventListener("mouseleave", () => {{
            hoverIdx = -1;
            tip.textContent = "Arahkan kursor ke grafik untuk melihat nilai tiap ronde.";
            draw(1);
          }});
        }}

        buildChart("lossCanvas", "lossTip", [
          {{ key: "global_val_loss", label: "Global val loss", color: "#D62839", width: 2.5 }},
          {{ key: "mean_local_train_loss", label: "Local train loss", color: "#0F6B7A", width: 2.0, dashed: true }}
        ], null);

        buildChart("metCanvas", "metTip", [
          {{ key: "global_val_roc_auc", label: "ROC-AUC", color: "#D62839", width: 2.5 }},
          {{ key: "global_val_f1", label: "F1", color: "#0F6B7A", width: 2.1 }}
        ], [0.5, 1.0]);
      }})();
      </script>
    </body>
    </html>
    """
    components.html(html, height=330, scrolling=False)


_NUMERIC_STR_RE = re.compile(
    r"^\s*[-+]?\d[\d.,]*(\s*(±|\+-)\s*\d[\d.,]*)?\s*%?\s*$"
)


def _classify_column_kind(series: pd.Series) -> str:
    """Menentukan perataan kolom secara otomatis tanpa mengubah isi data:
    - 'num'  : angka, persentase, metrik (termasuk format 'mean ± std') -> rata kanan
    - 'wrap' : teks keterangan sangat panjang (> 56 karakter, misal catatan reliabilitas) -> rata kiri, bungkus baris
    - 'text' : teks kategori dan nama (tidak dipotong / tidak patah sempit) -> rata kiri
    """
    if pd.api.types.is_numeric_dtype(series):
        return "num"

    non_null = [str(v).strip() for v in series.dropna().tolist() if str(v).strip() != ""]
    if non_null and all(_NUMERIC_STR_RE.match(v) is not None for v in non_null):
        return "num"

    max_len = max((len(v) for v in non_null), default=0)
    return "wrap" if max_len > 56 else "text"


def _format_cell_display(val: Any) -> str:
    """Memformat sel tampilan secara aman tanpa mengubah nilai atau struktur kolom."""
    if pd.isna(val):
        return "—"
    if isinstance(val, float):
        if val.is_integer():
            return str(int(val))
        return f"{val:.4f}" if abs(val) < 10 else f"{val:.2f}"
    return str(val)


def render_styled_table(
    df: pd.DataFrame,
    title: Optional[str] = None,
) -> None:
    """Merender tabel HTML responsif yang konsisten di seluruh aplikasi web:
    - Judul tabel rata kiri.
    - Header kolom rata tengah berlatar tegas (#1B1F3B) dengan aksen garis bawah EKG.
    - Teks kategori/nama/keterangan rata kiri.
    - Angka/persentase/metrik/hasil perhitungan rata kanan (tabular-nums).
    - Lebar kolom proporsional berbasis <colgroup>, tanpa teks terpotong, border tipis,
      zebra striping jelas, dan horizontal scrolling untuk tabel banyak kolom.
    """
    cols = list(df.columns)
    col_kinds = {col: _classify_column_kind(df[col]) for col in cols}

    # Hitung bobot lebar proporsional tiap kolom berdasarkan panjang header & isi terformat
    formatted_rows: List[List[str]] = []
    col_max_chars: Dict[Any, int] = {col: len(str(col)) for col in cols}
    for _, row in df.iterrows():
        fmt_row: List[str] = []
        for col in cols:
            txt = _format_cell_display(row[col])
            fmt_row.append(txt)
            # Batasi pengaruh teks keterangan sangat panjang agar tidak menekan kolom lain
            eff_len = min(len(txt), 48 if col_kinds[col] == "wrap" else 54)
            if eff_len > col_max_chars[col]:
                col_max_chars[col] = eff_len
        formatted_rows.append(fmt_row)

    # Aktifkan mode is-wide (horizontal scroll lebar) hanya untuk tabel berkolom banyak (>= 6 kolom)
    is_wide_table = len(cols) >= 6
    table_cls = "ekg-table is-wide" if is_wide_table else "ekg-table"

    colgroup_parts: List[str] = ["<colgroup>"]
    if is_wide_table:
        for col in cols:
            min_px = max(86, min(280, int((col_max_chars[col] + 3) * 7.6)))
            colgroup_parts.append(f'<col style="min-width:{min_px}px;">')
    else:
        weights = [max(10, col_max_chars[c] + 3) for c in cols]
        w_sum = float(sum(weights))
        for w in weights:
            pct = 100.0 * w / w_sum
            colgroup_parts.append(f'<col style="width:{pct:.2f}%;">')
    colgroup_parts.append("</colgroup>")

    kind_to_class = {"num": "col-num", "wrap": "col-wrap", "text": "col-text"}

    parts: List[str] = ['<div class="ekg-table-block">']
    if title:
        parts.append(f'<div class="ekg-table-title">{html_lib.escape(title)}</div>')
    parts.append(
        f'<div class="ekg-table-scroll" style="padding:0;margin:0;">'
        f'<table class="{table_cls}" style="margin:0;padding:0;width:100%;border-collapse:separate;border-spacing:0;">'
    )
    parts.extend(colgroup_parts)
    parts.append("<thead><tr>")
    for col in cols:
        parts.append(f"<th>{html_lib.escape(str(col))}</th>")
    parts.append("</tr></thead><tbody>")

    for fmt_row in formatted_rows:
        parts.append("<tr>")
        for col, txt in zip(cols, fmt_row):
            cls = kind_to_class[col_kinds[col]]
            parts.append(f'<td class="{cls}">{html_lib.escape(txt)}</td>')
        parts.append("</tr>")

    parts.append("</tbody></table></div></div>")
    st.markdown("".join(parts), unsafe_allow_html=True)


def render_home_side_visual() -> None:
    """Ilustrasi SVG animasi untuk mengisi ruang kanan atas Beranda (sejajar judul & CTA).

    Menampilkan simpul 4 institusi mengelilingi ikon jantung berdenyut dengan garis pulsa EKG
    di atas kertas grid merah muda lembut. Tetap tampil utuh pada mode prefers-reduced-motion.
    """
    svg_html = """
    <!DOCTYPE html>
    <html lang="id">
    <head>
      <meta charset="utf-8" />
      <link rel="preconnect" href="https://fonts.googleapis.com">
      <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
      <link href="https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:wght@700&family=Public+Sans:wght@500;600&display=swap" rel="stylesheet">
      <style>
        * { box-sizing: border-box; margin: 0; padding: 0; }
        body {
          background: transparent;
          font-family: 'Public Sans', sans-serif;
          overflow: hidden;
        }
        .art-card {
          background: #FFE8E4;
          border: 1px solid #EBC4BF;
          border-radius: 22px;
          padding: 12px 14px 10px 14px;
        }
        svg {
          width: 100%;
          height: auto;
          display: block;
        }
        @keyframes softBeat {
          0%, 100% { transform: scale(1); }
          18% { transform: scale(1.09); }
          32% { transform: scale(0.98); }
          48% { transform: scale(1.05); }
          68% { transform: scale(1); }
        }
        @keyframes ringBreath {
          0%, 100% { opacity: 0.35; }
          50% { opacity: 0.72; }
        }
        @keyframes traceFlow {
          from { stroke-dashoffset: 210; }
          to { stroke-dashoffset: 0; }
        }
        .heart-core {
          transform-box: fill-box;
          transform-origin: center;
          animation: softBeat 2.4s ease-in-out infinite;
        }
        .orbit-ring {
          animation: ringBreath 3.6s ease-in-out infinite;
        }
        .ekg-line {
          stroke-dasharray: 210;
          stroke-dashoffset: 0;
          animation: traceFlow 3.2s linear infinite;
        }
        @media (prefers-reduced-motion: reduce) {
          .heart-core, .orbit-ring, .ekg-line { animation: none !important; }
        }
      </style>
    </head>
    <body>
      <div class="art-card">
        <svg viewBox="0 0 380 265" role="img" aria-label="Ilustrasi kolaborasi empat rumah sakit menuju model global jantung">
          <defs>
            <pattern id="ekgMiniGrid" width="16" height="16" patternUnits="userSpaceOnUse">
              <path d="M 16 0 L 0 0 0 16" fill="none" stroke="rgba(214,40,57,0.13)" stroke-width="0.8"/>
            </pattern>
            <path id="orb1" d="M 76 58 Q 134 94 190 126" />
            <path id="orb2" d="M 304 58 Q 246 94 190 126" />
            <path id="orb3" d="M 76 196 Q 134 160 190 126" />
            <path id="orb4" d="M 304 196 Q 246 160 190 126" />
          </defs>

          <!-- Latar grid kertas EKG -->
          <rect x="2" y="2" width="376" height="261" rx="14" fill="url(#ekgMiniGrid)" />

          <!-- Lingkaran orbit privasi -->
          <circle cx="190" cy="126" r="82" fill="none" stroke="#E5B6B1" stroke-width="1.2" stroke-dasharray="4 4" class="orbit-ring"/>
          <circle cx="190" cy="126" r="50" fill="#FFFFFF" stroke="#E5B6B1" stroke-width="1.3"/>

          <!-- Garis koneksi 4 RS ke pusat -->
          <g fill="none" stroke="#0F6B7A" stroke-width="1.4" opacity="0.45">
            <use href="#orb1"/><use href="#orb2"/><use href="#orb3"/><use href="#orb4"/>
          </g>

          <!-- Gelombang EKG melintang di belakang pusat -->
          <path d="M 122 126 H 154 L 164 106 L 176 146 L 188 94 L 200 144 L 210 120 L 222 126 H 258"
                fill="none" stroke="#D62839" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round" class="ekg-line"/>

          <!-- Ikon jantung di pusat -->
          <g class="heart-core">
            <path d="M 190 150 C 190 150, 162 132, 162 114 C 162 104, 170 97, 178.5 97 C 184 97, 188 100.2, 190 104.5 C 192 100.2, 196 97, 201.5 97 C 210 97, 218 104, 218 114 C 218 132, 190 150, 190 150 Z"
                  fill="#D62839" opacity="0.16" stroke="#D62839" stroke-width="2.1" stroke-linejoin="round"/>
          </g>

          <!-- 4 Simpul Rumah Sakit di empat sudut -->
          <g>
            <rect x="20" y="34" width="112" height="44" rx="11" fill="#FFFFFF" stroke="#0F6B7A" stroke-width="1.2"/>
            <text x="32" y="53" font-family="Bricolage Grotesque, sans-serif" font-size="11.5" font-weight="700" fill="#1B1F3B">Cleveland</text>
            <text x="32" y="68" font-family="Public Sans, sans-serif" font-size="10" fill="#0F6B7A">303 rekam lokal</text>
          </g>
          <g>
            <rect x="248" y="34" width="112" height="44" rx="11" fill="#FFFFFF" stroke="#0F6B7A" stroke-width="1.2"/>
            <text x="260" y="53" font-family="Bricolage Grotesque, sans-serif" font-size="11.5" font-weight="700" fill="#1B1F3B">Hungarian</text>
            <text x="260" y="68" font-family="Public Sans, sans-serif" font-size="10" fill="#0F6B7A">293 rekam lokal</text>
          </g>
          <g>
            <rect x="20" y="176" width="112" height="44" rx="11" fill="#FFFFFF" stroke="#D62839" stroke-width="1.2"/>
            <text x="32" y="195" font-family="Bricolage Grotesque, sans-serif" font-size="11.5" font-weight="700" fill="#1B1F3B">Zurich</text>
            <text x="32" y="210" font-family="Public Sans, sans-serif" font-size="10" fill="#D62839">123 rekam lokal</text>
          </g>
          <g>
            <rect x="248" y="176" width="112" height="44" rx="11" fill="#FFFFFF" stroke="#0F6B7A" stroke-width="1.2"/>
            <text x="260" y="195" font-family="Bricolage Grotesque, sans-serif" font-size="11.5" font-weight="700" fill="#1B1F3B">VA Long Beach</text>
            <text x="260" y="210" font-family="Public Sans, sans-serif" font-size="10" fill="#0F6B7A">199 rekam lokal</text>
          </g>

          <!-- Titik bobot mengalir ke pusat -->
          <g id="sideAnimDots">
            <circle r="4" fill="#0F6B7A"><animateMotion dur="2.8s" repeatCount="indefinite" begin="0s"><mpath href="#orb1"/></animateMotion></circle>
            <circle r="4" fill="#0F6B7A"><animateMotion dur="2.8s" repeatCount="indefinite" begin="0.7s"><mpath href="#orb2"/></animateMotion></circle>
            <circle r="4" fill="#D62839"><animateMotion dur="2.8s" repeatCount="indefinite" begin="1.4s"><mpath href="#orb3"/></animateMotion></circle>
            <circle r="4" fill="#0F6B7A"><animateMotion dur="2.8s" repeatCount="indefinite" begin="2.1s"><mpath href="#orb4"/></animateMotion></circle>
          </g>

          <!-- Keterangan bawah dalam ilustrasi -->
          <text x="190" y="247" text-anchor="middle" font-family="Public Sans, sans-serif" font-size="10.5" font-weight="600" fill="#6B6470">
            918 rekam bersih · hanya bobot 1.729 parameter yang dibagikan
          </text>
        </svg>
      </div>
      <script>
        if (window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
          document.getElementById("sideAnimDots").style.display = "none";
        }
      </script>
    </body>
    </html>
    """
    components.html(svg_html, height=295, scrolling=False)


def render_footer(dataset_url: str, doi: str, license_name: str) -> None:
    """Satu baris footer kecil di semua halaman berisi disclaimer singkat dan sumber data."""
    st.markdown(
        f"""
        <div class="ekg-footer">
          <span>Untuk tujuan akademik (data historis era 1980-an), bukan alat diagnosis medis.</span>
          <span>Sumber data: <a href="{dataset_url}" target="_blank" rel="noopener">UCI Heart Disease</a> (DOI {doi}, {license_name}).</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
