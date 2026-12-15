"""Aplikasi Web Interaktif Streamlit (Fase 10 — Redesain Tampilan 'Kertas EKG'):
Prediksi Penyakit Jantung pada Empat Institusi Medis Menggunakan Federated Learning (FedAvg)
pada Data Non-IID.

Seluruh logika model, preprocessing, inferensi (src/inference.py), dan simulasi
Federated Learning (src/federated.py) TIDAK diubah.

Cara menjalankan dari root folder proyek:
    streamlit run app/app.py
"""

import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import streamlit as st
import torch

# Pastikan direktori app/ dan root proyek berada di sys.path agar impor selalu berjalan
APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent
for _p in (str(APP_DIR), str(PROJECT_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ui_components import (
    PALETTE,
    inject_ekg_theme_css,
    render_animated_convergence_chart,
    render_brand_html,
    render_ekg_hero_canvas,
    render_ekg_probability_gauge,
    render_footer,
    render_home_side_visual,
    render_how_it_works_svg,
    render_styled_table,
)
from src.config import (
    CLIENT_DISPLAY_NAMES,
    CLIENT_NAMES,
    DATASET_CITATION,
    DATASET_DOI,
    DATASET_LICENSE,
    DATASET_PAGE_URL,
    ETHICAL_DISCLAIMER,
    FIGURES_DIR,
    MODELS_DIR,
    PRINCIPAL_INVESTIGATORS,
    SEED,
    TABLES_DIR,
)
from src.federated import FederatedClient, FederatedServer
from src.inference import (
    AVAILABLE_MODELS,
    load_inference_artifacts,
    predict_all_models_comparison,
    predict_single_patient,
)

# Konfigurasi halaman terang tanpa sidebar
st.set_page_config(
    page_title="FedHeart — Prediksi Penyakit Jantung Berbasis FedAvg",
    layout="wide",
    initial_sidebar_state="collapsed",
)

inject_ekg_theme_css()

NAV_PAGES: List[str] = [
    "Beranda",
    "Prediksi",
    "Simulasi FL",
    "Hasil & Dataset",
    "Tentang",
]

if "active_page" not in st.session_state:
    st.session_state["active_page"] = "Beranda"


def navigate_to(page_name: str) -> None:
    """Callback perpindahan halaman menu bilah atas."""
    if page_name in NAV_PAGES:
        st.session_state["active_page"] = page_name


# ==============================================================================
# CACHING ARTEFAK (TANPA TRAINING SAAT STARTUP)
# ==============================================================================
@st.cache_resource
def get_cached_model_bundle(model_key: str):
    """Memuat model dan preprocessor tersimpan dengan caching."""
    return load_inference_artifacts(model_key)


@st.cache_data
def load_preprocessed_seed42_tensors() -> Dict[str, Any]:
    """Memuat tensor terproses SEED=42 untuk simulasi cepat di CPU."""
    tensor_path = MODELS_DIR / "preprocessed_seed42.pt"
    if not tensor_path.exists():
        raise FileNotFoundError(
            f"Berkas {tensor_path} tidak ditemukan. Jalankan 'python -m src.data_splitting' terlebih dahulu."
        )
    return torch.load(tensor_path, map_location="cpu", weights_only=False)


@st.cache_data
def load_report_csv(filename: str) -> Optional[pd.DataFrame]:
    """Membaca tabel CSV dari reports/tables/ secara dinamis (tanpa menulis angka manual)."""
    path = TABLES_DIR / filename
    if not path.exists():
        return None
    return pd.read_csv(path)


# ==============================================================================
# NAVIGASI BILAH ATAS (TOPBAR)
# ==============================================================================
def render_topbar() -> None:
    """Menampilkan merek aplikasi di kiri dan 5 menu navigasi di kanan."""
    current = st.session_state["active_page"]
    cols = st.columns([1.25, 1.0, 1.0, 1.22, 1.56, 1.05], gap="small", vertical_alignment="center")
    with cols[0]:
        st.markdown(render_brand_html(), unsafe_allow_html=True)

    for idx, page in enumerate(NAV_PAGES):
        with cols[idx + 1]:
            is_active = current == page
            slug = page.lower().replace(" ", "_").replace("&", "dan")
            btn_key = f"topbar_active_{slug}" if is_active else f"topbar_nav_{slug}"
            st.button(
                page,
                key=btn_key,
                type="secondary",
                width="stretch",
                on_click=navigate_to,
                args=(page,),
            )

    st.markdown('<div class="ekg-topbar-wrap"></div>', unsafe_allow_html=True)


# ==============================================================================
# HALAMAN 1: BERANDA
# ==============================================================================
def render_home_page() -> None:
    """Beranda dengan hero kertas EKG, ilustrasi animasi kanan atas, proporsi 4 RS, dan Cara kerja."""
    hero_left, hero_right = st.columns([1.35, 1.0], gap="large", vertical_alignment="center")
    with hero_left:
        st.markdown(
            '<div class="ekg-page-body">'
            '<div class="ekg-h1">Prediksi penyakit jantung lintas empat rumah sakit, tanpa berbagi data pasien.</div>'
            '<p class="ekg-lead">'
            "Aplikasi ini membandingkan model lokal, terpusat, dan Federated Learning (FedAvg serta FedProx) "
            "pada data non-IID dari Cleveland, Budapest, Zurich, dan Long Beach. Setiap institusi melatih jaringan "
            "di tempatnya sendiri dan hanya mengirim pembaruan bobot ke server."
            "</p></div>",
            unsafe_allow_html=True,
        )
        cta1, cta2, _ = st.columns([1.3, 1.3, 1.4], gap="small")
        with cta1:
            st.button(
                "Coba prediksi",
                key="home_cta_predict",
                type="primary",
                width="stretch",
                on_click=navigate_to,
                args=("Prediksi",),
            )
        with cta2:
            st.button(
                "Lihat hasil",
                key="home_cta_results",
                type="secondary",
                width="stretch",
                on_click=navigate_to,
                args=("Hasil & Dataset",),
            )

    with hero_right:
        render_home_side_visual()

    st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)

    # Momen utama 1: Hero Canvas Monitor EKG (4 RS + Model Global rata-rata berbobot FedAvg)
    render_ekg_hero_canvas()

    st.markdown('<hr class="ekg-rule" />', unsafe_allow_html=True)

    # Daftar 4 institusi dengan bar proporsi jumlah baris (dibaca langsung dari tabel cleaning)
    st.markdown(
        """
        <h2 class="ekg-h2">Empat institusi medis yang terlibat</h2>
        <p class="ekg-muted">
          Proporsi sampel dan distribusi kelas berbeda tajam antar rumah sakit (non-IID).
          Jumlah baris bersih di bawah dibaca langsung dari hasil pembersihan data proyek.
        </p>
        """,
        unsafe_allow_html=True,
    )

    clean_df = load_report_csv("cleaning_before_after.csv")
    if clean_df is not None and not clean_df.empty:
        total_rows = int(clean_df["baris_sesudah"].sum())
        max_rows = int(clean_df["baris_sesudah"].max())
        items_html: List[str] = ['<div class="ekg-inst-list">']
        for _, row in clean_df.iterrows():
            n_clean = int(row["baris_sesudah"])
            n_pos = int(row["kelas_1_sesudah"])
            pct_total = 100.0 * n_clean / total_rows
            pct_pos = 100.0 * n_pos / n_clean
            bar_width = 100.0 * n_clean / max_rows
            bar_color = PALETTE["ekg_red"] if str(row["client"]) == "switzerland" else PALETTE["teal"]
            row_html = (
                '<div class="ekg-inst-row">'
                '<div>'
                f'<div class="ekg-inst-name">{row["institusi"]}</div>'
                f'<div class="ekg-inst-meta">Proporsi kelas positif {pct_pos:.1f}% · nilai hilang fitur {float(row["persen_nan_sesudah"]):.1f}%</div>'
                '</div>'
                f'<div class="ekg-bar-track" aria-label="Proporsi {pct_total:.1f} persen">'
                f'<div class="ekg-bar-fill" style="width:{bar_width:.1f}%;background:{bar_color};"></div>'
                '</div>'
                f'<div class="ekg-inst-count">{n_clean} baris '
                f'<span style="font-weight:500;color:#6B6470;font-size:0.84rem;">({pct_total:.1f}%)</span></div>'
                '</div>'
            )
            items_html.append(row_html)
        items_html.append("</div>")
        st.markdown("".join(items_html), unsafe_allow_html=True)
    else:
        st.info("Tabel ringkasan pembersihan belum tersedia di reports/tables/cleaning_before_after.csv.")

    st.markdown('<hr class="ekg-rule" />', unsafe_allow_html=True)

    # Momen utama 2: Cara kerja (Diagram SVG animasi + 4 langkah berurutan)
    st.markdown(
        """
        <h2 class="ekg-h2">Cara kerja pelatihan terdesentralisasi</h2>
        <p class="ekg-muted">
          Pada setiap ronde komunikasi, empat rumah sakit memperbarui salinan model secara terpisah lalu
          mengirim hanya vektor bobot (1.729 parameter) ke server agregasi.
        </p>
        """,
        unsafe_allow_html=True,
    )
    render_how_it_works_svg()

    st.markdown(
        """
        <div class="ekg-steps-grid">
          <div>
            <div class="ekg-step-num">1</div>
            <div class="ekg-step-title">Latih di tempat</div>
            <div class="ekg-step-desc">Setiap rumah sakit melatih model MLP lokal memakai data pasien sendiri dan bobot kelas lokal.</div>
          </div>
          <div>
            <div class="ekg-step-num">2</div>
            <div class="ekg-step-title">Kirim bobot, bukan data</div>
            <div class="ekg-step-desc">Hanya parameter jaringan (6,9 KB) yang dikirim ke server; rekam medis pasien tidak pernah keluar.</div>
          </div>
          <div>
            <div class="ekg-step-num">3</div>
            <div class="ekg-step-title">Rata-ratakan dengan FedAvg</div>
            <div class="ekg-step-desc">Server menggabungkan bobot keempat rumah sakit secara berbobot menurut jumlah sampel latih tiap institusi.</div>
          </div>
          <div>
            <div class="ekg-step-num">4</div>
            <div class="ekg-step-title">Ulangi hingga konvergen</div>
            <div class="ekg-step-desc">Model global dikirim kembali ke tiap rumah sakit untuk ronde berikutnya sampai validasi global stabil.</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ==============================================================================
# HALAMAN 2: PREDIKSI (LOGIKA ASLI 100% TIDAK DIUBAH)
# ==============================================================================
def render_prediction_page() -> None:
    """Form 13 atribut standar UCI dalam 3 kolom rapi dengan hasil gauge bergaya EKG."""
    st.markdown(
        """
        <div class="ekg-page-body">
          <h1 class="ekg-h2" style="font-size:2rem;">Prediksi risiko penyakit jantung</h1>
          <p class="ekg-lead" style="margin-bottom:1.1rem;">
            Pilih model hasil pelatihan dan isi 13 atribut klinis standar UCI. Untuk pemeriksaan yang tidak
            selalu dilakukan di semua rumah sakit, gunakan opsi tidak tahu agar ditangani langsung oleh pipeline.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_model, col_preset = st.columns([2.2, 1.3], gap="large")
    with col_model:
        model_keys = list(AVAILABLE_MODELS.keys())
        selected_model_key = st.selectbox(
            "Model terlatih yang digunakan",
            options=model_keys,
            format_func=lambda k: AVAILABLE_MODELS[k]["label"],
            index=0,
        )
        note_cls = "ekg-note-box is-red" if selected_model_key in ("centralized", "local_switzerland") else "ekg-note-box"
        st.markdown(
            f'<div class="{note_cls}">{AVAILABLE_MODELS[selected_model_key]["note"]}</div>',
            unsafe_allow_html=True,
        )

    with col_preset:
        preset_choice = st.radio(
            "Contoh profil cepat",
            options=["Manual / bawaan", "Profil risiko rendah", "Profil risiko tinggi"],
            index=0,
        )

    if preset_choice == "Profil risiko rendah":
        defaults = {
            "age": 41, "sex": 0, "cp": 2, "trestbps": 122, "chol": 204, "chol_unknown": False,
            "fbs": "0", "restecg": 0, "thalach": 172, "exang": 0, "oldpeak": 0.2,
            "slope": "1", "ca": "0", "thal": "3",
        }
    elif preset_choice == "Profil risiko tinggi":
        defaults = {
            "age": 63, "sex": 1, "cp": 4, "trestbps": 150, "chol": 270, "chol_unknown": False,
            "fbs": "1", "restecg": 2, "thalach": 112, "exang": 1, "oldpeak": 2.6,
            "slope": "2", "ca": "2", "thal": "7",
        }
    else:
        defaults = {
            "age": 54, "sex": 1, "cp": 3, "trestbps": 130, "chol": 240, "chol_unknown": False,
            "fbs": "0", "restecg": 0, "thalach": 145, "exang": 0, "oldpeak": 1.0,
            "slope": "2", "ca": "Tidak tahu", "thal": "Tidak tahu",
        }

    with st.form("prediction_form"):
        c1, c2, c3 = st.columns(3, gap="large")

        with c1:
            st.markdown('<div class="ekg-h3">Demografi dan gejala</div>', unsafe_allow_html=True)
            age = st.number_input(
                "Usia (age, tahun)",
                min_value=18,
                max_value=120,
                value=int(defaults["age"]),
                step=1,
                help="Usia pasien dalam tahun. Rentang valid: 18 sampai 120 tahun.",
            )
            sex_options = {0: "0 — Perempuan", 1: "1 — Laki-laki"}
            sex = st.selectbox(
                "Jenis kelamin (sex)",
                options=[0, 1],
                index=[0, 1].index(defaults["sex"]),
                format_func=lambda v: sex_options[v],
                help="Jenis kelamin biologis pasien.",
            )
            cp_options = {
                1: "1 — Typical angina",
                2: "2 — Atypical angina",
                3: "3 — Non-anginal pain",
                4: "4 — Asymptomatic (tanpa nyeri khas)",
            }
            cp = st.selectbox(
                "Tipe nyeri dada (cp)",
                options=[1, 2, 3, 4],
                index=[1, 2, 3, 4].index(defaults["cp"]),
                format_func=lambda v: cp_options[v],
                help="Klasifikasi nyeri dada saat pemeriksaan; fitur paling berpengaruh pada model global.",
            )
            exang_options = {0: "0 — Tidak", 1: "1 — Ya"}
            exang = st.selectbox(
                "Angina dipicu latihan (exang)",
                options=[0, 1],
                index=[0, 1].index(defaults["exang"]),
                format_func=lambda v: exang_options[v],
                help="Apakah nyeri dada muncul saat uji latih jantung.",
            )

        with c2:
            st.markdown('<div class="ekg-h3">Tanda vital dan laboratorium</div>', unsafe_allow_html=True)
            trestbps = st.number_input(
                "Tekanan darah istirahat (trestbps, mm Hg)",
                min_value=50,
                max_value=300,
                value=int(defaults["trestbps"]),
                step=1,
                help="Tekanan darah sistolik saat istirahat. Rentang valid: 50 sampai 300 mm Hg.",
            )
            chol_unknown = st.checkbox(
                "Kolesterol serum tidak diketahui",
                value=bool(defaults["chol_unknown"]),
                help="Centang bila pemeriksaan kolesterol belum tersedia; tidak perlu memasukkan angka 0.",
            )
            chol_val = st.number_input(
                "Kolesterol serum (chol, mg/dl)",
                min_value=50,
                max_value=800,
                value=int(defaults["chol"]),
                step=1,
                disabled=chol_unknown,
                help="Kadar kolesterol serum dalam mg/dl. Rentang valid: 50 sampai 800 mg/dl.",
            )
            fbs_opts = ["0", "1", "Tidak tahu"]
            fbs_labels = {
                "0": "0 — Tidak (≤ 120 mg/dl)",
                "1": "1 — Ya (> 120 mg/dl)",
                "Tidak tahu": "Tidak tahu / belum diperiksa",
            }
            fbs_raw = st.selectbox(
                "Gula darah puasa > 120 mg/dl (fbs)",
                options=fbs_opts,
                index=fbs_opts.index(defaults["fbs"]),
                format_func=lambda v: fbs_labels[v],
                help="Status gula darah puasa di atas 120 mg/dl.",
            )
            thalach = st.number_input(
                "Denyut jantung maksimum (thalach, bpm)",
                min_value=40,
                max_value=250,
                value=int(defaults["thalach"]),
                step=1,
                help="Denyut jantung tertinggi saat uji latih. Rentang valid: 40 sampai 250 bpm.",
            )

        with c3:
            st.markdown('<div class="ekg-h3">EKG dan pemeriksaan lanjutan</div>', unsafe_allow_html=True)
            restecg_opts = {
                0: "0 — Normal",
                1: "1 — Abnormalitas gelombang ST-T",
                2: "2 — Hipertrofi ventrikel kiri (Estes)",
            }
            restecg = st.selectbox(
                "Hasil EKG istirahat (restecg)",
                options=[0, 1, 2],
                index=[0, 1, 2].index(defaults["restecg"]),
                format_func=lambda v: restecg_opts[v],
                help="Hasil rekaman elektrokardiografi saat istirahat.",
            )
            oldpeak = st.number_input(
                "Depresi segmen ST (oldpeak, mm)",
                min_value=-5.0,
                max_value=10.0,
                value=float(defaults["oldpeak"]),
                step=0.1,
                format="%.1f",
                help="Depresi segmen ST akibat latihan relatif terhadap istirahat (-5,0 sampai 10,0 mm).",
            )
            slope_opts = ["1", "2", "3", "Tidak tahu"]
            slope_labels = {
                "1": "1 — Upsloping (naik)",
                "2": "2 — Flat (datar)",
                "3": "3 — Downsloping (turun)",
                "Tidak tahu": "Tidak tahu / belum diperiksa",
            }
            slope_raw = st.selectbox(
                "Kemiringan segmen ST (slope)",
                options=slope_opts,
                index=slope_opts.index(defaults["slope"]),
                format_func=lambda v: slope_labels[v],
                help="Kemiringan segmen ST pada puncak latihan.",
            )
            ca_opts = ["Tidak tahu", "0", "1", "2", "3"]
            ca_labels = {
                "Tidak tahu": "Tidak tahu / belum diperiksa",
                "0": "0 pembuluh",
                "1": "1 pembuluh",
                "2": "2 pembuluh",
                "3": "3 pembuluh",
            }
            ca_raw = st.selectbox(
                "Jumlah pembuluh fluoroskopi (ca)",
                options=ca_opts,
                index=ca_opts.index(defaults["ca"]),
                format_func=lambda v: ca_labels[v],
                help="Jumlah pembuluh darah utama (0–3) terwarnai fluoroskopi. Pilih tidak tahu jika belum diperiksa.",
            )
            thal_opts = ["Tidak tahu", "3", "6", "7"]
            thal_labels = {
                "Tidak tahu": "Tidak tahu / belum diperiksa",
                "3": "3 — Normal",
                "6": "6 — Fixed defect",
                "7": "7 — Reversible defect",
            }
            thal_raw = st.selectbox(
                "Hasil tes talium (thal)",
                options=thal_opts,
                index=thal_opts.index(defaults["thal"]),
                format_func=lambda v: thal_labels[v],
                help="Hasil pemindaian talium (thallium stress test). Pilih tidak tahu jika belum diperiksa.",
            )

        st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)
        btn_col, _ = st.columns([1.4, 3.6])
        with btn_col:
            submitted = st.form_submit_button("Hitung prediksi", type="primary", width="stretch")

    if submitted:
        patient_record: Dict[str, Any] = {
            "age": age,
            "sex": sex,
            "cp": cp,
            "trestbps": trestbps,
            "chol": None if chol_unknown else chol_val,
            "fbs": None if fbs_raw == "Tidak tahu" else int(fbs_raw),
            "restecg": restecg,
            "thalach": thalach,
            "exang": exang,
            "oldpeak": oldpeak,
            "slope": None if slope_raw == "Tidak tahu" else int(slope_raw),
            "ca": None if ca_raw == "Tidak tahu" else int(ca_raw),
            "thal": None if thal_raw == "Tidak tahu" else int(thal_raw),
        }

        try:
            with st.spinner("Menghitung probabilitas dengan model terlatih..."):
                artifacts = get_cached_model_bundle(selected_model_key)
                result = predict_single_patient(
                    record=patient_record,
                    model_key=selected_model_key,
                    threshold=0.5,
                    loaded_artifacts=artifacts,
                )

            render_ekg_probability_gauge(
                probability=result["probability"],
                predicted_label=result["predicted_label"],
                risk_level=result["risk_level"],
                model_label=result["model_label"],
                model_note=result["model_note"],
                threshold=result["threshold"],
            )

            st.markdown("<div style='height:0.75rem;'></div>", unsafe_allow_html=True)
            with st.expander("Bandingkan prediksi seluruh model (FedAvg, FedProx, Centralized, dan Local-only)"):
                comp_df = predict_all_models_comparison(patient_record, threshold=0.5)
                render_styled_table(comp_df, title="Perbandingan prediksi lintas model")

        except ValueError as err:
            st.error(
                f"{err}\n\nPeriksa nilai yang berada di luar rentang fisiologis atau gunakan opsi 'Tidak tahu' "
                "untuk pemeriksaan yang tidak tersedia."
            )
        except FileNotFoundError as err:
            st.error(
                f"Berkas model atau preprocessor tidak ditemukan: {err}. "
                "Jalankan 'python -m src.train_all' dari root proyek untuk membangun ulang artefak model."
            )
        except Exception as err:
            st.error(f"Inferensi gagal dijalankan ({err}). Periksa kelengkapan berkas di direktori models/.")


# ==============================================================================
# HALAMAN 3: SIMULASI FL (LOGIKA FEDAVG/FEDPROX 100% TIDAK DIUBAH)
# ==============================================================================
def render_simulation_page() -> None:
    """Simulasi interaktif Federated Learning di CPU dengan kurva konvergensi tergambar."""
    st.markdown(
        """
        <div class="ekg-page-body">
          <h1 class="ekg-h2" style="font-size:2rem;">Simulasi Federated Learning</h1>
          <p class="ekg-lead" style="margin-bottom:1.1rem;">
            Atur jumlah ronde, local epochs, dan suku proksimal FedProx untuk menjalankan pelatihan
            kolaboratif empat rumah sakit secara langsung di CPU menggunakan partisi latih dan validasi seed 42.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4, gap="medium")
    with c1:
        sim_rounds = st.slider("Jumlah ronde komunikasi", min_value=5, max_value=30, value=12, step=1)
    with c2:
        sim_local_epochs = st.select_slider("Local epochs per ronde (E)", options=[1, 2, 3, 5], value=1)
    with c3:
        sim_mu = st.select_slider(
            "Parameter FedProx (μ)",
            options=[0.0, 0.01, 0.05, 0.1, 0.2],
            value=0.0,
            help="Nilai 0,0 menjalankan FedAvg standar; nilai lebih dari 0 menambahkan regularisasi proksimal FedProx.",
        )
    with c4:
        sim_lr = st.select_slider("Learning rate", options=[0.001, 0.003, 0.005], value=0.005)

    btn_col, _ = st.columns([1.4, 3.6])
    with btn_col:
        run_sim = st.button("Jalankan simulasi", key="btn_run_sim", type="primary", width="stretch")

    if run_sim:
        torch.set_num_threads(1)
        try:
            tensor_data = load_preprocessed_seed42_tensors()
            input_dim = int(tensor_data["input_dim"])
            clients: List[FederatedClient] = []
            for cid in CLIENT_NAMES:
                d = tensor_data["federated"][cid]
                clients.append(
                    FederatedClient(
                        client_id=cid,
                        X_train=d["X_train"].numpy(),
                        y_train=d["y_train"].numpy(),
                        X_val=d["X_val"].numpy(),
                        y_val=d["y_val"].numpy(),
                        input_dim=input_dim,
                    )
                )

            server = FederatedServer(clients=clients, input_dim=input_dim, seed=SEED)
            prog_bar = st.progress(0.0, text="Memulai pelatihan kolaboratif...")
            t_start = time.perf_counter()

            def _on_round_end(cur_r: int, tot_r: int, rec: Dict[str, Any]) -> None:
                prog_bar.progress(
                    cur_r / tot_r,
                    text=(
                        f"Ronde {cur_r} dari {tot_r} · Global validation loss: {rec['global_val_loss']:.4f} · "
                        f"ROC-AUC: {rec['global_val_roc_auc']:.4f}"
                    ),
                )

            sim_res = server.run_training(
                rounds=sim_rounds,
                local_epochs=sim_local_epochs,
                lr=sim_lr,
                batch_size=16,
                mu=sim_mu,
                patience=0,
                progress_callback=_on_round_end,
            )
            elapsed = time.perf_counter() - t_start
            prog_bar.empty()

            st.session_state["last_sim_result"] = {
                "algo": "FedAvg (μ = 0,0)" if sim_mu == 0.0 else f"FedProx (μ = {sim_mu})",
                "elapsed": elapsed,
                "best_val_loss": sim_res["best_val_loss"],
                "best_round": sim_res["best_round"],
                "best_metrics": sim_res["best_metrics"],
                "communication_total": sim_res["communication_total"],
                "history": sim_res["history"],
            }
        except FileNotFoundError as err:
            st.error(
                f"Berkas tensor prapemrosesan tidak ditemukan ({err}). "
                "Jalankan 'python -m src.data_splitting' untuk membuatnya."
            )
        except Exception as err:
            st.error(f"Simulasi tidak dapat diselesaikan ({err}). Periksa konfigurasi parameter dan coba ulang.")

    if "last_sim_result" in st.session_state:
        res = st.session_state["last_sim_result"]
        bm = res["best_metrics"]
        comm = res["communication_total"]
        hist_df = pd.DataFrame(res["history"])

        st.markdown(
            f"""
            <div class="ekg-stat-strip">
              <div>
                <div class="ekg-stat-label">Algoritma</div>
                <div class="ekg-stat-value" style="font-size:1.15rem;">{res["algo"]}</div>
                <div class="ekg-stat-sub">Selesai dalam {res["elapsed"]:.2f} detik</div>
              </div>
              <div>
                <div class="ekg-stat-label">Global val loss terbaik</div>
                <div class="ekg-stat-value">{res["best_val_loss"]:.4f}</div>
                <div class="ekg-stat-sub">Tercapai pada ronde {res["best_round"]}</div>
              </div>
              <div>
                <div class="ekg-stat-label">Global val ROC-AUC</div>
                <div class="ekg-stat-value">{bm["global_val_roc_auc"]:.4f}</div>
                <div class="ekg-stat-sub">F1 validasi {bm["global_val_f1"]:.4f}</div>
              </div>
              <div>
                <div class="ekg-stat-label">Total biaya komunikasi</div>
                <div class="ekg-stat-value">{comm["total_kb"]:.1f} KB</div>
                <div class="ekg-stat-sub">{comm["bytes_per_round"]:,} byte per ronde</div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        render_animated_convergence_chart(res["history"])

        st.markdown("<div style='height:0.6rem;'></div>", unsafe_allow_html=True)
        st.markdown('<div class="ekg-h3">Perkembangan F1 validasi per institusi</div>', unsafe_allow_html=True)
        client_f1_cols = {f"{cid}_val_f1": CLIENT_DISPLAY_NAMES[cid] for cid in CLIENT_NAMES}
        st.line_chart(hist_df.set_index("round")[list(client_f1_cols.keys())].rename(columns=client_f1_cols))

        with st.expander("Lihat tabel riwayat per ronde"):
            display_cols = [
                "round", "mean_local_train_loss", "global_val_loss",
                "global_val_acc", "global_val_f1", "global_val_roc_auc", "macro_val_f1",
            ]
            render_styled_table(hist_df[display_cols].round(4), title="Riwayat metrik simulasi per ronde")
    else:
        st.markdown(
            '<div class="ekg-note-box">Tekan tombol <strong>Jalankan simulasi</strong> untuk mengamati kurva '
            "konvergensi loss, ROC-AUC, F1, serta perhitungan biaya komunikasi per ronde secara langsung di CPU.</div>",
            unsafe_allow_html=True,
        )


# ==============================================================================
# HALAMAN 4: HASIL & DATASET (100% MEMBACA DARI CSV & PNG, TANPA ANGKA MANUAL)
# ==============================================================================
def render_results_page() -> None:
    """Menampilkan tabel CSV Fase 9, gambar 200 dpi dari reports/figures/, serta info dataset."""
    st.markdown(
        """
        <div class="ekg-page-body">
          <h1 class="ekg-h2" style="font-size:2rem;">Hasil evaluasi dan dataset</h1>
          <p class="ekg-lead" style="margin-bottom:1.1rem;">
            Seluruh angka evaluasi dan visualisasi di halaman ini dibaca langsung dari berkas keluaran
            eksperimen lima seed pada direktori reports/tables/ dan reports/figures/.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    gm_df = load_report_csv("eval_test_comparison_global_macro.csv")
    pc_df = load_report_csv("eval_test_per_client_mean_std.csv")
    abl_df = load_report_csv("eval_ablation_study.csv")
    imp_df = load_report_csv("eval_permutation_importance.csv")
    comm_df = load_report_csv("training_communication_cost.csv")
    clean_df = load_report_csv("cleaning_before_after.csv")

    if gm_df is not None:
        cols_gm = ["scope", "skenario", "accuracy_str", "precision_str", "recall_str", "specificity_str", "f1_str", "roc_auc_str"]
        render_styled_table(
            gm_df[cols_gm],
            title="Perbandingan Global Test (micro) dan rata-rata antar institusi (macro)",
        )

    if pc_df is not None:
        cols_pc = ["scope", "skenario", "accuracy_str", "recall_str", "specificity_str", "f1_str", "roc_auc_str", "catatan_reliabilitas"]
        render_styled_table(
            pc_df[cols_pc],
            title="Perbandingan kinerja per institusi (client)",
        )

    st.markdown('<hr class="ekg-rule" />', unsafe_allow_html=True)

    st.markdown('<div class="ekg-h3">Galeri visualisasi eksperimen dan EDA</div>', unsafe_allow_html=True)
    gallery_group = st.radio(
        "Kelompok gambar",
        options=["Evaluasi model (Fase 9)", "Analisis eksploratif dan non-IID (Fase 3)"],
        horizontal=True,
    )

    if gallery_group == "Evaluasi model (Fase 9)":
        fig_list = [
            ("fig07_kurva_konvergensi_fedavg.png", "Kurva konvergensi FedAvg dan FedProx lintas 5 seed."),
            ("fig08_perbandingan_skenario_per_client.png", "Perbandingan F1-Score dan ROC-AUC per institusi dan Global Test."),
            ("fig09_confusion_matrix_global_test.png", "Confusion matrix agregat Global Test lintas 5 seed."),
            ("fig10_kurva_roc_global_test.png", "Kurva ROC rata-rata lintas skenario pada Global Test."),
            ("fig11_ablation_study.png", "Ringkasan empat dimensi ablation study pada data test."),
            ("fig12_permutation_importance.png", "Grouped permutation importance model global FedAvg pada 13 fitur."),
        ]
    else:
        fig_list = [
            ("fig01_label_skew_antar_client.png", "Distribusi kelas target dan label skew antar empat institusi."),
            ("fig02_peta_missing_value.png", "Peta pola nilai hilang eksplisit dan nilai hilang terselubung."),
            ("fig03_distribusi_numerik_overlay.png", "Perbandingan distribusi fitur numerik antar institusi."),
            ("fig04_distribusi_kategorikal_biner.png", "Distribusi proporsi fitur biner dan kategorikal antar institusi."),
            ("fig05_boxplot_fitur_vs_target.png", "Sebaran fitur numerik menurut kelas target di tiap institusi."),
            ("fig06_heatmap_korelasi_per_client.png", "Matriks korelasi Spearman antar fitur dan target per institusi."),
        ]

    for i in range(0, len(fig_list), 2):
        g1, g2 = st.columns(2, gap="medium")
        for col_w, (fname, cap) in zip((g1, g2), fig_list[i : i + 2]):
            fpath = FIGURES_DIR / fname
            if fpath.exists():
                col_w.image(str(fpath), caption=cap, width="stretch")

    st.markdown('<hr class="ekg-rule" />', unsafe_allow_html=True)

    if abl_df is not None:
        render_styled_table(
            abl_df[["kelompok_ablation", "varian", "global_test_f1_mean", "global_test_auc_mean", "comm_kb_mean"]],
            title="Ringkasan ablation study",
        )
    if comm_df is not None:
        comm_agg = (
            comm_df.groupby("skenario", sort=False)
            .agg(
                parameter=("num_parameters", "first"),
                byte_per_ronde=("bytes_per_round", "first"),
                rata_ronde=("rounds_executed", "mean"),
                rata_kb=("total_kb_executed", "mean"),
            )
            .reset_index()
            .round(2)
        )
        render_styled_table(comm_agg, title="Ringkasan biaya komunikasi (5 seed)")

    if imp_df is not None:
        render_styled_table(imp_df, title="Permutation importance (13 fitur)")

    st.markdown('<hr class="ekg-rule" />', unsafe_allow_html=True)
    if clean_df is not None:
        render_styled_table(
            clean_df[
                ["institusi", "baris_sebelum", "baris_sesudah", "duplikat_dihapus", "persen_nan_sesudah", "kelas_0_sesudah", "kelas_1_sesudah"]
            ],
            title="Ringkasan dataset dan sitasi",
        )
    st.markdown(
        f"""
        <div class="ekg-note-box">
          <strong>Sitasi resmi dataset:</strong> {DATASET_CITATION}<br/>
          <strong>Halaman UCI:</strong> <a href="{DATASET_PAGE_URL}" target="_blank" rel="noopener">{DATASET_PAGE_URL}</a> ·
          <strong>Lisensi:</strong> {DATASET_LICENSE}
        </div>
        """,
        unsafe_allow_html=True,
    )


# ==============================================================================
# HALAMAN 5: TENTANG (PREMIS PRIVASI, DISCLAIMER MEDIS, & UCAPAN TERIMA KASIH)
# ==============================================================================
def render_about_page() -> None:
    """Menyajikan premis privasi, batas penggunaan klinis, metadata dataset, dan penghargaan peneliti."""
    st.markdown(
        """
        <div class="ekg-page-body">
          <h1 class="ekg-h2" style="font-size:2rem;">Tentang proyek dan etika penggunaan</h1>
          <p class="ekg-lead" style="margin-bottom:1.25rem;">
            Studi kasus kelompok (Case Based Method) Mata Kuliah Pembelajaran Mesin (INF11123),
            Program Studi Teknik Informatika, Universitas Maritim Raja Ali Haji.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_a, col_b = st.columns([1.15, 1.0], gap="large")
    with col_a:
        st.markdown('<div class="ekg-h3">Premis privasi dan skenario pembanding</div>', unsafe_allow_html=True)
        st.markdown(
            '<p class="ekg-prose ekg-justify">'
            "Dalam layanan kesehatan, rekam medis pasien bersifat sensitif dan terikat regulasi privasi sehingga "
            "tidak dapat dikumpulkan secara mentah di satu server pusat. Proyek ini memodelkan empat rumah sakit "
            "sebagai <em>client</em> terpisah dalam skema Federated Learning (FedAvg dan FedProx). Setiap rumah sakit "
            "menghitung statistik ringkas dan pembaruan bobot model secara lokal, sedangkan server hanya mengagregasi "
            "parameter tersebut."
            "</p>"
            '<p class="ekg-prose ekg-justify">'
            "Model <strong>Centralized</strong> disertakan dalam eksperimen dan pilihan perbandingan semata-mata "
            "sebagai batas atas teoretis (<em>upper bound</em>), dengan penegasan bahwa skenario tersebut melanggar "
            "premis privasi karena menggabungkan seluruh data latih mentah."
            "</p>",
            unsafe_allow_html=True,
        )

        st.markdown("<div style='height:0.6rem;'></div>", unsafe_allow_html=True)
        st.markdown('<div class="ekg-h3">Batas penggunaan dan disclaimer medis</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="ekg-note-box is-red ekg-justify">{ETHICAL_DISCLAIMER}</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<p class="ekg-muted ekg-justify">'
            "Dataset dikumpulkan pada era 1980-an dari pasien yang dirujuk menjalani angiografi koroner, "
            "sehingga tidak mencerminkan prevalensi populasi umum modern. Khusus institusi Zurich (Switzerland), "
            "jumlah pasien kelas negatif sangat kecil (8 sampel dari 123), sehingga evaluasi per-client di institusi "
            "tersebut memiliki variansi tinggi."
            "</p>",
            unsafe_allow_html=True,
        )

    with col_b:
        st.markdown('<div class="ekg-h3">Informasi dataset dan lisensi</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="ekg-note-box">'
            "<strong>Judul dataset:</strong> Heart Disease (14 atribut standar, 4 institusi)<br/>"
            "<strong>Repositori:</strong> UCI Machine Learning Repository<br/>"
            f'<strong>Halaman resmi:</strong> <a href="{DATASET_PAGE_URL}" target="_blank" rel="noopener">{DATASET_PAGE_URL}</a><br/>'
            f"<strong>DOI:</strong> {DATASET_DOI}<br/>"
            f"<strong>Lisensi:</strong> {DATASET_LICENSE}<br/>"
            f"<strong>Sitasi lengkap:</strong> {DATASET_CITATION}"
            "</div>",
            unsafe_allow_html=True,
        )

        st.markdown("<div style='height:0.6rem;'></div>", unsafe_allow_html=True)
        st.markdown('<div class="ekg-h3">Ucapan terima kasih kepada peneliti utama</div>', unsafe_allow_html=True)
        st.markdown(
            '<p class="ekg-muted ekg-justify">Sesuai permintaan penyedia dataset UCI Heart Disease, proyek ini mencantumkan '
            "penghargaan kepada para peneliti utama yang mengumpulkan data pada masing-masing institusi:</p>",
            unsafe_allow_html=True,
        )
        pi_html = "<ul style='color:#1B1F3B;font-size:0.94rem;line-height:1.7;padding-left:1.2rem;margin-top:0.4rem;'>"
        for pi in PRINCIPAL_INVESTIGATORS:
            pi_html += f"<li>{pi}</li>"
        pi_html += "</ul>"
        st.markdown(pi_html, unsafe_allow_html=True)


# ==============================================================================
# ROUTER UTAMA & FOOTER
# ==============================================================================
render_topbar()

active = st.session_state["active_page"]
if active == "Beranda":
    render_home_page()
elif active == "Prediksi":
    render_prediction_page()
elif active == "Simulasi FL":
    render_simulation_page()
elif active == "Hasil & Dataset":
    render_results_page()
elif active == "Tentang":
    render_about_page()

render_footer(DATASET_PAGE_URL, DATASET_DOI, DATASET_LICENSE)
