"""Generator diagram metodologi hitam-putih / skala abu-abu untuk BAB III Laporan Project:
1) reports/figures/fig3_1_alur_10_tahap.png — Alur 10 Tahap Data Science & 4 Produk Akhir
2) reports/figures/fig3_2_arsitektur_client_server.png — Arsitektur Simulasi Federated Learning (Client-Server)
"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from src.config import FIGURES_DIR


def _box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    facecolor: str = "#FFFFFF",
    edgecolor: str = "#111111",
    linewidth: float = 1.2,
    fontsize: float = 8.5,
    fontweight: str = "normal",
    linestyle: str = "-",
    pad: float = 0.08,
    ha: str = "center",
    va: str = "center",
) -> None:
    rect = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad={pad},rounding_size=0.14",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=linewidth,
        linestyle=linestyle,
    )
    ax.add_patch(rect)
    tx = x + w / 2.0 if ha == "center" else x + 0.15
    ty = y + h / 2.0 if va == "center" else y + h - 0.18
    ax.text(
        tx,
        ty,
        text,
        ha=ha,
        va=va,
        fontsize=fontsize,
        fontweight=fontweight,
        color="#111111",
        family="DejaVu Sans",
        linespacing=1.25,
    )


def _arrow(
    ax: plt.Axes,
    p1: tuple[float, float],
    p2: tuple[float, float],
    linestyle: str = "-",
    linewidth: float = 1.2,
    rad: float = 0.0,
    mutation_scale: float = 12.0,
) -> None:
    arr = FancyArrowPatch(
        p1,
        p2,
        arrowstyle="-|>",
        connectionstyle=f"arc3,rad={rad}",
        color="#111111",
        linestyle=linestyle,
        linewidth=linewidth,
        mutation_scale=mutation_scale,
    )
    ax.add_patch(arr)


def generate_fig3_1_alur_10_tahap(output_path: Path) -> None:
    """Membuat diagram alur 10 tahap Data Science & pemetaan ke 4 Produk Akhir (skala abu-abu)."""
    fig, ax = plt.subplots(figsize=(11.2, 6.8), dpi=200)
    ax.set_xlim(0, 14.0)
    ax.set_ylim(0, 8.6)
    ax.axis("off")
    fig.patch.set_facecolor("#FFFFFF")

    # Judul internal diagram (minimalis hitam-putih)
    ax.text(
        7.0,
        8.25,
        "ALUR 10 TAHAP DATA SCIENCE & PEMETAAN KE 4 PRODUK AKHIR",
        ha="center",
        va="center",
        fontsize=11.5,
        fontweight="bold",
        color="#111111",
        family="DejaVu Sans",
    )

    # Fase 0 (Setup proyek - fondasi)
    _box(
        ax,
        3.6,
        7.25,
        6.8,
        0.65,
        "Fase 0 — Setup Proyek & Reproduksibilitas\n(Struktur folder, config.py, utils.py, SEED = 42, verifikasi CPU)",
        facecolor="#EEEEEE",
        fontsize=8.2,
        fontweight="bold",
    )

    # Baris 1: Tahap 1 sampai 5 (kiri ke kanan)
    row1 = [
        ("Tahap 1\nData Collection", "4 berkas raw UCI\nSHA-256 & MANIFEST"),
        ("Tahap 2\nData Understanding", "Validasi num 0–4\nKamus data & profil"),
        ("Tahap 3\nEDA & Uji Non-IID", "6 grafik EDA, KS,\nChi-square, TVD/JSD"),
        ("Tahap 4\nData Cleaning", "Per-client tanpa imputasi\ncleaning_log.csv"),
        ("Tahap 5\nData Preprocessing", "Pipeline federated\n(n, sum, sum_sq), OHE"),
    ]
    bw, bh = 2.30, 1.35
    xs = [0.35, 3.05, 5.75, 8.45, 11.15]
    y1 = 5.35

    for idx, (title, sub) in enumerate(row1):
        _box(
            ax,
            xs[idx],
            y1,
            bw,
            bh,
            f"{title}\n\n{sub}",
            facecolor="#FFFFFF",
            fontsize=7.9,
        )
        if idx < 4:
            _arrow(ax, (xs[idx] + bw + 0.08, y1 + bh / 2), (xs[idx + 1] - 0.08, y1 + bh / 2))

    # Panah dari Fase 0 ke Tahap 1
    _arrow(ax, (3.52, 7.55), (xs[0] + bw / 2, y1 + bh + 0.10), rad=0.18)

    # Baris 2: Tahap 6 sampai 10 (kanan ke kiri — pola ular agar alur berkesinambungan)
    row2 = [
        ("Tahap 10\nDeployment", "Aplikasi Streamlit\n5 menu & smoke test"),
        ("Tahap 9\nModel Evaluation", "Uji TEST 5 seed,\nAblation & Perm. Imp."),
        ("Tahap 8\nModel Training", "Local, Centralized,\nFedAvg & FedProx"),
        ("Tahap 7\nData Splitting", "Stratified 70/15/15\nFit train & anti-leakage"),
        ("Tahap 6\nFeature Selection", "Audit bebas label\n(VIF & kolinearitas)"),
    ]
    y2 = 3.20

    for idx, (title, sub) in enumerate(row2):
        bg = "#F5F5F5" if idx in (1, 2) else "#FFFFFF"
        _box(
            ax,
            xs[idx],
            y2,
            bw,
            bh,
            f"{title}\n\n{sub}",
            facecolor=bg,
            fontsize=7.9,
        )

    # Panah turun dari Tahap 5 ke Tahap 6
    _arrow(ax, (xs[4] + bw / 2, y1 - 0.09), (xs[4] + bw / 2, y2 + bh + 0.09))
    # Panah kanan ke kiri di Baris 2 (Tahap 6 -> 7 -> 8 -> 9 -> 10)
    for idx in [4, 3, 2, 1]:
        _arrow(ax, (xs[idx] - 0.08, y2 + bh / 2), (xs[idx - 1] + bw + 0.08, y2 + bh / 2))

    # Garis pemisah menuju 4 Produk Akhir
    ax.plot([0.35, 13.50], [2.52, 2.52], color="#777777", linestyle="--", linewidth=0.9)
    ax.text(
        7.0,
        2.68,
        "KELUARAN TERINTEGRASI: 4 PRODUK AKHIR WAJIB",
        ha="center",
        va="center",
        fontsize=8.6,
        fontweight="bold",
        color="#222222",
        family="DejaVu Sans",
    )

    # 4 Produk Akhir Wajib di bagian bawah
    products = [
        ("Produk 1: DATASET", "dataset/raw/ + MANIFEST.md\ndataset/clean/*.csv (918 baris)\nkamus_data.md & cleaning_log.csv\n[Tahap 1, 2, 4]"),
        ("Produk 2: SOURCE CODE", "src/*.py (modular, SEED=42)\ntests/test_inference.py\nrequirements.txt & README.md\n[Fase 0, Tahap 1–10]"),
        ("Produk 3: APLIKASI", "app/app.py & ui_components.py\nStreamlit (Beranda, Prediksi,\nSimulasi FL, Hasil, Tentang)\n[Tahap 8, 9, 10]"),
        ("Produk 4: LAPORAN", "laporan/*.docx & *.md\n12 gambar & 29 tabel CSV\nAnalisis kritis & lampiran\n[Seluruh Tahap 1–10]"),
    ]
    pw, ph = 3.00, 1.55
    pxs = [0.35, 3.72, 7.09, 10.46]
    py = 0.65

    for idx, (pt, pb) in enumerate(products):
        _box(
            ax,
            pxs[idx],
            py,
            pw,
            ph,
            f"{pt}\n\n{pb}",
            facecolor="#EFEFEF",
            linewidth=1.35,
            fontsize=7.6,
        )
        # Panah kecil vertikal dari garis pemisah ke tiap produk
        _arrow(ax, (pxs[idx] + pw / 2, 2.52), (pxs[idx] + pw / 2, py + ph + 0.10), linewidth=1.0, mutation_scale=10)

    # Catatan anti-leakage di sudut bawah
    ax.text(
        7.0,
        0.22,
        "Catatan Metodologis: Imputasi & standardisasi federated hanya di-fit pada partisi TRAIN (Tahap 7); data TEST dikunci hingga Tahap 9.",
        ha="center",
        va="center",
        fontsize=7.6,
        style="italic",
        color="#333333",
        family="DejaVu Sans",
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)


def generate_fig3_2_arsitektur_client_server(output_path: Path) -> None:
    """Membuat diagram arsitektur simulasi Federated Learning Client-Server (hitam-putih / abu-abu)."""
    fig, ax = plt.subplots(figsize=(11.6, 7.4), dpi=200)
    ax.set_xlim(0, 14.0)
    ax.set_ylim(0, 9.6)
    ax.axis("off")
    fig.patch.set_facecolor("#FFFFFF")

    ax.text(
        7.0,
        9.25,
        "ARSITEKTUR SIMULASI FEDERATED LEARNING (CLIENT–SERVER)",
        ha="center",
        va="center",
        fontsize=11.5,
        fontweight="bold",
        color="#111111",
        family="DejaVu Sans",
    )

    # Kotak besar SERVER di sisi atas tengah (lebar cukup agar tidak ada teks meluap)
    _box(
        ax,
        1.55,
        6.85,
        10.90,
        1.95,
        "SERVER KOORDINATOR (FederatedServer & FederatedStatsServer)\n\n"
        "1. Pra-pelatihan: Agregasi statistik ringkas (n_k, sum_k, sum_sq_k) menjadi mean & std global\n"
        "2. Inisialisasi & distribusi bobot global w^(t) (MLP 36 -> 32 -> 16 -> 1; 1.729 parameter)\n"
        "3. Agregasi FedAvg berbobot jumlah sampel: w^(t+1) = Sum_k (n_k / N) * w_k^(t+1)\n"
        "4. Evaluasi Global Validation & Early Stopping (patience = 8, maks 40 ronde)",
        facecolor="#EAEAEA",
        edgecolor="#111111",
        linewidth=1.5,
        fontsize=8.0,
    )

    # Garis batas privasi (Privacy Boundary) di tengah ruang kosong antar Server & Client
    ax.plot([0.35, 13.65], [5.48, 5.48], color="#222222", linestyle="--", linewidth=1.2)
    ax.text(
        7.0,
        5.48,
        "  BATAS PRIVASI INSTITUSI — DATA MENTAH PASIEN TIDAK PERNAH MELEWATI GARIS INI  ",
        ha="center",
        va="center",
        fontsize=7.9,
        fontweight="bold",
        color="#111111",
        bbox=dict(boxstyle="square,pad=0.26", facecolor="#FFFFFF", edgecolor="#333333", linewidth=0.7),
        family="DejaVu Sans",
        zorder=5,
    )

    # 4 Client di sisi bawah
    clients = [
        ("Client 1: Cleveland", "Cleveland Clinic\nFoundation", "n_clean = 303\nn_train = 212 (33,0%)\nPositif: 45,87%\npos_weight = 1,1856"),
        ("Client 2: Hungarian", "Hungarian Institute of\nCardiology, Budapest", "n_clean = 293\nn_train = 205 (31,9%)\nPositif: 36,05%\npos_weight = 1,7703"),
        ("Client 3: Switzerland", "University Hospital,\nZurich, Switzerland", "n_clean = 123\nn_train = 86 (13,4%)\nPositif: 93,50%\npos_weight = 0,0750"),
        ("Client 4: VA Long Beach", "V.A. Medical Center,\nLong Beach", "n_clean = 199\nn_train = 139 (21,7%)\nPositif: 74,50%\npos_weight = 0,3495"),
    ]
    cw, ch = 2.98, 3.10
    cxs = [0.38, 3.79, 7.21, 10.62]
    cy = 1.45

    for idx, (cname, inst, stats) in enumerate(clients):
        # Kotak luar client (terisolasi)
        _box(
            ax,
            cxs[idx],
            cy,
            cw,
            ch,
            "",
            facecolor="#FFFFFF",
            edgecolor="#111111",
            linewidth=1.3,
        )
        # Header client
        _box(
            ax,
            cxs[idx] + 0.12,
            cy + ch - 0.82,
            cw - 0.24,
            0.68,
            f"{cname}\n{inst}",
            facecolor="#EFEFEF",
            edgecolor="#333333",
            linewidth=0.9,
            fontsize=7.5,
            fontweight="bold",
            pad=0.04,
        )
        # Isi statistik
        ax.text(
            cxs[idx] + cw / 2,
            cy + 1.54,
            stats,
            ha="center",
            va="center",
            fontsize=7.4,
            color="#111111",
            family="DejaVu Sans",
            linespacing=1.25,
        )
        # Sub-kotak pelatihan lokal
        _box(
            ax,
            cxs[idx] + 0.12,
            cy + 0.16,
            cw - 0.24,
            0.76,
            "FederatedClient.local_train()\nAdam + BCEWithLogitsLoss\nFedProx: (mu/2)||w - w_g||^2",
            facecolor="#F7F7F7",
            edgecolor="#555555",
            linewidth=0.85,
            fontsize=6.7,
            pad=0.04,
        )

        # Panah vertikal rapi tepat di atas tiap client menuju kotak Server (tanpa silang-silang)
        cx_center = cxs[idx] + cw / 2
        server_x_targets = [2.45, 5.28, 8.70, 11.55]
        sx = server_x_targets[idx]

        # Downlink (Server -> Client, garis putus-putus)
        _arrow(
            ax,
            (sx - 0.28, 6.77),
            (cx_center - 0.30, cy + ch + 0.10),
            linestyle="--",
            linewidth=1.15,
            mutation_scale=11,
        )
        # Uplink (Client -> Server, garis solid)
        _arrow(
            ax,
            (cx_center + 0.30, cy + ch + 0.10),
            (sx + 0.28, 6.77),
            linestyle="-",
            linewidth=1.30,
            mutation_scale=11,
        )

    # Kotak Legenda rapi di bawah 4 client (bebas dari tabrakan panah)
    _box(
        ax,
        0.38,
        0.72,
        13.22,
        0.48,
        "",
        facecolor="#F7F7F7",
        edgecolor="#666666",
        linewidth=0.85,
        pad=0.02,
    )
    ax.plot([0.65, 1.45], [0.96, 0.96], color="#111111", linestyle="--", linewidth=1.25)
    ax.text(
        1.58,
        0.96,
        "Unduh (Downlink): Bobot global w^(t) & mean/std global",
        ha="left",
        va="center",
        fontsize=7.6,
        color="#111111",
    )
    ax.plot([7.05, 7.85], [0.96, 0.96], color="#111111", linestyle="-", linewidth=1.35)
    ax.text(
        7.98,
        0.96,
        "Unggah (Uplink): Bobot lokal w_k^(t+1), n_k, & (n, sum, sum_sq)",
        ha="left",
        va="center",
        fontsize=7.6,
        color="#111111",
    )

    # Catatan komunikasi di bawah legenda
    ax.text(
        7.0,
        0.30,
        "Biaya Komunikasi per Ronde (4 Client, float32): 2 arah x 1.729 parameter x 4 byte x 4 client = 55.328 byte (54,03 KB/ronde).\n"
        "Simulasi dieksekusi dalam satu proses Python CPU dengan isolasi objek data penuh antar FederatedClient dan FederatedServer.",
        ha="center",
        va="center",
        fontsize=7.5,
        style="italic",
        color="#222222",
        family="DejaVu Sans",
        linespacing=1.3,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)


def main() -> None:
    p1 = FIGURES_DIR / "fig3_1_alur_10_tahap.png"
    p2 = FIGURES_DIR / "fig3_2_arsitektur_client_server.png"
    generate_fig3_1_alur_10_tahap(p1)
    generate_fig3_2_arsitektur_client_server(p2)
    print(f"Tersimpan: {p1}")
    print(f"Tersimpan: {p2}")


if __name__ == "__main__":
    main()
