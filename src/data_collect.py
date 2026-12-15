"""Fase 1 (Data Collection): Verifikasi file mentah UCI, pembuatan MANIFEST.md,
dan loader resmi untuk keempat institusi medis (client federated).
"""

import hashlib
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

from src.config import (
    CLIENT_DISPLAY_NAMES,
    CLIENT_NAMES,
    DATASET_CITATION,
    DATASET_DOI,
    DATASET_LICENSE,
    DATASET_PAGE_URL,
    EXPECTED_NUM_DISTRIBUTION,
    EXPECTED_RAW_ROW_COUNTS,
    PRINCIPAL_INVESTIGATORS,
    RAW_COLUMNS,
    RAW_DATA_DIR,
    RAW_FILE_SPECS,
    RAW_TARGET_COLUMN,
)
from src.utils import setup_logger


def compute_sha256(filepath: Path, chunk_size: int = 65536) -> str:
    """Menghitung hash SHA-256 sebuah file tanpa mengubah isinya."""
    sha256 = hashlib.sha256()
    with filepath.open("rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            sha256.update(chunk)
    return sha256.hexdigest()


def count_non_empty_lines(filepath: Path) -> int:
    """Menghitung jumlah baris non-kosong pada file teks mentah."""
    with filepath.open("r", encoding="utf-8", errors="replace") as f:
        return sum(1 for line in f if line.strip())


def inspect_raw_files(
    raw_dir: Path = RAW_DATA_DIR,
    file_specs: Dict[str, Dict[str, Any]] = RAW_FILE_SPECS,
) -> List[Dict[str, Any]]:
    """Memeriksa keberadaan 4 file mentah, jumlah baris, ukuran, dan hash SHA-256."""
    logger = setup_logger("data_collect")
    records: List[Dict[str, Any]] = []

    for client in CLIENT_NAMES:
        spec = file_specs[client]
        filepath = raw_dir / spec["filename"]

        if not filepath.exists():
            raise FileNotFoundError(
                f"File mentah untuk client '{client}' tidak ditemukan: {filepath}. "
                f"Pastikan arsip UCI Heart Disease telah diekstrak ke {raw_dir}."
            )

        non_empty_lines = count_non_empty_lines(filepath)
        expected_rows = EXPECTED_RAW_ROW_COUNTS[client]
        if non_empty_lines != expected_rows:
            raise ValueError(
                f"Jumlah baris tidak sesuai untuk '{client}' ({filepath.name}): "
                f"ditemukan {non_empty_lines}, seharusnya {expected_rows}."
            )

        file_hash = compute_sha256(filepath)
        file_size = filepath.stat().st_size

        records.append(
            {
                "client": client,
                "institution": CLIENT_DISPLAY_NAMES[client],
                "filename": spec["filename"],
                "size_bytes": file_size,
                "row_count": non_empty_lines,
                "expected_rows": expected_rows,
                "sha256": file_hash,
                "format_note": spec["format_note"],
            }
        )
        logger.info(
            "[OK] %-14s | %-28s | baris=%3d | %6d byte | sha256=%s...",
            client,
            spec["filename"],
            non_empty_lines,
            file_size,
            file_hash[:12],
        )

    return records


def load_raw_datasets(
    raw_dir: Path = RAW_DATA_DIR,
    file_specs: Dict[str, Dict[str, Any]] = RAW_FILE_SPECS,
) -> Dict[str, pd.DataFrame]:
    """Memuat 4 file mentah versi 14 atribut menjadi dict {nama_client: DataFrame}.

    File mentah di dataset/raw/ hanya dibaca (read-only) dan tidak pernah diubah.
    Penanda missing value sesuai format masing-masing file dikonversi menjadi NaN.
    """
    logger = setup_logger("data_collect")
    datasets: Dict[str, pd.DataFrame] = {}

    for client in CLIENT_NAMES:
        spec = file_specs[client]
        filepath = raw_dir / spec["filename"]
        if not filepath.exists():
            raise FileNotFoundError(f"File tidak ditemukan: {filepath}")

        df = pd.read_csv(
            filepath,
            header=None,
            names=RAW_COLUMNS,
            sep=spec["sep"],
            na_values=spec["na_values"],
            engine="python" if spec["sep"] == r"\s+" else "c",
            skip_blank_lines=True,
        )

        # Pastikan kolom bertipe numerik agar tidak ada string tak terduga
        for col in RAW_COLUMNS:
            df[col] = pd.to_numeric(df[col], errors="raise")

        expected_rows = EXPECTED_RAW_ROW_COUNTS[client]
        assert df.shape == (expected_rows, len(RAW_COLUMNS)), (
            f"Shape tidak sesuai untuk '{client}': ditemukan {df.shape}, "
            f"diharapkan ({expected_rows}, {len(RAW_COLUMNS)})."
        )

        datasets[client] = df
        logger.info("Loaded %-14s -> shape=%s", client, df.shape)

    return datasets


def validate_num_distributions(
    datasets: Dict[str, pd.DataFrame],
) -> Dict[str, Dict[str, Any]]:
    """Memvalidasi distribusi kolom asli 'num' (0..4) terhadap angka dokumentasi UCI."""
    results: Dict[str, Dict[str, Any]] = {}
    for client, df in datasets.items():
        observed_counts = (
            df[RAW_TARGET_COLUMN]
            .astype(int)
            .value_counts()
            .sort_index()
            .to_dict()
        )
        observed_full = {k: int(observed_counts.get(k, 0)) for k in range(5)}
        expected_full = EXPECTED_NUM_DISTRIBUTION[client]
        is_match = observed_full == expected_full
        results[client] = {
            "observed": observed_full,
            "expected": expected_full,
            "match": is_match,
        }
    return results


def write_manifest(
    records: List[Dict[str, Any]],
    validation_results: Dict[str, Dict[str, Any]],
    raw_dir: Path = RAW_DATA_DIR,
    download_date: str = "",
) -> Path:
    """Menulis file dataset/raw/MANIFEST.md sebagai dokumentasi integritas data mentah."""
    if not download_date:
        download_date = datetime.now().strftime("%Y-%m-%d")

    manifest_path = raw_dir / "MANIFEST.md"
    total_rows = sum(r["row_count"] for r in records)

    # Catat juga informasi pembanding untuk processed.hungarian.data jika tersedia
    alt_hungarian_path = raw_dir / "processed.hungarian.data"
    alt_hungarian_note = ""
    if alt_hungarian_path.exists():
        alt_hash = compute_sha256(alt_hungarian_path)
        alt_size = alt_hungarian_path.stat().st_size
        alt_rows = count_non_empty_lines(alt_hungarian_path)
        alt_hungarian_note = (
            f"- `processed.hungarian.data` (ukuran: {alt_size} byte, baris: {alt_rows}, "
            f"SHA-256: `{alt_hash}`) tersedia di arsip UCI, tetapi label `num` pada file tersebut "
            f"hanya berisi nilai `0` (188 baris) dan `1` (106 baris) karena kelas 1–4 telah digabung. "
            f"Sebaliknya, `reprocessed.hungarian.data` mempertahankan distribusi asli `num` 0–4 "
            f"(188, 37, 26, 28, 15) yang 100% sesuai dokumentasi `heart-disease.names`.\n"
        )

    lines: List[str] = [
        "# MANIFEST Dataset Mentah (UCI Heart Disease)",
        "",
        "Dokumen ini mencatat asal-usul (*provenance*), integritas hash SHA-256, jumlah baris, ",
        "dan verifikasi awal keempat berkas data mentah yang digunakan dalam proyek ",
        "**Prediksi Penyakit Jantung pada Empat Institusi Medis Menggunakan Federated Learning (FedAvg) pada Data Non-IID**.",
        "",
        "> **Aturan Integritas:** Seluruh berkas di direktori `dataset/raw/` adalah berkas asli dari UCI ",
        "> Machine Learning Repository dan **TIDAK BOLEH DIUBAH**.",
        "",
        "## 1. Informasi Sumber",
        f"- **Nama Dataset:** Heart Disease (4 Institusi Medis, versi 14 atribut standar)",
        f"- **Repositori:** UCI Machine Learning Repository",
        f"- **Halaman Resmi:** {DATASET_PAGE_URL}",
        f"- **DOI:** {DATASET_DOI}",
        f"- **Lisensi:** {DATASET_LICENSE}",
        f"- **Tanggal Pencatatan / Unduh:** {download_date}",
        f"- **Sitasi Resmi:** {DATASET_CITATION}",
        "",
        "## 2. Daftar Berkas Aktif (4 Client Federated — Versi 14 Atribut)",
        "",
        "| Client | Institusi Medis | Nama Berkas | Ukuran (Byte) | Jumlah Baris | Validasi `num` (0–4) | SHA-256 |",
        "|---|---|---|---:|---:|---|---|",
    ]

    for rec in records:
        val_info = validation_results[rec["client"]]
        status_str = "COCOK" if val_info["match"] else "BERBEDA"
        lines.append(
            f"| `{rec['client']}` | {rec['institution']} | `{rec['filename']}` | "
            f"{rec['size_bytes']} | {rec['row_count']} | {status_str} | `{rec['sha256']}` |"
        )

    lines.extend(
        [
            "",
            f"**Total baris gabungan (4 institusi):** {total_rows} baris.",
            "",
            "## 3. Catatan Format & Audit Pemilihan Berkas",
        ]
    )
    for rec in records:
        lines.append(f"- **`{rec['filename']}` ({rec['client']}):** {rec['format_note']}.")

    if alt_hungarian_note:
        lines.append(alt_hungarian_note.rstrip())

    lines.extend(
        [
            "- Arsip UCI juga memuat salinan 76 atribut (`cleveland.data`, `hungarian.data`, "
            "`switzerland.data`, `long-beach-va.data`). Sesuai praktik literatur standar dan "
            "berkas `WARNING` dari donor (David Aha) yang menyatakan `cleveland.data` versi 76 "
            "atribut sempat rusak, proyek ini menggunakan salinan resmi **14 atribut standar**.",
            "",
            "## 4. Ucapan Terima Kasih kepada Peneliti Utama (Sesuai Permintaan Penyedia Dataset)",
        ]
    )
    for pi in PRINCIPAL_INVESTIGATORS:
        lines.append(f"- {pi}")

    lines.append("")
    manifest_path.write_text("\n".join(lines), encoding="utf-8")
    return manifest_path


def main() -> int:
    """Menjalankan verifikasi Fase 1, menulis MANIFEST.md, dan menguji loader."""
    logger = setup_logger("data_collect")

    print("=" * 72)
    print("FASE 1: DATA COLLECTION — VERIFIKASI FILE MENTAH & LOADER UCI")
    print("=" * 72)

    records = inspect_raw_files()
    datasets = load_raw_datasets()
    validation_results = validate_num_distributions(datasets)

    print("\n--- Validasi Distribusi Label Asli 'num' (0..4) vs Dokumentasi UCI ---")
    all_matched = True
    for client in CLIENT_NAMES:
        res = validation_results[client]
        status = "COCOK" if res["match"] else "BERBEDA"
        if not res["match"]:
            all_matched = False
        print(
            f"  {client:<14} | Status: {status:<7} | "
            f"Aktual={res['observed']} | UCI={res['expected']}"
        )

    manifest_path = write_manifest(records, validation_results)
    logger.info("MANIFEST.md berhasil ditulis di: %s", manifest_path)

    print("\n--- Ringkasan Loader (dict {nama_client: DataFrame}) ---")
    total_rows = 0
    for client, df in datasets.items():
        total_rows += len(df)
        total_missing = int(df.isna().sum().sum())
        print(
            f"  {client:<14} | shape={str(df.shape):<10} | "
            f"total_NaN={total_missing:<4} | kolom={list(df.columns[:4])} ... {list(df.columns[-2:])}"
        )
    print(f"  TOTAL BARIS    : {total_rows}")
    print(f"  MANIFEST       : {manifest_path}")

    if not all_matched:
        print("\n[PERINGATAN] Terdapat ketidakcocokan distribusi 'num' dengan dokumentasi UCI!")
        return 1

    print("\n[OK] Fase 1 selesai: 4 file terverifikasi, MANIFEST.md terbuat, loader siap dipakai.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
