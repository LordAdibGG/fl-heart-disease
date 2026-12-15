"""Fungsi utilitas bersama: seed reproduksibilitas, logger, serta penyimpanan tabel & gambar."""

import json
import logging
import os
import random
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.config import (
    ALL_PROJECT_DIRS,
    FIGURE_DPI,
    FIGURES_DIR,
    SEED,
    TABLES_DIR,
)


def set_seed(seed: int = SEED) -> None:
    """Mengatur random seed secara konsisten untuk Python, NumPy, dan PyTorch (CPU/GPU)."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)

    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass

    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def setup_logger(
    name: str = "fl_heart",
    log_file: Optional[Path] = None,
    level: int = logging.INFO,
) -> logging.Logger:
    """Membuat dan mengonfigurasi logger standar tanpa duplikasi handler."""
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    if not any(
        isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler)
        for h in logger.handlers
    ):
        stream_handler = logging.StreamHandler()
        stream_handler.setLevel(level)
        stream_handler.setFormatter(formatter)
        logger.addHandler(stream_handler)

    if log_file is not None:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        resolved_target = str(log_path.resolve())
        existing_files = [
            str(Path(h.baseFilename).resolve())
            for h in logger.handlers
            if isinstance(h, logging.FileHandler)
        ]
        if resolved_target not in existing_files:
            file_handler = logging.FileHandler(log_path, encoding="utf-8")
            file_handler.setLevel(level)
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)

    return logger


def ensure_project_dirs() -> List[Path]:
    """Memastikan seluruh folder dalam struktur proyek tersedia."""
    created_or_verified: List[Path] = []
    for directory in ALL_PROJECT_DIRS:
        directory.mkdir(parents=True, exist_ok=True)
        created_or_verified.append(directory)
    return created_or_verified


def save_table(
    df: Any,
    filename: str,
    output_dir: Optional[Path] = None,
    index: bool = False,
) -> Path:
    """Menyimpan DataFrame pandas sebagai file CSV di reports/tables/ (atau folder tujuan)."""
    import pandas as pd

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Parameter 'df' harus berupa objek pandas.DataFrame.")

    target_dir = Path(output_dir) if output_dir is not None else TABLES_DIR
    target_dir.mkdir(parents=True, exist_ok=True)

    clean_name = filename if filename.lower().endswith(".csv") else f"{filename}.csv"
    output_path = target_dir / clean_name
    df.to_csv(output_path, index=index, encoding="utf-8")

    logger = setup_logger()
    logger.info(
        "Tabel tersimpan: %s (baris=%d, kolom=%d)",
        output_path,
        df.shape[0],
        df.shape[1],
    )
    return output_path


def save_figure(
    fig: Any,
    filename: str,
    output_dir: Optional[Path] = None,
    dpi: int = FIGURE_DPI,
    close: bool = True,
) -> Path:
    """Menyimpan figure Matplotlib sebagai gambar PNG beresolusi tinggi (default 200 dpi)."""
    import matplotlib.pyplot as plt

    target_dir = Path(output_dir) if output_dir is not None else FIGURES_DIR
    target_dir.mkdir(parents=True, exist_ok=True)

    clean_name = filename if filename.lower().endswith(".png") else f"{filename}.png"
    output_path = target_dir / clean_name
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight", facecolor="white")

    if close:
        plt.close(fig)

    logger = setup_logger()
    logger.info("Gambar tersimpan: %s (dpi=%d)", output_path, dpi)
    return output_path


def save_json(data: Dict[str, Any], filepath: Path) -> Path:
    """Menyimpan dictionary Python ke file JSON berformat rapi."""
    target_path = Path(filepath)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    with target_path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    return target_path


def load_json(filepath: Path) -> Dict[str, Any]:
    """Membaca file JSON menjadi dictionary Python."""
    target_path = Path(filepath)
    with target_path.open("r", encoding="utf-8") as f:
        return json.load(f)
