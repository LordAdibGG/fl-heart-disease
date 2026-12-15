"""Skrip pemeriksaan lingkungan Python, ketersediaan library, perangkat komputasi,
struktur folder proyek, dan uji sanity reproduksibilitas seed.
"""

import importlib
import os
import platform
import random
import sys
from pathlib import Path
from typing import List, Tuple

from src.config import ALL_PROJECT_DIRS, PROJECT_ROOT, SEED
from src.utils import ensure_project_dirs, set_seed, setup_logger

REQUIRED_PACKAGES: List[Tuple[str, str]] = [
    ("numpy", "numpy"),
    ("pandas", "pandas"),
    ("scipy", "scipy"),
    ("scikit-learn", "sklearn"),
    ("torch", "torch"),
    ("matplotlib", "matplotlib"),
    ("seaborn", "seaborn"),
    ("streamlit", "streamlit"),
    ("joblib", "joblib"),
    ("pytest", "pytest"),
]


def is_running_in_colab() -> bool:
    """Mendeteksi apakah kode berjalan di Google Colab."""
    return "google.colab" in sys.modules or "COLAB_GPU" in os.environ


def check_environment() -> int:
    """Menjalankan seluruh pemeriksaan lingkungan dan mengembalikan kode status (0 = siap)."""
    logger = setup_logger("check_env")

    print("=" * 72)
    print("PEMERIKSAAN LINGKUNGAN PROYEK FEDERATED LEARNING HEART DISEASE")
    print("=" * 72)

    py_version = sys.version.split()[0]
    py_ok = sys.version_info >= (3, 10)
    print(f"Python Version : {py_version} ({'OK >= 3.10' if py_ok else 'PERINGATAN < 3.10'})")
    print(f"OS / Platform  : {platform.platform()}")
    print(f"Arsitektur CPU : {platform.machine()} | Jumlah Logical Core: {os.cpu_count()}")
    print(f"Lingkungan     : {'Google Colab' if is_running_in_colab() else 'Lokal'}")
    print(f"Project Root   : {PROJECT_ROOT}")
    print(f"Working Dir    : {Path.cwd()}")

    print("\n--- 1. Verifikasi Struktur Folder ---")
    ensure_project_dirs()
    missing_dirs = [d for d in ALL_PROJECT_DIRS if not d.exists()]
    if not missing_dirs:
        print(f"[OK] Seluruh {len(ALL_PROJECT_DIRS)} direktori proyek tersedia.")
    else:
        print(f"[GAGAL] Direktori belum ada: {missing_dirs}")
        return 1

    print("\n--- 2. Verifikasi Library Python ---")
    missing_packages: List[str] = []
    for display_name, import_name in REQUIRED_PACKAGES:
        try:
            module = importlib.import_module(import_name)
            version = getattr(module, "__version__", "versi tidak terdeteksi")
            print(f"[OK]    {display_name:<15} : {version}")
        except ImportError:
            print(f"[GAGAL] {display_name:<15} : BELUM TERINSTAL")
            missing_packages.append(display_name)

    print("\n--- 3. Ketersediaan Perangkat Komputasi (PyTorch) ---")
    if "torch" not in missing_packages:
        import torch

        cuda_available = torch.cuda.is_available()
        device_name = torch.cuda.get_device_name(0) if cuda_available else "CPU Only"
        print(f"PyTorch CUDA Available : {cuda_available}")
        print(f"Perangkat Aktif        : {device_name}")
        print(f"PyTorch CPU Threads    : {torch.get_num_threads()}")
        print("Catatan                : Proyek dirancang agar berjalan lancar di CPU.")
    else:
        print("[SKIP] PyTorch belum terinstal, perangkat belum dapat diperiksa.")

    print("\n--- 4. Uji Sanity Reproduksibilitas (SEED = 42) ---")
    set_seed(SEED)
    py_r1 = random.random()
    set_seed(SEED)
    py_r2 = random.random()
    assert py_r1 == py_r2, "Seed random bawaan Python tidak deterministik!"

    if "numpy" not in missing_packages and "torch" not in missing_packages:
        import numpy as np
        import torch

        set_seed(SEED)
        np_r1 = float(np.random.rand())
        th_r1 = float(torch.rand(1).item())

        set_seed(SEED)
        np_r2 = float(np.random.rand())
        th_r2 = float(torch.rand(1).item())

        assert np_r1 == np_r2, "Seed NumPy tidak deterministik!"
        assert th_r1 == th_r2, "Seed PyTorch tidak deterministik!"
        print(
            f"[OK] Seed deterministik terverifikasi "
            f"(py={py_r1:.6f}, np={np_r1:.6f}, torch={th_r1:.6f})."
        )
    else:
        print("[SKIP] Uji NumPy/PyTorch dilewati karena library belum lengkap.")

    print("\n" + "=" * 72)
    if py_ok and not missing_packages:
        logger.info("Lingkungan SIAP digunakan untuk Fase 1.")
        print("STATUS AKHIR: SIAP (Semua syarat Fase 0 terpenuhi)")
        print("=" * 72)
        return 0

    logger.warning("Lingkungan belum lengkap. Periksa versi Python atau jalankan pip install.")
    print(f"STATUS AKHIR: BELUM SIAP (Paket kurang: {missing_packages})")
    print("=" * 72)
    return 1


if __name__ == "__main__":
    raise SystemExit(check_environment())
