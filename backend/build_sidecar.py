"""
Bundle the FastAPI backend into a standalone binary for shipping inside
the Tauri app. Run from the `backend/` directory:

    python build_sidecar.py

The output is placed at `frontend/src-tauri/binaries/ml-playground-sidecar[.exe]`
so Tauri's `externalBin` config can pick it up during `tauri build`.

Uses PyInstaller for MVP speed. Switch to Nuitka later for harder code
protection; the two can co-exist behind this script.
"""
from __future__ import annotations

import platform
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT_DIR = ROOT / "frontend" / "src-tauri" / "binaries"
BINARY_NAME = "ml-playground-sidecar"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    is_windows = platform.system() == "Windows"
    exe_suffix = ".exe" if is_windows else ""

    # Clean previous builds
    for d in ("build", "dist"):
        p = HERE / d
        if p.exists():
            shutil.rmtree(p)

    cmd = [
        sys.executable, "-m", "PyInstaller",
        "--noconfirm",
        "--onefile",
        "--name", BINARY_NAME,
        # Hidden imports that PyInstaller often misses
        "--hidden-import", "sklearn.utils._typedefs",
        "--hidden-import", "sklearn.neighbors._partition_nodes",
        "--hidden-import", "scipy.special.cython_special",
        "--hidden-import", "xgboost",
        "--collect-submodules", "sklearn",
        "--collect-submodules", "pandas",
        "--collect-data", "xgboost",
        str(HERE / "main.py"),
    ]

    print("Running:", " ".join(cmd))
    subprocess.check_call(cmd, cwd=HERE)

    src = HERE / "dist" / f"{BINARY_NAME}{exe_suffix}"
    dst = OUT_DIR / f"{BINARY_NAME}{exe_suffix}"
    shutil.copy2(src, dst)
    print(f"✓ Sidecar built: {dst}")


if __name__ == "__main__":
    main()
