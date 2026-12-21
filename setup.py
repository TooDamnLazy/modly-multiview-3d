#!/usr/bin/env python3
"""Standalone Modly extension installer for Hunyuan3D-2mv.

Creates an isolated `venv/` next to this file, detects NVIDIA GPU compute
capability to pick a compatible PyTorch CUDA wheel (cu118 for older Pascal/Maxwell
cards like GTX 1080 Ti, cu124 for Ampere+ cards, CPU fallback otherwise), and
installs `hy3dgen` plus lightweight runtime dependencies.

Usage:
    python setup.py
"""

from __future__ import annotations

import platform
import subprocess
import sys
from pathlib import Path
from typing import Optional, Tuple

EXT_DIR = Path(__file__).resolve().parent
VENV_DIR = EXT_DIR / "venv"

HY3D_GIT_URL = "git+https://github.com/Tencent/Hunyuan3D-2.git"

RUNTIME_PACKAGES = [
    "numpy",
    "Pillow",
    "scipy",
    "scikit-image",
    "trimesh",
    "einops",
    "omegaconf",
    "diffusers",
    "transformers",
    "accelerate",
    "huggingface_hub",
    "safetensors",
    "opencv-python-headless",
    "rembg[cpu]",
    "onnxruntime",
    "tqdm",
]


def _venv_python() -> Path:
    if platform.system() == "Windows":
        return VENV_DIR / "Scripts" / "python.exe"
    return VENV_DIR / "bin" / "python"


def _run(cmd: list[str], *, check: bool = True) -> subprocess.CompletedProcess:
    print(f"[setup] $ {' '.join(cmd)}")
    return subprocess.run(cmd, check=check)


def _detect_nvidia_compute_cap() -> Optional[Tuple[int, int]]:
    """Query nvidia-smi for the primary GPU compute capability (major, minor)."""
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
        first = res.stdout.strip().splitlines()[0].strip()
        major_s, minor_s = first.split(".", 1)
        return (int(major_s), int(minor_s))
    except Exception:
        return None


def _select_torch_index() -> Tuple[str, str]:
    """Return (label, pip_index_url) appropriate for the detected hardware."""
    cap = _detect_nvidia_compute_cap()
    if cap is None:
        return ("CPU", "https://download.pytorch.org/whl/cpu")

    major, minor = cap
    if major < 7:
        # Pascal / Maxwell (e.g., GTX 1080 Ti sm_61): cu118 preserves sm_61 kernels
        return (f"CUDA 11.8 (sm_{major}{minor})", "https://download.pytorch.org/whl/cu118")
    return (f"CUDA 12.4 (sm_{major}{minor})", "https://download.pytorch.org/whl/cu124")


def create_venv() -> Path:
    py = _venv_python()
    if not py.is_file():
        print(f"[setup] Creating venv at {VENV_DIR} using {sys.executable}...")
        _run([sys.executable, "-m", "venv", str(VENV_DIR)])
    _run([str(py), "-m", "pip", "install", "--upgrade", "pip", "setuptools", "wheel"])
    return py


def install_dependencies(py: Path) -> None:
    label, index_url = _select_torch_index()
    print(f"[setup] Selected PyTorch target: {label}")
    _run([str(py), "-m", "pip", "install", "torch==2.5.1", "torchvision==0.20.1", "--index-url", index_url])
    _run([str(py), "-m", "pip", "install", *RUNTIME_PACKAGES])
    # Install hy3dgen with --no-deps so it never overwrites the chosen PyTorch CUDA wheel
    _run([str(py), "-m", "pip", "install", "--no-deps", HY3D_GIT_URL])


def verify(py: Path) -> None:
    print("[setup] Verifying imports...")
    _run(
        [
            str(py),
            "-c",
            (
                "import torch, cv2, trimesh, rembg; "
                "from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline; "
                "print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available()); "
                "print('Hunyuan3D-2mv setup OK!')"
            ),
        ]
    )


def main() -> int:
    py = create_venv()
    install_dependencies(py)
    verify(py)
    print(f"[setup] Done! Extension ready at {EXT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
