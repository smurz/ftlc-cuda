"""Native tool identity shared by the independent build and measurement harnesses."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARCHITECTURES = ("sm_86", "sm_89", "sm_90", "sm_120")
FTLC_SHA256 = "35bc9b7788f7ef1c1d06a6cd2fb5c19b9ebf605885cfb7be2b5abb9445e9a61c"


def compiler():
    path = Path(os.getenv("FTLC_CUDA", ROOT / "build/ftlc-cuda")).resolve()
    if not path.is_file() or not os.access(path, os.X_OK) or not path.read_bytes().startswith(b"\x7fELF"):
        raise ValueError("build the native Linux driver with make, or set FTLC_CUDA")
    return path
