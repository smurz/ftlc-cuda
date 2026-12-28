"""CPU checks for emitted PTX and the public command line."""
# The frozen Python implementation is a differential oracle, never a compiler dependency.
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "reference"))
