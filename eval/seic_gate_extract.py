import sys as _sys
from pathlib import Path as _Path
_R = str(_Path(__file__).resolve().parents[1])
if _R not in _sys.path:
    _sys.path.insert(0, _R)
from omnitutor_seic.seic_gate_extract import *  # noqa: F401,F403