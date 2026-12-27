import sys as _sys
from pathlib import Path as _Path
_R = str(_Path(__file__).resolve().parents[1])
if _R not in _sys.path:
    _sys.path.insert(0, _R)
from omnitutor_seic.seic_pipeline import *  # noqa: F401,F403
from omnitutor_seic.seic_pipeline import _audio_rms_and_audible  # noqa: F401
