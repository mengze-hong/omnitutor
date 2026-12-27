"""OmniTutor Verified-278 causal evaluators and ablation runners."""
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
for _p in (str(_REPO), str(_REPO / "omnitutor_seic")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
