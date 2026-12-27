import os
import sys
from pathlib import Path
sys.path.insert(0, os.environ.get("OMNITUTOR_ROOT", "."))
sys.path.insert(0, str(Path(os.environ.get("OMNITUTOR_ROOT", ".")) / "eval"))
sys.path.insert(0, str(Path(os.environ.get("OMNITUTOR_ROOT", ".")) / "eval"))
import run_seic_extended_suite as ext

ext.ROOT_DIR = Path(os.environ.get("OMNITUTOR_ROOT", "."))
TR_KEY = Path(os.environ.get("OPENAI_API_KEY_FILE", str(Path.home() / ".config/omnitutor/api.key"))).read_text().strip()
_orig_init = ext.ExtendedVLMClient.__init__
def _patched_init(self, vlm_urls, *args, **kwargs):
    if "api.openai-compatible.example" in str(vlm_urls) and (not kwargs.get("api_key") or kwargs.get("api_key") == "EMPTY"):
        kwargs["api_key"] = TR_KEY
    return _orig_init(self, vlm_urls, *args, **kwargs)
ext.ExtendedVLMClient.__init__ = _patched_init

ext.main()
