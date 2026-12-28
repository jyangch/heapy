"""Top-level pytest configuration for local runtime cache isolation."""

import os
from pathlib import Path

_CACHE_ROOT = Path(__file__).resolve().parent / '.pytest_cache_runtime'
_CACHE_ROOT.mkdir(parents=True, exist_ok=True)
os.environ.setdefault('NUMBA_CACHE_DIR', str(_CACHE_ROOT / 'numba'))
os.environ.setdefault('MPLCONFIGDIR', str(_CACHE_ROOT / 'matplotlib'))
