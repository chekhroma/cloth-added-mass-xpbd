# Local environment and Warp initialisation helpers
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WARP_CACHE = Path(os.environ.get("WARP_CACHE_PATH", str(ROOT / ".warp_cache")))

def setup(scratch: Path | None = None):
    cache = Path(scratch) if scratch is not None else WARP_CACHE
    cache.mkdir(parents=True, exist_ok=True)
    return cache

def init_warp(quiet: bool = True):
    cache = setup()
    import warp as wp
    wp.config.kernel_cache_dir = str(cache)
    wp.config.use_precompiled_headers = False
    if quiet:
        wp.config.log_level = wp.LOG_WARNING
    wp.init()
    return wp
