"""Root CLI entrypoint for *typesafe logo finder."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

_ROOT = str(Path(__file__).resolve().parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from jev_finder import finder as _impl
from jev_finder.finder import (
    COMPRESS_MODES,
    SLOTS,
    ask,
    build_parser,
    correlations,
    crop,
    decide,
    find,
    find_anything,
    fit,
    foreground,
    grid_of,
    hybrid,
    ink_layers,
    judge,
    main,
    make_tiles,
    parse_find_queries,
    patches_for,
    proposals,
    read_image,
    read_key,
    save_result,
    separated,
    shortlist,
    tile,
    validate_options,
    verify_split,
    windows,
)

__all__ = [
    "COMPRESS_MODES",
    "SLOTS",
    "ask",
    "build_parser",
    "correlations",
    "crop",
    "decide",
    "find",
    "find_anything",
    "fit",
    "foreground",
    "grid_of",
    "hybrid",
    "ink_layers",
    "judge",
    "main",
    "make_tiles",
    "parse_find_queries",
    "patches_for",
    "proposals",
    "read_image",
    "read_key",
    "save_result",
    "separated",
    "shortlist",
    "tile",
    "validate_options",
    "verify_split",
    "windows",
]


def __getattr__(name: str) -> Any:
    return getattr(_impl, name)


if __name__ == "__main__":
    main()
