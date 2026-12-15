"""Core package for *typesafe logo finder (`jev-1.14.0`)."""

from __future__ import annotations

from importlib import import_module
from typing import Any

__version__ = "1.0.0"

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "Jev": ("jev_finder.jev", "Jev"),
    "MODEL": ("jev_finder.jev", "MODEL"),
    "find": ("jev_finder.finder", "find"),
    "find_anything": ("jev_finder.finder", "find_anything"),
    "read_image": ("jev_finder.imaging", "read_image"),
    "validate_options": ("jev_finder.finder", "validate_options"),
}

__all__ = [
    "MODEL",
    "Jev",
    "__version__",
    "find",
    "find_anything",
    "read_image",
    "validate_options",
]


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    value = getattr(import_module(module_name), attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted([*globals(), *__all__])
