"""Optional zero-dependency native Rust accelerator (`jev_fast`) via stdlib `ctypes`.

Loads the compiled `jev_fast` shared library (`jev_fast.dll` / `libjev_fast.so` /
`libjev_fast.dylib`) when present and verified against the expected C ABI version,
and transparently falls back to pure-Python/NumPy when absent or when
`JEV_DISABLE_RUST=1` is set in the environment.
"""

from __future__ import annotations

import ctypes
import os
import sys
import threading
from pathlib import Path
from typing import Any

import numpy as np

EXPECTED_ABI_VERSION = 1

_U8_PTR = ctypes.POINTER(ctypes.c_uint8)
_U32_PTR = ctypes.POINTER(ctypes.c_uint32)
_F32_PTR = ctypes.POINTER(ctypes.c_float)
_F64_PTR = ctypes.POINTER(ctypes.c_double)

_LOAD_LOCK = threading.Lock()
_LOADED = False
_LIB: ctypes.CDLL | None = None
_LIB_PATH: Path | None = None


def _disabled_by_env() -> bool:
    val = os.environ.get("JEV_DISABLE_RUST", "").strip().lower()
    return val in ("1", "true", "yes", "on")


def _lib_filenames() -> tuple[str, ...]:
    if sys.platform == "win32":
        return ("jev_fast.dll",)
    if sys.platform == "darwin":
        return ("libjev_fast.dylib", "jev_fast.dylib")
    return ("libjev_fast.so", "jev_fast.so")


def _candidate_paths() -> list[Path]:
    pkg_dir = Path(__file__).resolve().parent
    repo_root = pkg_dir.parent
    names = _lib_filenames()
    candidates: list[Path] = []

    override = os.environ.get("JEV_RUST_LIB", "").strip()
    if override:
        p = Path(override)
        if p.is_file():
            candidates.append(p)
        elif p.is_dir():
            candidates.extend(p / name for name in names)

    search_dirs = (
        repo_root / "rust" / "jev_fast" / "target" / "release",
        pkg_dir,
        repo_root,
        repo_root / "rust" / "jev_fast" / "target" / "debug",
    )
    for directory in search_dirs:
        for name in names:
            candidates.append(directory / name)
    return candidates


def _configure_signatures(lib: ctypes.CDLL) -> None:
    lib.jev_abi_version.argtypes = []
    lib.jev_abi_version.restype = ctypes.c_uint32

    lib.jev_free_buf.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t]
    lib.jev_free_buf.restype = None

    lib.jev_encode_sixel_rgb.argtypes = [
        _U8_PTR,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint8,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.jev_encode_sixel_rgb.restype = ctypes.c_int32

    lib.jev_bayer_dither_rgb.argtypes = [
        _U8_PTR,
        _U8_PTR,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_float,
    ]
    lib.jev_bayer_dither_rgb.restype = ctypes.c_int32

    lib.jev_pixel_sort_glitch_rgb.argtypes = [
        _U8_PTR,
        _U8_PTR,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_uint32,
    ]
    lib.jev_pixel_sort_glitch_rgb.restype = ctypes.c_int32

    lib.jev_live_glitch_frame_rgba.argtypes = [
        _U8_PTR,
        _U8_PTR,
        _F32_PTR,
        _F32_PTR,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_float,
        ctypes.c_float,
        _U8_PTR,
    ]
    lib.jev_live_glitch_frame_rgba.restype = ctypes.c_int32

    lib.jev_ink_layers_bgr.argtypes = [
        _U8_PTR,
        ctypes.c_uint32,
        ctypes.c_uint32,
        _U8_PTR,
        _U8_PTR,
        _U8_PTR,
    ]
    lib.jev_ink_layers_bgr.restype = ctypes.c_int32

    lib.jev_project_bgr_planes.argtypes = [
        _U8_PTR,
        ctypes.c_uint32,
        ctypes.c_uint32,
        _F32_PTR,
        ctypes.c_uint32,
        _U8_PTR,
    ]
    lib.jev_project_bgr_planes.restype = ctypes.c_int32

    lib.jev_nms_xywh.argtypes = [
        _F32_PTR,
        _F32_PTR,
        ctypes.c_size_t,
        ctypes.c_float,
        ctypes.c_size_t,
        _U32_PTR,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.jev_nms_xywh.restype = ctypes.c_int32

    if hasattr(lib, "jev_nms_xywh_f64"):
        lib.jev_nms_xywh_f64.argtypes = [
            _F64_PTR,
            _F64_PTR,
            ctypes.c_size_t,
            ctypes.c_double,
            ctypes.c_size_t,
            _U32_PTR,
            ctypes.POINTER(ctypes.c_size_t),
        ]
        lib.jev_nms_xywh_f64.restype = ctypes.c_int32

    lib.jev_hausdorff_l2_masks.argtypes = [
        _U8_PTR,
        _U8_PTR,
        ctypes.c_size_t,
        ctypes.c_uint32,
        ctypes.c_uint32,
        _F32_PTR,
    ]
    lib.jev_hausdorff_l2_masks.restype = ctypes.c_int32


def _ensure_loaded() -> ctypes.CDLL | None:
    global _LOADED, _LIB, _LIB_PATH
    if _disabled_by_env():
        return None
    if _LOADED:
        return _LIB
    with _LOAD_LOCK:
        if _LOADED:
            return _LIB
        for path in _candidate_paths():
            if not path.is_file():
                continue
            try:
                cdll = ctypes.CDLL(str(path))
                _configure_signatures(cdll)
                if int(cdll.jev_abi_version()) != EXPECTED_ABI_VERSION:
                    continue
                _LIB = cdll
                _LIB_PATH = path
                break
            except (AttributeError, OSError, ValueError):
                continue
        _LOADED = True
        return _LIB


def reset_loader() -> None:
    """Clear cached library probe state (mainly for tests)."""
    global _LOADED, _LIB, _LIB_PATH
    with _LOAD_LOCK:
        _LOADED = False
        _LIB = None
        _LIB_PATH = None


def available() -> bool:
    """Return True when the native Rust accelerator library is loaded and active."""
    return _ensure_loaded() is not None


def backend_name() -> str:
    """Return `'rust'` when the native accelerator is active, else `'python'`."""
    return "rust" if available() else "python"


def library_path() -> Path | None:
    """Return the loaded native shared library path, or None when using Python fallback."""
    if _ensure_loaded() is None:
        return None
    return _LIB_PATH


def abi_version() -> int | None:
    """Return the active native library ABI version, or None when unavailable."""
    lib = _ensure_loaded()
    if lib is None:
        return None
    return int(lib.jev_abi_version())


def _as_u8_contig(arr: np.ndarray) -> np.ndarray:
    if arr.dtype == np.uint8 and arr.flags.c_contiguous and arr.flags.aligned:
        return arr
    return np.require(arr, dtype=np.uint8, requirements=["C", "A"])


def _as_f32_contig(arr: np.ndarray) -> np.ndarray:
    if arr.dtype == np.float32 and arr.flags.c_contiguous and arr.flags.aligned:
        return arr
    return np.require(arr, dtype=np.float32, requirements=["C", "A"])


def _as_f64_contig(arr: np.ndarray) -> np.ndarray:
    if arr.dtype == np.float64 and arr.flags.c_contiguous and arr.flags.aligned:
        return arr
    return np.require(arr, dtype=np.float64, requirements=["C", "A"])


def encode_sixel_rgb(
    rgb: np.ndarray,
    *,
    colors: int = 22,
    dither: bool = False,
    max_width: int = 0,
    max_height: int = 0,
) -> str | None:
    """Encode an `(H, W, 3)` uint8 RGB image to an ANSI Sixel DCS sequence in Rust."""
    lib = _ensure_loaded()
    if lib is None:
        return None
    arr = _as_u8_contig(rgb)
    if arr.ndim != 3 or arr.shape[2] != 3 or arr.shape[0] <= 0 or arr.shape[1] <= 0:
        raise ValueError(f"Expected non-empty (H, W, 3) RGB uint8 array, got {arr.shape}")
    h, w = int(arr.shape[0]), int(arr.shape[1])

    out_ptr = ctypes.c_void_p()
    out_len = ctypes.c_size_t(0)
    out_cap = ctypes.c_size_t(0)
    rc = int(
        lib.jev_encode_sixel_rgb(
            arr.ctypes.data_as(_U8_PTR),
            w,
            h,
            max(0, int(max_width)),
            max(0, int(max_height)),
            max(8, min(256, int(colors))),
            1 if dither else 0,
            ctypes.byref(out_ptr),
            ctypes.byref(out_len),
            ctypes.byref(out_cap),
        )
    )
    try:
        if rc != 0 or not out_ptr.value:
            raise RuntimeError(f"jev_encode_sixel_rgb failed with status {rc}")
        raw = ctypes.string_at(out_ptr.value, out_len.value)
        return raw.decode("ascii")
    finally:
        if out_ptr.value and out_cap.value:
            lib.jev_free_buf(out_ptr, out_len.value, out_cap.value)


def bayer_dither_rgb(
    rgb: np.ndarray,
    *,
    levels: int = 4,
    strength: float = 1.0,
) -> np.ndarray | None:
    """Apply ordered 4x4 Bayer halftone quantization to an `(H, W, 3)` uint8 RGB image."""
    lib = _ensure_loaded()
    if lib is None:
        return None
    arr = _as_u8_contig(rgb)
    if arr.ndim != 3 or arr.shape[2] != 3 or arr.shape[0] <= 0 or arr.shape[1] <= 0:
        raise ValueError(f"Expected non-empty (H, W, 3) RGB uint8 array, got {arr.shape}")
    h, w = int(arr.shape[0]), int(arr.shape[1])
    out = np.empty_like(arr)
    rc = int(
        lib.jev_bayer_dither_rgb(
            arr.ctypes.data_as(_U8_PTR),
            out.ctypes.data_as(_U8_PTR),
            w,
            h,
            max(2, min(256, int(levels))),
            float(strength),
        )
    )
    if rc != 0:
        raise RuntimeError(f"jev_bayer_dither_rgb failed with status {rc}")
    return out


def pixel_sort_glitch_rgb(
    rgb: np.ndarray,
    *,
    phase: float = 0.0,
    strength: float = 1.0,
    seed: int = 2007,
) -> np.ndarray | None:
    """Run native luminance pixel-sort + 4x4 Bayer wave + RGB chromatic tears on RGB24."""
    lib = _ensure_loaded()
    if lib is None:
        return None
    arr = _as_u8_contig(rgb)
    if arr.ndim != 3 or arr.shape[2] != 3 or arr.shape[0] <= 0 or arr.shape[1] <= 0:
        raise ValueError(f"Expected non-empty (H, W, 3) RGB uint8 array, got {arr.shape}")
    h, w = int(arr.shape[0]), int(arr.shape[1])
    out = np.empty_like(arr)
    rc = int(
        lib.jev_pixel_sort_glitch_rgb(
            arr.ctypes.data_as(_U8_PTR),
            out.ctypes.data_as(_U8_PTR),
            w,
            h,
            float(phase),
            float(strength),
            int(seed) & 0xFFFFFFFF,
        )
    )
    if rc != 0:
        raise RuntimeError(f"jev_pixel_sort_glitch_rgb failed with status {rc}")
    return out


def live_glitch_frame_rgba(
    base_rgb: np.ndarray,
    sorted_rgb: np.ndarray,
    edge_1d: np.ndarray,
    col_phase_1d: np.ndarray,
    *,
    out_width: int,
    out_height: int,
    phase: float,
    glitch_strength: float,
    out_buf: np.ndarray | None = None,
) -> np.ndarray | None:
    """Render one `LiveGlitchBackdrop` RGBA frame directly in Rust (zero temp allocations)."""
    lib = _ensure_loaded()
    if lib is None:
        return None
    base = _as_u8_contig(base_rgb)
    sorted_c = _as_u8_contig(sorted_rgb)
    edge = _as_f32_contig(edge_1d)
    cphase = _as_f32_contig(col_phase_1d)
    if base.ndim != 3 or base.shape[2] != 3 or sorted_c.shape != base.shape:
        raise ValueError("base_rgb and sorted_rgb must have identical (H, W, 3) shapes")
    sh, sw = int(base.shape[0]), int(base.shape[1])
    if edge.shape != (sw,) or cphase.shape != (sw,):
        raise ValueError(f"edge_1d and col_phase_1d must have shape ({sw},)")

    ow, oh = int(out_width), int(out_height)
    if (
        out_buf is not None
        and out_buf.shape == (oh, ow, 4)
        and out_buf.dtype == np.uint8
        and out_buf.flags.c_contiguous
        and out_buf.flags.aligned
    ):
        dst = out_buf
    else:
        dst = np.empty((oh, ow, 4), dtype=np.uint8)

    rc = int(
        lib.jev_live_glitch_frame_rgba(
            base.ctypes.data_as(_U8_PTR),
            sorted_c.ctypes.data_as(_U8_PTR),
            edge.ctypes.data_as(_F32_PTR),
            cphase.ctypes.data_as(_F32_PTR),
            sw,
            sh,
            ow,
            oh,
            float(phase),
            float(glitch_strength),
            dst.ctypes.data_as(_U8_PTR),
        )
    )
    if rc != 0:
        raise RuntimeError(f"jev_live_glitch_frame_rgba failed with status {rc}")
    return dst


def ink_layers_bgr(
    bgr: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Extract `(chroma, dark_ink, bright_ink)` uint8 maps from BGR24 in one native pass."""
    lib = _ensure_loaded()
    if lib is None:
        return None
    arr = _as_u8_contig(bgr)
    if arr.ndim != 3 or arr.shape[2] != 3 or arr.shape[0] <= 0 or arr.shape[1] <= 0:
        raise ValueError(f"Expected non-empty (H, W, 3) BGR uint8 array, got {arr.shape}")
    h, w = int(arr.shape[0]), int(arr.shape[1])
    chroma = np.empty((h, w), dtype=np.uint8)
    dark_ink = np.empty((h, w), dtype=np.uint8)
    bright_ink = np.empty((h, w), dtype=np.uint8)
    rc = int(
        lib.jev_ink_layers_bgr(
            arr.ctypes.data_as(_U8_PTR),
            w,
            h,
            chroma.ctypes.data_as(_U8_PTR),
            dark_ink.ctypes.data_as(_U8_PTR),
            bright_ink.ctypes.data_as(_U8_PTR),
        )
    )
    if rc != 0:
        raise RuntimeError(f"jev_ink_layers_bgr failed with status {rc}")
    return chroma, dark_ink, bright_ink


def project_bgr_planes(
    bgr: np.ndarray,
    transforms: np.ndarray,
) -> list[np.ndarray] | None:
    """Project BGR24 pixels through `1..3` affine rows `[wb, wg, wr, bias]` in one pass."""
    lib = _ensure_loaded()
    if lib is None:
        return None
    arr = _as_u8_contig(bgr)
    xform = _as_f32_contig(transforms)
    if arr.ndim != 3 or arr.shape[2] != 3 or arr.shape[0] <= 0 or arr.shape[1] <= 0:
        raise ValueError(f"Expected non-empty (H, W, 3) BGR uint8 array, got {arr.shape}")
    if xform.ndim != 2 or xform.shape[1] != 4 or not (1 <= xform.shape[0] <= 3):
        raise ValueError(f"Expected (1..3, 4) float32 transforms, got {xform.shape}")
    h, w = int(arr.shape[0]), int(arr.shape[1])
    n_planes = int(xform.shape[0])
    out = np.empty((n_planes, h, w), dtype=np.uint8)
    rc = int(
        lib.jev_project_bgr_planes(
            arr.ctypes.data_as(_U8_PTR),
            w,
            h,
            xform.ctypes.data_as(_F32_PTR),
            n_planes,
            out.ctypes.data_as(_U8_PTR),
        )
    )
    if rc != 0:
        raise RuntimeError(f"jev_project_bgr_planes failed with status {rc}")
    return [out[i] for i in range(n_planes)]


def nms_xywh(
    boxes_xywh: Any,
    scores: Any,
    *,
    iou_threshold: float = 0.5,
    max_keep: int = 0,
) -> np.ndarray | None:
    """Score-sorted greedy IoU NMS returning kept box indices (`uint32` 1D array)."""
    lib = _ensure_loaded()
    if lib is None:
        return None
    use_f64 = hasattr(lib, "jev_nms_xywh_f64")
    if use_f64:
        boxes_arr = _as_f64_contig(np.asarray(boxes_xywh, dtype=np.float64))
        scores_arr = _as_f64_contig(np.asarray(scores, dtype=np.float64))
    else:
        boxes_arr = _as_f32_contig(np.asarray(boxes_xywh, dtype=np.float32))
        scores_arr = _as_f32_contig(np.asarray(scores, dtype=np.float32))
    if scores_arr.ndim != 1:
        raise ValueError(f"Expected 1D scores array, got shape {scores_arr.shape}")
    n = int(scores_arr.shape[0])
    if n == 0:
        return np.empty(0, dtype=np.uint32)
    if boxes_arr.ndim != 2 or boxes_arr.shape != (n, 4):
        raise ValueError(f"Expected ({n}, 4) boxes_xywh array, got shape {boxes_arr.shape}")

    mk = max(0, int(max_keep))
    cap = n if mk == 0 else min(n, mk)
    out = np.empty(cap, dtype=np.uint32)
    out_count = ctypes.c_size_t(0)
    if use_f64:
        rc = int(
            lib.jev_nms_xywh_f64(
                boxes_arr.ctypes.data_as(_F64_PTR),
                scores_arr.ctypes.data_as(_F64_PTR),
                n,
                float(iou_threshold),
                mk,
                out.ctypes.data_as(_U32_PTR),
                ctypes.byref(out_count),
            )
        )
        if rc != 0:
            raise RuntimeError(f"jev_nms_xywh_f64 failed with status {rc}")
    else:
        rc = int(
            lib.jev_nms_xywh(
                boxes_arr.ctypes.data_as(_F32_PTR),
                scores_arr.ctypes.data_as(_F32_PTR),
                n,
                float(iou_threshold),
                mk,
                out.ctypes.data_as(_U32_PTR),
                ctypes.byref(out_count),
            )
        )
        if rc != 0:
            raise RuntimeError(f"jev_nms_xywh failed with status {rc}")
    return out[: out_count.value].copy()


def hausdorff_l2_masks(
    ref_mask: np.ndarray,
    cand_masks: np.ndarray,
) -> np.ndarray | None:
    """Exact O(N) Felzenszwalb-Huttenlocher 2D L2 symmetric Hausdorff on binary masks."""
    lib = _ensure_loaded()
    if lib is None:
        return None
    ref = _as_u8_contig(ref_mask)
    cands = _as_u8_contig(cand_masks)
    if ref.ndim != 2 or ref.shape[0] <= 0 or ref.shape[1] <= 0:
        raise ValueError(f"Expected non-empty 2D ref_mask, got shape {ref.shape}")
    h, w = int(ref.shape[0]), int(ref.shape[1])

    if cands.ndim == 2:
        if cands.shape != (h, w):
            raise ValueError(f"cand_masks shape {cands.shape} != ref_mask shape {(h, w)}")
        cands = cands[None, :, :]
    elif cands.ndim == 3:
        if cands.shape[1:] != (h, w):
            raise ValueError(f"cand_masks mask shape {cands.shape[1:]} != ref_mask shape {(h, w)}")
    else:
        raise ValueError(f"Expected 2D or 3D cand_masks, got shape {cands.shape}")

    count = int(cands.shape[0])
    if count == 0:
        return np.empty(0, dtype=np.float32)

    out = np.empty(count, dtype=np.float32)
    rc = int(
        lib.jev_hausdorff_l2_masks(
            ref.ctypes.data_as(_U8_PTR),
            cands.ctypes.data_as(_U8_PTR),
            count,
            w,
            h,
            out.ctypes.data_as(_F32_PTR),
        )
    )
    if rc != 0:
        raise RuntimeError(f"jev_hausdorff_l2_masks failed with status {rc}")
    return out
