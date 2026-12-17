//! Pure-stdlib zero-dependency native Rust accelerator (`jev_fast`) for `jev_logo_finder`.
//!
//! Exposes a versioned, panic-safe, bounds-checked C ABI (`extern "C"`) so Python 3.10-3.13
//! can load the shared library via stdlib `ctypes` with zero CPython ABI lock-in.

pub mod cv;
pub mod shaders;
pub mod sixel;

use std::mem::ManuallyDrop;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::slice;

const ABI_VERSION: u32 = 1;
const ERR_NULL: i32 = -1;
const ERR_INVALID: i32 = -2;
const ERR_PANIC: i32 = -99;

fn ffi_guard<F: FnOnce() -> i32>(f: F) -> i32 {
    catch_unwind(AssertUnwindSafe(f)).unwrap_or(ERR_PANIC)
}

/// Return the C ABI version implemented by this shared library.
#[no_mangle]
pub extern "C" fn jev_abi_version() -> u32 {
    ABI_VERSION
}

/// Free a heap buffer returned by `jev_encode_sixel_rgb`.
///
/// # Safety
/// `(ptr, len, cap)` must have been returned by `jev_encode_sixel_rgb` and freed at most once.
#[no_mangle]
pub unsafe extern "C" fn jev_free_buf(ptr: *mut u8, len: usize, cap: usize) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !ptr.is_null() && cap > 0 && len <= cap {
            drop(Vec::from_raw_parts(ptr, len, cap));
        }
    }));
}

/// Encode an RGB24 buffer into a flicker-free ANSI Sixel DCS byte sequence.
///
/// On success (`0`), writes heap-allocated `(out_ptr, out_len, out_cap)` which the caller MUST
/// release via `jev_free_buf`.
///
/// # Safety
/// `rgb` must point to `width * height * 3` readable bytes; output pointers must be valid.
#[no_mangle]
pub unsafe extern "C" fn jev_encode_sixel_rgb(
    rgb: *const u8,
    width: u32,
    height: u32,
    max_width: u32,
    max_height: u32,
    colors: u32,
    dither: u8,
    out_ptr: *mut *mut u8,
    out_len: *mut usize,
    out_cap: *mut usize,
) -> i32 {
    ffi_guard(|| {
        if rgb.is_null() || out_ptr.is_null() || out_len.is_null() || out_cap.is_null() {
            return ERR_NULL;
        }
        if !out_ptr.is_aligned() || !out_len.is_aligned() || !out_cap.is_aligned() {
            return ERR_INVALID;
        }
        *out_ptr = std::ptr::null_mut();
        *out_len = 0;
        *out_cap = 0;

        let w = width as usize;
        let h = height as usize;
        let Some(n_bytes) = w.checked_mul(h).and_then(|n| n.checked_mul(3)) else {
            return ERR_INVALID;
        };
        if n_bytes == 0 {
            return ERR_INVALID;
        }
        let src = slice::from_raw_parts(rgb, n_bytes);
        match sixel::encode_sixel_rgb_impl(
            src,
            w,
            h,
            max_width as usize,
            max_height as usize,
            colors as usize,
            dither != 0,
        ) {
            Ok(vec) => {
                let mut md = ManuallyDrop::new(vec);
                *out_ptr = md.as_mut_ptr();
                *out_len = md.len();
                *out_cap = md.capacity();
                0
            }
            Err(code) => code,
        }
    })
}

/// Ordered 4x4 Bayer halftone dithering on an RGB24 image.
///
/// # Safety
/// `src_rgb` and `dst_rgb` must each point to `width * height * 3` valid bytes (non-overlapping).
#[no_mangle]
pub unsafe extern "C" fn jev_bayer_dither_rgb(
    src_rgb: *const u8,
    dst_rgb: *mut u8,
    width: u32,
    height: u32,
    levels: u32,
    strength: f32,
) -> i32 {
    ffi_guard(|| {
        if src_rgb.is_null() || dst_rgb.is_null() {
            return ERR_NULL;
        }
        let w = width as usize;
        let h = height as usize;
        let Some(n_bytes) = w.checked_mul(h).and_then(|n| n.checked_mul(3)) else {
            return ERR_INVALID;
        };
        if n_bytes == 0 {
            return ERR_INVALID;
        }
        let src = slice::from_raw_parts(src_rgb, n_bytes);
        let dst = slice::from_raw_parts_mut(dst_rgb, n_bytes);
        match shaders::bayer_dither_rgb_impl(src, dst, w, h, levels, strength) {
            Ok(()) => 0,
            Err(code) => code,
        }
    })
}

/// Luminance column pixel-sort + 4x4 Bayer wave + rolling horizontal RGB glitch tears on RGB24.
///
/// # Safety
/// `src_rgb` and `dst_rgb` must each point to `width * height * 3` valid bytes (non-overlapping).
#[no_mangle]
pub unsafe extern "C" fn jev_pixel_sort_glitch_rgb(
    src_rgb: *const u8,
    dst_rgb: *mut u8,
    width: u32,
    height: u32,
    phase: f32,
    strength: f32,
    seed: u32,
) -> i32 {
    ffi_guard(|| {
        if src_rgb.is_null() || dst_rgb.is_null() {
            return ERR_NULL;
        }
        let w = width as usize;
        let h = height as usize;
        let Some(n_bytes) = w.checked_mul(h).and_then(|n| n.checked_mul(3)) else {
            return ERR_INVALID;
        };
        if n_bytes == 0 {
            return ERR_INVALID;
        }
        let src = slice::from_raw_parts(src_rgb, n_bytes);
        let dst = slice::from_raw_parts_mut(dst_rgb, n_bytes);
        match shaders::pixel_sort_glitch_rgb_impl(src, dst, w, h, phase, strength, seed) {
            Ok(()) => 0,
            Err(code) => code,
        }
    })
}

/// Fused real-time frame renderer for `LiveGlitchBackdrop.render(phase)` outputting RGBA32.
///
/// # Safety
/// All input/output buffers must match `(sw, sh)` and `(out_w, out_h)` sizes.
#[no_mangle]
pub unsafe extern "C" fn jev_live_glitch_frame_rgba(
    base_rgb: *const u8,
    sorted_rgb: *const u8,
    edge_1d: *const f32,
    col_phase_1d: *const f32,
    sw: u32,
    sh: u32,
    out_w: u32,
    out_h: u32,
    phase: f32,
    glitch_strength: f32,
    dst_rgba: *mut u8,
) -> i32 {
    ffi_guard(|| {
        if base_rgb.is_null()
            || sorted_rgb.is_null()
            || edge_1d.is_null()
            || col_phase_1d.is_null()
            || dst_rgba.is_null()
        {
            return ERR_NULL;
        }
        if !edge_1d.is_aligned() || !col_phase_1d.is_aligned() {
            return ERR_INVALID;
        }
        let sw_u = sw as usize;
        let sh_u = sh as usize;
        let ow_u = out_w as usize;
        let oh_u = out_h as usize;
        let Some(small_len) = sw_u.checked_mul(sh_u).and_then(|n| n.checked_mul(3)) else {
            return ERR_INVALID;
        };
        let Some(out_len) = ow_u.checked_mul(oh_u).and_then(|n| n.checked_mul(4)) else {
            return ERR_INVALID;
        };
        if small_len == 0 || out_len == 0 {
            return ERR_INVALID;
        }
        let base = slice::from_raw_parts(base_rgb, small_len);
        let sorted = slice::from_raw_parts(sorted_rgb, small_len);
        let edge = slice::from_raw_parts(edge_1d, sw_u);
        let cphase = slice::from_raw_parts(col_phase_1d, sw_u);
        let dst = slice::from_raw_parts_mut(dst_rgba, out_len);
        match shaders::live_glitch_frame_rgba_impl(
            base,
            sorted,
            edge,
            cphase,
            sw_u,
            sh_u,
            ow_u,
            oh_u,
            phase,
            glitch_strength,
            dst,
        ) {
            Ok(()) => 0,
            Err(code) => code,
        }
    })
}

/// Single-pass BGR24 -> `(chroma, dark_ink, bright_ink)` uint8 maps.
///
/// # Safety
/// `bgr` must point to `width * height * 3` bytes; each output buffer must hold `width * height`.
#[no_mangle]
pub unsafe extern "C" fn jev_ink_layers_bgr(
    bgr: *const u8,
    width: u32,
    height: u32,
    out_chroma: *mut u8,
    out_dark: *mut u8,
    out_bright: *mut u8,
) -> i32 {
    ffi_guard(|| {
        if bgr.is_null() || out_chroma.is_null() || out_dark.is_null() || out_bright.is_null() {
            return ERR_NULL;
        }
        let w = width as usize;
        let h = height as usize;
        let Some(pixels) = w.checked_mul(h) else {
            return ERR_INVALID;
        };
        let Some(bgr_len) = pixels.checked_mul(3) else {
            return ERR_INVALID;
        };
        if pixels == 0 {
            return ERR_INVALID;
        }
        let src = slice::from_raw_parts(bgr, bgr_len);
        let ch = slice::from_raw_parts_mut(out_chroma, pixels);
        let dk = slice::from_raw_parts_mut(out_dark, pixels);
        let br = slice::from_raw_parts_mut(out_bright, pixels);
        match cv::ink_layers_bgr_impl(src, w, h, ch, dk, br) {
            Ok(()) => 0,
            Err(code) => code,
        }
    })
}

/// Single-pass BGR24 -> `n_planes` (`1..=3`) affine-projected uint8 planes.
///
/// # Safety
/// `bgr` has `width * height * 3` bytes, `transforms` has `n_planes * 4` f32s, `out_planes` has
/// `n_planes * width * height` bytes.
#[no_mangle]
pub unsafe extern "C" fn jev_project_bgr_planes(
    bgr: *const u8,
    width: u32,
    height: u32,
    transforms: *const f32,
    n_planes: u32,
    out_planes: *mut u8,
) -> i32 {
    ffi_guard(|| {
        if bgr.is_null() || transforms.is_null() || out_planes.is_null() {
            return ERR_NULL;
        }
        if !transforms.is_aligned() {
            return ERR_INVALID;
        }
        let w = width as usize;
        let h = height as usize;
        let np = n_planes as usize;
        if np == 0 || np > 3 {
            return ERR_INVALID;
        }
        let Some(pixels) = w.checked_mul(h) else {
            return ERR_INVALID;
        };
        let Some(bgr_len) = pixels.checked_mul(3) else {
            return ERR_INVALID;
        };
        let Some(out_len) = pixels.checked_mul(np) else {
            return ERR_INVALID;
        };
        if pixels == 0 {
            return ERR_INVALID;
        }
        let src = slice::from_raw_parts(bgr, bgr_len);
        let xform = slice::from_raw_parts(transforms, np * 4);
        let dst = slice::from_raw_parts_mut(out_planes, out_len);
        match cv::project_bgr_planes_impl(src, w, h, xform, np, dst) {
            Ok(()) => 0,
            Err(code) => code,
        }
    })
}

/// Score-sorted greedy IoU NMS over `(x, y, w, h)` float32 boxes.
///
/// # Safety
/// `boxes_xywh` must have `count * 4` f32s, `scores` `count` f32s, `out_indices` capacity >=
/// `min(count, max_keep)` (or `count` when `max_keep == 0`), and `out_count` valid.
#[no_mangle]
pub unsafe extern "C" fn jev_nms_xywh(
    boxes_xywh: *const f32,
    scores: *const f32,
    count: usize,
    iou_threshold: f32,
    max_keep: usize,
    out_indices: *mut u32,
    out_count: *mut usize,
) -> i32 {
    ffi_guard(|| {
        if out_count.is_null() {
            return ERR_NULL;
        }
        if !out_count.is_aligned() {
            return ERR_INVALID;
        }
        *out_count = 0;
        if count == 0 {
            return 0;
        }
        if boxes_xywh.is_null() || scores.is_null() || out_indices.is_null() {
            return ERR_NULL;
        }
        if !boxes_xywh.is_aligned() || !scores.is_aligned() || !out_indices.is_aligned() {
            return ERR_INVALID;
        }
        let Some(box_len) = count.checked_mul(4) else {
            return ERR_INVALID;
        };
        let cap = if max_keep == 0 {
            count
        } else {
            max_keep.min(count)
        };
        let b_slice = slice::from_raw_parts(boxes_xywh, box_len);
        let s_slice = slice::from_raw_parts(scores, count);
        let o_slice = slice::from_raw_parts_mut(out_indices, cap);
        match cv::nms_xywh_impl(b_slice, s_slice, iou_threshold, max_keep, o_slice) {
            Ok(kept) => {
                *out_count = kept;
                0
            }
            Err(code) => code,
        }
    })
}

/// Score-sorted greedy IoU NMS over `(x, y, w, h)` float64 boxes & scores.
///
/// # Safety
/// `boxes_xywh` must have `count * 4` f64s, `scores` `count` f64s, `out_indices` capacity >=
/// `min(count, max_keep)` (or `count` when `max_keep == 0`), and `out_count` valid.
#[no_mangle]
pub unsafe extern "C" fn jev_nms_xywh_f64(
    boxes_xywh: *const f64,
    scores: *const f64,
    count: usize,
    iou_threshold: f64,
    max_keep: usize,
    out_indices: *mut u32,
    out_count: *mut usize,
) -> i32 {
    ffi_guard(|| {
        if out_count.is_null() {
            return ERR_NULL;
        }
        if !out_count.is_aligned() {
            return ERR_INVALID;
        }
        *out_count = 0;
        if count == 0 {
            return 0;
        }
        if boxes_xywh.is_null() || scores.is_null() || out_indices.is_null() {
            return ERR_NULL;
        }
        if !boxes_xywh.is_aligned() || !scores.is_aligned() || !out_indices.is_aligned() {
            return ERR_INVALID;
        }
        let Some(box_len) = count.checked_mul(4) else {
            return ERR_INVALID;
        };
        let cap = if max_keep == 0 {
            count
        } else {
            max_keep.min(count)
        };
        let b_slice = slice::from_raw_parts(boxes_xywh, box_len);
        let s_slice = slice::from_raw_parts(scores, count);
        let o_slice = slice::from_raw_parts_mut(out_indices, cap);
        match cv::nms_xywh_f64_impl(b_slice, s_slice, iou_threshold, max_keep, o_slice) {
            Ok(kept) => {
                *out_count = kept;
                0
            }
            Err(code) => code,
        }
    })
}

/// Exact O(H*W) Felzenszwalb-Huttenlocher 2D L2 EDT + symmetric directed Hausdorff distance.
///
/// # Safety
/// `ref_mask` has `width * height` bytes, `cand_masks` has `count * width * height` bytes,
/// `out_dists` has `count` f32s.
#[no_mangle]
pub unsafe extern "C" fn jev_hausdorff_l2_masks(
    ref_mask: *const u8,
    cand_masks: *const u8,
    count: usize,
    width: u32,
    height: u32,
    out_dists: *mut f32,
) -> i32 {
    ffi_guard(|| {
        if count == 0 {
            return 0;
        }
        if ref_mask.is_null() || cand_masks.is_null() || out_dists.is_null() {
            return ERR_NULL;
        }
        if !out_dists.is_aligned() {
            return ERR_INVALID;
        }
        let w = width as usize;
        let h = height as usize;
        let Some(pixels) = w.checked_mul(h) else {
            return ERR_INVALID;
        };
        let Some(cand_len) = pixels.checked_mul(count) else {
            return ERR_INVALID;
        };
        if pixels == 0 {
            return ERR_INVALID;
        }
        let r_slice = slice::from_raw_parts(ref_mask, pixels);
        let c_slice = slice::from_raw_parts(cand_masks, cand_len);
        let o_slice = slice::from_raw_parts_mut(out_dists, count);
        match cv::hausdorff_l2_masks_impl(r_slice, c_slice, count, w, h, o_slice) {
            Ok(()) => 0,
            Err(code) => code,
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn abi_and_ffi_null_guards_return_errors() {
        assert_eq!(jev_abi_version(), 1);
        unsafe {
            let mut ptr: *mut u8 = std::ptr::null_mut();
            let mut len: usize = 0;
            let mut cap: usize = 0;
            assert_eq!(
                jev_encode_sixel_rgb(
                    std::ptr::null(),
                    10,
                    10,
                    0,
                    0,
                    22,
                    0,
                    &mut ptr,
                    &mut len,
                    &mut cap,
                ),
                ERR_NULL
            );
            assert_eq!(
                jev_bayer_dither_rgb(std::ptr::null(), std::ptr::null_mut(), 4, 4, 4, 1.0),
                ERR_NULL
            );
            assert_eq!(
                jev_ink_layers_bgr(
                    std::ptr::null(),
                    4,
                    4,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut()
                ),
                ERR_NULL
            );
            let mut out_count: usize = 99;
            assert_eq!(
                jev_nms_xywh(
                    std::ptr::null(),
                    std::ptr::null(),
                    0,
                    0.5,
                    0,
                    std::ptr::null_mut(),
                    &mut out_count
                ),
                0
            );
            assert_eq!(out_count, 0);
            out_count = 99;
            assert_eq!(
                jev_nms_xywh_f64(
                    std::ptr::null(),
                    std::ptr::null(),
                    0,
                    0.5,
                    0,
                    std::ptr::null_mut(),
                    &mut out_count
                ),
                0
            );
            assert_eq!(out_count, 0);
            assert_eq!(
                jev_hausdorff_l2_masks(
                    std::ptr::null(),
                    std::ptr::null(),
                    0,
                    64,
                    64,
                    std::ptr::null_mut()
                ),
                0
            );
        }
    }

    #[test]
    fn ffi_sixel_roundtrip_alloc_and_free() {
        let rgb = vec![128u8; 12 * 12 * 3];
        let mut ptr: *mut u8 = std::ptr::null_mut();
        let mut len: usize = 0;
        let mut cap: usize = 0;
        unsafe {
            let rc = jev_encode_sixel_rgb(
                rgb.as_ptr(),
                12,
                12,
                0,
                0,
                16,
                0,
                &mut ptr,
                &mut len,
                &mut cap,
            );
            assert_eq!(rc, 0);
            assert!(!ptr.is_null());
            assert!(len > 20);
            let s = std::str::from_utf8(slice::from_raw_parts(ptr, len)).unwrap();
            assert!(s.contains("#0;2;"));
            jev_free_buf(ptr, len, cap);
        }
    }

    #[test]
    fn ffi_unaligned_pointers_return_err_invalid() {
        let raw = [0u8; 64];
        let mut out_raw = [0u8; 64];
        let mut out_count: usize = 0;
        unsafe {
            let unaligned_f64 = raw.as_ptr().add(1) as *const f64;
            let unaligned_f32 = raw.as_ptr().add(1) as *const f32;
            let unaligned_u32 = out_raw.as_mut_ptr().add(1) as *mut u32;
            let unaligned_out_f32 = out_raw.as_mut_ptr().add(1) as *mut f32;

            let valid_boxes_f64 = [0.0_f64; 4];
            let valid_scores_f64 = [1.0_f64; 1];
            let mut valid_idx = [0u32; 1];
            assert_eq!(
                jev_nms_xywh_f64(
                    unaligned_f64,
                    valid_scores_f64.as_ptr(),
                    1,
                    0.5,
                    0,
                    valid_idx.as_mut_ptr(),
                    &mut out_count,
                ),
                ERR_INVALID
            );
            assert_eq!(
                jev_nms_xywh_f64(
                    valid_boxes_f64.as_ptr(),
                    unaligned_f64,
                    1,
                    0.5,
                    0,
                    valid_idx.as_mut_ptr(),
                    &mut out_count,
                ),
                ERR_INVALID
            );
            assert_eq!(
                jev_nms_xywh_f64(
                    valid_boxes_f64.as_ptr(),
                    valid_scores_f64.as_ptr(),
                    1,
                    0.5,
                    0,
                    unaligned_u32,
                    &mut out_count,
                ),
                ERR_INVALID
            );
            assert_eq!(
                jev_nms_xywh(
                    unaligned_f32,
                    unaligned_f32,
                    1,
                    0.5,
                    0,
                    valid_idx.as_mut_ptr(),
                    &mut out_count,
                ),
                ERR_INVALID
            );
            let bgr = [0u8; 3];
            let mut dst = [0u8; 1];
            assert_eq!(
                jev_project_bgr_planes(bgr.as_ptr(), 1, 1, unaligned_f32, 1, dst.as_mut_ptr()),
                ERR_INVALID
            );
            let mask = [1u8; 4];
            assert_eq!(
                jev_hausdorff_l2_masks(mask.as_ptr(), mask.as_ptr(), 1, 2, 2, unaligned_out_f32),
                ERR_INVALID
            );
            let mut rgba = [0u8; 16];
            assert_eq!(
                jev_live_glitch_frame_rgba(
                    raw.as_ptr(),
                    raw.as_ptr(),
                    unaligned_f32,
                    unaligned_f32,
                    2,
                    2,
                    2,
                    2,
                    0.0,
                    1.0,
                    rgba.as_mut_ptr(),
                ),
                ERR_INVALID
            );
        }
    }
}
