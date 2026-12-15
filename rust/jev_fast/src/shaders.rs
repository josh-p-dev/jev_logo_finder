//! Fast native Bayer halftone dithering and real-time pixel-sort + RGB-tear glitch shaders.

use std::cell::RefCell;
use std::f32::consts::TAU;

struct ShaderScratch {
    small: Vec<u8>,
    row_tmp: Vec<u8>,
    col_w: Vec<f32>,
}

impl ShaderScratch {
    fn new() -> Self {
        Self {
            small: Vec::new(),
            row_tmp: Vec::new(),
            col_w: Vec::new(),
        }
    }
}

thread_local! {
    static SHADER_SCRATCH: RefCell<ShaderScratch> = RefCell::new(ShaderScratch::new());
}

const BAYER_4X4: [[u8; 4]; 4] = [[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]];

const BAYER_8X8: [[u8; 8]; 8] = [
    [0, 32, 8, 40, 2, 34, 10, 42],
    [48, 16, 56, 24, 50, 18, 58, 26],
    [12, 44, 4, 36, 14, 46, 6, 38],
    [60, 28, 52, 20, 62, 30, 54, 22],
    [3, 35, 11, 43, 1, 33, 9, 41],
    [51, 19, 59, 27, 49, 17, 57, 25],
    [15, 47, 7, 39, 13, 45, 5, 37],
    [63, 31, 55, 23, 61, 29, 53, 21],
];

const CYAN_HALF: [u8; 3] = [0, 120, 127];
const PINK_HALF: [u8; 3] = [127, 15, 69];

/// Ordered 4x4 Bayer halftone quantization on an RGB24 buffer using a 4 KB L1-resident LUT.
pub fn bayer_dither_rgb_impl(
    src: &[u8],
    dst: &mut [u8],
    width: usize,
    height: usize,
    levels: u32,
    strength: f32,
) -> Result<(), i32> {
    if width == 0 || height == 0 {
        return Err(-2);
    }
    let expected = width
        .checked_mul(height)
        .and_then(|n| n.checked_mul(3))
        .ok_or(-2)?;
    if src.len() != expected || dst.len() != expected {
        return Err(-2);
    }

    let lv = levels.clamp(2, 256);
    let max_idx = (lv - 1) as f32;
    let step = 255.0_f32 / max_idx;
    let inv_step = max_idx / 255.0_f32;
    let str_c = if strength.is_finite() {
        strength.clamp(0.0, 4.0)
    } else {
        1.0
    };
    let amp = step * str_c;

    // Precompute exact 4x4 x 256 LUT (4 KB fits completely in L1 cache).
    let mut lut = [[[0u8; 256]; 4]; 4];
    for by in 0..4 {
        for bx in 0..4 {
            let b_off = ((f32::from(BAYER_4X4[by][bx]) + 0.5) / 16.0 - 0.5) * amp;
            let table = &mut lut[by][bx];
            for (v, out_slot) in table.iter_mut().enumerate() {
                let shifted = (v as f32 + b_off).clamp(0.0, 255.0);
                let q = (shifted * inv_step + 0.5).floor();
                *out_slot = (q * step + 0.5).floor().clamp(0.0, 255.0) as u8;
            }
        }
    }

    let row_bytes = width * 3;
    for y in 0..height {
        let s_row = &src[y * row_bytes..(y + 1) * row_bytes];
        let d_row = &mut dst[y * row_bytes..(y + 1) * row_bytes];
        let row_lut = &lut[y & 3];
        for (x, (sp, dp)) in s_row
            .as_chunks::<3>()
            .0
            .iter()
            .zip(d_row.as_chunks_mut::<3>().0.iter_mut())
            .enumerate()
        {
            let t = &row_lut[x & 3];
            dp[0] = t[usize::from(sp[0])];
            dp[1] = t[usize::from(sp[1])];
            dp[2] = t[usize::from(sp[2])];
        }
    }

    Ok(())
}

#[inline]
fn col_phase_hash(x: usize, seed: u32) -> f32 {
    let mut h = (x as u32)
        .wrapping_mul(2_654_435_761)
        .wrapping_add(seed.wrapping_mul(2_246_822_519));
    h ^= h >> 16;
    h = h.wrapping_mul(0x7feb_352d);
    h ^= h >> 15;
    (h & 0xFFFF) as f32 * (TAU / 65_536.0)
}

#[inline]
fn apply_rgb_tears_with_scratch(
    buf: &mut [u8],
    row_tmp: &mut Vec<u8>,
    width: usize,
    height: usize,
    phase: f32,
    glitch_strength: f32,
) {
    if width < 2 || height < 4 {
        return;
    }
    let row_bytes = width * 3;
    if row_tmp.len() < row_bytes {
        row_tmp.resize(row_bytes, 0);
    }
    let tmp = &mut row_tmp[..row_bytes];
    let max_span = height.saturating_sub(8).max(1) as f64;
    let phase_f64 = f64::from(phase);

    for idx in 0..6usize {
        let burst = (phase * (2.6 + idx as f32 * 0.57) + idx as f32 * 1.9)
            .sin()
            .abs();
        if burst < 0.35 {
            continue;
        }
        let raw_y = idx as f64 * 53.0 + phase_f64 * (24.0 + idx as f64 * 7.0);
        let ty = (raw_y.rem_euclid(max_span) as usize + 2).min(height - 1);
        let th = (1 + (idx % 3)).min(height - ty);
        let dir = if idx % 2 == 0 { 1.0_f32 } else { -1.0_f32 };
        let shift = ((burst - 0.35) * 16.0 * dir * glitch_strength).round() as isize;

        if shift != 0 {
            let w_isize = width as isize;
            let r_off = shift.rem_euclid(w_isize) as usize;
            let b_off = (-shift).rem_euclid(w_isize) as usize;

            for dy in 0..th {
                let r_start = (ty + dy) * row_bytes;
                let row = &mut buf[r_start..r_start + row_bytes];
                tmp.copy_from_slice(row);
                for x in 0..width {
                    let rx = if x + r_off < width {
                        x + r_off
                    } else {
                        x + r_off - width
                    };
                    let bx = if x + b_off < width {
                        x + b_off
                    } else {
                        x + b_off - width
                    };
                    row[x * 3] = tmp[rx * 3];
                    row[x * 3 + 2] = tmp[bx * 3 + 2];
                }
            }
        }

        if burst > 0.78 {
            let half = if idx % 2 == 0 { CYAN_HALF } else { PINK_HALF };
            let r_start = ty * row_bytes;
            let row = &mut buf[r_start..r_start + row_bytes];
            for px in row.as_chunks_mut::<3>().0.iter_mut() {
                px[0] = (px[0] >> 1).saturating_add(half[0]);
                px[1] = (px[1] >> 1).saturating_add(half[1]);
                px[2] = (px[2] >> 1).saturating_add(half[2]);
            }
        }
    }
}

#[inline]
fn apply_rgb_tears(buf: &mut [u8], width: usize, height: usize, phase: f32, glitch_strength: f32) {
    let mut row_tmp = Vec::new();
    apply_rgb_tears_with_scratch(buf, &mut row_tmp, width, height, phase, glitch_strength);
}

/// Standalone real-time luminance column pixel-sort + 4x4 Bayer melt wave + RGB chromatic tears.
pub fn pixel_sort_glitch_rgb_impl(
    src: &[u8],
    dst: &mut [u8],
    width: usize,
    height: usize,
    phase: f32,
    strength: f32,
    seed: u32,
) -> Result<(), i32> {
    if width == 0 || height == 0 {
        return Err(-2);
    }
    let expected = width
        .checked_mul(height)
        .and_then(|n| n.checked_mul(3))
        .ok_or(-2)?;
    if src.len() != expected || dst.len() != expected {
        return Err(-2);
    }

    let str_c = if strength.is_finite() {
        strength.clamp(0.0, 4.0)
    } else {
        1.0
    };
    let phase_c = if phase.is_finite() { phase } else { 0.0 };

    // 1. O(W*H) 4-band vertical column stable counting sort by integer BT.601 luminance.
    let mut sorted = src.to_vec();
    let bands = [
        (0usize, height / 2, false),
        (height / 4, (height * 3) / 4, true),
        (height / 2, height, false),
        (height / 6, (height * 5) / 6, true),
    ];

    let row_bytes = width * 3;
    let mut col_luma = vec![0u8; height];
    let mut col_rgb = vec![[0u8; 3]; height];
    let mut counts = [0usize; 256];
    let mut offsets = [0usize; 256];

    for x in 0..width {
        let (y0, y1, reverse) = bands[x & 3];
        let span = y1.saturating_sub(y0);
        if span < 4 {
            continue;
        }
        counts.fill(0);
        for dy in 0..span {
            let idx = (y0 + dy) * row_bytes + x * 3;
            let r = src[idx];
            let g = src[idx + 1];
            let b = src[idx + 2];
            let lum = ((77u32 * u32::from(r) + 150u32 * u32::from(g) + 29u32 * u32::from(b) + 128)
                >> 8) as u8;
            col_luma[dy] = lum;
            col_rgb[dy] = [r, g, b];
            counts[usize::from(lum)] += 1;
        }
        let mut acc = 0usize;
        for b in 0..256 {
            offsets[b] = acc;
            acc += counts[b];
        }
        if !reverse {
            for dy in 0..span {
                let lum = usize::from(col_luma[dy]);
                let pos = offsets[lum];
                offsets[lum] = pos + 1;
                let out_idx = (y0 + pos) * row_bytes + x * 3;
                let px = col_rgb[dy];
                sorted[out_idx] = px[0];
                sorted[out_idx + 1] = px[1];
                sorted[out_idx + 2] = px[2];
            }
        } else {
            // Exact reverse of stable ascending sort (matches np.argsort(..., kind="stable")[::-1]).
            for dy in 0..span {
                let lum = usize::from(col_luma[dy]);
                let pos = offsets[lum];
                offsets[lum] = pos + 1;
                let rev_pos = span - 1 - pos;
                let out_idx = (y0 + rev_pos) * row_bytes + x * 3;
                let px = col_rgb[dy];
                sorted[out_idx] = px[0];
                sorted[out_idx + 1] = px[1];
                sorted[out_idx + 2] = px[2];
            }
        }
    }

    // 2. Separable 2D wave + 4x4 Bayer halftone blend with vertical y_roll.
    let inv_w = if width > 1 {
        1.0_f32 / (width - 1) as f32
    } else {
        0.0
    };
    let inv_h = if height > 1 {
        1.0_f32 / (height - 1) as f32
    } else {
        0.0
    };

    let mut col_w = Vec::with_capacity(width);
    let mut edge = Vec::with_capacity(width);
    for x in 0..width {
        let nx = x as f32 * inv_w;
        let cp = col_phase_hash(x, seed);
        col_w.push(0.22 * (nx * 7.0 + phase_c * 1.15 + cp).sin());
        let d_left = (nx - 0.07) / 0.14;
        let d_right = (nx - 0.93) / 0.14;
        let e = ((0.85 * (-d_left * d_left).exp() + 0.88 * (-d_right * d_right).exp() + 0.34)
            * str_c)
            .clamp(0.22, 1.15);
        edge.push(e);
    }

    let mut bayer4_thr = [[0.0_f32; 4]; 4];
    for by in 0..4 {
        for bx in 0..4 {
            bayer4_thr[by][bx] = (f32::from(BAYER_4X4[by][bx]) / 16.0) * 0.82;
        }
    }

    let y_roll = (f64::from(phase_c) * 24.0)
        .round()
        .rem_euclid(height as f64) as usize;

    for y in 0..height {
        let ny = y as f32 * inv_h;
        let rw = 0.50 + 0.28 * (ny * 5.2 - phase_c * 1.85).sin();
        let src_sort_y = (y + height - y_roll) % height;
        let b_row = &src[y * row_bytes..(y + 1) * row_bytes];
        let s_row = &sorted[src_sort_y * row_bytes..(src_sort_y + 1) * row_bytes];
        let d_row = &mut dst[y * row_bytes..(y + 1) * row_bytes];
        let bthr = &bayer4_thr[y & 3];

        for x in 0..width {
            let melt = (rw + col_w[x]) * edge[x];
            let i3 = x * 3;
            if melt > bthr[x & 3] {
                d_row[i3] = s_row[i3];
                d_row[i3 + 1] = s_row[i3 + 1];
                d_row[i3 + 2] = s_row[i3 + 2];
            } else {
                d_row[i3] = b_row[i3];
                d_row[i3 + 1] = b_row[i3 + 1];
                d_row[i3 + 2] = b_row[i3 + 2];
            }
        }
    }

    // 3. Rolling horizontal RGB channel-split glitch tear pulses.
    apply_rgb_tears(dst, width, height, phase_c, str_c);
    Ok(())
}

/// Fused inner-loop accelerator for `tui.shaders.LiveGlitchBackdrop.render(phase)`.
///
/// Matches the exact 8x8 Bayer melt wave, vertical roll, and 6 RGB glitch tears of
/// `LiveGlitchBackdrop.render`, and optionally performs fused 2x nearest RGB->RGBA
/// expansion directly into `dst_rgba` (zero intermediate NumPy/PIL buffers).
#[allow(clippy::too_many_arguments)]
pub fn live_glitch_frame_rgba_impl(
    base_rgb: &[u8],
    sorted_rgb: &[u8],
    edge_1d: &[f32],
    col_phase_1d: &[f32],
    sw: usize,
    sh: usize,
    out_w: usize,
    out_h: usize,
    phase: f32,
    glitch_strength: f32,
    dst_rgba: &mut [u8],
) -> Result<(), i32> {
    if sw == 0 || sh == 0 || out_w == 0 || out_h == 0 {
        return Err(-2);
    }
    let small_len = sw
        .checked_mul(sh)
        .and_then(|n| n.checked_mul(3))
        .ok_or(-2)?;
    let out_len = out_w
        .checked_mul(out_h)
        .and_then(|n| n.checked_mul(4))
        .ok_or(-2)?;
    if base_rgb.len() != small_len
        || sorted_rgb.len() != small_len
        || edge_1d.len() != sw
        || col_phase_1d.len() != sw
        || dst_rgba.len() != out_len
    {
        return Err(-2);
    }

    let phase_c = if phase.is_finite() { phase } else { 0.0 };
    let str_c = if glitch_strength.is_finite() {
        glitch_strength
    } else {
        1.0
    };

    let inv_w = if sw > 1 {
        1.0_f32 / (sw - 1) as f32
    } else {
        0.0
    };
    let inv_h = if sh > 1 {
        1.0_f32 / (sh - 1) as f32
    } else {
        0.0
    };

    let mut bayer8_thr = [[0.0_f32; 8]; 8];
    for by in 0..8 {
        for bx in 0..8 {
            bayer8_thr[by][bx] = (f32::from(BAYER_8X8[by][bx]) / 64.0) * 0.82;
        }
    }

    let y_roll = (f64::from(phase_c) * 24.0).round().rem_euclid(sh as f64) as usize;
    let row_bytes = sw * 3;

    SHADER_SCRATCH.with(|cell| {
        let mut sc = cell.borrow_mut();
        sc.col_w.clear();
        for (x, &cp) in col_phase_1d.iter().enumerate() {
            let nx = x as f32 * inv_w;
            sc.col_w.push(0.22 * (nx * 7.0 + phase_c * 1.15 + cp).sin());
        }
        if sc.small.len() < small_len {
            sc.small.resize(small_len, 0);
        }
        let ShaderScratch {
            small: small_vec,
            row_tmp,
            col_w,
        } = &mut *sc;
        let small = &mut small_vec[..small_len];

        for y in 0..sh {
            let ny = y as f32 * inv_h;
            let rw = 0.50 + 0.28 * (ny * 5.2 - phase_c * 1.85).sin();
            let src_sort_y = (y + sh - y_roll) % sh;
            let b_row = &base_rgb[y * row_bytes..(y + 1) * row_bytes];
            let s_row = &sorted_rgb[src_sort_y * row_bytes..(src_sort_y + 1) * row_bytes];
            let d_row = &mut small[y * row_bytes..(y + 1) * row_bytes];
            let bthr = &bayer8_thr[y & 7];

            for x in 0..sw {
                let melt = (rw + col_w[x]) * edge_1d[x];
                let i3 = x * 3;
                if melt > bthr[x & 7] {
                    d_row[i3] = s_row[i3];
                    d_row[i3 + 1] = s_row[i3 + 1];
                    d_row[i3 + 2] = s_row[i3 + 2];
                } else {
                    d_row[i3] = b_row[i3];
                    d_row[i3 + 1] = b_row[i3 + 1];
                    d_row[i3 + 2] = b_row[i3 + 2];
                }
            }
        }

        apply_rgb_tears_with_scratch(small, row_tmp, sw, sh, phase_c, str_c);

        // Fused RGB -> RGBA (+ optional fast 2x or general nearest upscale).
        if out_w == sw && out_h == sh {
            for (sp, dp) in small
                .as_chunks::<3>()
                .0
                .iter()
                .zip(dst_rgba.as_chunks_mut::<4>().0.iter_mut())
            {
                dp[0] = sp[0];
                dp[1] = sp[1];
                dp[2] = sp[2];
                dp[3] = 255;
            }
        } else if out_w == sw * 2 && out_h == sh * 2 {
            let out_row_bytes = out_w * 4;
            for sy in 0..sh {
                let s_row = &small[sy * row_bytes..(sy + 1) * row_bytes];
                let dy0 = (sy * 2) * out_row_bytes;
                let (row0, rest) =
                    dst_rgba[dy0..dy0 + out_row_bytes * 2].split_at_mut(out_row_bytes);
                for (sx, sp) in s_row.as_chunks::<3>().0.iter().enumerate() {
                    let d0 = sx * 8;
                    row0[d0] = sp[0];
                    row0[d0 + 1] = sp[1];
                    row0[d0 + 2] = sp[2];
                    row0[d0 + 3] = 255;
                    row0[d0 + 4] = sp[0];
                    row0[d0 + 5] = sp[1];
                    row0[d0 + 6] = sp[2];
                    row0[d0 + 7] = 255;
                }
                rest.copy_from_slice(row0);
            }
        } else {
            let mut src_x = Vec::with_capacity(out_w);
            for ox in 0..out_w {
                let sx = (((ox as f64 + 0.5) * sw as f64) / out_w as f64) as usize;
                src_x.push(sx.min(sw - 1) * 3);
            }
            let out_row_bytes = out_w * 4;
            for oy in 0..out_h {
                let sy = ((((oy as f64 + 0.5) * sh as f64) / out_h as f64) as usize).min(sh - 1);
                let s_row = &small[sy * row_bytes..(sy + 1) * row_bytes];
                let d_row = &mut dst_rgba[oy * out_row_bytes..(oy + 1) * out_row_bytes];
                for (ox, &sx3) in src_x.iter().enumerate() {
                    let d4 = ox * 4;
                    d_row[d4] = s_row[sx3];
                    d_row[d4 + 1] = s_row[sx3 + 1];
                    d_row[d4 + 2] = s_row[sx3 + 2];
                    d_row[d4 + 3] = 255;
                }
            }
        }
    });

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bayer_dither_quantizes_to_exact_levels() {
        let w = 16;
        let h = 16;
        let mut src = vec![0u8; w * h * 3];
        for (i, slot) in src.iter_mut().enumerate() {
            *slot = ((i * 7) % 256) as u8;
        }
        let mut dst = vec![0u8; src.len()];
        bayer_dither_rgb_impl(&src, &mut dst, w, h, 4, 1.0).unwrap();
        // levels=4 -> valid outputs are strictly {0, 85, 170, 255}.
        for &v in &dst {
            assert!(matches!(v, 0 | 85 | 170 | 255), "unexpected level {v}");
        }
    }

    #[test]
    fn pixel_sort_glitch_is_deterministic_and_animates() {
        let w = 32;
        let h = 24;
        let mut src = vec![0u8; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let i = (y * w + x) * 3;
                src[i] = ((x * 8 + y * 3) % 256) as u8;
                src[i + 1] = ((y * 10) % 256) as u8;
                src[i + 2] = ((255 - x * 7) % 256) as u8;
            }
        }
        let mut d0a = vec![0u8; src.len()];
        let mut d0b = vec![0u8; src.len()];
        let mut d1 = vec![0u8; src.len()];
        pixel_sort_glitch_rgb_impl(&src, &mut d0a, w, h, 0.25, 1.0, 2007).unwrap();
        pixel_sort_glitch_rgb_impl(&src, &mut d0b, w, h, 0.25, 1.0, 2007).unwrap();
        pixel_sort_glitch_rgb_impl(&src, &mut d1, w, h, 1.35, 1.0, 2007).unwrap();
        assert_eq!(d0a, d0b);
        assert_ne!(d0a, d1);
    }

    #[test]
    fn live_glitch_2x_rgba_fills_opaque_alpha() {
        let sw = 16;
        let sh = 12;
        let base = vec![20u8; sw * sh * 3];
        let sorted = vec![220u8; sw * sh * 3];
        let edge = vec![0.8_f32; sw];
        let cphase = vec![0.5_f32; sw];
        let mut out = vec![0u8; (sw * 2) * (sh * 2) * 4];
        live_glitch_frame_rgba_impl(
            &base,
            &sorted,
            &edge,
            &cphase,
            sw,
            sh,
            sw * 2,
            sh * 2,
            0.9,
            1.0,
            &mut out,
        )
        .unwrap();
        for px in out.as_chunks::<4>().0.iter() {
            assert_eq!(px[3], 255);
        }
    }
}
