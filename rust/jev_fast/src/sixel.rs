//! Fast native RGB24 -> median-cut quantized palette + 6-row Sixel band full-RLE encoder.

use std::cell::RefCell;

const HIST_BITS: usize = 5;
const HIST_SIDE: usize = 1 << HIST_BITS; // 32
const HIST_SIZE: usize = HIST_SIDE * HIST_SIDE * HIST_SIDE; // 32_768
const PAD_RGB: [u8; 3] = [5, 6, 10];

#[derive(Clone, Copy)]
struct HistBin {
    r5: u8,
    g5: u8,
    b5: u8,
    count: u32,
    r_sum: u64,
    g_sum: u64,
    b_sum: u64,
}

#[derive(Clone, Copy)]
struct ColorBox {
    start: usize,
    end: usize,
    priority: u64,
    longest_axis: u8,
    total_count: u64,
}

struct SixelScratch {
    bin_map: Vec<u16>,
    lut_color: Vec<u8>,
    bins: Vec<HistBin>,
    touched_lut: Vec<usize>,
    band_bits: Vec<u8>,
    work_buf: Vec<u8>,
    err_cur: Vec<[i16; 3]>,
    err_next: Vec<[i16; 3]>,
}

impl SixelScratch {
    fn new() -> Self {
        Self {
            bin_map: vec![u16::MAX; HIST_SIZE],
            lut_color: vec![u8::MAX; HIST_SIZE],
            bins: Vec::with_capacity(2048),
            touched_lut: Vec::with_capacity(2048),
            band_bits: Vec::new(),
            work_buf: Vec::new(),
            err_cur: Vec::new(),
            err_next: Vec::new(),
        }
    }
}

thread_local! {
    static SIXEL_SCRATCH: RefCell<SixelScratch> = RefCell::new(SixelScratch::new());
}

#[inline]
fn isqrt_u64(n: u64) -> u64 {
    if n < 2 {
        return n;
    }
    let mut x = (n as f64).sqrt() as u64;
    while x.saturating_mul(x) > n {
        x -= 1;
    }
    while (x + 1).saturating_mul(x + 1) <= n {
        x += 1;
    }
    x
}

#[inline]
fn push_u32(out: &mut Vec<u8>, mut v: u32) {
    if v < 10 {
        out.push(b'0' + v as u8);
        return;
    }
    if v < 100 {
        out.push(b'0' + (v / 10) as u8);
        out.push(b'0' + (v % 10) as u8);
        return;
    }
    let mut buf = [0u8; 10];
    let mut i = 0usize;
    while v > 0 {
        buf[i] = b'0' + (v % 10) as u8;
        v /= 10;
        i += 1;
    }
    while i > 0 {
        i -= 1;
        out.push(buf[i]);
    }
}

#[inline]
fn push_usize(out: &mut Vec<u8>, v: usize) {
    push_u32(out, v as u32);
}

#[inline]
fn rgb555_key(r: u8, g: u8, b: u8) -> usize {
    ((usize::from(r >> 3)) << 10) | ((usize::from(g >> 3)) << 5) | usize::from(b >> 3)
}

fn measure_box(bins: &[HistBin], start: usize, end: usize) -> ColorBox {
    let mut min_r = 31u8;
    let mut max_r = 0u8;
    let mut min_g = 31u8;
    let mut max_g = 0u8;
    let mut min_b = 31u8;
    let mut max_b = 0u8;
    let mut total_count = 0u64;

    for bin in &bins[start..end] {
        min_r = min_r.min(bin.r5);
        max_r = max_r.max(bin.r5);
        min_g = min_g.min(bin.g5);
        max_g = max_g.max(bin.g5);
        min_b = min_b.min(bin.b5);
        max_b = max_b.max(bin.b5);
        total_count += u64::from(bin.count);
    }

    let sr = u64::from(max_r.saturating_sub(min_r));
    let sg = u64::from(max_g.saturating_sub(min_g));
    let sb = u64::from(max_b.saturating_sub(min_b));
    let (longest_axis, max_span) = if sr >= sg && sr >= sb {
        (0u8, sr)
    } else if sg >= sb {
        (1u8, sg)
    } else {
        (2u8, sb)
    };

    let priority = if end - start <= 1 || max_span == 0 {
        0
    } else {
        max_span
            .saturating_mul(max_span)
            .saturating_mul(isqrt_u64(total_count).max(1))
    };

    ColorBox {
        start,
        end,
        priority,
        longest_axis,
        total_count,
    }
}

fn build_palette(bins: &mut [HistBin], n_colors: usize) -> Vec<[u8; 3]> {
    if bins.is_empty() {
        return vec![[0, 0, 0]];
    }
    if bins.len() <= n_colors {
        let mut items: Vec<(u64, [u8; 3])> = bins
            .iter()
            .map(|b| {
                let c = u64::from(b.count).max(1);
                let rgb = [
                    ((b.r_sum + c / 2) / c).min(255) as u8,
                    ((b.g_sum + c / 2) / c).min(255) as u8,
                    ((b.b_sum + c / 2) / c).min(255) as u8,
                ];
                (c, rgb)
            })
            .collect();
        items.sort_by_key(|&(c, _)| std::cmp::Reverse(c));
        return items.into_iter().map(|(_, rgb)| rgb).collect();
    }

    let mut boxes: Vec<ColorBox> = Vec::with_capacity(n_colors);
    boxes.push(measure_box(bins, 0, bins.len()));

    while boxes.len() < n_colors {
        let mut best_idx = None;
        let mut best_pri = 0u64;
        for (i, bx) in boxes.iter().enumerate() {
            if bx.priority > best_pri {
                best_pri = bx.priority;
                best_idx = Some(i);
            }
        }
        let Some(idx) = best_idx else {
            break;
        };
        let bx = boxes.swap_remove(idx);
        let slice = &mut bins[bx.start..bx.end];
        match bx.longest_axis {
            0 => slice.sort_unstable_by_key(|b| b.r5),
            1 => slice.sort_unstable_by_key(|b| b.g5),
            _ => slice.sort_unstable_by_key(|b| b.b5),
        }

        let half = bx.total_count / 2;
        let mut acc = 0u64;
        let mut split_rel = 1usize;
        for (i, b) in slice.iter().enumerate() {
            acc += u64::from(b.count);
            if acc >= half {
                split_rel = (i + 1).clamp(1, slice.len() - 1);
                break;
            }
        }
        let mid = bx.start + split_rel;
        boxes.push(measure_box(bins, bx.start, mid));
        boxes.push(measure_box(bins, mid, bx.end));
    }

    let mut centroids: Vec<(u64, [u8; 3])> = Vec::with_capacity(boxes.len());
    for bx in boxes {
        let mut cnt = 0u64;
        let mut rs = 0u64;
        let mut gs = 0u64;
        let mut bs = 0u64;
        for b in &bins[bx.start..bx.end] {
            cnt += u64::from(b.count);
            rs += b.r_sum;
            gs += b.g_sum;
            bs += b.b_sum;
        }
        if cnt > 0 {
            centroids.push((
                cnt,
                [
                    ((rs + cnt / 2) / cnt).min(255) as u8,
                    ((gs + cnt / 2) / cnt).min(255) as u8,
                    ((bs + cnt / 2) / cnt).min(255) as u8,
                ],
            ));
        }
    }
    centroids.sort_by_key(|&(c, _)| std::cmp::Reverse(c));
    if centroids.is_empty() {
        vec![[0, 0, 0]]
    } else {
        centroids.into_iter().map(|(_, rgb)| rgb).collect()
    }
}

#[inline]
fn nearest_palette_index(palette: &[[u8; 3]], r: i32, g: i32, b: i32) -> u8 {
    let mut best_i = 0usize;
    let mut best_d = i32::MAX;
    for (i, &[pr, pg, pb]) in palette.iter().enumerate() {
        let dr = r - i32::from(pr);
        let dg = g - i32::from(pg);
        let db = b - i32::from(pb);
        let d = dr * dr + dg * dg + db * db;
        if d < best_d {
            best_d = d;
            best_i = i;
            if d == 0 {
                break;
            }
        }
    }
    best_i as u8
}

/// Fit, quantize, and encode an RGB24 buffer into a flicker-free ANSI Sixel sequence.
pub fn encode_sixel_rgb_impl(
    rgb: &[u8],
    width: usize,
    height: usize,
    max_width: usize,
    max_height: usize,
    colors: usize,
    dither: bool,
) -> Result<Vec<u8>, i32> {
    if width == 0 || height == 0 {
        return Err(-2);
    }
    let expected = width
        .checked_mul(height)
        .and_then(|n| n.checked_mul(3))
        .ok_or(-2)?;
    if rgb.len() != expected {
        return Err(-2);
    }

    let n_colors = colors.clamp(8, 256);

    let (nw, nh) = if max_width > 0 && max_height > 0 {
        let scale = (max_width as f64 / width as f64)
            .min(max_height as f64 / height as f64)
            .min(1.0);
        let tw = ((width as f64 * scale).round() as usize).max(2);
        let th_raw = ((height as f64 * scale).round() as usize).max(6);
        let th = ((th_raw / 6) * 6).max(6);
        (tw, th)
    } else {
        (width, height)
    };

    let pad_h = (6 - (nh % 6)) % 6;
    let ph = nh + pad_h;

    SIXEL_SCRATCH.with(|cell| {
        let mut sc = cell.borrow_mut();
        sc.bins.clear();
        sc.touched_lut.clear();

        let use_direct = nw == width && nh == height && pad_h == 0;
        if !use_direct {
            let need = nw * ph * 3;
            sc.work_buf.resize(need, 0);
            if nw == width && nh == height {
                sc.work_buf[..rgb.len()].copy_from_slice(rgb);
            } else {
                let mut src_x = Vec::with_capacity(nw);
                for x in 0..nw {
                    let sx = (((x as f64 + 0.5) * width as f64) / nw as f64) as usize;
                    src_x.push(sx.min(width - 1) * 3);
                }
                for y in 0..nh {
                    let sy =
                        ((((y as f64 + 0.5) * height as f64) / nh as f64) as usize).min(height - 1);
                    let src_row = &rgb[sy * width * 3..(sy + 1) * width * 3];
                    let dst_row = &mut sc.work_buf[y * nw * 3..(y + 1) * nw * 3];
                    for (dx, &sx3) in src_x.iter().enumerate() {
                        let d3 = dx * 3;
                        dst_row[d3] = src_row[sx3];
                        dst_row[d3 + 1] = src_row[sx3 + 1];
                        dst_row[d3 + 2] = src_row[sx3 + 2];
                    }
                }
            }
            if pad_h > 0 {
                for px in sc.work_buf[nh * nw * 3..].as_chunks_mut::<3>().0.iter_mut() {
                    *px = PAD_RGB;
                }
            }
        }

        // Split borrows cleanly out of `sc`.
        let SixelScratch {
            bin_map,
            lut_color,
            bins,
            touched_lut,
            band_bits,
            work_buf,
            err_cur,
            err_next,
        } = &mut *sc;
        let work: &[u8] = if use_direct { rgb } else { &work_buf[..] };

        // Pass 1: 5-5-5 RGB histogram over all pixels (O(active_bins) reset!).
        for px in work.as_chunks::<3>().0.iter() {
            let r = px[0];
            let g = px[1];
            let b = px[2];
            let r5 = r >> 3;
            let g5 = g >> 3;
            let b5 = b >> 3;
            let key = ((usize::from(r5)) << 10) | ((usize::from(g5)) << 5) | usize::from(b5);
            let slot = bin_map[key];
            if slot == u16::MAX {
                let new_idx = bins.len();
                bin_map[key] = new_idx as u16;
                bins.push(HistBin {
                    r5,
                    g5,
                    b5,
                    count: 1,
                    r_sum: u64::from(r),
                    g_sum: u64::from(g),
                    b_sum: u64::from(b),
                });
            } else {
                let entry = &mut bins[usize::from(slot)];
                entry.count += 1;
                entry.r_sum += u64::from(r);
                entry.g_sum += u64::from(g);
                entry.b_sum += u64::from(b);
            }
        }

        // Clear only active bin_map entries immediately (restores clean u16::MAX invariant).
        for b in bins.iter() {
            let key = ((usize::from(b.r5)) << 10) | ((usize::from(b.g5)) << 5) | usize::from(b.b5);
            bin_map[key] = u16::MAX;
        }

        // Pass 2: Median-cut quantization into <= n_colors palette entries.
        let raw_palette = build_palette(bins, n_colors);

        // Pass 3: Map active 5-5-5 bins to nearest palette index.
        let palette: Vec<[u8; 3]> = if !dither {
            let mut used_flag = [false; 256];
            let mut bin_to_raw = Vec::with_capacity(bins.len());
            for b in bins.iter() {
                let c = u64::from(b.count).max(1);
                let r = ((b.r_sum + c / 2) / c) as i32;
                let g = ((b.g_sum + c / 2) / c) as i32;
                let bl = ((b.b_sum + c / 2) / c) as i32;
                let pi = nearest_palette_index(&raw_palette, r, g, bl);
                used_flag[usize::from(pi)] = true;
                let key =
                    ((usize::from(b.r5)) << 10) | ((usize::from(b.g5)) << 5) | usize::from(b.b5);
                bin_to_raw.push((key, pi));
            }
            let mut remap = [0u8; 256];
            let mut compacted = Vec::with_capacity(raw_palette.len());
            for (old_i, &col) in raw_palette.iter().enumerate() {
                if used_flag[old_i] {
                    remap[old_i] = compacted.len() as u8;
                    compacted.push(col);
                }
            }
            for (key, raw_pi) in bin_to_raw {
                lut_color[key] = remap[usize::from(raw_pi)];
                touched_lut.push(key);
            }
            compacted
        } else {
            for b in bins.iter() {
                let c = u64::from(b.count).max(1);
                let r = ((b.r_sum + c / 2) / c) as i32;
                let g = ((b.g_sum + c / 2) / c) as i32;
                let bl = ((b.b_sum + c / 2) / c) as i32;
                let key =
                    ((usize::from(b.r5)) << 10) | ((usize::from(b.g5)) << 5) | usize::from(b.b5);
                lut_color[key] = nearest_palette_index(&raw_palette, r, g, bl);
                touched_lut.push(key);
            }
            raw_palette
        };

        let k = palette.len();
        let n_bands = ph / 6;

        let mut out = Vec::with_capacity(nw * n_bands * 2 + k * 18 + 128);
        out.extend_from_slice(b"\x1b[?2026h\x1b[H\x1bP0;1;0q\"1;1;");
        push_usize(&mut out, nw);
        out.push(b';');
        push_usize(&mut out, ph);

        for (ci, &[r, g, b]) in palette.iter().enumerate() {
            let rp = (u32::from(r) * 100 + 127) / 255;
            let gp = (u32::from(g) * 100 + 127) / 255;
            let bp = (u32::from(b) * 100 + 127) / 255;
            out.push(b'#');
            push_usize(&mut out, ci);
            out.extend_from_slice(b";2;");
            push_u32(&mut out, rp);
            out.push(b';');
            push_u32(&mut out, gp);
            out.push(b';');
            push_u32(&mut out, bp);
        }

        // Pass 4: Band-by-band L1-resident sixel bit-packing + full RLE emit.
        let need_bits = k * nw;
        if band_bits.len() < need_bits {
            band_bits.resize(need_bits, 0);
        }
        let mut present = [false; 256];
        let mut active_colors: Vec<usize> = Vec::with_capacity(k);

        if dither {
            err_cur.clear();
            err_cur.resize(nw + 2, [0i16; 3]);
            err_next.clear();
            err_next.resize(nw + 2, [0i16; 3]);
        }

        let row_stride = nw * 3;
        for band in 0..n_bands {
            if band > 0 {
                out.push(b'-');
            }
            active_colors.clear();

            let y_base = band * 6;
            for dy in 0..6 {
                let bit = 1u8 << dy;
                let row_rgb = &work[(y_base + dy) * row_stride..(y_base + dy + 1) * row_stride];

                if !dither {
                    for (x, px) in row_rgb.as_chunks::<3>().0.iter().enumerate() {
                        let ci = usize::from(lut_color[rgb555_key(px[0], px[1], px[2])]);
                        if !present[ci] {
                            present[ci] = true;
                            active_colors.push(ci);
                        }
                        band_bits[ci * nw + x] |= bit;
                    }
                } else {
                    err_next.fill([0i16; 3]);
                    for (x, px) in row_rgb.as_chunks::<3>().0.iter().enumerate() {
                        let e = err_cur[x + 1];
                        let r = (i32::from(px[0]) + i32::from(e[0])).clamp(0, 255);
                        let g = (i32::from(px[1]) + i32::from(e[1])).clamp(0, 255);
                        let b = (i32::from(px[2]) + i32::from(e[2])).clamp(0, 255);
                        let key = rgb555_key(r as u8, g as u8, b as u8);
                        let mut ci_u8 = lut_color[key];
                        if ci_u8 == u8::MAX {
                            ci_u8 = nearest_palette_index(&palette, r, g, b);
                            lut_color[key] = ci_u8;
                            touched_lut.push(key);
                        }
                        let ci = usize::from(ci_u8);
                        let [pr, pg, pb] = palette[ci];
                        let er = r - i32::from(pr);
                        let eg = g - i32::from(pg);
                        let eb = b - i32::from(pb);

                        err_cur[x + 2][0] =
                            err_cur[x + 2][0].saturating_add(((er * 7) >> 4) as i16);
                        err_cur[x + 2][1] =
                            err_cur[x + 2][1].saturating_add(((eg * 7) >> 4) as i16);
                        err_cur[x + 2][2] =
                            err_cur[x + 2][2].saturating_add(((eb * 7) >> 4) as i16);

                        err_next[x][0] = err_next[x][0].saturating_add(((er * 3) >> 4) as i16);
                        err_next[x][1] = err_next[x][1].saturating_add(((eg * 3) >> 4) as i16);
                        err_next[x][2] = err_next[x][2].saturating_add(((eb * 3) >> 4) as i16);

                        err_next[x + 1][0] =
                            err_next[x + 1][0].saturating_add(((er * 5) >> 4) as i16);
                        err_next[x + 1][1] =
                            err_next[x + 1][1].saturating_add(((eg * 5) >> 4) as i16);
                        err_next[x + 1][2] =
                            err_next[x + 1][2].saturating_add(((eb * 5) >> 4) as i16);

                        err_next[x + 2][0] = err_next[x + 2][0].saturating_add((er >> 4) as i16);
                        err_next[x + 2][1] = err_next[x + 2][1].saturating_add((eg >> 4) as i16);
                        err_next[x + 2][2] = err_next[x + 2][2].saturating_add((eb >> 4) as i16);

                        if !present[ci] {
                            present[ci] = true;
                            active_colors.push(ci);
                        }
                        band_bits[ci * nw + x] |= bit;
                    }
                    std::mem::swap(err_cur, err_next);
                }
            }

            active_colors.sort_unstable();
            let mut first_in_band = true;
            for &ci in &active_colors {
                let row = &mut band_bits[ci * nw..(ci + 1) * nw];
                let mut end = nw;
                while end > 0 && row[end - 1] == 0 {
                    end -= 1;
                }
                if end > 0 {
                    if !first_in_band {
                        out.push(b'$');
                    }
                    first_in_band = false;
                    out.push(b'#');
                    push_usize(&mut out, ci);

                    let mut x = 0usize;
                    while x < end {
                        let val = row[x];
                        let mut run = 1usize;
                        while x + run < end && row[x + run] == val {
                            run += 1;
                        }
                        let ch = val + 63;
                        if run >= 4 {
                            out.push(b'!');
                            push_usize(&mut out, run);
                            out.push(ch);
                        } else {
                            for _ in 0..run {
                                out.push(ch);
                            }
                        }
                        x += run;
                    }
                    row[..end].fill(0);
                }
                present[ci] = false;
            }
        }

        // Restore clean lut_color entries for next call (O(touched_lut) writes!).
        for &key in touched_lut.iter() {
            lut_color[key] = u8::MAX;
        }

        out.extend_from_slice(b"\x1b\\\x1b[?2026l");
        Ok(out)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sixel_encodes_valid_dcs_framing_and_palette() {
        let w = 24;
        let h = 12;
        let mut rgb = vec![6u8; w * h * 3];
        for y in 2..10 {
            for x in 4..20 {
                let i = (y * w + x) * 3;
                rgb[i] = 255;
                rgb[i + 1] = 30;
                rgb[i + 2] = 138;
            }
        }
        let encoded = encode_sixel_rgb_impl(&rgb, w, h, 0, 0, 22, false).unwrap();
        let s = std::str::from_utf8(&encoded).unwrap();
        assert!(s.starts_with("\x1b[?2026h\x1b[H\x1bP0;1;0q\"1;1;24;12"));
        assert!(s.contains("#0;2;"));
        assert!(s.contains("#1;2;"));
        assert!(s.ends_with("\x1b\\\x1b[?2026l"));
    }

    #[test]
    fn sixel_handles_1x1_and_dither_and_resize() {
        let rgb1 = [200u8, 100, 50];
        let enc1 = encode_sixel_rgb_impl(&rgb1, 1, 1, 0, 0, 16, false).unwrap();
        let s1 = std::str::from_utf8(&enc1).unwrap();
        assert!(s1.contains("\"1;1;1;6"));
        assert!(s1.contains("#0;2;"));

        let mut grad = vec![0u8; 64 * 36 * 3];
        for y in 0..36 {
            for x in 0..64 {
                let i = (y * 64 + x) * 3;
                grad[i] = (x * 4) as u8;
                grad[i + 1] = (y * 7) as u8;
                grad[i + 2] = ((x + y) * 2) as u8;
            }
        }
        let enc_d = encode_sixel_rgb_impl(&grad, 64, 36, 32, 18, 16, true).unwrap();
        let sd = std::str::from_utf8(&enc_d).unwrap();
        assert!(sd.contains("\"1;1;32;18"));
        assert!(sd.ends_with("\x1b\\\x1b[?2026l"));
    }
}
