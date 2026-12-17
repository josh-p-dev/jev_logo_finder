//! Fast deterministic Computer Vision inner-loop kernels:
//! - `ink_layers_bgr_impl`: single-pass BGR24 -> (chroma, dark_ink, bright_ink) uint8 maps.
//! - `project_bgr_planes_impl`: single-pass fixed-point BGR24 -> 1..3 affine uint8 planes.
//! - `nms_xywh_impl`: score-sorted greedy IoU non-maximum suppression.
//! - `hausdorff_l2_masks_impl`: exact O(N) Felzenszwalb-Huttenlocher 2D EDT + symmetric Hausdorff.

use std::cell::RefCell;
use std::cmp::Ordering;
use std::thread;

const PARALLEL_PIXELS: usize = 500_000;

#[inline]
fn worker_count(pixels: usize) -> usize {
    if pixels < PARALLEL_PIXELS {
        return 1;
    }
    thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(4)
}

#[inline]
fn ink_layers_bgr_chunk(
    bgr: &[u8],
    out_chroma: &mut [u8],
    out_dark: &mut [u8],
    out_bright: &mut [u8],
) {
    for (((px, ch), dk), br) in bgr
        .as_chunks::<3>()
        .0
        .iter()
        .zip(out_chroma.iter_mut())
        .zip(out_dark.iter_mut())
        .zip(out_bright.iter_mut())
    {
        let b = px[0];
        let g = px[1];
        let r = px[2];
        let cmax = b.max(g).max(r);
        let cmin = b.min(g).min(r);
        let luma = ((29u32 * u32::from(b) + 150u32 * u32::from(g) + 77u32 * u32::from(r) + 128)
            >> 8) as u8;
        *ch = cmax - cmin;
        *dk = 255 - luma;
        *br = luma;
    }
}

/// Single-pass BGR24 -> `(chroma, dark_ink, bright_ink)` uint8 maps with zero temp allocations.
pub fn ink_layers_bgr_impl(
    bgr: &[u8],
    width: usize,
    height: usize,
    out_chroma: &mut [u8],
    out_dark: &mut [u8],
    out_bright: &mut [u8],
) -> Result<(), i32> {
    if width == 0 || height == 0 {
        return Err(-2);
    }
    let pixels = width.checked_mul(height).ok_or(-2)?;
    let bgr_len = pixels.checked_mul(3).ok_or(-2)?;
    if bgr.len() != bgr_len
        || out_chroma.len() != pixels
        || out_dark.len() != pixels
        || out_bright.len() != pixels
    {
        return Err(-2);
    }

    let threads = worker_count(pixels);
    if threads <= 1 {
        ink_layers_bgr_chunk(bgr, out_chroma, out_dark, out_bright);
        return Ok(());
    }

    let chunk_px = pixels.div_ceil(threads);
    thread::scope(|s| {
        let mut bgr_rem = bgr;
        let mut ch_rem = out_chroma;
        let mut dk_rem = out_dark;
        let mut br_rem = out_bright;
        for _ in 0..threads {
            if ch_rem.is_empty() {
                break;
            }
            let take = chunk_px.min(ch_rem.len());
            let (b_part, b_rest) = bgr_rem.split_at(take * 3);
            let (c_part, c_rest) = ch_rem.split_at_mut(take);
            let (d_part, d_rest) = dk_rem.split_at_mut(take);
            let (r_part, r_rest) = br_rem.split_at_mut(take);
            bgr_rem = b_rest;
            ch_rem = c_rest;
            dk_rem = d_rest;
            br_rem = r_rest;
            s.spawn(move || ink_layers_bgr_chunk(b_part, c_part, d_part, r_part));
        }
    });

    Ok(())
}

#[inline]
fn round_f32_to_u8(v: f32) -> u8 {
    // Matches OpenCV `saturate_cast<uchar>(cvRound(v))` bit-for-bit on all in-range values,
    // while safely clamping +/-inf and extreme floats and mapping NaN -> 0.
    if v > 0.0 {
        if v >= 255.0 {
            255
        } else {
            v.round_ties_even() as u8
        }
    } else {
        0
    }
}

#[inline]
fn project_chunk_1(
    bgr: &[u8],
    p0: &mut [u8],
    lb0: &[f32; 256],
    lg0: &[f32; 256],
    lr0: &[f32; 256],
    bias0: f32,
) {
    for (px, d0) in bgr.as_chunks::<3>().0.iter().zip(p0.iter_mut()) {
        let s = lb0[usize::from(px[0])] + lg0[usize::from(px[1])] + lr0[usize::from(px[2])] + bias0;
        *d0 = round_f32_to_u8(s);
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn project_chunk_2(
    bgr: &[u8],
    p0: &mut [u8],
    p1: &mut [u8],
    lb0: &[f32; 256],
    lg0: &[f32; 256],
    lr0: &[f32; 256],
    bias0: f32,
    lb1: &[f32; 256],
    lg1: &[f32; 256],
    lr1: &[f32; 256],
    bias1: f32,
) {
    for ((px, d0), d1) in bgr
        .as_chunks::<3>()
        .0
        .iter()
        .zip(p0.iter_mut())
        .zip(p1.iter_mut())
    {
        let bi = usize::from(px[0]);
        let gi = usize::from(px[1]);
        let ri = usize::from(px[2]);
        *d0 = round_f32_to_u8(lb0[bi] + lg0[gi] + lr0[ri] + bias0);
        *d1 = round_f32_to_u8(lb1[bi] + lg1[gi] + lr1[ri] + bias1);
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn project_chunk_3(
    bgr: &[u8],
    p0: &mut [u8],
    p1: &mut [u8],
    p2: &mut [u8],
    lb: &[[f32; 256]; 3],
    lg: &[[f32; 256]; 3],
    lr: &[[f32; 256]; 3],
    bias: &[f32; 3],
) {
    let (lb0, lg0, lr0, b0) = (&lb[0], &lg[0], &lr[0], bias[0]);
    let (lb1, lg1, lr1, b1) = (&lb[1], &lg[1], &lr[1], bias[1]);
    let (lb2, lg2, lr2, b2) = (&lb[2], &lg[2], &lr[2], bias[2]);
    for (((px, d0), d1), d2) in bgr
        .as_chunks::<3>()
        .0
        .iter()
        .zip(p0.iter_mut())
        .zip(p1.iter_mut())
        .zip(p2.iter_mut())
    {
        let bi = usize::from(px[0]);
        let gi = usize::from(px[1]);
        let ri = usize::from(px[2]);
        *d0 = round_f32_to_u8(lb0[bi] + lg0[gi] + lr0[ri] + b0);
        *d1 = round_f32_to_u8(lb1[bi] + lg1[gi] + lr1[ri] + b1);
        *d2 = round_f32_to_u8(lb2[bi] + lg2[gi] + lr2[ri] + b2);
    }
}

/// Single-pass fused affine BGR24 projection into `n_planes` (`1..=3`) uint8 planes.
///
/// Uses L1-resident `f32` channel LUTs (`1 KB`/channel) accumulated in exact OpenCV
/// `cv.transform` order (`b*wb + g*wg + r*wr + bias`) with `round_ties_even()` for
/// bit-exact `max_diff == 0` parity against OpenCV `cv.transform` without Q16 quantization.
pub fn project_bgr_planes_impl(
    bgr: &[u8],
    width: usize,
    height: usize,
    transforms: &[f32],
    n_planes: usize,
    out_planes: &mut [u8],
) -> Result<(), i32> {
    if width == 0 || height == 0 || n_planes == 0 || n_planes > 3 {
        return Err(-2);
    }
    let pixels = width.checked_mul(height).ok_or(-2)?;
    let bgr_len = pixels.checked_mul(3).ok_or(-2)?;
    let out_len = pixels.checked_mul(n_planes).ok_or(-2)?;
    if bgr.len() != bgr_len || transforms.len() != n_planes * 4 || out_planes.len() != out_len {
        return Err(-2);
    }

    let mut lb = [[0.0_f32; 256]; 3];
    let mut lg = [[0.0_f32; 256]; 3];
    let mut lr = [[0.0_f32; 256]; 3];
    let mut bias = [0.0_f32; 3];
    for p in 0..n_planes {
        let wb = transforms[p * 4];
        let wg = transforms[p * 4 + 1];
        let wr = transforms[p * 4 + 2];
        bias[p] = transforms[p * 4 + 3];
        for v in 0..256 {
            let vf = v as f32;
            lb[p][v] = wb * vf;
            lg[p][v] = wg * vf;
            lr[p][v] = wr * vf;
        }
    }

    let threads = worker_count(pixels);
    let chunk_px = pixels.div_ceil(threads);
    let lb_ref = &lb;
    let lg_ref = &lg;
    let lr_ref = &lr;
    let bias_ref = &bias;

    match n_planes {
        1 => {
            if threads <= 1 {
                project_chunk_1(bgr, out_planes, &lb[0], &lg[0], &lr[0], bias[0]);
            } else {
                thread::scope(|s| {
                    let mut bgr_rem = bgr;
                    let mut p0_rem = out_planes;
                    for _ in 0..threads {
                        if p0_rem.is_empty() {
                            break;
                        }
                        let take = chunk_px.min(p0_rem.len());
                        let (b_part, b_rest) = bgr_rem.split_at(take * 3);
                        let (p_part, p_rest) = p0_rem.split_at_mut(take);
                        bgr_rem = b_rest;
                        p0_rem = p_rest;
                        s.spawn(move || {
                            project_chunk_1(
                                b_part,
                                p_part,
                                &lb_ref[0],
                                &lg_ref[0],
                                &lr_ref[0],
                                bias_ref[0],
                            );
                        });
                    }
                });
            }
        }
        2 => {
            let (p0, p1) = out_planes.split_at_mut(pixels);
            if threads <= 1 {
                project_chunk_2(
                    bgr, p0, p1, &lb[0], &lg[0], &lr[0], bias[0], &lb[1], &lg[1], &lr[1], bias[1],
                );
            } else {
                thread::scope(|s| {
                    let mut bgr_rem = bgr;
                    let mut p0_rem = p0;
                    let mut p1_rem = p1;
                    for _ in 0..threads {
                        if p0_rem.is_empty() {
                            break;
                        }
                        let take = chunk_px.min(p0_rem.len());
                        let (b_part, b_rest) = bgr_rem.split_at(take * 3);
                        let (a_part, a_rest) = p0_rem.split_at_mut(take);
                        let (c_part, c_rest) = p1_rem.split_at_mut(take);
                        bgr_rem = b_rest;
                        p0_rem = a_rest;
                        p1_rem = c_rest;
                        s.spawn(move || {
                            project_chunk_2(
                                b_part,
                                a_part,
                                c_part,
                                &lb_ref[0],
                                &lg_ref[0],
                                &lr_ref[0],
                                bias_ref[0],
                                &lb_ref[1],
                                &lg_ref[1],
                                &lr_ref[1],
                                bias_ref[1],
                            );
                        });
                    }
                });
            }
        }
        3 => {
            let (p0, rest) = out_planes.split_at_mut(pixels);
            let (p1, p2) = rest.split_at_mut(pixels);
            if threads <= 1 {
                project_chunk_3(bgr, p0, p1, p2, lb_ref, lg_ref, lr_ref, bias_ref);
            } else {
                thread::scope(|s| {
                    let mut bgr_rem = bgr;
                    let mut p0_rem = p0;
                    let mut p1_rem = p1;
                    let mut p2_rem = p2;
                    for _ in 0..threads {
                        if p0_rem.is_empty() {
                            break;
                        }
                        let take = chunk_px.min(p0_rem.len());
                        let (b_part, b_rest) = bgr_rem.split_at(take * 3);
                        let (a_part, a_rest) = p0_rem.split_at_mut(take);
                        let (c_part, c_rest) = p1_rem.split_at_mut(take);
                        let (d_part, d_rest) = p2_rem.split_at_mut(take);
                        bgr_rem = b_rest;
                        p0_rem = a_rest;
                        p1_rem = c_rest;
                        p2_rem = d_rest;
                        s.spawn(move || {
                            project_chunk_3(
                                b_part, a_part, c_part, d_part, lb_ref, lg_ref, lr_ref, bias_ref,
                            );
                        });
                    }
                });
            }
        }
        _ => return Err(-2),
    }

    Ok(())
}

/// Score-sorted greedy IoU non-maximum suppression over `(x, y, w, h)` float32 boxes (ABI-1 compat).
pub fn nms_xywh_impl(
    boxes_xywh: &[f32],
    scores: &[f32],
    iou_threshold: f32,
    max_keep: usize,
    out_indices: &mut [u32],
) -> Result<usize, i32> {
    let n = scores.len();
    if boxes_xywh.len() != n.checked_mul(4).ok_or(-2)? {
        return Err(-2);
    }
    if n == 0 {
        return Ok(0);
    }
    let cap = if max_keep == 0 { n } else { max_keep.min(n) };
    if out_indices.len() < cap {
        return Err(-3);
    }

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| {
        let sa = scores[a];
        let sb = scores[b];
        match (sa.is_nan(), sb.is_nan()) {
            (true, true) => a.cmp(&b),
            (true, false) => Ordering::Greater,
            (false, true) => Ordering::Less,
            (false, false) => sb
                .partial_cmp(&sa)
                .unwrap_or(Ordering::Equal)
                .then_with(|| a.cmp(&b)),
        }
    });

    let thr = f64::from(iou_threshold);
    let mut kept_boxes: Vec<[f64; 5]> = Vec::with_capacity(cap.min(64));
    let mut kept_n = 0usize;

    for idx in order {
        let b4 = idx * 4;
        let x0 = f64::from(boxes_xywh[b4]);
        let y0 = f64::from(boxes_xywh[b4 + 1]);
        let w = f64::from(boxes_xywh[b4 + 2]).max(0.0);
        let h = f64::from(boxes_xywh[b4 + 3]).max(0.0);
        let x1 = x0 + w;
        let y1 = y0 + h;
        let area = w * h;

        let mut suppressed = false;
        for kb in &kept_boxes {
            if x0 >= kb[2] || kb[0] >= x1 || y0 >= kb[3] || kb[1] >= y1 {
                continue;
            }
            let ix = x1.min(kb[2]) - x0.max(kb[0]);
            let iy = y1.min(kb[3]) - y0.max(kb[1]);
            let inter = ix * iy;
            let denom = area + kb[4] - inter;
            if denom > 0.0 && (inter / denom) > thr {
                suppressed = true;
                break;
            }
        }

        if !suppressed {
            out_indices[kept_n] = idx as u32;
            kept_n += 1;
            kept_boxes.push([x0, y0, x1, y1, area]);
            if kept_n >= cap {
                break;
            }
        }
    }

    Ok(kept_n)
}

/// Score-sorted greedy IoU non-maximum suppression over `(x, y, w, h)` float64 boxes & scores.
///
/// Matches Python `fast_cv.nms_xywh` bit-for-bit in IEEE-754 double precision.
pub fn nms_xywh_f64_impl(
    boxes_xywh: &[f64],
    scores: &[f64],
    iou_threshold: f64,
    max_keep: usize,
    out_indices: &mut [u32],
) -> Result<usize, i32> {
    let n = scores.len();
    if boxes_xywh.len() != n.checked_mul(4).ok_or(-2)? {
        return Err(-2);
    }
    if n == 0 {
        return Ok(0);
    }
    let cap = if max_keep == 0 { n } else { max_keep.min(n) };
    if out_indices.len() < cap {
        return Err(-3);
    }

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| {
        let sa = scores[a];
        let sb = scores[b];
        match (sa.is_nan(), sb.is_nan()) {
            (true, true) => a.cmp(&b),
            (true, false) => Ordering::Greater,
            (false, true) => Ordering::Less,
            (false, false) => sb
                .partial_cmp(&sa)
                .unwrap_or(Ordering::Equal)
                .then_with(|| a.cmp(&b)),
        }
    });

    let mut kept_boxes: Vec<[f64; 5]> = Vec::with_capacity(cap.min(64));
    let mut kept_n = 0usize;

    for idx in order {
        let b4 = idx * 4;
        let x0 = boxes_xywh[b4];
        let y0 = boxes_xywh[b4 + 1];
        let w = boxes_xywh[b4 + 2].max(0.0);
        let h = boxes_xywh[b4 + 3].max(0.0);
        let x1 = x0 + w;
        let y1 = y0 + h;
        let area = w * h;

        let mut suppressed = false;
        for kb in &kept_boxes {
            if x0 >= kb[2] || kb[0] >= x1 || y0 >= kb[3] || kb[1] >= y1 {
                continue;
            }
            let ix = x1.min(kb[2]) - x0.max(kb[0]);
            let iy = y1.min(kb[3]) - y0.max(kb[1]);
            let inter = ix * iy;
            let denom = area + kb[4] - inter;
            if denom > 0.0 && (inter / denom) > iou_threshold {
                suppressed = true;
                break;
            }
        }

        if !suppressed {
            out_indices[kept_n] = idx as u32;
            kept_n += 1;
            kept_boxes.push([x0, y0, x1, y1, area]);
            if kept_n >= cap {
                break;
            }
        }
    }

    Ok(kept_n)
}

const EDT_INF_U32: u32 = 1_000_000_000;
const EDT_INF_F32: f32 = 1.0e20;
const EDT_INF_CHECK: f32 = 1.0e19;

struct EdtScratch {
    row_l1: Vec<u32>,
    tmp_t: Vec<f32>,
    v: Vec<usize>,
    v_term: Vec<f32>,
    z: Vec<f32>,
    inv_2d: Vec<f32>,
    d2_ref: Vec<f32>,
    ref_col_offsets: Vec<usize>,
    ref_col_ys: Vec<usize>,
}

impl EdtScratch {
    fn new() -> Self {
        Self {
            row_l1: Vec::new(),
            tmp_t: Vec::new(),
            v: Vec::new(),
            v_term: Vec::new(),
            z: Vec::new(),
            inv_2d: Vec::new(),
            d2_ref: Vec::new(),
            ref_col_offsets: Vec::new(),
            ref_col_ys: Vec::new(),
        }
    }

    fn ensure(&mut self, width: usize, height: usize) {
        let pixels = width * height;
        if self.row_l1.len() < width {
            self.row_l1.resize(width, 0);
        }
        if self.tmp_t.len() < pixels {
            self.tmp_t.resize(pixels, 0.0);
        }
        if self.v.len() < height {
            self.v.resize(height, 0);
        }
        if self.v_term.len() < height {
            self.v_term.resize(height, 0.0);
        }
        if self.z.len() < height + 1 {
            self.z.resize(height + 1, 0.0);
        }
        if self.inv_2d.len() <= height {
            self.inv_2d.resize(height + 1, 0.0);
            for (d, slot) in self.inv_2d.iter_mut().enumerate().skip(1) {
                *slot = 0.5_f32 / d as f32;
            }
        }
        if self.d2_ref.len() < pixels {
            self.d2_ref.resize(pixels, 0.0);
        }
        if self.ref_col_offsets.len() < width + 1 {
            self.ref_col_offsets.resize(width + 1, 0);
        }
    }

    /// Pass 1 (2-sweep exact integer L1 -> squared L2) into transposed `tmp_t[x * height + y]`.
    fn pass1_binary_rows(&mut self, mask: &[u8], width: usize, height: usize) -> bool {
        let mut any_fg = false;
        let row_l1 = &mut self.row_l1[..width];
        for y in 0..height {
            let row = &mask[y * width..(y + 1) * width];
            let mut d = EDT_INF_U32;
            let mut row_fg = false;
            for (x, &m) in row.iter().enumerate() {
                if m != 0 {
                    d = 0;
                    row_fg = true;
                } else if d < EDT_INF_U32 {
                    d += 1;
                }
                row_l1[x] = d;
            }
            if !row_fg {
                for x in 0..width {
                    self.tmp_t[x * height + y] = EDT_INF_F32;
                }
                continue;
            }
            any_fg = true;
            d = EDT_INF_U32;
            for x in (0..width).rev() {
                let cur = row_l1[x];
                if cur == 0 {
                    d = 0;
                    self.tmp_t[x * height + y] = 0.0;
                } else {
                    if d < EDT_INF_U32 {
                        d += 1;
                    }
                    let best = cur.min(d);
                    let bf = best as f32;
                    self.tmp_t[x * height + y] = bf * bf;
                }
            }
        }
        any_fg
    }

    /// Build 1D parabola lower envelope for column slice `f`; returns `true` if finite.
    #[inline]
    fn build_envelope(&mut self, f: &[f32]) -> bool {
        let mut has_any = false;
        let mut k = 0usize;
        for (q, &fq) in f.iter().enumerate() {
            if fq >= EDT_INF_CHECK {
                continue;
            }
            let qf = q as f32;
            let q_term = fq + qf * qf;
            if !has_any {
                self.v[0] = q;
                self.v_term[0] = q_term;
                self.z[0] = f32::NEG_INFINITY;
                self.z[1] = f32::INFINITY;
                k = 0;
                has_any = true;
                continue;
            }
            loop {
                let vk = self.v[k];
                let s = (q_term - self.v_term[k]) * self.inv_2d[q - vk];
                if s <= self.z[k] {
                    k -= 1;
                } else {
                    k += 1;
                    self.v[k] = q;
                    self.v_term[k] = q_term;
                    self.z[k] = s;
                    self.z[k + 1] = f32::INFINITY;
                    break;
                }
            }
        }
        has_any
    }

    /// Full Pass 2 writing transposed squared EDT into `dst_t` (used once for reference mask).
    fn pass2_full_transposed(&mut self, width: usize, height: usize, dst_t: &mut [f32]) {
        let tmp_t = std::mem::take(&mut self.tmp_t);
        for x in 0..width {
            let col_base = x * height;
            let f = &tmp_t[col_base..col_base + height];
            let out = &mut dst_t[col_base..col_base + height];
            if !self.build_envelope(f) {
                out.fill(EDT_INF_F32);
                continue;
            }
            let mut env_k = 0usize;
            for (q, out_slot) in out.iter_mut().enumerate() {
                let qf = q as f32;
                while self.z[env_k + 1] < qf {
                    env_k += 1;
                }
                let vk = self.v[env_k];
                let d = qf - vk as f32;
                *out_slot = d * d + f[vk];
            }
        }
        self.tmp_t = tmp_t;
    }

    /// Sparse-column Pass 2 evaluating `max_{(x, y) in ref_mask} d2_cand(x, y)` on the fly!
    /// Skips all columns where `ref_mask` has no ink and avoids writing a `d2_cand` buffer.
    fn pass2_max_over_ref_cols(&mut self, width: usize, height: usize) -> f32 {
        let tmp_t = std::mem::take(&mut self.tmp_t);
        let offsets = std::mem::take(&mut self.ref_col_offsets);
        let col_ys = std::mem::take(&mut self.ref_col_ys);
        let mut max_d2 = 0.0_f32;

        for x in 0..width {
            let ys = &col_ys[offsets[x]..offsets[x + 1]];
            if ys.is_empty() {
                continue;
            }
            let col_base = x * height;
            let f = &tmp_t[col_base..col_base + height];
            if !self.build_envelope(f) {
                max_d2 = EDT_INF_F32;
                break;
            }
            let mut env_k = 0usize;
            for &y in ys {
                let yf = y as f32;
                while self.z[env_k + 1] < yf {
                    env_k += 1;
                }
                let vk = self.v[env_k];
                let d = yf - vk as f32;
                let val = d * d + f[vk];
                if val > max_d2 {
                    max_d2 = val;
                }
            }
        }

        self.tmp_t = tmp_t;
        self.ref_col_offsets = offsets;
        self.ref_col_ys = col_ys;
        max_d2
    }
}

thread_local! {
    static EDT_SCRATCH: RefCell<EdtScratch> = RefCell::new(EdtScratch::new());
}

/// Exact O(H*W) Felzenszwalb-Huttenlocher 2D L2 EDT + symmetric directed Hausdorff distance
/// between 1 reference mask and `count` candidate masks (sparse-column + thread-local scratch).
pub fn hausdorff_l2_masks_impl(
    ref_mask: &[u8],
    cand_masks: &[u8],
    count: usize,
    width: usize,
    height: usize,
    out_dists: &mut [f32],
) -> Result<(), i32> {
    if width == 0 || height == 0 {
        return Err(-2);
    }
    let pixels = width.checked_mul(height).ok_or(-2)?;
    let total_cand = pixels.checked_mul(count).ok_or(-2)?;
    if ref_mask.len() != pixels || cand_masks.len() != total_cand || out_dists.len() != count {
        return Err(-2);
    }
    if count == 0 {
        return Ok(());
    }

    let empty_dist = width.max(height) as f32;
    EDT_SCRATCH.with(|cell| {
        let mut sc = cell.borrow_mut();
        sc.ensure(width, height);

        let ref_has_fg = sc.pass1_binary_rows(ref_mask, width, height);
        if !ref_has_fg {
            out_dists.fill(empty_dist);
            return;
        }
        let mut d2_ref = std::mem::take(&mut sc.d2_ref);
        sc.pass2_full_transposed(width, height, &mut d2_ref[..pixels]);

        // Index ref foreground y-coordinates per column (sorted ascending!) once for the batch.
        sc.ref_col_ys.clear();
        sc.ref_col_offsets[0] = 0;
        for x in 0..width {
            for y in 0..height {
                if ref_mask[y * width + x] != 0 {
                    sc.ref_col_ys.push(y);
                }
            }
            sc.ref_col_offsets[x + 1] = sc.ref_col_ys.len();
        }

        for (i, out_slot) in out_dists.iter_mut().enumerate() {
            let cand = &cand_masks[i * pixels..(i + 1) * pixels];
            let cand_has_fg = sc.pass1_binary_rows(cand, width, height);
            if !cand_has_fg {
                *out_slot = empty_dist;
                continue;
            }

            // Directed A -> B via sparse-column Pass 2 (skips empty ref columns!).
            let mut max_d2 = sc.pass2_max_over_ref_cols(width, height);

            // Directed B -> A against precomputed d2_ref.
            for y in 0..height {
                let row = &cand[y * width..(y + 1) * width];
                for (x, &m) in row.iter().enumerate() {
                    if m != 0 {
                        let d = d2_ref[x * height + y];
                        if d > max_d2 {
                            max_d2 = d;
                        }
                    }
                }
            }
            *out_slot = max_d2.sqrt();
        }
        sc.d2_ref = d2_ref;
    });

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ink_layers_bgr_exact_channels() {
        let bgr = [0u8, 0, 255, 255, 255, 255, 0, 0, 0];
        let mut ch = [0u8; 3];
        let mut dk = [0u8; 3];
        let mut br = [0u8; 3];
        ink_layers_bgr_impl(&bgr, 3, 1, &mut ch, &mut dk, &mut br).unwrap();
        assert_eq!(ch, [255, 0, 0]);
        assert_eq!(br, [77, 255, 0]);
        assert_eq!(dk, [178, 0, 255]);
    }

    #[test]
    fn nms_suppresses_overlaps_and_preserves_distinct() {
        let boxes = [
            10.0_f32, 10.0, 20.0, 20.0, 11.0, 11.0, 20.0, 20.0, 100.0, 100.0, 20.0, 20.0, 102.0,
            101.0, 20.0, 20.0,
        ];
        let scores = [0.90_f32, 0.95, 0.50, 0.40];
        let mut out = [0u32; 4];
        let kept = nms_xywh_impl(&boxes, &scores, 0.5, 0, &mut out).unwrap();
        assert_eq!(&out[..kept], &[1, 2]);
    }

    #[test]
    fn hausdorff_exact_pythagorean_distance_and_empty_guard() {
        let w = 64;
        let h = 64;
        let mut a = vec![0u8; w * h];
        let mut b = vec![0u8; w * h];
        let empty = vec![0u8; w * h];

        a[10 * w + 10] = 1;
        b[14 * w + 13] = 1;

        let mut cands = Vec::with_capacity(w * h * 3);
        cands.extend_from_slice(&a);
        cands.extend_from_slice(&b);
        cands.extend_from_slice(&empty);

        let mut dists = [0.0_f32; 3];
        hausdorff_l2_masks_impl(&a, &cands, 3, w, h, &mut dists).unwrap();
        assert!((dists[0] - 0.0).abs() < 1e-6);
        assert!((dists[1] - 5.0).abs() < 1e-5);
        assert!((dists[2] - 64.0).abs() < 1e-5);
    }

    #[test]
    fn project_bgr_planes_matches_linear_combination() {
        let bgr = [100u8, 50, 200, 10, 20, 30];
        let transforms = [0.0_f32, 0.0, 1.0, 0.0, 1.0_f32, 0.0, 0.0, 10.0];
        let mut out = [0u8; 4];
        project_bgr_planes_impl(&bgr, 2, 1, &transforms, 2, &mut out).unwrap();
        assert_eq!(out, [200, 30, 110, 20]);
    }

    #[test]
    fn project_bgr_planes_large_cancelling_weights_preserve_signal() {
        // 100 * 101 - 100 * 100 = 100; previously clamped at +/-8192 before summing -> 0!
        let bgr = [101u8, 100, 50, 100, 100, 50, 202, 200, 0];
        let transforms = [100.0_f32, -100.0, 0.0, 0.0];
        let mut out = [0u8; 3];
        project_bgr_planes_impl(&bgr, 3, 1, &transforms, 1, &mut out).unwrap();
        assert_eq!(out, [100, 0, 200]);

        // No Q16 half-tie quantization: pixel [1, 0, 0] with 2.5000002 rounds to 3 (not 2).
        let bgr_tie = [1u8, 0, 0];
        let w_tie = [2.5000002_f32, 0.0, 0.0, 0.0];
        let mut out_tie = [0u8; 1];
        project_bgr_planes_impl(&bgr_tie, 1, 1, &w_tie, 1, &mut out_tie).unwrap();
        assert_eq!(out_tie, [3]);
    }

    #[test]
    fn nms_f64_preserves_exact_iou_and_score_precision() {
        // Nested boxes: exact IoU = 6011003 / 12022006 == 0.5 (not > 0.5 -> keep both!).
        let boxes = [0.0_f64, 0.0, 6002.0, 2003.0, 0.0, 0.0, 3001.0, 2003.0];
        let scores = [0.9_f64, 0.8];
        let mut out = [0u32; 2];
        let kept = nms_xywh_f64_impl(&boxes, &scores, 0.5, 0, &mut out).unwrap();
        assert_eq!(&out[..kept], &[0, 1]);

        // f64 score ordering distinguishes values that collide in f32.
        let boxes2 = [0.0_f64, 0.0, 10.0, 10.0, 0.0, 0.0, 10.0, 10.0];
        let scores2 = [0.50000001_f64, 0.50000002_f64];
        let mut out2 = [0u32; 2];
        let kept2 = nms_xywh_f64_impl(&boxes2, &scores2, 0.5, 0, &mut out2).unwrap();
        assert_eq!(&out2[..kept2], &[1]);
    }
}
