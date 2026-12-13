// SPDX-License-Identifier: LGPL-3.0-or-later
//! Coverage of polygons, antialiased by exact area. Each edge adds the area it covers to the
//! cells of the columns it crosses; summing down the columns, a whole row at a time, gives every
//! pixel's winding, its absolute value clamped to one being the coverage (so overlapping parts
//! don't cancel out).

use std::simd::prelude::*;

use crate::bitmap::{Bitmap, stride_for};
use crate::outline::Pt;
use crate::simd::dispatch;

/// Columns a bit of [`Cells::touched`] stands for.
const BLOCK: usize = 32;
/// Masks with this many pixels or more keep track of which blocks edges touched.
const TRACKED: usize = 1 << 16;

/// Reusable working memory for [`fill_groups`].
#[derive(Default)]
pub(crate) struct Scratch {
    acc: Vec<f32>,
    touched: Vec<u64>,
}

/// Where edges add their areas: a cell per pixel, and two rows more (edges below the mask land in
/// the first), then a row for the windings summed so far.
struct Cells<'a> {
    acc: &'a mut [f32],
    w: usize,
    h: usize,
    stride: usize,
    /// For large masks, a bit per row and [`BLOCK`] columns that edges touched; the rest of a row
    /// comes out as the row above did, so it's neither read nor summed. Empty for small masks.
    touched: &'a mut [u64],
    words: usize,
}

impl<'a> Cells<'a> {
    fn new(scratch: &'a mut Scratch, w: usize, h: usize, tracked: bool) -> Cells<'a> {
        let stride = stride_for(w as i32);
        let words = (stride / BLOCK).div_ceil(64);
        let acc_len = stride * (h + 3);
        if scratch.acc.len() < acc_len {
            scratch.acc.resize(acc_len, 0.0);
        }
        let acc = &mut scratch.acc[..acc_len];
        acc.fill(0.0);

        let touched = if tracked {
            let tlen = words * (h + 2);
            if scratch.touched.len() < tlen {
                scratch.touched.resize(tlen, 0);
            }
            let t = &mut scratch.touched[..tlen];
            t.fill(0);
            t
        } else {
            &mut []
        };

        Cells { acc, w, h, stride, touched, words }
    }

    fn clear(&mut self) {
        self.acc.fill(0.0);
        self.touched.fill(0);
    }

    #[inline(always)]
    fn add<const TRACKED: bool>(&mut self, row: usize, x: usize, v: f32) {
        debug_assert!(row <= self.h + 1 && x < self.w);
        // SAFETY: rows are at most `h + 1` and columns less than `w`, inside `acc`.
        unsafe { *self.acc.get_unchecked_mut(row * self.stride + x) += v };

        if TRACKED {
            let b = x / BLOCK;
            // SAFETY: row <= h + 1 and b / 64 < words.
            unsafe { *self.touched.get_unchecked_mut(row * self.words + b / 64) |= 1 << (b % 64) };
        }
    }

    /// Adds the closed polylines' edges, shifting by `(-ox, -oy)`.
    fn draw(&mut self, polys: &[Vec<Pt>], ox: f64, oy: f64) {
        if self.touched.is_empty() {
            draw_untracked(self.acc, self.w, self.h, self.stride, polys, ox, oy);
        } else {
            draw_tracked(self.acc, self.touched, self.w, self.h, self.stride, self.words, polys, ox, oy);
        }
    }

    /// Writes the coverage into a mask's rows.
    fn integrate(&mut self, out: &mut [u8]) {
        let (stride, h) = (self.stride, self.h);
        let (acc, run) = self.acc.split_at_mut(stride * (h + 2));

        if self.touched.is_empty() {
            integrate(acc, run, out, stride, h);
        } else {
            integrate_touched(acc, run, out, stride, h, self.touched, self.words);
        }
    }

    /// Merges the coverage into a mask's rows by taking the maximum.
    fn integrate_max(&mut self, out: &mut [u8]) {
        let (stride, h) = (self.stride, self.h);
        let (acc, run) = self.acc.split_at_mut(stride * (h + 2));
        debug_assert!(self.touched.is_empty());
        integrate_max(acc, run, out, stride, h);
    }
}

/// Rasterizes the polylines, given relative to the mask's corner, into a `w`×`h` mask at
/// `(left, top)`.
#[cfg(test)]
fn fill(polys: &[Vec<Pt>], left: i32, top: i32, w: i32, h: i32) -> Bitmap {
    fill_with(polys, left, top, w, h, stride_for(w) * h.max(0) as usize >= TRACKED)
}

#[cfg(test)]
fn fill_with(polys: &[Vec<Pt>], left: i32, top: i32, w: i32, h: i32, tracked: bool) -> Bitmap {
    let mut bm = Bitmap::new(left, top, w, h);
    let mut scratch = Scratch::default();
    let mut cells = Cells::new(&mut scratch, w as usize, h as usize, tracked);
    cells.draw(polys, 0.0, 0.0);
    cells.integrate(&mut bm.data);
    bm
}

#[inline(always)]
fn fast_ceil_f32(v: f32) -> usize {
    let i = v as usize;
    i + (v > i as f32) as usize
}

#[inline(always)]
fn span_col<const TRACKED: bool>(cells: &mut Cells, cx: usize, d: f32, ya: f32, yb: f32) {
    let y0i = ya as usize;
    let y0f = y0i as f32;
    let y1i = fast_ceil_f32(yb);

    if y1i <= y0i + 1 {
        let ymf = 0.5 * (ya + yb) - y0f;
        let d1 = d * ymf;
        if !TRACKED {
            let idx = y0i * cells.stride + cx;
            debug_assert!(y0i + 1 <= cells.h + 1 && cx < cells.w);
            // SAFETY: y0i + 1 <= h + 1 and cx < w, inside `acc`.
            unsafe {
                *cells.acc.get_unchecked_mut(idx) += d - d1;
                *cells.acc.get_unchecked_mut(idx + cells.stride) += d1;
            }
        } else {
            cells.add::<true>(y0i, cx, d - d1);
            cells.add::<true>(y0i + 1, cx, d1);
        }
    } else {
        let y1c = y1i as f32;
        let s = 1.0 / (yb - ya);
        let yf0 = ya - y0f;
        let one_m_yf0 = 1.0 - yf0;
        let a0 = 0.5 * s * one_m_yf0 * one_m_yf0;
        let yf1 = yb - y1c + 1.0;
        let am = 0.5 * s * yf1 * yf1;
        cells.add::<TRACKED>(y0i, cx, d * a0);

        if y1i == y0i + 2 {
            cells.add::<TRACKED>(y0i + 1, cx, d * (1.0 - a0 - am));
        } else {
            let a1 = s * (1.5 - yf0);
            cells.add::<TRACKED>(y0i + 1, cx, d * (a1 - a0));
            let ds = d * s;

            if !TRACKED {
                let stride = cells.stride;
                let mut idx = (y0i + 2) * stride + cx;
                for _ in y0i + 2..y1i - 1 {
                    // SAFETY: row < y1i <= h + 1 and cx < w.
                    unsafe { *cells.acc.get_unchecked_mut(idx) += ds };
                    idx += stride;
                }
            } else {
                for row in y0i + 2..y1i - 1 {
                    cells.add::<true>(row, cx, ds);
                }
            }

            let a2 = a1 + (y1i - y0i - 3) as f32 * s;
            cells.add::<TRACKED>(y1i - 1, cx, d * (1.0 - a2 - am));
        }

        cells.add::<TRACKED>(y1i, cx, d * am);
    }
}

/// Adds an edge's area into the cells of the columns it crosses; parts above or below the mask
/// count as running along its top or bottom.
#[inline(always)]
fn line<const TRACKED: bool>(cells: &mut Cells, p0: Pt, p1: Pt) {
    let h = cells.h;

    if p0.x == p1.x {
        return;
    }

    let hf = h as f64;

    if (0.0..=hf).contains(&p0.y) && (0.0..=hf).contains(&p1.y) {
        if p0.x.is_finite() && p1.x.is_finite() {
            span::<TRACKED>(cells, p0, p1);
        }
        return;
    }

    if !(p0.x.is_finite() && p1.x.is_finite() && p0.y.is_finite() && p1.y.is_finite()) {
        return;
    }

    let mut cuts = [0.0, 1.0, 1.0, 1.0];
    let mut n = 1;

    for edge in [0.0, hf] {
        let t = (edge - p0.y) / (p1.y - p0.y);

        if t > 0.0 && t < 1.0 {
            cuts[n] = t;
            n += 1;
        }
    }

    cuts[..=n].sort_by(f64::total_cmp);
    let at = |t: f64| crate::outline::pt(p0.x + (p1.x - p0.x) * t, p0.y + (p1.y - p0.y) * t);

    for i in 0..n {
        let (a, b) = (at(cuts[i]), at(cuts[i + 1]));
        let mid = (a.y + b.y) * 0.5;

        if mid <= 0.0 || mid >= hf {
            let y = if mid <= 0.0 { 0.0 } else { hf };
            span::<TRACKED>(cells, crate::outline::pt(a.x, y), crate::outline::pt(b.x, y));
        } else {
            span::<TRACKED>(cells, a, b);
        }
    }
}

#[inline(always)]
fn span<const TRACKED: bool>(cells: &mut Cells, p0: Pt, p1: Pt) {
    let (w, h) = (cells.w, cells.h);

    if p0.x == p1.x {
        return;
    }

    let (dir, p0, p1) = if p0.x < p1.x { (1.0f32, p0, p1) } else { (-1.0f32, p1, p0) };
    let wf = w as f64;
    let x0d = p0.x.max(0.0);
    let x1d = p1.x.min(wf);

    if !(x0d < x1d) {
        return;
    }

    let x0 = x0d as f32;
    let x1 = x1d as f32;
    let cx0 = x0 as usize;
    let cx1 = fast_ceil_f32(x1).min(w);

    if cx0 >= cx1 {
        return;
    }

    let hf = h as f32;

    // Fast path: edge lies within a single column and isn't horizontally clipped.
    if cx0 + 1 == cx1 && x0d == p0.x && x1d == p1.x {
        let d = (x1 - x0) * dir;
        let (p0y, p1y) = (p0.y as f32, p1.y as f32);
        let (ya, yb) = if p0y < p1y { (p0y, p1y) } else { (p1y, p0y) };
        span_col::<TRACKED>(cells, cx0, d, ya.clamp(0.0, hf), yb.clamp(0.0, hf));
        return;
    }

    let dydx_d = (p1.y - p0.y) / (p1.x - p0.x);
    let mut y = (p0.y + (x0d - p0.x) * dydx_d) as f32;
    let dydx = dydx_d as f32;

    if cx0 + 1 == cx1 {
        let dx = x1 - x0;
        let ynext = y + dydx * dx;
        let (ya, yb) = if y < ynext { (y, ynext) } else { (ynext, y) };
        span_col::<TRACKED>(cells, cx0, dx * dir, ya.clamp(0.0, hf), yb.clamp(0.0, hf));
        return;
    }

    // First partial column
    {
        let dx = (cx0 + 1) as f32 - x0;
        let ynext = y + dydx * dx;
        let (ya, yb) = if y < ynext { (y, ynext) } else { (ynext, y) };
        span_col::<TRACKED>(cells, cx0, dx * dir, ya.clamp(0.0, hf), yb.clamp(0.0, hf));
        y = ynext;
    }

    // Middle full columns (dx == 1.0)
    for cx in cx0 + 1..cx1 - 1 {
        let ynext = y + dydx;
        let (ya, yb) = if y < ynext { (y, ynext) } else { (ynext, y) };
        span_col::<TRACKED>(cells, cx, dir, ya.clamp(0.0, hf), yb.clamp(0.0, hf));
        y = ynext;
    }

    // Last partial column
    {
        let cx = cx1 - 1;
        let dx = x1 - cx as f32;
        let ynext = y + dydx * dx;
        let (ya, yb) = if y < ynext { (y, ynext) } else { (ynext, y) };
        span_col::<TRACKED>(cells, cx, dx * dir, ya.clamp(0.0, hf), yb.clamp(0.0, hf));
    }
}

#[inline(always)]
fn draw_untracked_kernel<const _N: usize>(
    acc: &mut [f32],
    w: usize,
    h: usize,
    stride: usize,
    polys: &[Vec<Pt>],
    ox: f64,
    oy: f64,
) {
    let mut cells = Cells { acc, w, h, stride, touched: &mut [], words: 0 };
    for poly in polys {
        let Some(&first) = poly.first() else { continue };
        let first = crate::outline::pt(first.x - ox, first.y - oy);
        let mut prev = first;

        for &p in &poly[1..] {
            let cur = crate::outline::pt(p.x - ox, p.y - oy);
            line::<false>(&mut cells, prev, cur);
            prev = cur;
        }

        line::<false>(&mut cells, prev, first);
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn draw_tracked_kernel<const _N: usize>(
    acc: &mut [f32],
    touched: &mut [u64],
    w: usize,
    h: usize,
    stride: usize,
    words: usize,
    polys: &[Vec<Pt>],
    ox: f64,
    oy: f64,
) {
    let mut cells = Cells { acc, w, h, stride, touched, words };
    for poly in polys {
        let Some(&first) = poly.first() else { continue };
        let first = crate::outline::pt(first.x - ox, first.y - oy);
        let mut prev = first;

        for &p in &poly[1..] {
            let cur = crate::outline::pt(p.x - ox, p.y - oy);
            line::<true>(&mut cells, prev, cur);
            prev = cur;
        }

        line::<true>(&mut cells, prev, first);
    }
}

dispatch!(
    fn draw_untracked(acc: &mut [f32], w: usize, h: usize, stride: usize, polys: &[Vec<Pt>], ox: f64, oy: f64) =
        draw_untracked_kernel::<16, 32>
);
dispatch!(
    fn draw_tracked(
        acc: &mut [f32],
        touched: &mut [u64],
        w: usize,
        h: usize,
        stride: usize,
        words: usize,
        polys: &[Vec<Pt>],
        ox: f64,
        oy: f64,
    ) = draw_tracked_kernel::<16, 32>
);

/// Adds `N` cells from `x` on to the windings so far, and writes their coverage.
#[inline(always)]
fn sum<const N: usize>(run: &mut [f32], src: &[f32], dst: &mut [u8], x: usize) {
    let r = Simd::<f32, N>::from_slice(&run[x..]) + Simd::from_slice(&src[x..]);
    r.copy_to_slice(&mut run[x..x + N]);
    // Clamped with a select, as a float min's NaN rules and saturating casts aren't single
    // instructions on wasm and x86_64.
    let a = r.abs();
    let v = a.simd_lt(Simd::splat(1.0)).select(a * Simd::splat(256.0), Simd::splat(255.0));
    // SAFETY: `v` is in 0..256.
    unsafe { v.to_int_unchecked::<i32>() }.cast::<u8>().copy_to_slice(&mut dst[x..x + N]);
}

#[inline(always)]
fn integrate_kernel<const N: usize>(acc: &[f32], run: &mut [f32], out: &mut [u8], stride: usize, h: usize) {
    for y in 0..h {
        let src = &acc[y * stride..][..stride];
        let dst = &mut out[y * stride..][..stride];

        for x in (0..stride).step_by(N) {
            sum::<N>(run, src, dst, x);
        }
    }
}

/// [`integrate_kernel`], summing only the blocks edges touched.
#[inline(always)]
fn integrate_touched_kernel<const N: usize>(
    acc: &[f32],
    run: &mut [f32],
    out: &mut [u8],
    stride: usize,
    h: usize,
    touched: &[u64],
    words: usize,
) {
    for y in 0..h {
        if y > 0 {
            out.copy_within((y - 1) * stride..y * stride, y * stride);
        }

        let src = &acc[y * stride..][..stride];
        let dst = &mut out[y * stride..][..stride];

        for (i, &word) in touched[y * words..][..words].iter().enumerate() {
            let mut bits = word;

            while bits != 0 {
                let block = (i * 64 + bits.trailing_zeros() as usize) * BLOCK;
                bits &= bits - 1;

                for x in (block..block + BLOCK).step_by(N) {
                    sum::<N>(run, src, dst, x);
                }
            }
        }
    }
}

#[inline(always)]
fn sum_max<const N: usize>(run: &mut [f32], src: &[f32], dst: &mut [u8], x: usize) {
    let r = Simd::<f32, N>::from_slice(&run[x..]) + Simd::from_slice(&src[x..]);
    r.copy_to_slice(&mut run[x..x + N]);
    let a = r.abs();
    let v = a.simd_lt(Simd::splat(1.0)).select(a * Simd::splat(256.0), Simd::splat(255.0));
    // SAFETY: `v` is in 0..256.
    let cov = unsafe { v.to_int_unchecked::<i32>() }.cast::<u8>();
    let cur = Simd::<u8, N>::from_slice(&dst[x..]);
    cur.simd_max(cov).copy_to_slice(&mut dst[x..x + N]);
}

#[inline(always)]
fn integrate_max_kernel<const N: usize>(acc: &[f32], run: &mut [f32], out: &mut [u8], stride: usize, h: usize) {
    for y in 0..h {
        let src = &acc[y * stride..][..stride];
        let dst = &mut out[y * stride..][..stride];

        for x in (0..stride).step_by(N) {
            sum_max::<N>(run, src, dst, x);
        }
    }
}

dispatch!(
    fn integrate(acc: &[f32], run: &mut [f32], out: &mut [u8], stride: usize, h: usize) = integrate_kernel::<16, 32>
);
dispatch!(
    fn integrate_max(acc: &[f32], run: &mut [f32], out: &mut [u8], stride: usize, h: usize) = integrate_max_kernel::<16, 32>
);
dispatch!(
    fn integrate_touched(
        acc: &[f32],
        run: &mut [f32],
        out: &mut [u8],
        stride: usize,
        h: usize,
        touched: &[u64],
        words: usize
    ) = integrate_touched_kernel::<16, 32>
);

/// The mask's box: the polylines' bounds, a pixel more on each side.
fn bounds<'a>(points: impl IntoIterator<Item = &'a Pt>) -> Option<(i32, i32, i32, i32)> {
    let (mut x0, mut y0, mut x1, mut y1) = (f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);

    for p in points {
        x0 = x0.min(p.x);
        y0 = y0.min(p.y);
        x1 = x1.max(p.x);
        y1 = y1.max(p.y);
    }

    if x0 > x1 || y0 > y1 || !(x1 - x0).is_finite() || !(y1 - y0).is_finite() {
        return None;
    }

    const LIMIT: f64 = 1e6;

    if x0 < -LIMIT || y0 < -LIMIT || x1 > LIMIT || y1 > LIMIT {
        return None;
    }

    let (l, t) = ((x0 - 1.0 / 64.0).floor() as i32, (y0 - 1.0 / 64.0).floor() as i32);
    let (r, b) = ((x1 + 2.0 - 1.0 / 64.0).floor() as i32, (y1 + 2.0 - 1.0 / 64.0).floor() as i32);
    Some((l, t, r - l, b - t))
}

/// Coverage of each group, merged by taking the larger: a border's two offset outlines are
/// filled apart, as each is meant on its own. Only what's within `clip` (left, top, right and
/// bottom), if given, is drawn.
pub(crate) fn fill_groups(groups: &[&[Vec<Pt>]], clip: Option<[i32; 4]>, scratch: &mut Scratch) -> Option<Bitmap> {
    let (mut l, mut t, mut w, mut h) = bounds(groups.iter().copied().flatten().flatten())?;
    let full = [l, t, l + w, t + h];
    let mut cut = None;

    // Columns are summed from the top and edges above the mask count along its top, so a cut
    // box covers the same as the whole one does.
    if let Some([cl, ct, cr, cb]) = clip
        && (l < cl || t < ct || l + w > cr || t + h > cb)
    {
        let (r, b) = ((l + w).min(cr), (t + h).min(cb));
        (l, t) = (l.max(cl), t.max(ct));
        (w, h) = ((r - l).max(0), (b - t).max(0));
        cut = Some(full);

        if w == 0 || h == 0 {
            return Some(Bitmap { cut, ..Bitmap::new(l, t, 0, 0) });
        }
    }
    let tracked = stride_for(w) * h as usize >= TRACKED;
    let mut out: Option<Bitmap> = None;
    let mut cells = Cells::new(scratch, w as usize, h as usize, tracked);
    let (ox, oy) = (l as f64, t as f64);

    for (i, g) in groups.iter().enumerate() {
        if i > 0 {
            cells.clear();
        }

        cells.draw(g, ox, oy);

        match &mut out {
            Some(o) if !tracked => cells.integrate_max(&mut o.data),
            Some(o) => {
                let mut bm = Bitmap::new(l, t, w, h);
                cells.integrate(&mut bm.data);
                o.max(&bm);
            },
            None => {
                let mut bm = Bitmap::new(l, t, w, h);
                cells.integrate(&mut bm.data);
                out = Some(bm);
            },
        }
    }

    out.map(|mut b| {
        b.stride = stride_for(b.w);
        b.cut = cut;
        b
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::outline::pt;

    fn rect(x0: f64, y0: f64, x1: f64, y1: f64) -> Vec<Pt> {
        vec![pt(x0, y0), pt(x1, y0), pt(x1, y1), pt(x0, y1)]
    }

    #[test]
    fn fills_a_square() {
        let bm = fill(&[rect(1.0, 1.0, 3.0, 3.0)], 0, 0, 4, 4);
        let px = |x: usize, y: usize| bm.data[y * bm.stride + x];
        assert_eq!(px(1, 1), 255);
        assert_eq!(px(2, 2), 255);
        assert_eq!(px(0, 0), 0);
        assert_eq!(px(3, 1), 0);
    }

    #[test]
    fn antialiases_by_area() {
        let bm = fill(&[rect(0.5, 0.0, 2.0, 2.0)], 0, 0, 3, 2);
        assert_eq!(bm.data[0], 128);

        let tri = vec![pt(0.0, 0.0), pt(2.0, 0.0), pt(0.0, 2.0)];
        let bm = fill(&[tri], 0, 0, 2, 2);
        assert_eq!(bm.data[1], 128);
        assert_eq!(bm.data[bm.stride + 1], 0);
    }

    #[test]
    fn overlaps_dont_cancel() {
        let back = vec![pt(0.0, 0.0), pt(0.0, 4.0), pt(4.0, 4.0), pt(4.0, 0.0)];
        let bm = fill(&[rect(0.0, 0.0, 4.0, 4.0), back], 0, 0, 4, 4);
        assert_eq!(bm.data[0], 0);

        let bm = fill(&[rect(0.0, 0.0, 4.0, 4.0), rect(1.0, 1.0, 3.0, 3.0)], 0, 0, 4, 4);
        assert_eq!(bm.data[bm.stride + 1], 255);
    }

    #[test]
    fn tracking_blocks_changes_nothing() {
        let star: Vec<Pt> = (0..14)
            .map(|i| {
                let (a, r) = (i as f64 * std::f64::consts::PI / 7.0, if i % 2 == 0 { 390.0 } else { 120.0 });
                pt(400.5 + r * a.cos(), 300.25 + r * a.sin())
            })
            .collect();
        let polys = [star, rect(10.3, 10.6, 700.2, 40.9), rect(-20.0, 500.5, 30.0, 700.0)];
        let dense = fill_with(&polys, 0, 0, 800, 600, false);
        let tracked = fill_with(&polys, 0, 0, 800, 600, true);
        assert!(dense.data.contains(&255));
        assert_eq!(dense.data, tracked.data);
    }

    #[test]
    fn clips_to_the_mask() {
        let bm = fill(&[rect(-5.0, -5.0, 2.0, 2.0)], 0, 0, 4, 4);
        assert_eq!(bm.data[0], 255);
        assert_eq!(bm.data[bm.stride + 1], 255);
        assert_eq!(bm.data[2 * bm.stride + 2], 0);
    }
}
