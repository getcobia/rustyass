// SPDX-License-Identifier: LGPL-3.0-or-later
//! `\blur`, a gaussian approximated by shrinking, filtering and growing back (libass's cascade),
//! and `\be`, VSFilter's 3×3 box blur. Passes run down columns, all of a row at once; horizontal
//! ones run on the image turned on its side.

use std::simd::prelude::*;

use crate::bitmap::{Bitmap, stride_for};
use crate::simd::dispatch;

/// How far `\be` spreads a mask, so it's padded by that much first.
pub(crate) fn be_padding(be: i32) -> i32 {
    match be {
        ..=3 => be,
        4..=7 => 4,
        _ => 5,
    }
}

#[derive(Clone)]
struct Method {
    level: u32,
    radius: usize,
    coeff: [i16; 8],
}

fn calc_gauss(res: &mut [f64], n: usize, r2: f64) {
    let alpha = 0.5 / r2;
    let mut mul = (-alpha).exp();
    let mul2 = mul * mul;
    let mut cur = (alpha / std::f64::consts::PI).sqrt();
    res[0] = cur;
    cur *= mul;
    res[1] = cur;

    for r in res.iter_mut().take(n).skip(2) {
        mul *= mul2;
        cur *= mul;
        *r = cur;
    }
}

fn coeff_filter(coeff: &mut [f64], n: usize, kernel: &[f64; 4]) {
    let (mut prev1, mut prev2, mut prev3) = (coeff[1], coeff[2], coeff[3]);

    for i in 0..n {
        let res = coeff[i] * kernel[0]
            + (prev1 + coeff[i + 1]) * kernel[1]
            + (prev2 + coeff[i + 2]) * kernel[2]
            + (prev3 + coeff[i + 3]) * kernel[3];
        prev3 = prev2;
        prev2 = prev1;
        prev1 = coeff[i];
        coeff[i] = res;
    }
}

fn calc_matrix(mat: &mut [[f64; 8]; 8], freq: &[f64], n: usize) {
    for i in 0..n {
        mat[i][i] = freq[2 * i + 2] + 3.0 * freq[0] - 4.0 * freq[i + 1];

        for j in i + 1..n {
            let v = freq[i + j + 2] + freq[j - i] + 2.0 * (freq[0] - freq[i + 1] - freq[j + 1]);
            mat[i][j] = v;
            mat[j][i] = v;
        }
    }

    // Inverts it in place.
    for k in 0..n {
        let z = 1.0 / mat[k][k];
        mat[k][k] = 1.0;

        for i in 0..n {
            if i == k {
                continue;
            }

            let mul = mat[i][k] * z;
            mat[i][k] = 0.0;

            for j in 0..n {
                mat[i][j] -= mat[k][j] * mul;
            }
        }

        for j in 0..n {
            mat[k][j] *= z;
        }
    }
}

/// The main filter's kernel: least squares against the gaussian, given the shrinking around it.
fn calc_coeff(mu: &mut [f64; 8], n: usize, r2: f64, mul: f64) {
    let w = 12096.0;

    let kernel = [
        (((3280.0 / w) * mul + 1092.0 / w) * mul + 2520.0 / w) * mul + 5204.0 / w,
        (((-2460.0 / w) * mul - 273.0 / w) * mul - 210.0 / w) * mul + 2943.0 / w,
        (((984.0 / w) * mul - 546.0 / w) * mul - 924.0 / w) * mul + 486.0 / w,
        (((-164.0 / w) * mul + 273.0 / w) * mul - 126.0 / w) * mul + 17.0 / w,
    ];

    let mut freq = [0.0; 17];
    freq[..4].copy_from_slice(&kernel);
    coeff_filter(&mut freq, 7, &kernel);

    let mut vec_freq = [0.0; 12];
    calc_gauss(&mut vec_freq, n + 4, r2 * mul);
    coeff_filter(&mut vec_freq, n + 1, &kernel);

    let mut mat = [[0.0; 8]; 8];
    calc_matrix(&mut mat, &freq, n);

    let mut vec = [0.0; 8];

    for i in 0..n {
        vec[i] = freq[0] - freq[i + 1] - vec_freq[0] + vec_freq[i + 1];
    }

    for i in 0..n {
        let res: f64 = (0..n).map(|j| mat[i][j] * vec[j]).sum();
        mu[i] = res.max(0.0);
    }
}

fn method(r2: f64) -> Method {
    let mut mu = [0.0; 8];

    let (level, radius) = if r2 < 0.5 {
        mu[1] = 0.085 * r2 * r2 * r2;
        mu[0] = 0.5 * r2 - 4.0 * mu[1];
        (0, 4)
    } else {
        let v = (0.11569 * r2 + 0.20591047).sqrt();
        // frexp: v = frac * 2^level, frac in [0.5, 1).
        let mut level = v.log2().floor() as i32 + 1;
        let mut frac = v / 2f64.powi(level);

        if frac < 0.5 {
            frac *= 2.0;
            level -= 1;
        } else if frac >= 1.0 {
            frac /= 2.0;
            level += 1;
        }

        let mul = 0.25f64.powi(level);
        let radius = (8 - ((10.1525 + 0.8335 * mul) * (1.0 - frac)) as i32).max(4) as usize;
        calc_coeff(&mut mu, radius, r2, mul);
        (level as u32, radius)
    };

    let mut coeff = [0i16; 8];

    for i in 0..radius {
        coeff[i] = (65536.0 * mu[i] + 0.5) as i32 as i16;
    }

    Method { level, radius, coeff }
}

/// Reusable working memory for [`gaussian`] and [`be`].
#[derive(Default)]
pub(crate) struct Scratch {
    img: Image,
    tmp: Image,
    zero: Vec<i16>,
    line: Vec<u16>,
    sums: [Vec<u16>; 3],
}

/// A 16-bit image, a pixel's full value being 0x4000.
#[derive(Default)]
struct Image {
    w: usize,
    h: usize,
    stride: usize,
    data: Vec<i16>,
}

impl Image {
    #[cfg(test)]
    fn new(w: usize, h: usize) -> Image {
        let stride = w.div_ceil(32) * 32;
        Image { w, h, stride, data: vec![0; stride * h] }
    }

    fn reset(&mut self, w: usize, h: usize, zero_fill: bool) {
        self.w = w;
        self.h = h;
        self.stride = w.div_ceil(32) * 32;
        let len = self.stride * h;
        if self.data.len() < len {
            self.data.resize(len, 0);
        }
        if zero_fill {
            self.data[..len].fill(0);
        }
    }

    fn row(&self, y: isize) -> Option<&[i16]> {
        (y >= 0 && (y as usize) < self.h).then(|| &self.data[y as usize * self.stride..][..self.stride])
    }
}

#[inline(always)]
fn transpose_kernel<const _N: usize>(src: &Image, dst: &mut Image) {
    dst.reset(src.h, src.w, true);

    for by in (0..src.h).step_by(8) {
        for bx in (0..src.w).step_by(8) {
            let mut v: [Simd<i16, 8>; 8] = std::array::from_fn(|i| load::<8>(src.row((by + i) as isize), bx));

            // Interleaving rows k and k + 4 three times over transposes the block.
            for _ in 0..3 {
                let mut n = v;

                for k in 0..4 {
                    (n[2 * k], n[2 * k + 1]) = v[k].interleave(v[k + 4]);
                }

                v = n;
            }

            let dstride = dst.stride;
            for (x, col) in (bx..src.w).zip(v) {
                col.copy_to_slice(&mut dst.data[x * dstride + by..][..8]);
            }
        }
    }
}

#[inline(always)]
fn load<const N: usize>(row: Option<&[i16]>, x: usize) -> Simd<i16, N> {
    match row {
        Some(r) => Simd::from_slice(&r[x..]),
        None => Simd::splat(0),
    }
}

#[inline(always)]
fn shrink_kernel<const N: usize>(src: &Image, dst: &mut Image) {
    let dh = (src.h + 5) >> 1;
    dst.reset(src.w, dh, false);
    let dstride = dst.stride;

    for (y, out) in dst.data[..dstride * dh].chunks_exact_mut(dstride).enumerate() {
        let r = |k: isize| src.row(2 * y as isize + k);
        let (p1p, p1n, z0p, z0n, n1p, n1n) = (r(-4), r(-3), r(-2), r(-1), r(0), r(1));

        for x in (0..src.stride).step_by(N) {
            let l = |row| load::<N>(row, x).cast::<i32>();
            let (p1p, p1n, z0p, z0n, n1p, n1n) = (l(p1p), l(p1n), l(z0p), l(z0n), l(n1p), l(n1n));
            let mut v = (p1p + p1n + n1p + n1n) >> 1;
            v = (v + z0p + z0n) >> 1;
            v = (v + p1n + n1p) >> 1;
            v = (v + z0p + z0n + Simd::splat(2)) >> 2;
            v.cast::<i16>().copy_to_slice(&mut out[x..x + N]);
        }
    }
}

#[inline(always)]
fn expand_kernel<const N: usize>(src: &Image, dst: &mut Image) {
    let dh = 2 * src.h + 4;
    dst.reset(src.w, dh, false);
    let stride = dst.stride;

    for k in 0..src.h + 2 {
        let r = |d: isize| src.row(k as isize + d);
        let (p1, z0, n1) = (r(-2), r(-1), r(0));
        let (even, odd) = dst.data[2 * k * stride..][..2 * stride].split_at_mut(stride);

        for x in (0..src.stride).step_by(N) {
            let l = |row| load::<N>(row, x).cast::<u16>();
            let (p1, z0, n1) = (l(p1), l(z0), l(n1));
            let one = Simd::splat(1);
            let r = (((p1 + n1) >> 1) + z0) >> 1;
            let rp = (((r + p1) >> 1) + z0 + one) >> 1;
            let rn = (((r + n1) >> 1) + z0 + one) >> 1;
            rp.cast::<i16>().copy_to_slice(&mut even[x..x + N]);
            rn.cast::<i16>().copy_to_slice(&mut odd[x..x + N]);
        }
    }
}

#[inline(always)]
fn blur_kernel<const N: usize>(src: &Image, dst: &mut Image, m: &Method, zero: &[i16]) {
    let n = m.radius;
    let dh = src.h + 2 * n;
    dst.reset(src.w, dh, false);
    let dstride = dst.stride;
    let coeff = m.coeff.map(|c| Simd::<i32, N>::splat(c as i32));
    let zero_row = &zero[..src.stride];
    let row = |y: isize| src.row(y).unwrap_or(zero_row).as_chunks::<N>().0;

    for (y, out) in dst.data[..dstride * dh].chunks_exact_mut(dstride).enumerate() {
        let y = y as isize - n as isize;
        let center = row(y);
        let taps: [_; 8] = std::array::from_fn(|i| (row(y - 1 - i as isize), row(y + 1 + i as isize)));
        let taps = &taps[..n];
        let coeff = &coeff[..n];

        for (x, (c, out)) in center.iter().zip(out.as_chunks_mut::<N>().0).enumerate() {
            let c = Simd::from_array(*c);
            let mut acc = Simd::<i32, N>::splat(0x8000);

            for (p, (a, b)) in coeff.iter().zip(taps).rev() {
                let a = (Simd::from_array(a[x]) - c).cast::<i32>();
                let b = (Simd::from_array(b[x]) - c).cast::<i32>();
                acc += (a + b) * p;
            }

            *out = (c + (acc >> 16).cast::<i16>()).to_array();
        }
    }
}

#[inline(always)]
fn to_i16_kernel<const N: usize>(src: &[u8], ss: usize, dst: &mut [i16], ds: usize, w: usize, h: usize) {
    let one = Simd::<u16, N>::splat(1);
    for y in 0..h {
        let s = &src[y * ss..][..w];
        let d = &mut dst[y * ds..][..ds];
        let mut x = 0;
        while x + N <= w {
            let v = Simd::<u8, N>::from_slice(&s[x..]).cast::<u16>();
            ((((v << 7) | (v >> 1)) + one) >> 1).cast::<i16>().copy_to_slice(&mut d[x..x + N]);
            x += N;
        }
        for x in x..w {
            let v = s[x] as u16;
            d[x] = ((((v << 7) | (v >> 1)) + 1) >> 1) as i16;
        }
        d[w..].fill(0);
    }
}

#[inline(always)]
fn to_u8_kernel<const N: usize>(src: &[i16], ss: usize, dst: &mut [u8], ds: usize, w: usize, h: usize) {
    let zero = Simd::<i16, N>::splat(0);
    let max = Simd::<i16, N>::splat(0x4000);
    let dither_even = Simd::<u16, N>::from_array(std::array::from_fn(|i| if i & 1 == 0 { 8 } else { 40 }));
    let dither_odd = Simd::<u16, N>::from_array(std::array::from_fn(|i| if i & 1 == 0 { 56 } else { 24 }));

    for y in 0..h {
        let s = &src[y * ss..][..w];
        let d = &mut dst[y * ds..][..w];
        let dither = if y & 1 == 0 { dither_even } else { dither_odd };
        let mut x = 0;
        while x + N <= w {
            let v = Simd::<i16, N>::from_slice(&s[x..]).simd_clamp(zero, max).cast::<u16>();
            ((v - (v >> 8) + dither) >> 6).cast::<u8>().copy_to_slice(&mut d[x..x + N]);
            x += N;
        }
        for x in x..w {
            let dither = match (y & 1, x & 1) {
                (0, 0) => 8,
                (0, _) => 40,
                (_, 0) => 56,
                _ => 24,
            };
            let v = s[x].clamp(0, 0x4000) as u16;
            d[x] = ((v - (v >> 8) + dither) >> 6) as u8;
        }
    }
}

dispatch!(fn transpose(src: &Image, dst: &mut Image) = transpose_kernel::<8, 16>);
dispatch!(fn shrink(src: &Image, dst: &mut Image) = shrink_kernel::<8, 16>);
dispatch!(fn expand(src: &Image, dst: &mut Image) = expand_kernel::<8, 16>);
dispatch!(fn blur(src: &Image, dst: &mut Image, m: &Method, zero: &[i16]) = blur_kernel::<8, 16>);
dispatch!(fn to_i16(src: &[u8], ss: usize, dst: &mut [i16], ds: usize, w: usize, h: usize) = to_i16_kernel::<8, 16>);
dispatch!(fn to_u8(src: &[i16], ss: usize, dst: &mut [u8], ds: usize, w: usize, h: usize) = to_u8_kernel::<8, 16>);

/// How far apart, across and down, masks can start and still blur alike: the cascade's steps,
/// and the dither's.
pub(crate) fn grid(r2x: f64, r2y: f64) -> (i32, i32) {
    let step = |r2: f64| if r2 > 0.001 { 1 << method(r2).level.max(1) } else { 2 };
    (step(r2x), step(r2y))
}

/// Gaussian blur with variances `r2x` and `r2y`; the mask grows to hold it.
pub(crate) fn gaussian(bm: &mut Bitmap, r2x: f64, r2y: f64, scratch: &mut Scratch) {
    if bm.is_empty() {
        return;
    }

    let mx = method(r2x);
    let my = if r2y == r2x { mx.clone() } else { method(r2y) };

    let img = &mut scratch.img;
    let tmp = &mut scratch.tmp;
    img.reset(bm.w as usize, bm.h as usize, false);

    to_i16(&bm.data, bm.stride, &mut img.data, img.stride, img.w, img.h);

    for _ in 0..my.level {
        shrink(img, tmp);
        std::mem::swap(img, tmp);
    }

    transpose(img, tmp);
    std::mem::swap(img, tmp);

    for _ in 0..mx.level {
        shrink(img, tmp);
        std::mem::swap(img, tmp);
    }

    let max_stride = img.stride.max((img.h + 2 * mx.radius).div_ceil(32) * 32);
    if scratch.zero.len() < max_stride {
        scratch.zero.resize(max_stride, 0);
    }

    blur(img, tmp, &mx, &scratch.zero);
    std::mem::swap(img, tmp);

    for _ in 0..mx.level {
        expand(img, tmp);
        std::mem::swap(img, tmp);
    }

    transpose(img, tmp);
    std::mem::swap(img, tmp);

    if scratch.zero.len() < img.stride {
        scratch.zero.resize(img.stride, 0);
    }
    blur(img, tmp, &my, &scratch.zero);
    std::mem::swap(img, tmp);

    for _ in 0..my.level {
        expand(img, tmp);
        std::mem::swap(img, tmp);
    }

    let (w, h) = (img.w, img.h);
    bm.left -= ((mx.radius as i32 + 4) << mx.level) - 4;
    bm.top -= ((my.radius as i32 + 4) << my.level) - 4;
    bm.w = w as i32;
    bm.h = h as i32;
    bm.stride = stride_for(bm.w);
    bm.data = vec![0; bm.stride * h];

    to_u8(&img.data, img.stride, &mut bm.data, bm.stride, w, h);
}

/// `\be`, `passes` times, on a mask already padded for it.
pub(crate) fn be(bm: &mut Bitmap, passes: i32, scratch: &mut Scratch) {
    if passes <= 0 || bm.is_empty() {
        return;
    }

    let (w, h, stride) = (bm.w as usize, bm.h as usize, bm.stride);
    let data = &mut bm.data;

    if passes > 1 {
        // Repeated passes work at 0..64, so rounding doesn't wear the mask away.
        for row in data.chunks_exact_mut(stride) {
            for p in &mut row[..w] {
                *p = ((*p >> 1) + 1) >> 1;
            }
        }

        for _ in 1..passes {
            box_blur(data, stride, w, h, scratch);
        }

        for row in data.chunks_exact_mut(stride) {
            for p in &mut row[..w] {
                *p = (((*p as u16) << 2) - (*p > 32) as u16) as u8;
            }
        }
    }

    box_blur(data, stride, w, h, scratch);
}

#[inline(always)]
fn box_sums<const N: usize>(src: Option<&[u8]>, line: &mut [u16], out: &mut [u16]) {
    let Some(src) = src else {
        out.fill(0);
        return;
    };

    let w = src.len();
    let mut x = 0;
    while x + N <= w {
        Simd::<u8, N>::from_slice(&src[x..]).cast::<u16>().copy_to_slice(&mut line[1 + x..1 + x + N]);
        x += N;
    }
    for x in x..w {
        line[1 + x] = src[x] as u16;
    }
    line[1 + w..].fill(0);

    for x in (0..out.len()).step_by(N) {
        let a = Simd::<u16, N>::from_slice(&line[x..]);
        let b = Simd::<u16, N>::from_slice(&line[x + 1..]);
        let c = Simd::<u16, N>::from_slice(&line[x + 2..]);
        (a + b + b + c).copy_to_slice(&mut out[x..x + N]);
    }
}

#[inline(always)]
fn box_kernel<const N: usize>(data: &mut [u8], stride: usize, w: usize, h: usize, scratch: &mut Scratch) {
    let padded = w.div_ceil(N) * N;
    if scratch.line.len() < padded + 2 {
        scratch.line.resize(padded + 2, 0);
    }
    let line = &mut scratch.line[..padded + 2];
    line[0] = 0;

    for s in &mut scratch.sums {
        if s.len() < padded {
            s.resize(padded, 0);
        }
    }
    scratch.sums[0][..padded].fill(0);

    box_sums::<N>((0 < h).then(|| &data[..w]), line, &mut scratch.sums[1][..padded]);
    box_sums::<N>((1 < h).then(|| &data[stride..stride + w]), line, &mut scratch.sums[2][..padded]);

    for y in 0..h {
        let (above, mid, below) = (&scratch.sums[0][..padded], &scratch.sums[1][..padded], &scratch.sums[2][..padded]);
        let out = &mut data[y * stride..][..w];
        let mut x = 0;

        while x + N <= w {
            let a = Simd::<u16, N>::from_slice(&above[x..]);
            let b = Simd::<u16, N>::from_slice(&mid[x..]);
            let c = Simd::<u16, N>::from_slice(&below[x..]);
            ((a + b + b + c) >> 4).cast::<u8>().copy_to_slice(&mut out[x..x + N]);
            x += N;
        }

        for x in x..w {
            out[x] = ((above[x] + 2 * mid[x] + below[x]) >> 4) as u8;
        }

        scratch.sums.rotate_left(1);
        let next = (y + 2 < h).then(|| &data[(y + 2) * stride..][..w]);
        box_sums::<N>(next, line, &mut scratch.sums[2][..padded]);
    }
}

dispatch!(fn box_blur(data: &mut [u8], stride: usize, w: usize, h: usize, scratch: &mut Scratch) = box_kernel::<8, 16>);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transposes() {
        for (w, h) in [(1, 1), (7, 9), (8, 8), (33, 17), (70, 41)] {
            let mut img = Image::new(w, h);

            for y in 0..h {
                for x in 0..w {
                    img.data[y * img.stride + x] = (y * 1000 + x) as i16;
                }
            }

            let mut t = Image { w: 0, h: 0, stride: 0, data: Vec::new() };
            transpose(&img, &mut t);
            assert_eq!((t.w, t.h), (h, w));

            for y in 0..w {
                for x in 0..t.stride {
                    let want = if x < h { (x * 1000 + y) as i16 } else { 0 };
                    assert_eq!(t.data[y * t.stride + x], want, "{w}×{h} at {x}, {y}");
                }
            }
        }
    }

    fn dot() -> Bitmap {
        let mut b = Bitmap::new(0, 0, 9, 9);
        b.data[4 * b.stride + 4] = 255;
        b
    }

    #[test]
    fn be_spreads_a_dot() {
        let mut b = dot();
        be(&mut b, 1, &mut Scratch::default());
        let px = |x: usize, y: usize| b.data[y * b.stride + x];
        assert_eq!(px(4, 4), (255 * 4 / 16) as u8);
        assert_eq!(px(3, 4), (255 * 2 / 16) as u8);
        assert_eq!(px(3, 3), (255 / 16) as u8);
        assert_eq!(px(2, 2), 0);
    }

    #[test]
    fn repeated_be_keeps_full_coverage() {
        let mut b = Bitmap::new(0, 0, 16, 16);
        b.data.fill(255);
        be(&mut b, 3, &mut Scratch::default());
        assert_eq!(b.data[8 * b.stride + 8], 255);
    }

    #[test]
    fn gaussian_keeps_the_mass() {
        let mut scratch = Scratch::default();
        for r2 in [0.3, 4.0, 40.0, 400.0] {
            let mut b = Bitmap::new(0, 0, 32, 32);

            for y in 8..24 {
                b.data[y * b.stride + 8..y * b.stride + 24].fill(255);
            }

            let before: u32 = b.data.iter().map(|&v| v as u32).sum();
            gaussian(&mut b, r2, r2, &mut scratch);
            let after: u32 = b.data.iter().map(|&v| v as u32).sum();
            let ratio = after as f64 / before as f64;
            assert!((ratio - 1.0).abs() < 0.02, "r2 {r2}: {ratio}");
            assert!(b.left < 0 && b.top < 0);
        }
    }
}
