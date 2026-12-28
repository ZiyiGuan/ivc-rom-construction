//! Batched radix-2 coset FFTs over Goldilocks on canonical words (gl.rs).
//!
//! The data is a row-major matrix: each of the `len` rows holds `lanes`
//! words that share one butterfly and one twiddle. A raw coset is the h
//! blocks of the committed matrix side by side, so row k is exactly the
//! payload of leaf k; a switched polynomial is its four extension
//! coefficients side by side. Coset shift powers and twiddles are computed
//! once per call instead of once per block, the input is loaded in
//! bit-reversed order while it is transposed, and the decimation-in-time
//! stages then leave the evaluations in natural order. The first stages run
//! on cache-sized tiles of rows. Rows and stages are split across Rayon
//! workers. The result is f(s w^k) for k < len, exactly as arkworks'
//! Radix2EvaluationDomain::get_coset(s).fft_in_place, which the tests keep
//! as the reference.
// With the avx512 feature:
// On a CPU with AVX-512 the transforms of one, four or a multiple of eight
// lanes run on the packed kernels of simd.rs (coset_rows_packed): the same
// butterflies in another order, with canonical words at every stage.
#[cfg(feature = "avx512")]
use crate::field::E;
use crate::gl;
#[cfg(feature = "avx512")]
use crate::simd::{self, Packed};
use crate::{lg, rootof};
use rayon::prelude::*;

/// Rows per tile for the early stages: 256 KiB of words.
const TILE_WORDS: usize = 1 << 15;
/// Butterfly rows per parallel task in the late stages.
const TASK_ROWS: usize = 256;

#[inline(always)]
pub(crate) fn reverse(i: usize, bits: usize) -> usize {
    if bits == 0 {
        0
    } else {
        i.reverse_bits() >> (usize::BITS as usize - bits)
    }
}

#[cfg(feature = "avx512")]
/// The words of twiddles(len): len/2, or len with the packed kernels.
pub(crate) fn twiddle_words(len: usize) -> usize {
    assert!(len.is_power_of_two());
    if simd::kernels().is_some() {
        len
    } else {
        (len / 2).max(1)
    }
}

#[cfg(not(feature = "avx512"))]
/// w^k for k < len/2, with w = rootof(len).
pub(crate) fn twiddles(len: usize) -> Vec<u64> {
    assert!(len.is_power_of_two());
    let half = (len / 2).max(1);
    let w = rootof(len);
    let mut t = Vec::with_capacity(half);
    let mut x = 1u64;
    for _ in 0..half {
        t.push(x);
        x = gl::mul(x, w);
    }
    t
}
#[cfg(feature = "avx512")]
/// w^k for k < len/2, with w = rootof(len). With the packed kernels these
/// are the upper half of a table for every stage: word h + j is
/// rootof(2 h)^j for j < h and h = 1, 2, 4, .., len/2.
pub(crate) fn twiddles(len: usize) -> Vec<u64> {
    twiddle_table(len, twiddle_words(len))
}
#[cfg(feature = "avx512")]
fn twiddle_table(len: usize, words: usize) -> Vec<u64> {
    let mut t = vec![1u64; words];
    let half = (len / 2).max(1);
    let below = t.len() - half;
    let w = rootof(len);
    let mut x = 1u64;
    for y in &mut t[below..] {
        *y = x;
        x = gl::mul(x, w);
    }
    for i in (1..below).rev() {
        t[i] = t[2 * i];
    }
    t
}

#[inline(always)]
fn butterflies(lo: &mut [u64], hi: &mut [u64], lanes: usize, tw: &[u64], first: usize, step: usize) {
    if lanes == 1 {
        // One word per row (the replay prover's raw blocks): index
        // directly instead of iterating one-word chunks.
        for (j, (x, y)) in lo.iter_mut().zip(hi.iter_mut()).enumerate() {
            let k = (first + j) * step;
            let u = *x;
            let v = if k == 0 { *y } else { gl::mul(*y, tw[k]) };
            *x = gl::add(u, v);
            *y = gl::sub(u, v);
        }
        return;
    }
    for (j, (a, b)) in lo
        .chunks_exact_mut(lanes)
        .zip(hi.chunks_exact_mut(lanes))
        .enumerate()
    {
        let k = (first + j) * step;
        if k == 0 {
            for (x, y) in a.iter_mut().zip(b.iter_mut()) {
                let (u, v) = (*x, *y);
                *x = gl::add(u, v);
                *y = gl::sub(u, v);
            }
        } else {
            let w = tw[k];
            for (x, y) in a.iter_mut().zip(b.iter_mut()) {
                let u = *x;
                let v = gl::mul(*y, w);
                *x = gl::add(u, v);
                *y = gl::sub(u, v);
            }
        }
    }
}

/// In-place decimation-in-time FFT of the row-major matrix `data` (len rows
/// of `lanes` words, rows in bit-reversed order) into natural order. `tw`
/// holds twiddles(len).
pub(crate) fn dit_rows(data: &mut [u64], lanes: usize, tw: &[u64]) {
    let len = data.len() / lanes;
    assert_eq!(data.len(), len * lanes);
    assert!(len.is_power_of_two() && tw.len() == (len / 2).max(1));
    if len == 1 {
        return;
    }
    if lanes == 1 {
        return dit_one(data, tw);
    }
    // Early stages inside tiles of rows.
    let tile = (TILE_WORDS / lanes).next_power_of_two().clamp(2, len);
    data.par_chunks_exact_mut(tile * lanes).for_each(|t| {
        let mut half = 1;
        while half < tile {
            let step = len / (2 * half);
            for block in t.chunks_exact_mut(2 * half * lanes) {
                let (lo, hi) = block.split_at_mut(half * lanes);
                butterflies(lo, hi, lanes, tw, 0, step);
            }
            half *= 2;
        }
    });
    // Late stages across tiles, split into tasks of TASK_ROWS butterflies.
    let mut half = tile;
    while half < len {
        let step = len / (2 * half);
        let task = TASK_ROWS.min(half);
        data.par_chunks_exact_mut(2 * half * lanes).for_each(|block| {
            let (lo, hi) = block.split_at_mut(half * lanes);
            lo.par_chunks_mut(task * lanes)
                .zip(hi.par_chunks_mut(task * lanes))
                .enumerate()
                .for_each(|(i, (a, b))| butterflies(a, b, lanes, tw, i * task, step));
        });
        half *= 2;
    }
}

// One butterfly stage of half-size `half` on a slice of whole blocks.
#[inline(always)]
fn stage_one(t: &mut [u64], half: usize, step: usize, tw: &[u64]) {
    if half == 1 {
        for p in t.chunks_exact_mut(2) {
            let (u, v) = (p[0], p[1]);
            p[0] = gl::add(u, v);
            p[1] = gl::sub(u, v);
        }
        return;
    }
    for block in t.chunks_exact_mut(2 * half) {
        let (lo, hi) = block.split_at_mut(half);
        let (u, v) = (lo[0], hi[0]);
        lo[0] = gl::add(u, v);
        hi[0] = gl::sub(u, v);
        for j in 1..half {
            let u = lo[j];
            let v = gl::mul(hi[j], tw[j * step]);
            lo[j] = gl::add(u, v);
            hi[j] = gl::sub(u, v);
        }
    }
}

// dit_rows for one lane: the same butterflies, with plain indexing.
fn dit_one(data: &mut [u64], tw: &[u64]) {
    let len = data.len();
    let tile = TILE_WORDS.min(len);
    data.par_chunks_exact_mut(tile).for_each(|t| {
        let mut half = 1;
        while half < tile {
            stage_one(t, half, len / (2 * half), tw);
            half *= 2;
        }
    });
    let mut half = tile;
    while half < len {
        let step = len / (2 * half);
        let task = TASK_ROWS.min(half);
        data.par_chunks_exact_mut(2 * half).for_each(|block| {
            let (lo, hi) = block.split_at_mut(half);
            lo.par_chunks_mut(task)
                .zip(hi.par_chunks_mut(task))
                .enumerate()
                .for_each(|(i, (a, b))| butterflies(a, b, 1, tw, i * task, step));
        });
        half *= 2;
    }
}

#[cfg(feature = "avx512")]
/// The coefficients of the polynomials of one transform.
pub(crate) trait Coeffs: Sync {
    /// Write coefficients i..i + K of lane c to out[c], as canonical words.
    fn read<const K: usize>(&self, i: usize, out: &mut [[u64; K]]);
}
#[cfg(feature = "avx512")]
/// Lane c is the c-th block of `len` words.
pub(crate) struct Blocks<'a> {
    pub words: &'a [u64],
    pub len: usize,
}
#[cfg(feature = "avx512")]
impl Coeffs for Blocks<'_> {
    #[inline]
    fn read<const K: usize>(&self, i: usize, out: &mut [[u64; K]]) {
        for (y, block) in out.iter_mut().zip(self.words.chunks_exact(self.len)) {
            y.copy_from_slice(&block[i..i + K]);
        }
    }
}
#[cfg(feature = "avx512")]
/// Extension coefficients: one lane per coordinate.
impl Coeffs for [E] {
    #[inline]
    fn read<const K: usize>(&self, i: usize, out: &mut [[u64; K]]) {
        for (k, e) in self[i..i + K].iter().enumerate() {
            for (y, x) in out.iter_mut().zip(e.coeffs()) {
                y[k] = x;
            }
        }
    }
}

#[cfg(not(feature = "avx512"))]
/// Evaluations of `lanes` polynomials of length len on the coset s<w>,
/// w = rootof(len), as a row-major [len][lanes] matrix in natural order.
/// `load(i, row)` writes coefficient i of every lane into row (canonical
/// words). `tw` holds twiddles(len).
pub(crate) fn coset_rows(
    len: usize,
    lanes: usize,
    s: u64,
    tw: &[u64],
    load: impl Fn(usize, &mut [u64]) + Sync,
) -> Vec<u64> {
    assert!(len.is_power_of_two() && lanes > 0);
    let bits = lg(len);
    let mut data = vec![0u64; len * lanes];
    // Coefficient i goes to row rev(i). Split i by its residue c modulo
    // classes = 2^tau: the rows of class c form the contiguous range
    // rev_tau(c) * len/classes + rev_(bits-tau)(m) for i = c + classes*m,
    // so the classes fill disjoint slices in parallel.
    let classes = len.min(64);
    let tau = lg(classes);
    let per = len / classes;
    let stride = gl_pow(s, classes);
    data.par_chunks_exact_mut(per * lanes)
        .enumerate()
        .for_each(|(q, slice)| {
            let c = reverse(q, tau);
            let mut p = gl_pow(s, c);
            for m in 0..per {
                let row = reverse(m, bits - tau);
                let row = &mut slice[row * lanes..(row + 1) * lanes];
                load(c + classes * m, row);
                // The kernels assume canonical words.
                debug_assert!(row.iter().all(|&x| x < gl::P), "non-canonical coefficient");
                if p != 1 {
                    for x in row.iter_mut() {
                        *x = gl::mul(*x, p);
                    }
                }
                p = gl::mul(p, stride);
            }
        });
    dit_rows(&mut data, lanes, tw);
    data
}

#[cfg(feature = "avx512")]
/// Evaluations of `lanes` polynomials of length len on the coset s<w>,
/// w = rootof(len), as a row-major [len][lanes] matrix in natural order.
/// `tw` holds twiddles(len).
pub(crate) fn coset_rows(
    len: usize,
    lanes: usize,
    s: u64,
    tw: &[u64],
    coeffs: &(impl Coeffs + ?Sized),
) -> Vec<u64> {
    let mut data = vec![];
    coset_rows_into(&mut data, len, lanes, s, tw, coeffs);
    data
}
#[cfg(feature = "avx512")]
/// coset_rows into a matrix that may have been used before. Reusing one
/// saves the page faults of a fresh allocation.
pub(crate) fn coset_rows_into(
    data: &mut Vec<u64>,
    len: usize,
    lanes: usize,
    s: u64,
    tw: &[u64],
    coeffs: &(impl Coeffs + ?Sized),
) {
    assert!(len.is_power_of_two() && lanes > 0);
    if data.len() != len * lanes {
        *data = vec![0u64; len * lanes];
    }
    if let (Some(k), Some(tile)) = (simd::kernels(), packed_tile(len, lanes)) {
        coset_rows_packed(k, data, tile, lanes, s, tw, coeffs)
    } else {
        coset_rows_scalar(data, lanes, s, &tw[tw.len() - (len / 2).max(1)..], coeffs)
    }
}

#[cfg(feature = "avx512")]
/// coset_rows into data on the scalar kernels. tw holds w^k for k < len/2.
fn coset_rows_scalar(data: &mut [u64], lanes: usize, s: u64, tw: &[u64], coeffs: &(impl Coeffs + ?Sized)) {
    let len = data.len() / lanes;
    let bits = lg(len);
    // Coefficient i goes to row rev(i). Split i by its residue c modulo
    // classes = 2^tau: the rows of class c form the contiguous range
    // rev_tau(c) * len/classes + rev_(bits-tau)(m) for i = c + classes*m,
    // so the classes fill disjoint slices in parallel.
    let classes = len.min(64);
    let tau = lg(classes);
    let per = len / classes;
    let stride = gl_pow(s, classes);
    data.par_chunks_exact_mut(per * lanes)
        .enumerate()
        .for_each(|(q, slice)| {
            let c = reverse(q, tau);
            let mut p = gl_pow(s, c);
            for m in 0..per {
                let row = reverse(m, bits - tau);
                let row = &mut slice[row * lanes..(row + 1) * lanes];
                coeffs.read(c + classes * m, row.as_chunks_mut::<1>().0);
                // The kernels assume canonical words.
                debug_assert!(row.iter().all(|&x| x < gl::P), "non-canonical coefficient");
                if p != 1 {
                    for x in row.iter_mut() {
                        *x = gl::mul(*x, p);
                    }
                }
                p = gl::mul(p, stride);
            }
        });
    dit_rows(data, lanes, tw);
}

#[cfg(feature = "avx512")]
/// Rows per tile of the packed transform, or None if this size has none.
/// Eight tiles are loaded together, 1 MiB for the usual tile of 2^14 words.
/// A tile twice as large saves a pass over the whole matrix when that pass
/// would have a single stage.
fn packed_tile(len: usize, lanes: usize) -> Option<usize> {
    const WORDS: usize = 1 << 14;
    let least = match lanes {
        1 => 64,
        4 => 16,
        _ if lanes % 8 == 0 => 8,
        _ => return None,
    };
    if len < 8 * least {
        return None;
    }
    let tile = (WORDS / lanes).next_power_of_two().clamp(least, len / 8);
    if lg(len / tile) % 3 == 1 && len >= 16 * tile {
        Some(2 * tile)
    } else {
        Some(tile)
    }
}

#[cfg(feature = "avx512")]
/// coset_rows on the packed kernels.
///
/// The rows of the first tile stages are loaded in bit-reversed order, as
/// in coset_rows, but eight consecutive coefficients at a time: they belong
/// to eight tiles, so every cache line of the input is read once. The
/// remaining stages run three at a time on eight rows at equal distance,
/// one pass over the matrix for three stages.
fn coset_rows_packed<K: Packed>(
    k: K,
    data: &mut [u64],
    tile: usize,
    lanes: usize,
    s: u64,
    tw: &[u64],
    coeffs: &(impl Coeffs + ?Sized),
) {
    let len = data.len() / lanes;
    assert_eq!(tw.len(), len);
    // Coefficient 8 a + e + tiles m, for e < 8 and 8 a < tiles, goes to row
    // rev(m) of tile rev(8 a + e) = groups rev(e) + rev(a).
    let tiles = len / tile;
    let groups = tiles / 8;
    let step = gl_pow(s, tiles);
    let mut parts: Vec<_> = data.chunks_exact_mut(tile * lanes).map(Some).collect();
    let work: Vec<[&mut [u64]; 8]> = (0..groups)
        .map(|a| std::array::from_fn(|e| parts[groups * reverse(e, 3) + reverse(a, lg(groups))].take().unwrap()))
        .collect();
    work.into_par_iter().enumerate().for_each(|(a, mut group)| {
        let mut p = gl_pow(s, 8 * a);
        let mut powers = [0u64; 8];
        for x in &mut powers {
            *x = p;
            p = gl::mul(p, s);
        }
        // One step m per call, or 64 steps of a single lane.
        let steps = if lanes == 1 { 64 } else { 1 };
        let mut buf = vec![[0u64; 8]; lanes * steps];
        for m in (0..tile).step_by(steps) {
            for (i, buf) in buf.chunks_exact_mut(lanes).enumerate() {
                coeffs.read(8 * a + tiles * (m + i), buf);
            }
            debug_assert!(buf.as_flattened().iter().all(|&x| x < gl::P), "non-canonical coefficient");
            if lanes == 1 {
                k.fft_load_one(&buf, m, &mut powers, step, &mut group);
            } else {
                let at = reverse(m, lg(tile)) * lanes;
                k.fft_load(&buf, &mut powers, step, group.each_mut().map(|t| &mut t[at..at + lanes]));
            }
        }
        for t in group {
            k.fft_tile(t, lanes, tw);
        }
    });
    let mut h = tile;
    while h < len {
        let n = simd::fft_radix(len / h);
        match n {
            8 => packed_pass::<K, 8>(k, data, lanes, tw, h),
            4 => packed_pass::<K, 4>(k, data, lanes, tw, h),
            _ => packed_pass::<K, 2>(k, data, lanes, tw, h),
        }
        h *= n;
    }
}

#[cfg(feature = "avx512")]
/// The lg N stages from half-size h rows on, in tasks of a few rows from
/// each of the N parts of a block.
fn packed_pass<K: Packed, const N: usize>(k: K, data: &mut [u64], lanes: usize, tw: &[u64], h: usize) {
    let rows = (TILE_WORDS / (N * lanes)).next_power_of_two().clamp(8, h);
    data.par_chunks_exact_mut(N * h * lanes).for_each(|block| {
        let mut parts: Vec<_> = block
            .chunks_exact_mut(h * lanes)
            .map(|part| part.chunks_exact_mut(rows * lanes))
            .collect();
        let tasks: Vec<[&mut [u64]; N]> = (0..h / rows)
            .map(|_| std::array::from_fn(|i| parts[i].next().unwrap()))
            .collect();
        tasks
            .into_par_iter()
            .enumerate()
            .for_each(|(i, parts)| k.fft_pass(parts, lanes, tw, h, i * rows));
    });
}

#[cfg(feature = "avx512")]
/// y[i] += c x[i], for canonical y.
pub(crate) fn add_scaled(y: &mut [u64], x: &[u64], c: u64) {
    if let Some(k) = simd::kernels() {
        k.add_scaled(y, x, c);
    } else {
        for (y, &x) in y.iter_mut().zip(x) {
            *y = gl::add(*y, gl::mul(c, x));
        }
    }
}

fn gl_pow(mut x: u64, mut n: usize) -> u64 {
    let mut y = 1u64;
    while n > 0 {
        if n & 1 == 1 {
            y = gl::mul(y, x);
        }
        x = gl::mul(x, x);
        n >>= 1;
    }
    y
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::{word, Base};
    use crate::{power, E, MOD};
    use ark_poly::{EvaluationDomain, Radix2EvaluationDomain};

    #[cfg(feature = "avx512")]
    // The packed transform against the scalar one, for every size that the
    // packed driver takes up to 2^12 and every size of the SHA-256 profiles.
    #[test]
    fn packed_cosets_match_scalar() {
        let Some(k) = simd::test_kernels() else {
            eprintln!("no AVX-512F and IFMA on this CPU");
            return;
        };
        let mut sizes = vec![];
        for lanes in [1usize, 4, 8, 16, 24, 32, 64, 128] {
            for bits in 0..=12 {
                sizes.push((1usize << bits, lanes));
            }
        }
        // (lg length, lanes) of the raw and switched cosets above 2^12 at
        // every chain length, stored and replayed, and a few others.
        for (bits, lanes) in [
            (13, 4),
            (14, 4),
            (14, 8),
            (14, 16),
            (14, 32),
            (14, 64),
            (14, 128),
            (15, 1),
            (15, 4),
            (16, 1),
            (16, 4),
            (17, 1),
            (17, 4),
            (17, 8),
            (18, 4),
            (18, 16),
            (18, 32),
            (19, 4),
            (19, 32),
            (20, 1),
        ] {
            sizes.push((1 << bits, lanes));
        }
        let mut seed = 0x33_8421u64;
        let mut packed = 0;
        for (len, lanes) in sizes {
            let Some(tile) = packed_tile(len, lanes) else {
                // Small transforms stay scalar.
                assert!(len * lanes.min(8) < 512, "len {len} lanes {lanes}");
                continue;
            };
            assert!(tile * 8 <= len && tile * lanes >= 64);
            packed += 1;
            let words: Vec<u64> = (0..len * lanes)
                .map(|i| {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    match seed % 8 {
                        0 => seed >> 8 & 15,
                        1 => MOD - 1 - (seed >> 8 & 15),
                        2 => [0, 1, MOD - 1, (1 << 32) - 1, 1 << 32, 1 << 63][i % 6],
                        _ => seed % MOD,
                    }
                })
                .collect();
            let table = twiddle_table(len, len);
            let coeffs = Blocks { words: &words, len };
            let shifts = [power(rootof(len * 16), 11), rootof(len * 16), 1];
            for &s in &shifts[..if len > 1 << 14 { 1 } else { 3 }] {
                let mut want = vec![0; len * lanes];
                coset_rows_scalar(&mut want, lanes, s, &table[len / 2..], &coeffs);
                // The matrix is reused: its old content must not matter.
                let mut got = vec![u64::MAX; len * lanes];
                coset_rows_packed(k, &mut got, tile, lanes, s, &table, &coeffs);
                assert!(got == want, "len {len} lanes {lanes} shift {s}");
            }
            if lanes == crate::field::DEG && len <= 1 << 16 {
                let f: Vec<E> = (0..len)
                    .map(|i| E::from_coeffs(std::array::from_fn(|c| words[c * len + i])))
                    .collect();
                let mut want = vec![0; len * lanes];
                coset_rows_scalar(&mut want, lanes, shifts[1], &table[len / 2..], &f[..]);
                let mut got = vec![0; len * lanes];
                coset_rows_packed(k, &mut got, tile, lanes, shifts[1], &table, &f[..]);
                assert!(got == want, "extension len {len}");
            }
        }
        assert!(packed > 40);
    }

    #[cfg(feature = "avx512")]
    #[test]
    fn stage_twiddles() {
        for bits in 0..12 {
            let len = 1usize << bits;
            let t = twiddle_table(len, len);
            let half = twiddle_table(len, (len / 2).max(1));
            assert_eq!(t[len - (len / 2).max(1)..], half);
            let mut h = 1;
            while h < len {
                for j in 0..h {
                    assert_eq!(t[h + j], power(rootof(2 * h), j));
                }
                h *= 2;
            }
        }
    }

    #[cfg(not(feature = "avx512"))]
    #[test]
    fn coset_rows_match_arkworks() {
        let mut seed = 0x77u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            match seed % 5 {
                0 => seed % 16,
                1 => MOD - 1 - seed % 3,
                _ => seed % MOD,
            }
        };
        for (len, lanes, b) in [
            (1usize, 1usize, 4usize),
            (2, 3, 4),
            (4, 1, 8),
            (8, 4, 16),
            (64, 32, 4),
            (1024, 4, 8),
            (1 << 13, 2, 4),
            (1 << 10, 1, 4),
            (1 << 16, 1, 4),
            (1 << 15, 5, 4),
        ] {
            let coeffs: Vec<Vec<u64>> = (0..lanes).map(|_| (0..len).map(|_| next()).collect()).collect();
            let tw = twiddles(len);
            let plan = Radix2EvaluationDomain::<Base>::new(len).unwrap();
            let w = rootof(len * b);
            for t in [0usize, 1, b - 1] {
                let s = power(w, t);
                let got = coset_rows(len, lanes, s, &tw, |i, row| {
                    for (c, x) in row.iter_mut().enumerate() {
                        *x = coeffs[c][i];
                    }
                });
                let coset = plan.get_coset(Base::from(s)).unwrap();
                for (c, f) in coeffs.iter().enumerate() {
                    let mut v: Vec<Base> = f.iter().copied().map(Base::from).collect();
                    coset.fft_in_place(&mut v);
                    for k in 0..len {
                        assert_eq!(got[k * lanes + c], word(v[k]), "len {len} lanes {lanes} t {t} k {k}");
                    }
                }
                // Extension-valued coefficients, as advance_switch uses.
                if lanes == crate::field::DEG {
                    let f: Vec<E> = (0..len)
                        .map(|i| E::from_coeffs(std::array::from_fn(|c| coeffs[c][i])))
                        .collect();
                    let y = coset.fft(&f);
                    for k in 0..len {
                        assert_eq!(
                            y[k].coeffs(),
                            std::array::from_fn(|c| got[k * lanes + c]),
                            "extension len {len} t {t} k {k}"
                        );
                    }
                }
            }
        }
    }

    #[cfg(feature = "avx512")]
    #[test]
    fn coset_rows_match_arkworks() {
        let mut seed = 0x77u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            match seed % 5 {
                0 => seed % 16,
                1 => MOD - 1 - seed % 3,
                _ => seed % MOD,
            }
        };
        for (len, lanes, b) in [
            (1usize, 1usize, 4usize),
            (2, 3, 4),
            (4, 1, 8),
            (8, 4, 16),
            (64, 32, 4),
            (1024, 4, 8),
            (1 << 13, 2, 4),
            (1 << 10, 1, 4),
            (1 << 16, 1, 4),
            (1 << 15, 5, 4),
        ] {
            let coeffs: Vec<Vec<u64>> = (0..lanes).map(|_| (0..len).map(|_| next()).collect()).collect();
            let tw = twiddles(len);
            let plan = Radix2EvaluationDomain::<Base>::new(len).unwrap();
            let w = rootof(len * b);
            for t in [0usize, 1, b - 1] {
                let s = power(w, t);
                let words = coeffs.concat();
                let got = coset_rows(len, lanes, s, &tw, &Blocks { words: &words, len });
                let coset = plan.get_coset(Base::from(s)).unwrap();
                for (c, f) in coeffs.iter().enumerate() {
                    let mut v: Vec<Base> = f.iter().copied().map(Base::from).collect();
                    coset.fft_in_place(&mut v);
                    for k in 0..len {
                        assert_eq!(got[k * lanes + c], word(v[k]), "len {len} lanes {lanes} t {t} k {k}");
                    }
                }
                // Extension-valued coefficients, as advance_switch uses.
                if lanes == crate::field::DEG {
                    let f: Vec<E> = (0..len)
                        .map(|i| E::from_coeffs(std::array::from_fn(|c| coeffs[c][i])))
                        .collect();
                    let y = coset.fft(&f);
                    for k in 0..len {
                        assert_eq!(
                            y[k].coeffs(),
                            std::array::from_fn(|c| got[k * lanes + c]),
                            "extension len {len} t {t} k {k}"
                        );
                    }
                }
            }
        }
    }
}
