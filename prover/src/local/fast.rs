//! The wire sumcheck on canonical words (gl.rs), for inputs outside the
//! radix-4 table path. Every round message is an exact field sum over all
//! rows and columns, so any evaluation order gives the same bytes; the tests
//! compare messages, coins and output pairs with the arkworks schedule
//! (first_wire/finish_wire and wide.rs), which stays as the reference.
//!
//! The pass schedule is the installed one: with n rows and width W, a
//! narrow input (n W < 2^25) folds one bit from the raw rows and then
//! materializes the pair table; a wide input folds bits from raw passes
//! until at most 2^23 pairs remain. Two changes reduce the raw visits:
//! - the first two rounds of a wide input come from one pass that records,
//!   per quad of columns, the four weighted first moments and the ten
//!   weighted second moments (as in the repository's C++ moments.hpp; this
//!   is the grouped evaluation-basis pass of Dao, DeStefano, Bagad, Domb and
//!   Thaler, ePrint 2026/587, for two rounds);
//! - columns whose coefficients b and d vanish and which are zero on every
//!   row (the padding tail of a layer input) are skipped: their blocks stay
//!   (0, 0) through low-bit-first folding.
//! Rows are summed in parallel chunks; the per-row work uses delayed
//! reduction. Kernels are generic over the extension degree D and Z^D = W.
//! Inputs must be canonical words, as every layer input and committed row is.
// With the avx512 feature:
// Each pass takes the packed kernels of simd.rs, if the CPU has them, and
// then uses those instead of its scalar loop: the same sums, equal word
// for word.
use super::*;
use crate::gl::{self, Acc, AccE};
#[cfg(feature = "avx512")]
use crate::simd::{self, Columns, Fold, Kernels, MomentTmp, Packed, QuadSums, BLOCK, GROUPS, PAIRS};

/// Same thresholds as wire_prove and wide.rs.
pub(super) const WIDE: usize = 1 << 25;
pub(super) const MAX_PAIRS: usize = 1 << 23;

type X<const D: usize> = [u64; D];
type FP<const D: usize> = (X<D>, X<D>);
#[cfg(feature = "avx512")]
/// An entry of the pair table: a pair as an array, so that a row of the
/// table is also a slice of words.
type Cell<const D: usize> = [X<D>; 2];

#[cfg(feature = "avx512")]
/// The packed kernels, which are written for F_p[Z]/(Z^4 - 7).
fn packed<const D: usize, const W: u64>() -> Option<Kernels> {
    if D == 4 && W == 7 {
        simd::kernels()
    } else {
        None
    }
}
#[cfg(feature = "avx512")]
// Conversions between a generic D and the D = 4 of the packed kernels.
fn wide<const D: usize>(x: &X<D>) -> [u64; 4] {
    std::array::from_fn(|k| x[k])
}
#[cfg(feature = "avx512")]
fn narrow<const D: usize>(x: &[u64; 4]) -> X<D> {
    std::array::from_fn(|k| x[k])
}
#[cfg(feature = "avx512")]
fn cells<const D: usize>(row: &[Cell<D>]) -> &[[u64; 8]] {
    row.as_flattened().as_flattened().as_chunks().0
}
#[cfg(feature = "avx512")]
fn cells_mut<const D: usize>(row: &mut [Cell<D>]) -> &mut [[u64; 8]] {
    row.as_flattened_mut().as_flattened_mut().as_chunks_mut().0
}

/// Rows processed per parallel task.
fn row_tasks(n: usize) -> usize {
    let threads = rayon::current_num_threads().max(1);
    (n / (4 * threads)).clamp(1, 64)
}

fn sum_parts<const D: usize>(parts: Vec<FP<D>>) -> FP<D> {
    parts.iter().fold((gl::zero(), gl::zero()), |a, p| {
        (gl::eadd(&a.0, &p.0), gl::eadd(&a.1, &p.1))
    })
}

/// Columns before the zero tail: the tail has b = d = 0 and is zero on
/// every row. Without such a tail the full width is used.
fn used_prefix<const D: usize>(raw: &[u64], b: &[X<D>], d: &[X<D>]) -> usize {
    let width = b.len();
    let mut used = width;
    while used > 0 && b[used - 1] == [0; D] && d[used - 1] == [0; D] {
        used -= 1;
    }
    if used == width {
        return width;
    }
    let clean = raw
        .par_chunks_exact(width)
        .all(|row| row[used..].iter().all(|&x| x == 0));
    if clean {
        used.max(1)
    } else {
        width
    }
}

/// First round from base values (a = 1): returns (c, l).
fn first_pass<const D: usize, const W: u64>(
    raw: &[u64],
    b: &[X<D>],
    d: &[X<D>],
    w: &[X<D>],
    used: usize,
) -> FP<D> {
    let width = b.len();
    let n = w.len();
    let db: Vec<X<D>> = (0..width / 2)
        .map(|k| gl::esub(&b[2 * k + 1], &b[2 * k]))
        .collect();
    let rows = row_tasks(n);
    let pairs = used.div_ceil(2);
    let parts: Vec<FP<D>> = raw
        .par_chunks(rows * width)
        .zip(w.par_chunks(rows))
        .map(|(block, ws)| {
            let mut tc = [Acc::default(); D];
            let mut tl = [Acc::default(); D];
            for (x, wt) in block.chunks_exact(width).zip(ws) {
                let mut c = AccE::<D>::default();
                let mut l = AccE::<D>::default();
                for k in 0..pairs {
                    let (x0, x1) = (x[2 * k], x[2 * k + 1]);
                    c.mac(&b[2 * k], x0);
                    c.mac(&d[2 * k], gl::mul(x0, x0));
                    let dx = gl::sub(x1, x0);
                    l.mac(&db[k], dx);
                    l.mac(&d[2 * k + 1], gl::mul(dx, x1));
                    l.mac(&d[2 * k], gl::neg(gl::mul(dx, x0)));
                }
                let ww = gl::wrap::<D, W>(wt);
                gl::emac_wrapped(&mut tc, &c.get(), wt, &ww);
                gl::emac_wrapped(&mut tl, &l.get(), wt, &ww);
            }
            (gl::get(&tc), gl::get(&tl))
        })
        .collect();
    sum_parts(parts)
}

#[cfg(not(feature = "avx512"))]
/// Pass over raw blocks of `size` columns. Column i carries the pair
/// (a_i x_i, b_i + d_i x_i); bsum holds the row-independent block sums of b.
fn block_pass<const D: usize, const W: u64>(
    raw: &[u64],
    a: &[X<D>],
    d: &[X<D>],
    bsum: &[X<D>],
    w: &[X<D>],
    size: usize,
    used: usize,
) -> FP<D> {
    let width = a.len();
    let n = w.len();
    let rows = row_tasks(n);
    let quads = used.div_ceil(2 * size);
    let parts: Vec<FP<D>> = raw
        .par_chunks(rows * width)
        .zip(w.par_chunks(rows))
        .map(|(chunk, ws)| {
            let mut tc = [Acc::default(); D];
            let mut tl = [Acc::default(); D];
            for (x, wt) in chunk.chunks_exact(width).zip(ws) {
                let (mut cl, mut ch) = ([Acc::default(); D], [Acc::default(); D]);
                let (mut ll, mut lh) = ([Acc::default(); D], [Acc::default(); D]);
                for q in 0..quads {
                    let s0 = 2 * q * size;
                    let blk = |s: usize| {
                        let mut u = AccE::<D>::default();
                        let mut v = AccE::<D>::default();
                        for i in s..s + size {
                            u.mac(&a[i], x[i]);
                            v.mac(&d[i], x[i]);
                        }
                        (u.get(), gl::eadd(&v.get(), &bsum[s / size]))
                    };
                    let (u0, v0) = blk(s0);
                    let (u1, v1) = blk(s0 + size);
                    gl::emac(&mut cl, &mut ch, &u0, &v0);
                    gl::emac(&mut ll, &mut lh, &gl::esub(&u1, &u0), &gl::esub(&v1, &v0));
                }
                let ww = gl::wrap::<D, W>(wt);
                gl::emac_wrapped(&mut tc, &gl::split_get::<D, W>(&cl, &ch), wt, &ww);
                gl::emac_wrapped(&mut tl, &gl::split_get::<D, W>(&ll, &lh), wt, &ww);
            }
            (gl::get(&tc), gl::get(&tl))
        })
        .collect();
    sum_parts(parts)
}

#[cfg(feature = "avx512")]
/// Pass over raw blocks of `size` columns. Column i carries the pair
/// (a_i x_i, b_i + d_i x_i); bsum holds the row-independent block sums of b.
#[allow(clippy::too_many_arguments)]
fn block_pass<const D: usize, const W: u64>(
    packed: Option<Kernels>,
    raw: &[u64],
    a: &[X<D>],
    d: &[X<D>],
    bsum: &[X<D>],
    w: &[X<D>],
    size: usize,
    used: usize,
) -> FP<D> {
    let width = a.len();
    let n = w.len();
    let rows = row_tasks(n);
    let quads = used.div_ceil(2 * size);
    if let Some(k) = packed.filter(|_| width >= 8 && 2 * size <= BLOCK) {
        return block_pass_packed::<D, W>(k, raw, a, d, bsum, w, size, 2 * quads);
    }
    let parts: Vec<FP<D>> = raw
        .par_chunks(rows * width)
        .zip(w.par_chunks(rows))
        .map(|(chunk, ws)| {
            let mut tc = [Acc::default(); D];
            let mut tl = [Acc::default(); D];
            for (x, wt) in chunk.chunks_exact(width).zip(ws) {
                let (mut cl, mut ch) = ([Acc::default(); D], [Acc::default(); D]);
                let (mut ll, mut lh) = ([Acc::default(); D], [Acc::default(); D]);
                for q in 0..quads {
                    let s0 = 2 * q * size;
                    let blk = |s: usize| {
                        let mut u = AccE::<D>::default();
                        let mut v = AccE::<D>::default();
                        for i in s..s + size {
                            u.mac(&a[i], x[i]);
                            v.mac(&d[i], x[i]);
                        }
                        (u.get(), gl::eadd(&v.get(), &bsum[s / size]))
                    };
                    let (u0, v0) = blk(s0);
                    let (u1, v1) = blk(s0 + size);
                    gl::emac(&mut cl, &mut ch, &u0, &v0);
                    gl::emac(&mut ll, &mut lh, &gl::esub(&u1, &u0), &gl::esub(&v1, &v0));
                }
                let ww = gl::wrap::<D, W>(wt);
                gl::emac_wrapped(&mut tc, &gl::split_get::<D, W>(&cl, &ch), wt, &ww);
                gl::emac_wrapped(&mut tl, &gl::split_get::<D, W>(&ll, &lh), wt, &ww);
            }
            (gl::get(&tc), gl::get(&tl))
        })
        .collect();
    sum_parts(parts)
}

#[cfg(not(feature = "avx512"))]
// Moments of a quad of columns: m[0..4] = P_a = sum_t w_t x_a and
// m[4..14] = M_ab = sum_t w_t x_a x_b for a <= b, in this order.
const PAIRS: [(usize, usize); 10] = [
    (0, 0),
    (0, 1),
    (0, 2),
    (0, 3),
    (1, 1),
    (1, 2),
    (1, 3),
    (2, 2),
    (2, 3),
    (3, 3),
];

#[cfg(feature = "avx512")]
/// `blocks` rounded up so that they cover a multiple of eight columns. The
/// width is a multiple of eight, and any added block lies in the zero tail.
fn round_up(blocks: usize, size: usize) -> usize {
    (blocks * size).next_multiple_of(8) / size
}
#[cfg(feature = "avx512")]
/// block_pass on the packed kernels, for `blocks` blocks (an even number).
/// The rows of a task visit the columns in tiles of at most BLOCK, so that
/// the tile's coefficients stay in the cache.
#[allow(clippy::too_many_arguments)]
fn block_pass_packed<const D: usize, const W: u64>(
    k: Kernels,
    raw: &[u64],
    a: &[X<D>],
    d: &[X<D>],
    bsum: &[X<D>],
    w: &[X<D>],
    size: usize,
    blocks: usize,
) -> FP<D> {
    let width = a.len();
    let blocks = round_up(blocks, size);
    let cols = Columns::new(a, d, bsum, size, blocks);
    let per = BLOCK / size;
    let rows = row_tasks(w.len());
    let parts: Vec<FP<D>> = raw
        .par_chunks(rows * width)
        .zip(w.par_chunks(rows))
        .map(|(chunk, ws)| {
            let mut sums = vec![[[0u64; 4]; 2]; ws.len()];
            let mut buf = simd::CellBuffer::new();
            for first in (0..blocks).step_by(per) {
                let tile = &mut buf.cells()[..per.min(blocks - first)];
                let columns = first * size..(first + tile.len()) * size;
                for (x, sum) in chunk.chunks_exact(width).zip(&mut sums) {
                    k.block_sums(&cols, first, &x[columns.clone()], tile);
                    for (s, x) in sum.iter_mut().zip(k.round(tile)) {
                        *s = gl::eadd(s, &x);
                    }
                }
            }
            weigh_rows::<D, W>(sums, ws)
        })
        .collect();
    sum_parts(parts)
}
#[cfg(feature = "avx512")]
/// sum_j w_j (c_j, l_j) over the row sums (c_j, l_j).
fn weigh_rows<const D: usize, const W: u64>(sums: impl IntoIterator<Item = [[u64; 4]; 2]>, w: &[X<D>]) -> FP<D> {
    let (mut tc, mut tl) = ([Acc::default(); D], [Acc::default(); D]);
    for ([c, l], wt) in sums.into_iter().zip(w) {
        let ww = gl::wrap::<D, W>(wt);
        gl::emac_wrapped(&mut tc, &narrow(&c), wt, &ww);
        gl::emac_wrapped(&mut tl, &narrow(&l), wt, &ww);
    }
    (gl::get(&tc), gl::get(&tl))
}
#[cfg(not(feature = "avx512"))]
const fn mid(a: usize, b: usize) -> usize {
    let (a, b) = if a <= b { (a, b) } else { (b, a) };
    // Index of (a, b) in PAIRS.
    4 + match (a, b) {
        (0, x) => x,
        (1, x) => 3 + x,
        (2, x) => 5 + x,
        _ => 9,
    }
}

#[cfg(feature = "avx512")]
// Moments of a quad of columns: m[0..4] = P_a = sum_t w_t x_a and
// m[4..14] = M_ab = sum_t w_t x_a x_b for a <= b, in the order of PAIRS.
const fn mid(a: usize, b: usize) -> usize {
    let (a, b) = if a <= b { (a, b) } else { (b, a) };
    // Index of (a, b) in PAIRS.
    4 + match (a, b) {
        (0, x) => x,
        (1, x) => 3 + x,
        (2, x) => 5 + x,
        _ => 9,
    }
}
#[cfg(feature = "avx512")]
/// Rows per call of quad_rows.
const R: usize = 32;
#[cfg(feature = "avx512")]
/// Adds the moments of quad q over at most R rows from j0 on to acc.
fn quad_rows<const D: usize>(
    raw: &[u64],
    width: usize,
    w: &[X<D>],
    q: usize,
    j0: usize,
    rows: usize,
    vals: &mut [[u64; 14]; R],
    acc: &mut [[Acc; D]; 14],
) {
    for r in 0..rows {
        let base = (j0 + r) * width + 4 * q;
        let x = &raw[base..base + 4];
        let v = &mut vals[r];
        v[..4].copy_from_slice(x);
        for (k, &(a, b)) in PAIRS.iter().enumerate() {
            let (p, c) = (x[a], x[b]);
            v[4 + k] = if (p | c) >> 32 == 0 {
                p * c
            } else {
                gl::mul(p, c)
            };
        }
    }
    for k in 0..14 {
        let mut s = [Acc::default(); D];
        for r in 0..rows {
            let wj = &w[j0 + r];
            let m = vals[r][k];
            for c in 0..D {
                s[c].mac(wj[c], m);
            }
        }
        for c in 0..D {
            acc[k][c].merge(&s[c]);
        }
    }
}
#[cfg(not(feature = "avx512"))]
fn quad_moments<const D: usize>(raw: &[u64], width: usize, w: &[X<D>], used: usize) -> Vec<[X<D>; 14]> {
    const TQ: usize = 8;
    const R: usize = 32;
    let n = w.len();
    let quads = used.div_ceil(4);
    let mut out = vec![[gl::zero::<D>(); 14]; quads];
    out.par_chunks_mut(TQ).enumerate().for_each(|(ti, dst)| {
        let q0 = ti * TQ;
        let nq = dst.len();
        let mut acc = vec![[[Acc::default(); D]; 14]; nq];
        let mut vals = [[0u64; 14]; R];
        for j0 in (0..n).step_by(R) {
            let rows = R.min(n - j0);
            for q in 0..nq {
                for r in 0..rows {
                    let base = (j0 + r) * width + 4 * (q0 + q);
                    let x = &raw[base..base + 4];
                    let v = &mut vals[r];
                    v[..4].copy_from_slice(x);
                    for (k, &(a, b)) in PAIRS.iter().enumerate() {
                        let (p, c) = (x[a], x[b]);
                        v[4 + k] = if (p | c) >> 32 == 0 {
                            p * c
                        } else {
                            gl::mul(p, c)
                        };
                    }
                }
                for k in 0..14 {
                    let mut s = [Acc::default(); D];
                    for r in 0..rows {
                        let wj = &w[j0 + r];
                        let m = vals[r][k];
                        for c in 0..D {
                            s[c].mac(wj[c], m);
                        }
                    }
                    for c in 0..D {
                        acc[q][k][c].merge(&s[c]);
                    }
                }
            }
        }
        for q in 0..nq {
            for k in 0..14 {
                dst[q][k] = gl::get(&acc[q][k]);
            }
        }
    });
    out
}
#[cfg(feature = "avx512")]
fn quad_moments<const D: usize>(
    packed: Option<Kernels>,
    raw: &[u64],
    width: usize,
    w: &[X<D>],
    used: usize,
) -> Vec<[X<D>; 14]> {
    const TQ: usize = 8;
    if let Some(k) = packed.filter(|_| width >= 8 && width % 8 == 0) {
        return quad_moments_packed(k, raw, width, w, used);
    }
    let n = w.len();
    let quads = used.div_ceil(4);
    let mut out = vec![[gl::zero::<D>(); 14]; quads];
    out.par_chunks_mut(TQ).enumerate().for_each(|(ti, dst)| {
        let q0 = ti * TQ;
        let nq = dst.len();
        let mut acc = vec![[[Acc::default(); D]; 14]; nq];
        let mut vals = [[0u64; 14]; R];
        for j0 in (0..n).step_by(R) {
            for (q, acc) in acc.iter_mut().enumerate() {
                quad_rows(raw, width, w, q0 + q, j0, R.min(n - j0), &mut vals, acc);
            }
        }
        for q in 0..nq {
            for k in 0..14 {
                dst[q][k] = gl::get(&acc[q][k]);
            }
        }
    });
    out
}
#[cfg(feature = "avx512")]
/// quad_moments on the packed kernels. A task takes 256 columns; for every
/// 8 GROUPS rows it copies them, shifted, next to each other, and adds the
/// moments two quads at a time. Quads with a cell of 2^39 or more in those
/// rows, and the last n mod 8 rows, take the scalar loop.
fn quad_moments_packed<const D: usize>(
    k: Kernels,
    raw: &[u64],
    width: usize,
    w: &[X<D>],
    used: usize,
) -> Vec<[X<D>; 14]> {
    const TQ: usize = 64;
    const ROWS: usize = 8 * GROUPS;
    // Rows are read in lines of eight columns.
    assert!(width >= 8 && width % 8 == 0);
    let n = w.len();
    let whole = n - n % 8;
    let weights = simd::row_weights(w);
    let totals: Vec<[u64; 4]> = w[..whole]
        .par_chunks(ROWS)
        .map(|w| wide(&w.iter().fold(gl::zero(), |s, w| gl::eadd(&s, w))))
        .collect();
    let mut out = vec![[gl::zero::<D>(); 14]; used.div_ceil(4)];
    out.par_chunks_mut(TQ).enumerate().for_each_init(
        || (vec![simd::Line::ZERO; ROWS * TQ / 2], MomentTmp::new(), [[0u64; 14]; R]),
        |(shifted, tmp, vals), (ti, dst)| {
            let q0 = ti * TQ;
            // Lines of eight columns per row.
            let per = dst.len().div_ceil(2);
            let mut sums = vec![[QuadSums::ZERO; 2]; per];
            let mut rest = vec![[[Acc::default(); D]; 14]; dst.len()];
            for ((j0, weights), total) in (0..whole).step_by(ROWS).zip(weights.chunks(GROUPS)).zip(&totals) {
                let rows = 8 * weights.len();
                let part = raw[j0 * width..(j0 + rows) * width].chunks_exact(width);
                for (x, y) in part.zip(shifted.chunks_exact_mut(per)) {
                    k.shift_cells(&x[4 * q0..4 * q0 + 8 * per], y);
                }
                for (g, sums) in sums.iter_mut().enumerate() {
                    let sizes = k.moments(&shifted[g..], per, weights, tmp, sums);
                    for (i, size) in sizes.into_iter().enumerate() {
                        let q = 2 * g + i;
                        if !sums[i].weigh(size, total) && q < dst.len() {
                            for j in (j0..j0 + rows).step_by(R) {
                                let rows = R.min(j0 + rows - j);
                                quad_rows(raw, width, w, q0 + q, j, rows, vals, &mut rest[q]);
                            }
                        }
                    }
                }
            }
            for (q, (dst, rest)) in dst.iter_mut().zip(&mut rest).enumerate() {
                quad_rows(raw, width, w, q0 + q, whole, n - whole, vals, rest);
                let sums = sums[q / 2][q % 2].moments();
                for k in 0..14 {
                    dst[k] = gl::eadd(&narrow(&sums[k]), &gl::get(&rest[k]));
                }
            }
        },
    );
    out
}
fn round1_from_moments<const D: usize, const W: u64>(
    mom: &[[X<D>; 14]],
    b: &[X<D>],
    d: &[X<D>],
) -> FP<D> {
    let mul = gl::emul::<D, W>;
    mom.par_iter()
        .enumerate()
        .map(|(q, m)| {
            let (b, d) = (&b[4 * q..4 * q + 4], &d[4 * q..4 * q + 4]);
            let mut c = gl::zero();
            let mut l = gl::zero();
            for a in [0usize, 2] {
                let (p0, p1) = (&m[a], &m[a + 1]);
                let (m00, m01, m11) = (&m[mid(a, a)], &m[mid(a, a + 1)], &m[mid(a + 1, a + 1)]);
                c = gl::eadd(&c, &gl::eadd(&mul(&b[a], p0), &mul(&d[a], m00)));
                let t1 = mul(&gl::esub(&b[a + 1], &b[a]), &gl::esub(p1, p0));
                let t2 = mul(&d[a + 1], &gl::esub(m11, m01));
                let t3 = mul(&d[a], &gl::esub(m01, m00));
                l = gl::eadd(&l, &gl::esub(&gl::eadd(&t1, &t2), &t3));
            }
            (c, l)
        })
        .reduce(
            || (gl::zero(), gl::zero()),
            |x, y| (gl::eadd(&x.0, &y.0), gl::eadd(&x.1, &y.1)),
        )
}
fn round2_from_moments<const D: usize, const W: u64>(
    mom: &[[X<D>; 14]],
    b: &[X<D>],
    d: &[X<D>],
    z: &X<D>,
) -> FP<D> {
    let mul = gl::emul::<D, W>;
    let e0 = gl::esub(&gl::one(), z);
    let e1 = *z;
    mom.par_iter()
        .enumerate()
        .map(|(q, m)| {
            let (b, d) = (&b[4 * q..4 * q + 4], &d[4 * q..4 * q + 4]);
            let bb0 = gl::eadd(&mul(&e0, &b[0]), &mul(&e1, &b[1]));
            let bb1 = gl::eadd(&mul(&e0, &b[2]), &mul(&e1, &b[3]));
            // c: X'_0 Y'_0
            let px = gl::eadd(&mul(&e0, &m[0]), &mul(&e1, &m[1]));
            let mut c = mul(&bb0, &px);
            let al0 = [e0, e1];
            let be0 = [mul(&e0, &d[0]), mul(&e1, &d[1])];
            for a in 0..2 {
                for bi in 0..2 {
                    c = gl::eadd(&c, &mul(&mul(&al0[a], &be0[bi]), &m[mid(a, bi)]));
                }
            }
            // l: (X'_1 - X'_0)(Y'_1 - Y'_0)
            let ne0 = gl::eneg(&e0);
            let ne1 = gl::eneg(&e1);
            let al = [ne0, ne1, e0, e1];
            let be = [
                mul(&ne0, &d[0]),
                mul(&ne1, &d[1]),
                mul(&e0, &d[2]),
                mul(&e1, &d[3]),
            ];
            let mut pa = gl::zero();
            for a in 0..4 {
                pa = gl::eadd(&pa, &mul(&al[a], &m[a]));
            }
            let mut l = mul(&gl::esub(&bb1, &bb0), &pa);
            for a in 0..4 {
                for bi in 0..4 {
                    l = gl::eadd(&l, &mul(&mul(&al[a], &be[bi]), &m[mid(a, bi)]));
                }
            }
            (c, l)
        })
        .reduce(
            || (gl::zero(), gl::zero()),
            |x, y| (gl::eadd(&x.0, &y.0), gl::eadd(&x.1, &y.1)),
        )
}

#[cfg(not(feature = "avx512"))]
fn materialize<const D: usize>(
    raw: &[u64],
    a: &[X<D>],
    d: &[X<D>],
    bsum: &[X<D>],
    n: usize,
    size: usize,
    used: usize,
) -> Vec<FP<D>> {
    let stride = a.len() / size;
    let mut pairs = vec![(gl::zero::<D>(), gl::zero::<D>()); n * stride];
    materialize_into(&mut pairs, raw, a, d, bsum, size, used);
    pairs
}

#[cfg(feature = "avx512")]
#[allow(clippy::too_many_arguments)]
fn materialize<const D: usize>(
    packed: Option<Kernels>,
    raw: &[u64],
    a: &[X<D>],
    d: &[X<D>],
    bsum: &[X<D>],
    n: usize,
    size: usize,
    used: usize,
    memory: Vec<u64>,
) -> Table<D> {
    let mut pairs = Table::new(n * a.len() / size, memory);
    materialize_into(packed, pairs.cells(), raw, a, d, bsum, size, used);
    pairs
}

#[cfg(feature = "avx512")]
/// A pair table that starts on a cache line, so that no cell of the packed
/// kernels straddles two.
struct Table<const D: usize> {
    words: Vec<u64>,
    skip: usize,
    len: usize,
}
#[cfg(feature = "avx512")]
impl<const D: usize> Table<D> {
    /// A table in the given memory if that suffices, with any content.
    fn new(len: usize, memory: Vec<u64>) -> Self {
        let words = crate::machine::reuse(memory, 2 * D * len + 7);
        // Seven words always suffice for an allocation of u64; the bound
        // only guards the index.
        let skip = words.as_ptr().align_offset(64).min(7);
        Self { words, skip, len }
    }
    fn cells(&mut self) -> &mut [Cell<D>] {
        let words = &mut self.words[self.skip..][..2 * D * self.len];
        words.as_chunks_mut::<D>().0.as_chunks_mut::<2>().0
    }
}

#[cfg(not(feature = "avx512"))]
// materialize into rows of an existing table (prove_bounded's chunks).
fn materialize_into<const D: usize>(
    pairs: &mut [FP<D>],
    raw: &[u64],
    a: &[X<D>],
    d: &[X<D>],
    bsum: &[X<D>],
    size: usize,
    used: usize,
) {
    let width = a.len();
    let stride = width / size;
    let live = used.div_ceil(size);
    assert_eq!(pairs.len() / stride, raw.len() / width);
    pairs
        .par_chunks_exact_mut(stride)
        .zip(raw.par_chunks_exact(width))
        .for_each(|(row, x)| {
            for (q, p) in row.iter_mut().enumerate() {
                if q >= live {
                    *p = (gl::zero(), bsum[q]);
                    continue;
                }
                let mut u = AccE::<D>::default();
                let mut v = AccE::<D>::default();
                for i in q * size..(q + 1) * size {
                    u.mac(&a[i], x[i]);
                    v.mac(&d[i], x[i]);
                }
                *p = (u.get(), gl::eadd(&v.get(), &bsum[q]));
            }
        });
}

#[cfg(feature = "avx512")]
// materialize into rows of an existing table (prove_bounded's chunks).
#[allow(clippy::too_many_arguments)]
fn materialize_into<const D: usize>(
    packed: Option<Kernels>,
    pairs: &mut [Cell<D>],
    raw: &[u64],
    a: &[X<D>],
    d: &[X<D>],
    bsum: &[X<D>],
    size: usize,
    used: usize,
) {
    let width = a.len();
    let stride = width / size;
    let live = used.div_ceil(size);
    assert_eq!(pairs.len() / stride, raw.len() / width);
    if let Some(k) = packed.filter(|_| width >= 8 && size <= BLOCK) {
        // Tiles of columns under a few rows, as in block_pass_packed.
        let live = round_up(live, size);
        let cols = Columns::new(a, d, bsum, size, live);
        let rows = row_tasks(raw.len() / width);
        pairs
            .par_chunks_mut(rows * stride)
            .zip(raw.par_chunks(rows * width))
            .for_each(|(out, chunk)| {
                for first in (0..live).step_by(BLOCK / size) {
                    let end = live.min(first + BLOCK / size);
                    for (row, x) in out.chunks_exact_mut(stride).zip(chunk.chunks_exact(width)) {
                        k.block_sums(&cols, first, &x[first * size..end * size], cells_mut(&mut row[first..end]));
                    }
                }
                for row in out.chunks_exact_mut(stride) {
                    for (p, b) in row[live..].iter_mut().zip(&bsum[live..]) {
                        *p = [gl::zero(), *b];
                    }
                }
            });
        return;
    }
    pairs
        .par_chunks_exact_mut(stride)
        .zip(raw.par_chunks_exact(width))
        .for_each(|(row, x)| {
            for (q, p) in row.iter_mut().enumerate() {
                if q >= live {
                    *p = [gl::zero(), bsum[q]];
                    continue;
                }
                let mut u = AccE::<D>::default();
                let mut v = AccE::<D>::default();
                for i in q * size..(q + 1) * size {
                    u.mac(&a[i], x[i]);
                    v.mac(&d[i], x[i]);
                }
                *p = [u.get(), gl::eadd(&v.get(), &bsum[q])];
            }
        });
}

#[cfg(not(feature = "avx512"))]
#[inline(always)]
fn ffold<const D: usize, const W: u64>(a: &FP<D>, b: &FP<D>, z: &X<D>) -> FP<D> {
    (
        gl::eadd(&a.0, &gl::emul::<D, W>(z, &gl::esub(&b.0, &a.0))),
        gl::eadd(&a.1, &gl::emul::<D, W>(z, &gl::esub(&b.1, &a.1))),
    )
}

#[cfg(feature = "avx512")]
#[inline(always)]
fn ffold<const D: usize, const W: u64>(a: &Cell<D>, b: &Cell<D>, z: &X<D>) -> Cell<D> {
    [
        gl::eadd(&a[0], &gl::emul::<D, W>(z, &gl::esub(&b[0], &a[0]))),
        gl::eadd(&a[1], &gl::emul::<D, W>(z, &gl::esub(&b[1], &a[1]))),
    ]
}

#[cfg(not(feature = "avx512"))]
/// Message of one round over the pair table (stride entries per row, of
/// which the first m are current and the first `live` may be nonzero).
fn table_round<const D: usize, const W: u64>(
    a: &[FP<D>],
    w: &[X<D>],
    stride: usize,
    m: usize,
    live: usize,
) -> FP<D> {
    let n = w.len();
    let rows = row_tasks(n);
    let span = live.min(m).next_multiple_of(2).min(m);
    let parts: Vec<FP<D>> = a
        .par_chunks(rows * stride)
        .zip(w.par_chunks(rows))
        .map(|(chunk, ws)| {
            let mut tc = [Acc::default(); D];
            let mut tl = [Acc::default(); D];
            for (p, wt) in chunk.chunks_exact(stride).zip(ws) {
                let (mut cl, mut ch) = ([Acc::default(); D], [Acc::default(); D]);
                let (mut ll, mut lh) = ([Acc::default(); D], [Acc::default(); D]);
                for pair in p[..span].chunks_exact(2) {
                    let (x, y) = (&pair[0], &pair[1]);
                    gl::emac(&mut cl, &mut ch, &x.0, &x.1);
                    gl::emac(&mut ll, &mut lh, &gl::esub(&y.0, &x.0), &gl::esub(&y.1, &x.1));
                }
                let ww = gl::wrap::<D, W>(wt);
                gl::emac_wrapped(&mut tc, &gl::split_get::<D, W>(&cl, &ch), wt, &ww);
                gl::emac_wrapped(&mut tl, &gl::split_get::<D, W>(&ll, &lh), wt, &ww);
            }
            (gl::get(&tc), gl::get(&tl))
        })
        .collect();
    sum_parts(parts)
}

#[cfg(feature = "avx512")]
/// Message of one round over the pair table (stride entries per row, of
/// which the first m are current and the first `live` may be nonzero).
fn table_round<const D: usize, const W: u64>(
    packed: Option<Kernels>,
    a: &[Cell<D>],
    w: &[X<D>],
    stride: usize,
    m: usize,
    live: usize,
) -> FP<D> {
    let n = w.len();
    let rows = row_tasks(n);
    let span = live.min(m).next_multiple_of(2).min(m);
    let parts: Vec<FP<D>> = a
        .par_chunks(rows * stride)
        .zip(w.par_chunks(rows))
        .map(|(chunk, ws)| {
            if let Some(k) = packed {
                let sums = chunk.chunks_exact(stride).map(|p| k.round(cells(&p[..span])));
                return weigh_rows::<D, W>(sums, ws);
            }
            let mut tc = [Acc::default(); D];
            let mut tl = [Acc::default(); D];
            for (p, wt) in chunk.chunks_exact(stride).zip(ws) {
                let (mut cl, mut ch) = ([Acc::default(); D], [Acc::default(); D]);
                let (mut ll, mut lh) = ([Acc::default(); D], [Acc::default(); D]);
                for pair in p[..span].chunks_exact(2) {
                    let (x, y) = (&pair[0], &pair[1]);
                    gl::emac(&mut cl, &mut ch, &x[0], &x[1]);
                    gl::emac(&mut ll, &mut lh, &gl::esub(&y[0], &x[0]), &gl::esub(&y[1], &x[1]));
                }
                let ww = gl::wrap::<D, W>(wt);
                gl::emac_wrapped(&mut tc, &gl::split_get::<D, W>(&cl, &ch), wt, &ww);
                gl::emac_wrapped(&mut tl, &gl::split_get::<D, W>(&ll, &lh), wt, &ww);
            }
            (gl::get(&tc), gl::get(&tl))
        })
        .collect();
    sum_parts(parts)
}

#[cfg(not(feature = "avx512"))]
/// Fold the low bit of every row of the table with challenge z.
fn table_fold<const D: usize, const W: u64>(
    a: &mut [FP<D>],
    stride: usize,
    m: usize,
    live: usize,
    z: &X<D>,
) -> usize {
    let half = live.div_ceil(2).min(m / 2);
    a.par_chunks_exact_mut(stride).for_each(|p| {
        for i in 0..half {
            p[i] = ffold::<D, W>(&p[2 * i], &p[2 * i + 1], z);
        }
        for q in &mut p[half..m / 2] {
            *q = (gl::zero(), gl::zero());
        }
    });
    half
}

#[cfg(feature = "avx512")]
/// Fold the low bit of every row of the table with challenge z.
fn table_fold<const D: usize, const W: u64>(
    packed: Option<Kernels>,
    a: &mut [Cell<D>],
    stride: usize,
    m: usize,
    live: usize,
    z: &X<D>,
) -> usize {
    let half = live.div_ceil(2).min(m / 2);
    let packed = packed.map(|k| (k, Fold::new(z)));
    a.par_chunks_exact_mut(stride).for_each(|p| {
        if let Some((k, z)) = &packed {
            k.fold(cells_mut(p), half, z);
        } else {
            for i in 0..half {
                p[i] = ffold::<D, W>(&p[2 * i], &p[2 * i + 1], z);
            }
        }
        for q in &mut p[half..m / 2] {
            *q = [gl::zero(), gl::zero()];
        }
    });
    half
}

#[cfg(feature = "avx512")]
/// table_fold, and then table_round on the m / 2 folded entries (zeros if
/// m = 2). The packed kernels do both in one visit of each row; the scalar
/// path makes the two passes.
fn table_step<const D: usize, const W: u64>(
    packed: Option<Kernels>,
    a: &mut [Cell<D>],
    w: &[X<D>],
    stride: usize,
    m: usize,
    live: usize,
    z: &X<D>,
) -> (usize, FP<D>) {
    let Some(k) = packed.filter(|_| m > 2) else {
        let half = table_fold::<D, W>(packed, a, stride, m, live, z);
        let next = if m > 2 {
            table_round::<D, W>(packed, a, w, stride, m / 2, half)
        } else {
            (gl::zero(), gl::zero())
        };
        return (half, next);
    };
    let z = Fold::new(z);
    let half = live.div_ceil(2).min(m / 2);
    let span = half.next_multiple_of(2).min(m / 2);
    let rows = row_tasks(w.len());
    let parts: Vec<FP<D>> = a
        .par_chunks_mut(rows * stride)
        .zip(w.par_chunks(rows))
        .map(|(chunk, ws)| {
            let sums = chunk.chunks_exact_mut(stride).map(|p| {
                k.fold(cells_mut(p), half, &z);
                for q in &mut p[half..m / 2] {
                    *q = [gl::zero(), gl::zero()];
                }
                k.round(cells(&p[..span]))
            });
            weigh_rows::<D, W>(sums, ws)
        })
        .collect();
    (half, sum_parts(parts))
}

/// Scale the column coefficients by the weight of bit `size` at z.
fn scale<const D: usize, const W: u64>(cols: &mut [&mut [X<D>]], size: usize, z: &X<D>) {
    let one_minus = gl::esub(&gl::one(), z);
    for v in cols.iter_mut() {
        for (i, c) in v.iter_mut().enumerate() {
            let weight = if i & size == 0 { &one_minus } else { z };
            *c = gl::emul::<D, W>(c, weight);
        }
    }
}
fn block_sums<const D: usize>(b: &[X<D>], size: usize) -> Vec<X<D>> {
    b.chunks_exact(size)
        .map(|ch| ch.iter().fold(gl::zero(), |s, v| gl::eadd(&s, v)))
        .collect()
}

/// The schedule knobs, fixed in production; tests lower them to reach the
/// large-n schedule at small n.
#[derive(Clone, Copy)]
pub(super) struct Knobs {
    pub wide: usize,
    pub max_pairs: usize,
    pub moments: bool,
}
pub(super) const INSTALLED: Knobs = Knobs {
    wide: WIDE,
    max_pairs: MAX_PAIRS,
    moments: true,
};

#[cfg(not(feature = "avx512"))]
/// Same bits, folded pairs and final claim as wire_prove's arkworks paths.
pub(super) fn prove(
    raw: &[u64],
    b: &[E],
    d: &[E],
    w: &[E],
    t: E,
    coins: &mut Coins,
    dst: &mut Vec<u8>,
) -> (Vec<E>, Vec<Pair>, E) {
    prove_with(raw, b, d, w, t, coins, dst, INSTALLED)
}

#[cfg(feature = "avx512")]
/// Same bits, folded pairs and final claim as wire_prove's arkworks paths.
#[allow(clippy::too_many_arguments)]
pub(super) fn prove(
    raw: &[u64],
    b: &[E],
    d: &[E],
    w: &[E],
    t: E,
    coins: &mut Coins,
    dst: &mut Vec<u8>,
    memory: &mut Vec<u64>,
) -> (Vec<E>, Vec<Pair>, E) {
    let packed = packed::<{ gl::ext::D }, { gl::ext::W }>();
    prove_with(packed, raw, b, d, w, t, coins, dst, INSTALLED, memory)
}

#[cfg(not(feature = "avx512"))]
pub(super) fn prove_with(
    raw: &[u64],
    b: &[E],
    d: &[E],
    w: &[E],
    mut t: E,
    coins: &mut Coins,
    dst: &mut Vec<u8>,
    k: Knobs,
) -> (Vec<E>, Vec<Pair>, E) {
    use gl::ext::{of, to, D, W};
    let width = b.len();
    let n = w.len();
    assert_eq!(raw.len(), width * n);
    assert!(width >= 2 && width.is_power_of_two() && n > 0);
    // The delayed-reduction kernels assume canonical words; every caller's
    // input is checked on entry.
    debug_assert!(raw.iter().all(|&x| x < gl::P), "non-canonical layer input");
    let wf: Vec<X<D>> = gl::ext::vec(w);
    let mut a: Vec<X<D>> = vec![gl::one(); width];
    let mut bb: Vec<X<D>> = gl::ext::vec(b);
    let mut dd: Vec<X<D>> = gl::ext::vec(d);
    let wide = n * width >= k.wide;
    let max_pairs = if wide { k.max_pairs.max(n) } else { n * width / 2 };
    let used = used_prefix(raw, &bb, &dd);
    let mut bits = vec![];
    let mut stride = width;
    let mut size = 1;
    while n * stride > max_pairs {
        if size == 1 && width >= 4 && n * (stride / 2) > max_pairs && k.moments {
            // Rounds 1 and 2 from one pass over the raw rows.
            let mom = quad_moments(raw, width, &wf, used);
            let (c, l) = round1_from_moments::<D, W>(&mom, &bb, &dd);
            let (c, l) = (to(c), to(l));
            let z1 = message(coins, dst, 211, c, l);
            bits.push(z1);
            t = wire_eval(t, z1, c, l);
            let (c, l) = round2_from_moments::<D, W>(&mom, &bb, &dd, &of(z1));
            let (c, l) = (to(c), to(l));
            let z2 = message(coins, dst, 211, c, l);
            bits.push(z2);
            t = wire_eval(t, z2, c, l);
            for (sz, z) in [(1usize, z1), (2, z2)] {
                scale::<D, W>(&mut [&mut a[..], &mut bb[..], &mut dd[..]], sz, &of(z));
            }
            size = 4;
            stride /= 4;
            continue;
        }
        let (c, l) = if size == 1 {
            first_pass::<D, W>(raw, &bb, &dd, &wf, used)
        } else {
            let bsum = block_sums(&bb, size);
            block_pass::<D, W>(raw, &a, &dd, &bsum, &wf, size, used)
        };
        let (c, l) = (to(c), to(l));
        let z = message(coins, dst, 211, c, l);
        bits.push(z);
        t = wire_eval(t, z, c, l);
        scale::<D, W>(&mut [&mut a[..], &mut bb[..], &mut dd[..]], size, &of(z));
        size *= 2;
        stride /= 2;
    }
    let bsum = block_sums(&bb, size);
    let mut pairs = materialize(raw, &a, &dd, &bsum, n, size, used);
    drop((a, bb, dd, bsum));
    // Tail pairs are (0, 0): the tail's block sums of b vanish.
    let mut live = if used < width {
        used.div_ceil(size)
    } else {
        width / size
    };
    let mut m = stride;
    while m > 1 {
        let (c, l) = table_round::<D, W>(&pairs, &wf, stride, m, live);
        let (c, l) = (to(c), to(l));
        let z = message(coins, dst, 211, c, l);
        bits.push(z);
        t = wire_eval(t, z, c, l);
        live = table_fold::<D, W>(&mut pairs, stride, m, live, &of(z));
        m /= 2;
    }
    let out = pairs
        .chunks_exact(stride)
        .map(|row| (to(row[0].0), to(row[0].1)))
        .collect();
    (bits, out, t)
}

#[cfg(feature = "avx512")]
#[allow(clippy::too_many_arguments)]
pub(super) fn prove_with(
    packed: Option<Kernels>,
    raw: &[u64],
    b: &[E],
    d: &[E],
    w: &[E],
    mut t: E,
    coins: &mut Coins,
    dst: &mut Vec<u8>,
    k: Knobs,
    memory: &mut Vec<u64>,
) -> (Vec<E>, Vec<Pair>, E) {
    use gl::ext::{of, to, D, W};
    let width = b.len();
    let n = w.len();
    assert_eq!(raw.len(), width * n);
    assert!(width >= 2 && width.is_power_of_two() && n > 0);
    // The delayed-reduction kernels assume canonical words; every caller's
    // input is checked on entry.
    debug_assert!(raw.iter().all(|&x| x < gl::P), "non-canonical layer input");
    let wf: Vec<X<D>> = gl::ext::vec(w);
    let mut a: Vec<X<D>> = vec![gl::one(); width];
    let mut bb: Vec<X<D>> = gl::ext::vec(b);
    let mut dd: Vec<X<D>> = gl::ext::vec(d);
    let wide = n * width >= k.wide;
    let max_pairs = if wide { k.max_pairs.max(n) } else { n * width / 2 };
    let used = used_prefix(raw, &bb, &dd);
    let mut bits = vec![];
    let mut stride = width;
    let mut size = 1;
    while n * stride > max_pairs {
        if size == 1 && width >= 4 && n * (stride / 2) > max_pairs && k.moments {
            // Rounds 1 and 2 from one pass over the raw rows.
            let mom = quad_moments(packed, raw, width, &wf, used);
            let (c, l) = round1_from_moments::<D, W>(&mom, &bb, &dd);
            let (c, l) = (to(c), to(l));
            let z1 = message(coins, dst, 211, c, l);
            bits.push(z1);
            t = wire_eval(t, z1, c, l);
            let (c, l) = round2_from_moments::<D, W>(&mom, &bb, &dd, &of(z1));
            let (c, l) = (to(c), to(l));
            let z2 = message(coins, dst, 211, c, l);
            bits.push(z2);
            t = wire_eval(t, z2, c, l);
            for (sz, z) in [(1usize, z1), (2, z2)] {
                scale::<D, W>(&mut [&mut a[..], &mut bb[..], &mut dd[..]], sz, &of(z));
            }
            size = 4;
            stride /= 4;
            continue;
        }
        let (c, l) = if size == 1 {
            first_pass::<D, W>(raw, &bb, &dd, &wf, used)
        } else {
            let bsum = block_sums(&bb, size);
            block_pass::<D, W>(packed, raw, &a, &dd, &bsum, &wf, size, used)
        };
        let (c, l) = (to(c), to(l));
        let z = message(coins, dst, 211, c, l);
        bits.push(z);
        t = wire_eval(t, z, c, l);
        scale::<D, W>(&mut [&mut a[..], &mut bb[..], &mut dd[..]], size, &of(z));
        size *= 2;
        stride /= 2;
    }
    let bsum = block_sums(&bb, size);
    let mut table = materialize(packed, raw, &a, &dd, &bsum, n, size, used, std::mem::take(memory));
    let pairs = table.cells();
    drop((a, bb, dd, bsum));
    // Tail pairs are (0, 0): the tail's block sums of b vanish.
    let mut live = if used < width {
        used.div_ceil(size)
    } else {
        width / size
    };
    let mut m = stride;
    let mut next = if m > 1 {
        table_round::<D, W>(packed, pairs, &wf, stride, m, live)
    } else {
        (gl::zero(), gl::zero())
    };
    while m > 1 {
        let (c, l) = (to(next.0), to(next.1));
        let z = message(coins, dst, 211, c, l);
        bits.push(z);
        t = wire_eval(t, z, c, l);
        (live, next) = table_step::<D, W>(packed, pairs, &wf, stride, m, live, &of(z));
        m /= 2;
    }
    let out = pairs
        .chunks_exact(stride)
        .map(|row| (to(row[0][0]), to(row[0][1])))
        .collect();
    *memory = table.words;
    (bits, out, t)
}

/// Ticks per unit of the passes of prove_bounded (bounded.rs): per row and
/// column of a raw pass (quad moments, first and block passes, the pair
/// table), and per row and pair of a table round and fold.
#[derive(Clone, Copy, Debug)]
pub(crate) struct WireCosts {
    pub rows: usize,
    pub quad: usize,
    pub first: usize,
    pub block: usize,
    pub table: usize,
    pub round: usize,
    pub fold: usize,
}

/// The passes of prove_with(INSTALLED) for n rows of the given width, in
/// order, as (kind, ticks of the whole pass): what prove_bounded charges.
pub(crate) fn wire_passes(n: usize, width: usize, c: &WireCosts) -> Vec<(&'static str, usize)> {
    let k = INSTALLED;
    let mut out = vec![];
    let max_pairs = if n * width >= k.wide { k.max_pairs.max(n) } else { n * width / 2 };
    let (mut stride, mut size) = (width, 1);
    while n * stride > max_pairs {
        if size == 1 && width >= 4 && n * (stride / 2) > max_pairs && k.moments {
            out.push(("quad moments", c.quad * n * width));
            size = 4;
            stride /= 4;
            continue;
        }
        out.push(if size == 1 {
            ("first pass", c.first * n * width)
        } else {
            ("block pass", c.block * n * width)
        });
        size *= 2;
        stride /= 2;
    }
    out.push(("pair table", c.table * n * width));
    let mut m = stride;
    while m > 1 {
        out.push(("table round", c.round * n * m));
        out.push(("table fold", c.fold * n * m));
        m /= 2;
    }
    out
}

#[cfg(not(feature = "avx512"))]
/// prove_with(INSTALLED) for the bounded-step prover: the same bits, folded
/// pairs and claim, byte for byte. Every pass over the rows runs in chunks
/// of c.rows rows, each charged its share of the pass's ticks before it
/// runs; the partial sums of the chunks are added as field elements, so
/// they equal the sums of whole passes. The pair table is the same array.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn prove_bounded(
    raw: &[u64],
    b: &[E],
    d: &[E],
    w: &[E],
    mut t: E,
    coins: &mut Coins,
    dst: &mut Vec<u8>,
    clock: &mut Pace,
    c: &WireCosts,
    trace: &crate::bounded::Trace,
) -> (Vec<E>, Vec<Pair>, E) {
    use gl::ext::{of, to, D, W};
    let k = INSTALLED;
    let width = b.len();
    let n = w.len();
    assert_eq!(raw.len(), width * n);
    assert!(width >= 2 && width.is_power_of_two() && n > 0 && c.rows > 0);
    debug_assert!(raw.iter().all(|&x| x < gl::P), "non-canonical layer input");
    let wf: Vec<X<D>> = gl::ext::vec(w);
    let mut a: Vec<X<D>> = vec![gl::one(); width];
    let mut bb: Vec<X<D>> = gl::ext::vec(b);
    let mut dd: Vec<X<D>> = gl::ext::vec(d);
    let wide = n * width >= k.wide;
    let max_pairs = if wide { k.max_pairs.max(n) } else { n * width / 2 };
    let used = used_prefix(raw, &bb, &dd);
    let mut bits = vec![];
    let mut stride = width;
    let mut size = 1;
    // Rows per chunk: about c.rows ticks (at least 16 rows).
    let chunks = |per_row: usize| {
        let rows = (c.rows / per_row.max(1)).clamp(16, n.max(16));
        (0..n).step_by(rows).map(move |r0| (r0, (r0 + rows).min(n)))
    };
    while n * stride > max_pairs {
        if size == 1 && width >= 4 && n * (stride / 2) > max_pairs && k.moments {
            let timer = trace.start();
            let mut mom = vec![[gl::zero::<D>(); 14]; used.div_ceil(4)];
            for (r0, r1) in chunks(c.quad * width) {
                clock.charge(c.quad * (r1 - r0) * width).await;
                let part = quad_moments(&raw[r0 * width..r1 * width], width, &wf[r0..r1], used);
                for (m, p) in mom.iter_mut().zip(&part) {
                    for j in 0..14 {
                        m[j] = gl::eadd(&m[j], &p[j]);
                    }
                }
            }
            trace.add("quad moments", timer, c.quad * n * width);
            let (cc, l) = round1_from_moments::<D, W>(&mom, &bb, &dd);
            let (cc, l) = (to(cc), to(l));
            let z1 = message(coins, dst, 211, cc, l);
            bits.push(z1);
            t = wire_eval(t, z1, cc, l);
            let (cc, l) = round2_from_moments::<D, W>(&mom, &bb, &dd, &of(z1));
            let (cc, l) = (to(cc), to(l));
            let z2 = message(coins, dst, 211, cc, l);
            bits.push(z2);
            t = wire_eval(t, z2, cc, l);
            for (sz, z) in [(1usize, z1), (2, z2)] {
                scale::<D, W>(&mut [&mut a[..], &mut bb[..], &mut dd[..]], sz, &of(z));
            }
            size = 4;
            stride /= 4;
            continue;
        }
        let timer = trace.start();
        let (unit, label) = if size == 1 { (c.first, "first pass") } else { (c.block, "block pass") };
        let bsum = if size == 1 { vec![] } else { block_sums(&bb, size) };
        let mut parts = vec![];
        for (r0, r1) in chunks(unit * width) {
            clock.charge(unit * (r1 - r0) * width).await;
            let (rr, ww) = (&raw[r0 * width..r1 * width], &wf[r0..r1]);
            parts.push(if size == 1 {
                first_pass::<D, W>(rr, &bb, &dd, ww, used)
            } else {
                block_pass::<D, W>(rr, &a, &dd, &bsum, ww, size, used)
            });
        }
        trace.add(label, timer, unit * n * width);
        let (cc, l) = sum_parts(parts);
        let (cc, l) = (to(cc), to(l));
        let z = message(coins, dst, 211, cc, l);
        bits.push(z);
        t = wire_eval(t, z, cc, l);
        scale::<D, W>(&mut [&mut a[..], &mut bb[..], &mut dd[..]], size, &of(z));
        size *= 2;
        stride /= 2;
    }
    let bsum = block_sums(&bb, size);
    let timer = trace.start();
    let mut pairs = vec![(gl::zero::<D>(), gl::zero::<D>()); n * stride];
    for (r0, r1) in chunks(c.table * width) {
        clock.charge(c.table * (r1 - r0) * width).await;
        materialize_into(
            &mut pairs[r0 * stride..r1 * stride],
            &raw[r0 * width..r1 * width],
            &a,
            &dd,
            &bsum,
            size,
            used,
        );
    }
    trace.add("pair table", timer, c.table * n * width);
    drop((a, bb, dd, bsum));
    let mut live = if used < width {
        used.div_ceil(size)
    } else {
        width / size
    };
    let mut m = stride;
    while m > 1 {
        let timer = trace.start();
        let mut parts = vec![];
        for (r0, r1) in chunks(c.round * m) {
            clock.charge(c.round * (r1 - r0) * m).await;
            parts.push(table_round::<D, W>(&pairs[r0 * stride..r1 * stride], &wf[r0..r1], stride, m, live));
        }
        trace.add("table round", timer, c.round * n * m);
        let (cc, l) = sum_parts(parts);
        let (cc, l) = (to(cc), to(l));
        let z = message(coins, dst, 211, cc, l);
        bits.push(z);
        t = wire_eval(t, z, cc, l);
        let timer = trace.start();
        let mut half = live;
        for (r0, r1) in chunks(c.fold * m) {
            clock.charge(c.fold * (r1 - r0) * m).await;
            half = table_fold::<D, W>(&mut pairs[r0 * stride..r1 * stride], stride, m, live, &of(z));
        }
        trace.add("table fold", timer, c.fold * n * m);
        live = half;
        m /= 2;
    }
    let out = pairs
        .chunks_exact(stride)
        .map(|row| (to(row[0].0), to(row[0].1)))
        .collect();
    (bits, out, t)
}

#[cfg(feature = "avx512")]
/// prove_with(INSTALLED) for the bounded-step prover: the same bits, folded
/// pairs and claim, byte for byte. Every pass over the rows runs in chunks
/// of c.rows rows, each charged its share of the pass's ticks before it
/// runs; the partial sums of the chunks are added as field elements, so
/// they equal the sums of whole passes. The pair table is the same array.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn prove_bounded(
    raw: &[u64],
    b: &[E],
    d: &[E],
    w: &[E],
    mut t: E,
    coins: &mut Coins,
    dst: &mut Vec<u8>,
    clock: &mut Pace,
    c: &WireCosts,
    trace: &crate::bounded::Trace,
) -> (Vec<E>, Vec<Pair>, E) {
    use gl::ext::{of, to, D, W};
    let k = INSTALLED;
    let packed = packed::<D, W>();
    let width = b.len();
    let n = w.len();
    assert_eq!(raw.len(), width * n);
    assert!(width >= 2 && width.is_power_of_two() && n > 0 && c.rows > 0);
    debug_assert!(raw.iter().all(|&x| x < gl::P), "non-canonical layer input");
    let wf: Vec<X<D>> = gl::ext::vec(w);
    let mut a: Vec<X<D>> = vec![gl::one(); width];
    let mut bb: Vec<X<D>> = gl::ext::vec(b);
    let mut dd: Vec<X<D>> = gl::ext::vec(d);
    let wide = n * width >= k.wide;
    let max_pairs = if wide { k.max_pairs.max(n) } else { n * width / 2 };
    let used = used_prefix(raw, &bb, &dd);
    let mut bits = vec![];
    let mut stride = width;
    let mut size = 1;
    // Rows per chunk: about c.rows ticks (at least 16 rows).
    let chunks = |per_row: usize| {
        let rows = (c.rows / per_row.max(1)).clamp(16, n.max(16));
        (0..n).step_by(rows).map(move |r0| (r0, (r0 + rows).min(n)))
    };
    while n * stride > max_pairs {
        if size == 1 && width >= 4 && n * (stride / 2) > max_pairs && k.moments {
            let timer = trace.start();
            let mut mom = vec![[gl::zero::<D>(); 14]; used.div_ceil(4)];
            for (r0, r1) in chunks(c.quad * width) {
                clock.charge(c.quad * (r1 - r0) * width).await;
                let part = quad_moments(packed, &raw[r0 * width..r1 * width], width, &wf[r0..r1], used);
                for (m, p) in mom.iter_mut().zip(&part) {
                    for j in 0..14 {
                        m[j] = gl::eadd(&m[j], &p[j]);
                    }
                }
            }
            trace.add("quad moments", timer, c.quad * n * width);
            let (cc, l) = round1_from_moments::<D, W>(&mom, &bb, &dd);
            let (cc, l) = (to(cc), to(l));
            let z1 = message(coins, dst, 211, cc, l);
            bits.push(z1);
            t = wire_eval(t, z1, cc, l);
            let (cc, l) = round2_from_moments::<D, W>(&mom, &bb, &dd, &of(z1));
            let (cc, l) = (to(cc), to(l));
            let z2 = message(coins, dst, 211, cc, l);
            bits.push(z2);
            t = wire_eval(t, z2, cc, l);
            for (sz, z) in [(1usize, z1), (2, z2)] {
                scale::<D, W>(&mut [&mut a[..], &mut bb[..], &mut dd[..]], sz, &of(z));
            }
            size = 4;
            stride /= 4;
            continue;
        }
        let timer = trace.start();
        let (unit, label) = if size == 1 { (c.first, "first pass") } else { (c.block, "block pass") };
        let bsum = if size == 1 { vec![] } else { block_sums(&bb, size) };
        let mut parts = vec![];
        for (r0, r1) in chunks(unit * width) {
            clock.charge(unit * (r1 - r0) * width).await;
            let (rr, ww) = (&raw[r0 * width..r1 * width], &wf[r0..r1]);
            parts.push(if size == 1 {
                first_pass::<D, W>(rr, &bb, &dd, ww, used)
            } else {
                block_pass::<D, W>(packed, rr, &a, &dd, &bsum, ww, size, used)
            });
        }
        trace.add(label, timer, unit * n * width);
        let (cc, l) = sum_parts(parts);
        let (cc, l) = (to(cc), to(l));
        let z = message(coins, dst, 211, cc, l);
        bits.push(z);
        t = wire_eval(t, z, cc, l);
        scale::<D, W>(&mut [&mut a[..], &mut bb[..], &mut dd[..]], size, &of(z));
        size *= 2;
        stride /= 2;
    }
    let bsum = block_sums(&bb, size);
    let timer = trace.start();
    let mut table = Table::new(n * stride, vec![]);
    let pairs = table.cells();
    for (r0, r1) in chunks(c.table * width) {
        clock.charge(c.table * (r1 - r0) * width).await;
        materialize_into(
            packed,
            &mut pairs[r0 * stride..r1 * stride],
            &raw[r0 * width..r1 * width],
            &a,
            &dd,
            &bsum,
            size,
            used,
        );
    }
    trace.add("pair table", timer, c.table * n * width);
    drop((a, bb, dd, bsum));
    let mut live = if used < width {
        used.div_ceil(size)
    } else {
        width / size
    };
    let mut m = stride;
    while m > 1 {
        let timer = trace.start();
        let mut parts = vec![];
        for (r0, r1) in chunks(c.round * m) {
            clock.charge(c.round * (r1 - r0) * m).await;
            let rows = &pairs[r0 * stride..r1 * stride];
            parts.push(table_round::<D, W>(packed, rows, &wf[r0..r1], stride, m, live));
        }
        trace.add("table round", timer, c.round * n * m);
        let (cc, l) = sum_parts(parts);
        let (cc, l) = (to(cc), to(l));
        let z = message(coins, dst, 211, cc, l);
        bits.push(z);
        t = wire_eval(t, z, cc, l);
        let timer = trace.start();
        let mut half = live;
        for (r0, r1) in chunks(c.fold * m) {
            clock.charge(c.fold * (r1 - r0) * m).await;
            let rows = &mut pairs[r0 * stride..r1 * stride];
            half = table_fold::<D, W>(packed, rows, stride, m, live, &of(z));
        }
        trace.add("table fold", timer, c.fold * n * m);
        live = half;
        m /= 2;
    }
    let out = pairs
        .chunks_exact(stride)
        .map(|row| (to(row[0][0]), to(row[0][1])))
        .collect();
    (bits, out, t)
}

/// top_input over the rows of range only (prove_bounded's chunks); the sum
/// over consecutive ranges is top_input.
pub(crate) fn top_input_rows(
    starts: &[u64],
    end: &[u64],
    g: usize,
    wire: &[E],
    w: &[E],
    c: E,
    range: std::ops::Range<usize>,
) -> E {
    use gl::ext::{of, to, vec, wrap, D};
    let n = w.len();
    let live = end.len();
    assert_eq!(starts.len(), n * g);
    let wiref = vec(wire);
    let cf = of(c);
    let rows = row_tasks(range.len());
    let sum = range
        .into_par_iter()
        .chunks(rows)
        .map(|ts| {
            let mut tot = [Acc::default(); D];
            for t in ts {
                let next = if t + 1 == n {
                    end
                } else {
                    &starts[(t + 1) * g..(t + 1) * g + live]
                };
                let same = &starts[t * g + live..(t + 1) * g];
                let mut s = AccE::<D>::default();
                for (wj, &x) in wiref[..live].iter().zip(next) {
                    s.mac(wj, x);
                }
                for (wj, &x) in wiref[live..].iter().zip(same) {
                    s.mac(wj, x);
                }
                let v = gl::esub(&s.get(), &cf);
                let wt = gl::ext::of(w[t]);
                gl::emac_wrapped(&mut tot, &v, &wt, &wrap(&wt));
            }
            gl::get(&tot)
        })
        .reduce(|| gl::zero(), |a, b| gl::eadd(&a, &b));
    to(sum)
}

/// sum_t w_t (sum_j wire_j next_t[j] for j < live, plus the same row's
/// cells beyond live, minus c): the top layer's input claim.
pub(super) fn top_input(
    starts: &[u64],
    end: &[u64],
    g: usize,
    wire: &[E],
    w: &[E],
    c: E,
) -> E {
    use gl::ext::{of, to, vec, wrap, D};
    let n = w.len();
    let live = end.len();
    assert_eq!(starts.len(), n * g);
    let wiref = vec(wire);
    let wf = vec(w);
    let cf = of(c);
    let rows = row_tasks(n);
    let sum = (0..n)
        .into_par_iter()
        .chunks(rows)
        .map(|ts| {
            let mut tot = [Acc::default(); D];
            for t in ts {
                let next = if t + 1 == n {
                    end
                } else {
                    &starts[(t + 1) * g..(t + 1) * g + live]
                };
                let same = &starts[t * g + live..(t + 1) * g];
                let mut s = AccE::<D>::default();
                for (wj, &x) in wiref[..live].iter().zip(next) {
                    s.mac(wj, x);
                }
                for (wj, &x) in wiref[live..].iter().zip(same) {
                    s.mac(wj, x);
                }
                let v = gl::esub(&s.get(), &cf);
                gl::emac_wrapped(&mut tot, &v, &wf[t], &wrap(&wf[t]));
            }
            gl::get(&tot)
        })
        .reduce(|| gl::zero(), |a, b| gl::eadd(&a, &b));
    to(sum)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reference(
        raw: &[u64],
        b: &[E],
        d: &[E],
        w: &[E],
        t: E,
        coins: &mut Coins,
        dst: &mut Vec<u8>,
        k: Knobs,
    ) -> (Vec<E>, Vec<Pair>, E) {
        let n = w.len();
        if n * b.len() >= k.wide {
            wide::limited_dense(raw, b, d, w, t, coins, dst, k.max_pairs)
        } else {
            let first = first_wire(raw, b, d, w, t, coins, dst);
            finish_wire(first, w, coins, dst)
        }
    }

    #[cfg(feature = "avx512")]
    // The scalar path and, if this machine can run them, the packed kernels
    // (which exist for the quartic field only).
    fn paths() -> Vec<Option<Kernels>> {
        let kernels = simd::test_kernels().filter(|_| gl::ext::D == 4);
        [None].into_iter().chain(kernels.map(Some)).collect()
    }

    #[cfg(feature = "avx512")]
    // Every pass on layer inputs like those of the SHA-256 circuit: mostly
    // small signed cells by column, some columns near 2^39 and a few of full
    // size. The packed passes must equal the scalar ones word for word.
    #[test]
    fn packed_passes_match_scalar() {
        const D: usize = gl::ext::D;
        const W: u64 = gl::ext::W;
        let mut seed = 0x9_1735u64;
        let mut word = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed >> 3
        };
        for (width, n, tail) in [
            (8usize, 5usize, 0usize),
            (16, 64, 3),
            (64, 16, 0),
            (512, 131, 37),
            (1024, 300, 1),
            (4096, 40, 1000),
            (8192, 24, 3064),
            (16384, 9, 1665),
        ] {
            let used = width - tail;
            let raw: Vec<u64> = (0..n * width)
                .map(|i| {
                    let c = i % width;
                    // The bound of a column, the same on most rows.
                    let bound = match (c / 5 * 7 + c / 64) % 11 {
                        _ if c >= used => return 0,
                        _ if word() % 5000 == 0 => return word() % MOD,
                        0..=5 => 8,
                        6 | 7 => 1 << 18,
                        8 | 9 => 1 << 38,
                        _ if c % 9 == 0 => MOD / 2,
                        _ => 1 << 30,
                    };
                    gl::sub(word() % (2 * bound), bound)
                })
                .collect();
            let mut ext = |zero: bool| -> X<D> {
                std::array::from_fn(|_| if zero { 0 } else { word() % MOD })
            };
            let b: Vec<X<D>> = (0..width).map(|i| ext(i >= used)).collect();
            let d: Vec<X<D>> = (0..width).map(|i| ext(i >= used)).collect();
            let w: Vec<X<D>> = (0..n).map(|_| ext(false)).collect();
            let z = ext(false);
            let mut runs = vec![];
            for packed in paths() {
                let mut run: Vec<X<D>> = vec![];
                for m in quad_moments(packed, &raw, width, &w, used) {
                    run.extend(m);
                }
                let mut size = 2;
                while size < width {
                    let a: Vec<X<D>> = (0..width).map(|i| b[(i % size + used / 2) % used]).collect();
                    let bsum = block_sums(&b, size);
                    let (c, l) = block_pass::<D, W>(packed, &raw, &a, &d, &bsum, &w, size, used);
                    run.extend([c, l]);
                    let stale = vec![u64::MAX; if size == 2 { 0 } else { n * width * D + 7 }];
                    let mut table = materialize(packed, &raw, &a, &d, &bsum, n, size, used, stale);
                    let pairs = table.cells();
                    run.extend(pairs.as_flattened());
                    let (stride, mut m, mut live) = (width / size, width / size, used.div_ceil(size));
                    // Two steps in one visit, the others in two passes.
                    for k in 0.. {
                        if m < 2 {
                            break;
                        }
                        let (c, l) = table_round::<D, W>(packed, pairs, &w, stride, m, live);
                        run.extend([c, l]);
                        if k < 2 {
                            let (half, (c, l)) = table_step::<D, W>(packed, pairs, &w, stride, m, live, &z);
                            run.extend([c, l]);
                            live = half;
                        } else {
                            live = table_fold::<D, W>(packed, pairs, stride, m, live, &z);
                        }
                        m /= 2;
                        for row in pairs.chunks_exact(stride) {
                            run.extend(row[..m].as_flattened());
                        }
                    }
                    size *= 2;
                }
                runs.push(run);
            }
            for run in &runs[1..] {
                assert_eq!(run.len(), runs[0].len());
                let differs = (0..run.len()).find(|&i| run[i] != runs[0][i]);
                assert_eq!(differs, None, "width {width} n {n} tail {tail}");
            }
        }
    }

    #[cfg(not(feature = "avx512"))]
    #[test]
    fn fast_wire_matches_arkworks() {
        let mut seed = 0x5151_2323_abcdu64;
        let mut digit = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        // (width, n, wide threshold, pair cap, zero tail)
        for (width, n, wide, cap, tail) in [
            (2usize, 8usize, 1usize << 40, 1usize << 23, 0usize),
            (2, 8, 1, 8, 0),
            (4, 16, 1, 16, 0),
            (8, 16, 1usize << 40, 1usize << 23, 0),
            (64, 32, 1, 64, 0),
            (256, 64, 1, 64 * 16, 0),
            (1024, 16, 1, 16 * 64, 0),
            (2048, 8, 1 << 40, 0, 0),
            (1024, 16, 1, 16 * 16, 300),
            (1024, 16, 1, 16 * 4, 1023),
            (256, 4, 1 << 40, 0, 255),
            (512, 32, 1, 32, 3),
            (16, 2, 1, 2, 4),
        ] {
            let mut raw: Vec<u64> = (0..width * n)
                .map(|i| match i % 5 {
                    0 => digit() % 16,
                    1 => MOD - 1 - digit() % 7,
                    2 => digit() % MOD,
                    _ => digit() % (1 << 36),
                })
                .collect();
            let mut values = |l| {
                (0..l)
                    .map(|_| E::from_coeffs(std::array::from_fn(|_| digit() % MOD)))
                    .collect::<Vec<_>>()
            };
            let (mut b, mut d, w) = (values(width), values(width), values(n));
            for j in 0..n {
                for i in width - tail..width {
                    raw[j * width + i] = 0;
                }
            }
            for i in width - tail..width {
                b[i] = E::ZERO;
                d[i] = E::ZERO;
            }
            for moments in [false, true] {
                let k = Knobs {
                    wide,
                    max_pairs: cap,
                    moments,
                };
                let run = |fast: bool| {
                    let mut coins = Coins::new(b"fast wire parity");
                    let mut dst = vec![1];
                    let t = E::from(91);
                    let r = if fast {
                        prove_with(&raw, &b, &d, &w, t, &mut coins, &mut dst, k)
                    } else {
                        reference(&raw, &b, &d, &w, t, &mut coins, &mut dst, k)
                    };
                    (r, coins.state, dst)
                };
                assert_eq!(run(true), run(false), "width {width} n {n} tail {tail} moments {moments}");
            }
            // A tail whose rows are not all zero is not skipped.
            if tail > 0 {
                raw[(n - 1) * width + width - 1] = 5;
                let k = Knobs {
                    wide,
                    max_pairs: cap,
                    moments: true,
                };
                let run = |fast: bool| {
                    let mut coins = Coins::new(b"fast wire parity");
                    let mut dst = vec![];
                    let r = if fast {
                        prove_with(&raw, &b, &d, &w, E::ONE, &mut coins, &mut dst, k)
                    } else {
                        reference(&raw, &b, &d, &w, E::ONE, &mut coins, &mut dst, k)
                    };
                    (r, coins.state, dst)
                };
                assert_eq!(run(true), run(false), "dirty tail width {width} n {n}");
            }
        }
    }

    #[cfg(feature = "avx512")]
    #[test]
    fn fast_wire_matches_arkworks() {
        let mut seed = 0x5151_2323_abcdu64;
        let mut digit = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        // (width, n, wide threshold, pair cap, zero tail)
        for (width, n, wide, cap, tail) in [
            (2usize, 8usize, 1usize << 40, 1usize << 23, 0usize),
            (2, 8, 1, 8, 0),
            (4, 16, 1, 16, 0),
            (8, 16, 1usize << 40, 1usize << 23, 0),
            (64, 32, 1, 64, 0),
            (256, 64, 1, 64 * 16, 0),
            (1024, 16, 1, 16 * 64, 0),
            (2048, 8, 1 << 40, 0, 0),
            (1024, 16, 1, 16 * 16, 300),
            (1024, 16, 1, 16 * 4, 1023),
            (256, 4, 1 << 40, 0, 255),
            (512, 32, 1, 32, 3),
            (16, 2, 1, 2, 4),
        ] {
            let mut raw: Vec<u64> = (0..width * n)
                .map(|i| match i % 5 {
                    0 => digit() % 16,
                    1 => MOD - 1 - digit() % 7,
                    2 => digit() % MOD,
                    _ => digit() % (1 << 36),
                })
                .collect();
            let mut values = |l| {
                (0..l)
                    .map(|_| E::from_coeffs(std::array::from_fn(|_| digit() % MOD)))
                    .collect::<Vec<_>>()
            };
            let (mut b, mut d, w) = (values(width), values(width), values(n));
            for j in 0..n {
                for i in width - tail..width {
                    raw[j * width + i] = 0;
                }
            }
            for i in width - tail..width {
                b[i] = E::ZERO;
                d[i] = E::ZERO;
            }
            for moments in [false, true] {
                let k = Knobs {
                    wide,
                    max_pairs: cap,
                    moments,
                };
                let run = |fast: Option<Option<Kernels>>| {
                    let mut coins = Coins::new(b"fast wire parity");
                    let mut dst = vec![1];
                    let t = E::from(91);
                    let r = if let Some(packed) = fast {
                        let mut stale = vec![u64::MAX; width * n * 2 * gl::ext::D + 9];
                        prove_with(packed, &raw, &b, &d, &w, t, &mut coins, &mut dst, k, &mut stale)
                    } else {
                        reference(&raw, &b, &d, &w, t, &mut coins, &mut dst, k)
                    };
                    (r, coins.state, dst)
                };
                let want = run(None);
                for packed in paths() {
                    assert_eq!(run(Some(packed)), want, "width {width} n {n} tail {tail} moments {moments}");
                }
            }
            // A tail whose rows are not all zero is not skipped.
            if tail > 0 {
                raw[(n - 1) * width + width - 1] = 5;
                let k = Knobs {
                    wide,
                    max_pairs: cap,
                    moments: true,
                };
                let run = |fast: Option<Option<Kernels>>| {
                    let mut coins = Coins::new(b"fast wire parity");
                    let mut dst = vec![];
                    let r = if let Some(packed) = fast {
                        prove_with(packed, &raw, &b, &d, &w, E::ONE, &mut coins, &mut dst, k, &mut vec![])
                    } else {
                        reference(&raw, &b, &d, &w, E::ONE, &mut coins, &mut dst, k)
                    };
                    (r, coins.state, dst)
                };
                let want = run(None);
                for packed in paths() {
                    assert_eq!(run(Some(packed)), want, "dirty tail width {width} n {n}");
                }
            }
        }
    }

    #[test]
    fn top_input_matches_arkworks() {
        let mut seed = 77u64;
        let mut digit = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for (g, n, live) in [(8usize, 4usize, 3usize), (64, 32, 16), (16, 2, 15)] {
            let starts: Vec<u64> = (0..n * g).map(|_| digit() % MOD).collect();
            let end: Vec<u64> = (0..live).map(|_| digit() % 16).collect();
            let coin = |i: u64| {
                let c = [i, i * i % MOD, MOD - 1 - i, 7 * i];
                E::from_coeffs(std::array::from_fn(|k| c[k]))
            };
            let wire: Vec<E> = (0..g as u64).map(coin).collect();
            let w: Vec<E> = (0..n as u64).map(|i| coin(i + 1000)).collect();
            let c = coin(5);
            let mut want = E::ZERO;
            for (t, &wt) in w.iter().enumerate() {
                let next = if t + 1 == n {
                    &end[..]
                } else {
                    &starts[(t + 1) * g..(t + 2) * g]
                };
                let same = &starts[t * g + live..(t + 1) * g];
                want += wt
                    * (weighted(&wire[..live], &next[..live]) + weighted(&wire[live..], same) - c);
            }
            assert_eq!(top_input(&starts, &end, g, &wire, &w, c), want);
        }
    }
}
