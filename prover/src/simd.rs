//! Packed Goldilocks kernels for the hot loops of the prover: the wire
//! sumcheck (local/fast.rs), the coset FFTs (ntt.rs) and the batched layer
//! evaluation (fast.rs). Eight words per vector with AVX-512F and AVX-512
//! IFMA (52-bit multiply-add), chosen at run time.
//!
//! kernels() returns the kernels if the CPU has both features. Otherwise,
//! and in every cubic build, the callers run their scalar code (gl.rs),
//! which stays the reference: each kernel returns canonical words, so its
//! result equals the scalar one word for word and no proof byte depends on
//! the choice.
//!
//! The kernels are written once (simd/kernels.rs) and compiled twice: on
//! the instructions (simd/avx512.rs, which holds all unsafe code of this
//! crate) and on a software model of those instructions (simd/model.rs).
//! The tests below run the kernels on the model on every machine, compare
//! the model with the instructions, and compare the kernels with the scalar
//! code. The cargo feature simd-model makes kernels() return the model, so
//! that a machine without AVX-512 can run the whole prover on the packed
//! code paths; it is slow and meant for tests only.
use crate::gl::{self, P};

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
#[cfg_attr(feature = "simd-model", allow(dead_code))]
mod avx512;
#[cfg(any(test, feature = "simd-model", not(target_arch = "x86_64")))]
mod model;

#[cfg(all(target_arch = "x86_64", not(feature = "simd-model")))]
pub(crate) type Kernels = avx512::Avx512;
#[cfg(any(feature = "simd-model", not(target_arch = "x86_64")))]
pub(crate) type Kernels = model::Model;

/// The packed kernels, if this machine runs them. They are written for the
/// quartic extension field.
#[inline]
pub(crate) fn kernels() -> Option<Kernels> {
    if crate::field::DEG == 4 {
        Kernels::detect()
    } else {
        None
    }
}

/// The kernels that the tests of the callers compare with the scalar code:
/// the instructions on x86 (None if the CPU lacks them), elsewhere the
/// model.
#[cfg(test)]
pub(crate) fn test_kernels() -> Option<Kernels> {
    #[cfg(all(target_arch = "x86_64", not(feature = "simd-model")))]
    return Kernels::detect();
    #[cfg(any(feature = "simd-model", not(target_arch = "x86_64")))]
    return Some(Kernels::for_tests());
}

/// Eight words on a cache line of their own.
#[derive(Clone, Copy)]
#[repr(align(64))]
pub(crate) struct Line(pub [u64; 8]);
impl Line {
    pub(crate) const ZERO: Self = Self([0; 8]);
}
impl Default for Line {
    fn default() -> Self {
        Self::ZERO
    }
}

/// Cells are shifted by this before a product: a cell x with |x| < 2^39 as
/// a signed residue then gives x + SHIFT < 2^40.
const SHIFT: u64 = 1 << 39;
/// The smaller shift of the quad moments: |x| < 2^19 gives x + SMALL < 2^20.
const SMALL: u64 = 1 << 19;
/// Cells per call of block_sums and the largest block, and the most edges
/// per output of a packed layer.
pub(crate) const BLOCK: usize = 1024;

/// Space for the block sums of one call of block_sums, on cache lines.
#[repr(align(64))]
pub(crate) struct CellBuffer([[u64; 8]; BLOCK / 2]);
impl CellBuffer {
    pub(crate) fn new() -> Box<Self> {
        Box::new(Self([[0; 8]; BLOCK / 2]))
    }
    pub(crate) fn cells(&mut self) -> &mut [[u64; 8]] {
        &mut self.0
    }
}

fn split(words: [u64; 8]) -> [Line; 2] {
    [Line(words.map(|x| x & ((1 << 52) - 1))), Line(words.map(|x| x >> 52))]
}

/// The columns of a raw pass of the wire sumcheck in blocks of `size`:
/// column i has the eight words (a_i, d_i), and block q of a row x sums to
/// (sum a_i x_i, bsum_q + sum d_i x_i).
pub(crate) struct Columns {
    size: usize,
    lo: Vec<Line>,
    // The high 12 bits of the words of lo.
    hi: Vec<Line>,
    // (0, bsum_q) - SHIFT sum (a_i, d_i), in limbs.
    constant: Vec<[Line; 2]>,
}
impl Columns {
    pub(crate) fn new<const D: usize>(
        a: &[[u64; D]],
        d: &[[u64; D]],
        bsum: &[[u64; D]],
        size: usize,
        blocks: usize,
    ) -> Self {
        assert!(D == 4 && size.is_power_of_two() && size <= BLOCK && blocks <= bsum.len());
        let pair = |u: &[u64; D], v: &[u64; D]| -> [u64; 8] {
            std::array::from_fn(|k| if k < 4 { u[k] } else { v[k - 4] })
        };
        let words = |i: usize| pair(&a[i], &d[i]);
        let constant = (0..blocks)
            .map(|q| {
                let mut c = pair(&[0; D], &bsum[q]);
                for i in q * size..(q + 1) * size {
                    for (c, x) in c.iter_mut().zip(words(i)) {
                        *c = gl::sub(*c, gl::mul(SHIFT, x));
                    }
                }
                split(c)
            })
            .collect();
        Self {
            size,
            lo: (0..blocks * size).map(|i| Line(words(i))).collect(),
            hi: (0..blocks * size).map(|i| split(words(i))[1]).collect(),
            constant,
        }
    }
}

/// c_k from the lane sums a and b of cell_products (kernels.rs).
fn quartic(a: &[u64; 8], b: &[u64; 8]) -> [u64; 4] {
    let add = |x: &[u64]| x.iter().fold(0, |s, &v| gl::add(s, v));
    [
        gl::add(a[0], gl::mul(7, add(&[a[4], b[0], b[4]]))),
        gl::add(add(&[a[1], a[5]]), gl::mul(7, gl::add(b[1], b[5]))),
        gl::add(add(&[a[2], a[6], b[2]]), gl::mul(7, b[6])),
        add(&[a[3], a[7], b[3], b[7]]),
    ]
}

/// A linear map on each half of a cell: row i holds the image of Z^i for
/// both halves, its high 12 bits, and the same for 2^40 Z^i.
pub(crate) struct Fold([FoldRow; 4]);
struct FoldRow {
    lo: Line,
    hi: Line,
    lo40: Line,
    hi40: Line,
}
impl Fold {
    /// (u, v) to (z u, z v) in F_p[Z]/(Z^4 - 7).
    pub(crate) fn new<const D: usize>(z: &[u64; D]) -> Self {
        Self::by(z, z)
    }
    /// (u, v) to (z u, v).
    pub(crate) fn first<const D: usize>(z: &[u64; D]) -> Self {
        Self::by(z, &std::array::from_fn(|k| u64::from(k == 0)))
    }
    fn by<const D: usize>(first: &[u64; D], second: &[u64; D]) -> Self {
        assert_eq!(D, 4);
        Self(std::array::from_fn(|i| {
            let row: [u64; 8] = std::array::from_fn(|k| {
                let (z, k) = if k < 4 { (first, k) } else { (second, k - 4) };
                if k >= i {
                    z[k - i]
                } else {
                    gl::mul(7, z[4 + k - i])
                }
            });
            let up = row.map(|x| gl::mul(x, 1 << 40));
            FoldRow {
                lo: Line(row),
                hi: split(row)[1],
                lo40: Line(up),
                hi40: split(up)[1],
            }
        }))
    }
}

/// Grids per call of grid_cells: enough that the sums, which fill a good
/// part of the second-level cache, are not reloaded for every product.
pub(crate) const GRIDS: usize = 4;
/// Products per entry between two calls of settle.
pub(crate) const SETTLE: usize = 1024;
/// A sum of products u v over cells (u, v), in limbs. At most SETTLE
/// products may be added after settle, and fewer than 2^30 in all.
#[derive(Clone, Copy, Default)]
pub(crate) struct CellSums([Line; 6]);
impl CellSums {
    pub(crate) fn total(&self) -> [u64; 4] {
        let lanes = |s: &[Line]| -> [u64; 8] {
            std::array::from_fn(|k| {
                let mut x = gl::Acc::new(s[0].0[k]);
                x.mac(gl::canonical(s[1].0[k]), 1 << 52);
                gl::sub(x.get(), s[2].0[k] << 8)
            })
        };
        quartic(&lanes(&self.0[..3]), &lanes(&self.0[3..]))
    }
}
/// The columns of grid_base: (d_i, d_j) with its high bits, and
/// (b_i, b_j) - SHIFT (d_i, d_j) in limbs, for the columns i and j at the
/// same place of two blocks of `span` columns that follow each other.
pub(crate) struct PairColumns(Vec<[Line; 4]>);
impl PairColumns {
    pub(crate) fn new<const D: usize>(b: &[[u64; D]], d: &[[u64; D]], span: usize) -> Self {
        assert!(D == 4 && b.len() % (2 * span) == 0);
        let pair = |x: &[[u64; D]], i: usize| -> [u64; 8] {
            std::array::from_fn(|k| if k < 4 { x[i][k] } else { x[i + span][k - 4] })
        };
        Self(
            (0..b.len())
                .filter(|i| i / span % 2 == 0)
                .map(|i| {
                    let (b, d) = (pair(b, i), pair(d, i));
                    let c = std::array::from_fn(|k| gl::sub(b[k], gl::mul(SHIFT, d[k])));
                    let [c0, c1] = split(c);
                    [Line(d), split(d)[1], c0, c1]
                })
                .collect(),
        )
    }
}

/// Index pairs of the second moments of a quad of columns.
pub(crate) const PAIRS: [(usize, usize); 10] = [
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
/// Groups of eight rows per call of moments.
pub(crate) const GROUPS: usize = 16;

/// How moments treated a quad of columns.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Size {
    Small,
    Wide,
    Large,
}
/// The moments of a quad by class, 14 extension elements each in the order
/// of quad_moments, for the shifted columns.
#[derive(Clone, Copy)]
pub(crate) struct QuadSums {
    small: [Line; 7],
    wide: [Line; 7],
    weight: [[u64; 4]; 2],
}
impl QuadSums {
    pub(crate) const ZERO: Self = Self {
        small: [Line::ZERO; 7],
        wide: [Line::ZERO; 7],
        weight: [[0; 4]; 2],
    };
    /// Count the sum of the row weights of a call of moments; false for a
    /// quad it did not handle.
    pub(crate) fn weigh(&mut self, size: Size, w: &[u64; 4]) -> bool {
        let class = match size {
            Size::Small => 0,
            Size::Wide => 1,
            Size::Large => return false,
        };
        self.weight[class] = gl::eadd(&self.weight[class], w);
        true
    }
    /// The moments of the columns themselves. With y_a = x_a + c and S the
    /// weight sum: P_a = P(y_a) - c S and
    /// M_ab = M(y_a, y_b) - c (P(y_a) + P(y_b)) + c^2 S.
    pub(crate) fn moments(&self) -> [[u64; 4]; 14] {
        let mut out = [[0; 4]; 14];
        for (sums, s, c) in [(&self.small, &self.weight[0], SMALL), (&self.wide, &self.weight[1], SHIFT)] {
            let y: [[u64; 4]; 14] =
                std::array::from_fn(|k| std::array::from_fn(|i| sums[k / 2].0[4 * (k % 2) + i]));
            let cs = gl::emul_base(s, c);
            for a in 0..4 {
                out[a] = gl::eadd(&out[a], &gl::esub(&y[a], &cs));
            }
            for (k, &(a, b)) in PAIRS.iter().enumerate() {
                let p = gl::emul_base(&gl::esub(&gl::eadd(&y[a], &y[b]), &cs), c);
                out[4 + k] = gl::eadd(&out[4 + k], &gl::esub(&y[4 + k], &p));
            }
        }
        out
    }
}
/// Working storage of moments, kept by the caller to avoid clearing it.
pub(crate) struct MomentTmp {
    columns: [[Line; GROUPS]; 8],
    v0: [[Line; GROUPS]; 14],
    v1: [[Line; GROUPS]; 14],
}
impl MomentTmp {
    pub(crate) fn new() -> Box<Self> {
        Box::new(Self {
            columns: [[Line::ZERO; GROUPS]; 8],
            v0: [[Line::ZERO; GROUPS]; 14],
            v1: [[Line::ZERO; GROUPS]; 14],
        })
    }
}
/// The weights of every full group of eight rows: line c holds coefficient
/// c of each, line 4 + c its high 12 bits.
pub(crate) fn row_weights<const D: usize>(w: &[[u64; D]]) -> Vec<[Line; 8]> {
    assert_eq!(D, 4);
    w.as_chunks::<8>()
        .0
        .iter()
        .map(|w| {
            std::array::from_fn(|c| {
                Line(std::array::from_fn(|r| if c < 4 { w[r][c] } else { w[r][c - 4] >> 52 }))
            })
        })
        .collect()
}

/// The radix of the next FFT pass when the block grows by a factor `left`
/// in all: as many passes of radix 8 as possible, none of radix 2 unless
/// left is 2.
pub(crate) fn fft_radix(left: usize) -> usize {
    match left {
        2 => 2,
        4 | 16 => 4,
        _ => 8,
    }
}

/// Edge offsets by output, and (input, coefficient) of every edge.
pub(crate) type EdgeRows<'a> = (&'a [u32], &'a [(u32, u64)]);
/// A compiled layer (fast.rs) for the packed evaluation.
pub(crate) struct Edges<'a> {
    /// layer_constant of each output.
    pub constant: &'a [u64],
    /// The inputs of linear and of square edges.
    pub shifted: &'a [u32],
    pub squared: &'a [u32],
    pub linear: EdgeRows<'a>,
    pub square: EdgeRows<'a>,
}
/// The constant of an output: its bias less SHIFT times its linear
/// coefficients.
pub(crate) fn layer_constant(bias: u64, linear: &[(u32, u64)]) -> u64 {
    linear.iter().fold(bias, |s, &(_, c)| gl::sub(s, gl::mul(SHIFT, c)))
}

// The kernels by signature; kernels.rs says what each one computes.
macro_rules! packed_api {
    ($then:ident) => {
        $then! {
            block_sums(cols: &Columns, first: usize, x: &[u64], out: &mut [[u64; 8]]);
            round(cells: &[[u64; 8]]) -> [[u64; 4]; 2];
            fold(cells: &mut [[u64; 8]], half: usize, z: &Fold);
            scale(cells: &mut [[u64; 8]], m: &Fold);
            grid_cells(steps: &[(u32, u32, u32)], count: usize, grid: &mut [[Line; GRIDS]], sums: &mut [CellSums]);
            settle(sums: &mut [CellSums]);
            grid_base(cols: &PairColumns, first: usize, x: &[u64], place: &[usize], steps: &[(u32, u32, u32)], grid: &mut [[Line; 2]], sums: &mut [[Line; 3]]);
            half_totals(sums: &[[Line; 3]], out: &mut [[u64; 4]]);
            shift_cells(x: &[u64], out: &mut [Line]);
            moments(cells: &[Line], per: usize, w: &[[Line; 8]], tmp: &mut MomentTmp, sums: &mut [QuadSums; 2]) -> [Size; 2];
            fft_tile(data: &mut [u64], lanes: usize, stages: &[u64]);
            fft_pass[const N](parts: [&mut [u64]; N], lanes: usize, stages: &[u64], h: usize, j0: usize);
            fft_load(coeffs: &[[u64; 8]], powers: &mut [u64; 8], step: u64, rows: [&mut [u64]; 8]);
            fft_load_one(coeffs: &[[u64; 8]], m: usize, powers: &mut [u64; 8], step: u64, tiles: &mut [&mut [u64]; 8]);
            add_scaled(y: &mut [u64], x: &[u64], c: u64);
            layer(l: &Edges<'_>, x: &mut [[u64; 8]], out: &mut [[u64; 8]], squares: &mut [[u64; 8]], big: &mut [bool]);
            gather(x: &[u64], out: &mut [[u64; 8]]);
            spread(x: &[[u64; 8]], out: &mut [u64]);
        }
    };
}
use packed_api;
macro_rules! declare {
    ($($name:ident $([const $n:ident])? ($($arg:ident: $ty:ty),*) $(-> $ret:ty)?;)*) => {
        pub(crate) trait Packed: Copy + Send + Sync {
            $( fn $name $(<const $n: usize>)? (self, $($arg: $ty),*) $(-> $ret)?; )*
        }
    };
}
packed_api!(declare);

#[cfg(test)]
mod tests;
