//! Grouped layer passes for the replayed prover. Every wire round message
//! is an exact field sum over rows and columns, so the bytes do not depend
//! on how it is computed; the tests compare with the per-round scans of
//! replay.rs and with the stored provers.
//!
//! The per-round scans regenerate each layer input lg(w) + lg(N) times.
//! Here one pass over the span answers a group of h consecutive wire
//! rounds, and the time rounds run in memory:
//! - With r rounds already bound, a row's layer input folds to the w/2^r
//!   pairs (u, v) = (X, B + D X) at the bound challenges (as Projection
//!   in replay.rs). Each block of 2^h consecutive pairs is extended to the
//!   grid {0, 1, inf}^h (inf: the difference of the values at 1 and 0) and
//!   the products u v are added up over blocks and rows, weighted by the
//!   row's time weight. Each round message of the group is then a sum over
//!   this table of 3^h entries, with weights 1 - z, z and z (z - 1) for
//!   the coordinates already bound in the group. This is the
//!   evaluation-basis grouping of Dao, DeStefano, Bagad, Domb and Thaler
//!   (ePrint 2026/587) and of the repository's moments.hpp.
//! - The last pass of a layer keeps its 2^h pairs per row and folds them
//!   once the group's challenges are known: those are the per-row pairs
//!   (X, B + D X) of the stored provers, and the lg(N) time rounds then
//!   run on N pairs exactly as in reduce_paced.
//! Passes per layer: one per group of the schedule (ReplayGroups). Extra
//! working storage: the table of 3^h entries per busy worker, N 2^h_last
//! pairs for the last pass, N pairs and N time weights.
use super::replay::Scratch;
use super::*;
use crate::cut::{Rows, MARK};
use crate::gl::{ext as q, Acc, AccE, Dot};
#[cfg(feature = "avx512")]
use crate::simd::{self, CellSums, Columns, Fold, Kernels, Line, Packed, PairColumns, BLOCK, GRIDS, SETTLE};
use q::X;
type XP = (X, X);

/// Group sizes of the wire rounds of one layer with lg(width) = m: a first
/// group of at most `first` rounds (on base-field inputs, where the grid
/// costs (3/2)^h products per column), middle groups of at most `mid`
/// rounds, and a last group of at most `last` rounds, whose 2^last pairs
/// per row are kept until its challenges are known.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReplayGroups {
    pub first: usize,
    pub mid: usize,
    pub last: usize,
}
impl ReplayGroups {
    pub const DEFAULT: Self = Self {
        first: 4,
        mid: 6,
        last: 4,
    };
    /// The group sizes for lg(width) = m; a width-one layer has one pass
    /// with no wire round.
    pub fn schedule(&self, m: usize) -> Vec<usize> {
        assert!(self.first >= 1 && self.mid >= 1 && self.last >= 1);
        assert!(self.first <= 12 && self.mid <= 12 && self.last <= 12);
        if m == 0 {
            return vec![0];
        }
        let first = m.min(self.first);
        let mut out = vec![first];
        let rest = m - first;
        if rest == 0 {
            return out;
        }
        let last = rest.min(self.last);
        let mid = rest - last;
        let parts = mid.div_ceil(self.mid);
        for i in 0..parts {
            // Near-equal parts, larger first.
            out.push(mid / parts + usize::from(i < mid % parts));
        }
        out.push(last);
        out
    }
    /// Passes over the span for a layer of the given width.
    pub fn passes(&self, width: usize) -> usize {
        self.schedule(lg(width)).len()
    }
}

/// Index tables for extending 2^h values to the grid {0, 1, inf}^h, with
/// coordinate k at digit k (base 3) and bit k of the binary index.
struct Grid {
    size: usize,
    place: Vec<usize>,
    steps: Vec<(u32, u32, u32)>,
}
impl Grid {
    fn new(h: usize) -> Self {
        let size = 3usize.pow(h as u32);
        let place = (0..1usize << h)
            .map(|t| (0..h).map(|k| (t >> k & 1) * 3usize.pow(k as u32)).sum())
            .collect();
        let mut steps = vec![];
        for k in 0..h {
            let p = 3usize.pow(k as u32);
            for g in 0..size {
                let digit = |i: usize| g / 3usize.pow(i as u32) % 3;
                if digit(k) == 2 && (k + 1..h).all(|i| digit(i) < 2) {
                    steps.push((g as u32, (g - p) as u32, (g - 2 * p) as u32));
                }
            }
        }
        Self { size, place, steps }
    }
    #[inline]
    fn extend_base(&self, g: &mut [u64]) {
        for &(d, a, b) in &self.steps {
            g[d as usize] = crate::gl::sub(g[a as usize], g[b as usize]);
        }
    }
    #[inline]
    fn extend(&self, g: &mut [X]) {
        for &(d, a, b) in &self.steps {
            g[d as usize] = q::sub(&g[a as usize], &g[b as usize]);
        }
    }
}

// The round message of round s of a group from its grid table: c sums
// digit s = 0, l digit s = inf, the later digits over {0, 1}, and the
// earlier digits with weights 1 - z, z, z (z - 1) at the group's earlier
// challenges.
fn group_message(table: &[E], h: usize, s: usize, z: &[E]) -> (E, E) {
    let mut c = E::ZERO;
    let mut l = E::ZERO;
    for (g, &v) in table.iter().enumerate() {
        let digit = |i: usize| g / 3usize.pow(i as u32) % 3;
        if (s + 1..h).any(|i| digit(i) == 2) || digit(s) == 1 {
            continue;
        }
        let mut coef = E::ONE;
        for (k, &zk) in z.iter().enumerate().take(s) {
            coef *= match digit(k) {
                0 => E::ONE - zk,
                1 => zk,
                _ => zk * (zk - E::ONE),
            };
        }
        if digit(s) == 0 {
            c += coef * v;
        } else {
            l += coef * v;
        }
    }
    (c, l)
}

/// Rows evaluated together by the batched prefix (Compiled::run_batch):
/// eight for spans of at least SPAN_8 rows, else four. A busy worker holds
/// three buffers of BATCH words per cell of the widest layer input (3 MiB
/// at width 2^14 and BATCH = 8), which would set the peak of short spans.
/// The unit tests use 32, so that their spans of 32 and 64 rows take the
/// eight-row batches and the shorter ones the four-row batches.
const SPAN_8: usize = if cfg!(test) { 32 } else { 2048 };

#[cfg(not(feature = "avx512"))]
#[derive(Default)]
struct Batch<const R: usize> {
    v: Vec<[u64; R]>,
    y: Vec<[u64; R]>,
    sq: Vec<[u64; R]>,
}

#[cfg(feature = "avx512")]
#[derive(Default)]
struct Batch<const R: usize> {
    v: Vec<[u64; R]>,
    y: Vec<[u64; R]>,
    sq: crate::fast::BatchScratch<R>,
}

/// One worker's state for a pass: the prefix-evaluation scratch (per row
/// and batched), the worker's grid table, and row buffers.
#[derive(Default)]
pub(super) struct Work {
    scratch: Scratch,
    b8: Batch<8>,
    b4: Batch<4>,
    x: Vec<u64>,
    k: Kernel,
}
#[cfg(not(feature = "avx512"))]
#[derive(Default)]
struct Kernel {
    acc: Vec<Dot<{ q::D }>>,
    row: Vec<AccE<{ q::D }>>,
    gu: Vec<X>,
    gb: Vec<u64>,
    gv: Vec<X>,
    u: Vec<X>,
    v: Vec<X>,
}
#[cfg(feature = "avx512")]
#[derive(Default)]
struct Kernel {
    acc: Vec<Dot<{ q::D }>>,
    row: Vec<AccE<{ q::D }>>,
    gu: Vec<X>,
    gb: Vec<u64>,
    gv: Vec<X>,
    u: Vec<X>,
    v: Vec<X>,
    // Packed kernels: the table (r > 0; the first pass uses acc), the
    // products added since its last settle, the pairs of a row, and grids.
    sums: Vec<CellSums>,
    added: usize,
    cells: Vec<[u64; 8]>,
    grids: Vec<[Line; GRIDS]>,
    row_sums: Vec<[Line; 3]>,
    totals: Vec<[u64; 4]>,
    base: Vec<[Line; 2]>,
}
#[cfg(feature = "avx512")]
impl Kernel {
    // Add this worker's table to `table`.
    fn add_to(&self, table: &mut [X]) {
        for (x, acc) in table.iter_mut().zip(&self.acc) {
            *x = q::add(x, &acc.get::<{ q::W }>());
        }
        for (x, sums) in table.iter_mut().zip(&self.sums) {
            let sum = sums.total();
            *x = q::add(x, &std::array::from_fn(|k| sum[k]));
        }
    }
}

#[cfg(feature = "avx512")]
// The coefficients of a pass in the form of the packed kernels.
enum Coefficients {
    // The first pass, on two blocks of base-field cells at a time.
    Base(PairColumns),
    // Later passes: the sums over blocks of 2^r columns.
    Blocks(Columns),
}

#[cfg(not(feature = "avx512"))]
// Row-independent data of one pass.
struct Pass<'a> {
    prefix: &'a [Layer],
    b: &'a [X],
    d: &'a [X],
    wt: &'a [X],
    grid: Grid,
    h: usize,
    r: usize,
    last: bool,
    // r > 0: the multilinear basis of the bound challenges, d scaled by it
    // and the block sums of b scaled by it.
    a: Vec<X>,
    dd: Vec<X>,
    bsum: Vec<X>,
}

#[cfg(feature = "avx512")]
// Row-independent data of one pass.
struct Pass<'a> {
    prefix: &'a [Layer],
    b: &'a [X],
    d: &'a [X],
    wt: &'a [X],
    grid: Grid,
    h: usize,
    r: usize,
    last: bool,
    // r > 0: the multilinear basis of the bound challenges, d scaled by it
    // and the block sums of b scaled by it.
    a: Vec<X>,
    dd: Vec<X>,
    bsum: Vec<X>,
    packed: Option<(Kernels, Coefficients)>,
}

impl Pass<'_> {
    #[cfg(feature = "avx512")]
    // Prepare the packed kernels, for the shapes they handle: not a first
    // pass that is also the last (width at most 2^first), nor blocks longer
    // than BLOCK, nor more grid pairs per row than one limb sum takes.
    fn pack(mut self, kernels: Option<Kernels>) -> Self {
        let (width, span) = (self.b.len(), 1usize << self.h);
        self.packed = kernels.filter(|_| q::D == 4).and_then(|k| {
            if self.r > 0 {
                let block = 1usize << self.r;
                let a: Vec<X> = (0..width).map(|i| self.a[i % block]).collect();
                (block <= BLOCK && width >= 8)
                    .then(|| (k, Coefficients::Blocks(Columns::new(&a, &self.dd, &self.bsum, block, width / block))))
            } else {
                (!self.last && 2 * span <= width && width / span <= 2 * SETTLE)
                    .then(|| (k, Coefficients::Base(PairColumns::new(self.b, self.d, span))))
            }
        });
        self
    }
    #[cfg(feature = "avx512")]
    // kernel on the packed kernels.
    fn packed_kernel(&self, k: Kernels, coefficients: &Coefficients, j: usize, x: &[u64], s: &mut Kernel) -> Vec<XP> {
        let size = self.grid.size;
        let span = 1usize << self.h;
        let w = &self.wt[j];
        let cols = match coefficients {
            Coefficients::Base(cols) => {
                s.acc.resize(size, Dot::default());
                s.base.resize(size, [Line::ZERO; 2]);
                s.totals.resize(size, [0; 4]);
                s.row_sums.clear();
                s.row_sums.resize(size, [Line::ZERO; 3]);
                for (p, x) in x.chunks_exact(2 * span).enumerate() {
                    if x.iter().any(|&v| v != 0) {
                        let (place, steps) = (&self.grid.place, &self.grid.steps);
                        k.grid_base(cols, p * span, x, place, steps, &mut s.base, &mut s.row_sums);
                    }
                }
                k.half_totals(&s.row_sums, &mut s.totals);
                for (acc, r) in s.acc.iter_mut().zip(&s.totals) {
                    acc.mac(&std::array::from_fn(|k| r[k]), w);
                }
                return vec![];
            }
            Coefficients::Blocks(cols) => cols,
        };
        let block = 1usize << self.r;
        let per = BLOCK.min(x.len()) / block;
        s.cells.resize(x.len() / block, [0; 8]);
        for (i, (x, cells)) in x.chunks(per * block).zip(s.cells.chunks_mut(per)).enumerate() {
            k.block_sums(cols, i * per, x, cells);
        }
        let half = |cell: &[u64; 8], i: usize| -> X { std::array::from_fn(|k| cell[4 * i + k]) };
        let mut out = vec![];
        if self.last {
            out.extend(s.cells.iter().map(|c| (half(c, 0), half(c, 1))));
        }
        k.scale(&mut s.cells, &Fold::first(w));
        s.sums.resize(size, CellSums::default());
        s.grids.resize(size, [Line::ZERO; GRIDS]);
        let mut count = 0;
        for cells in s.cells.chunks_exact(span) {
            // u = 0 on the whole grid.
            if cells.iter().all(|c| c[..4] == [0; 4]) {
                continue;
            }
            for (c, &at) in cells.iter().zip(&self.grid.place) {
                s.grids[at][count] = Line(*c);
            }
            count += 1;
            if count == GRIDS {
                flush(k, &self.grid.steps, &mut count, &mut s.grids, &mut s.sums, &mut s.added);
            }
        }
        flush(k, &self.grid.steps, &mut count, &mut s.grids, &mut s.sums, &mut s.added);
        out
    }
    #[cfg(not(feature = "avx512"))]
    // One row: add its weighted grid products to the worker's table and,
    // in the last pass, return its 2^h unweighted pairs.
    fn row(&self, j: usize, row: &[u64], s: &mut Work) -> Vec<XP> {
        let x = s.scratch.layer_input(self.prefix, row);
        self.kernel(j, x, &mut s.k)
    }

    #[cfg(feature = "avx512")]
    // One row: add its weighted grid products to the worker's table and,
    // in the last pass, return its 2^h unweighted pairs.
    fn row(&self, j: usize, row: &[u64], s: &mut Work) -> Vec<XP> {
        let x = s.scratch.layer_input(self.prefix, row);
        self.kernel(j, x, &mut s.k)
    }

    #[cfg(not(feature = "avx512"))]
    // The rows of a range, R at a time through the prefix.
    fn range<const R: usize>(&self, rows: crate::cut::RangeRows<'_>, s: &mut Work) -> Vec<Vec<XP>> {
        let mut out = vec![];
        let mut pending: Vec<(usize, Vec<u64>)> = Vec::with_capacity(R);
        let flush = |pending: &mut Vec<(usize, Vec<u64>)>, s: &mut Work, out: &mut Vec<Vec<XP>>| {
            if pending.len() < R || self.prefix.is_empty() {
                for (j, row) in pending.drain(..) {
                    out.push(self.row(j, &row, s));
                }
                return;
            }
            let Work { b8, b4, x, k, .. } = s;
            let b: &mut Batch<R> = match (R, b8 as &mut dyn std::any::Any, b4 as &mut dyn std::any::Any) {
                (8, b, _) | (4, _, b) => b.downcast_mut().unwrap(),
                _ => unreachable!(),
            };
            let g = pending[0].1.len();
            b.v.clear();
            b.v.extend((0..g).map(|i| std::array::from_fn(|r| pending[r].1[i])));
            for l in self.prefix {
                b.y.resize(l.output(), [0; R]);
                l.fast.run_batch::<R>(&b.v, &mut b.y, &mut b.sq);
                std::mem::swap(&mut b.v, &mut b.y);
            }
            for (r, (j, _)) in pending.drain(..).enumerate() {
                x.clear();
                x.extend(b.v.iter().map(|c| c[r]));
                out.push(self.kernel(j, x, k));
            }
        };
        for (j, row, _) in rows {
            pending.push((j, row));
            if pending.len() == R {
                flush(&mut pending, s, &mut out);
            }
        }
        flush(&mut pending, s, &mut out);
        out
    }

    #[cfg(feature = "avx512")]
    // The rows of a range, R at a time through the prefix.
    fn range<const R: usize>(&self, rows: crate::cut::RangeRows<'_>, s: &mut Work) -> Vec<Vec<XP>> {
        let mut out = vec![];
        let mut pending: Vec<(usize, Vec<u64>)> = Vec::with_capacity(R);
        let flush = |pending: &mut Vec<(usize, Vec<u64>)>, s: &mut Work, out: &mut Vec<Vec<XP>>| {
            if pending.len() < R || self.prefix.is_empty() {
                for (j, row) in pending.drain(..) {
                    out.push(self.row(j, &row, s));
                }
                return;
            }
            let Work { b8, b4, x, k, .. } = s;
            let b: &mut Batch<R> = match (R, b8 as &mut dyn std::any::Any, b4 as &mut dyn std::any::Any) {
                (8, b, _) | (4, _, b) => b.downcast_mut().unwrap(),
                _ => unreachable!(),
            };
            let g = pending[0].1.len();
            b.v.clear();
            b.v.extend((0..g).map(|i| std::array::from_fn(|r| pending[r].1[i])));
            for l in self.prefix {
                b.y.resize(l.output(), [0; R]);
                l.fast.run_batch::<R>(&mut b.v, &mut b.y, &mut b.sq);
                std::mem::swap(&mut b.v, &mut b.y);
            }
            for (r, (j, _)) in pending.drain(..).enumerate() {
                x.clear();
                x.extend(b.v.iter().map(|c| c[r]));
                out.push(self.kernel(j, x, k));
            }
        };
        for (j, row, _) in rows {
            pending.push((j, row));
            if pending.len() == R {
                flush(&mut pending, s, &mut out);
            }
        }
        flush(&mut pending, s, &mut out);
        out
    }

    #[cfg(not(feature = "avx512"))]
    // The pass on one row's layer input x.
    fn kernel(&self, j: usize, x: &[u64], s: &mut Kernel) -> Vec<XP> {
        let width = self.b.len();
        let size = self.grid.size;
        let span = 1usize << self.h;
        if s.acc.len() != size {
            s.acc = vec![Dot::default(); size];
        }
        let mut out = vec![];
        if self.r == 0 {
            // Base-field inputs: u = x and v = b + d x per column.
            s.row.clear();
            s.row.resize(size, AccE::default());
            s.gb.resize(size, 0);
            s.gv.resize(size, q::ZERO);
            for blk in 0..width / span {
                let xs = &x[blk * span..(blk + 1) * span];
                // A block of zero inputs has u = 0 on the whole grid.
                if !self.last && xs.iter().all(|&v| v == 0) {
                    continue;
                }
                for (t, &xt) in xs.iter().enumerate() {
                    let i = blk * span + t;
                    let mut v = AccE::<{ q::D }>::default();
                    for k in 0..q::D {
                        v.0[k] = Acc::new(self.b[i][k]);
                    }
                    v.mac(&self.d[i], xt);
                    let v = v.get();
                    let p = self.grid.place[t];
                    s.gb[p] = xt;
                    s.gv[p] = v;
                    if self.last {
                        let mut u = q::ZERO;
                        u[0] = xt;
                        out.push((u, v));
                    }
                }
                self.grid.extend_base(&mut s.gb);
                self.grid.extend(&mut s.gv);
                for (acc, (v, &u)) in s.row.iter_mut().zip(s.gv.iter().zip(&s.gb)) {
                    acc.mac(v, u);
                }
            }
            let w = &self.wt[j];
            for (acc, r) in s.acc.iter_mut().zip(&s.row) {
                acc.mac(&r.get(), w);
            }
        } else {
            let blk = 1usize << self.r;
            let count = width / blk;
            s.u.clear();
            s.v.clear();
            for k in 0..count {
                let xs = &x[k * blk..(k + 1) * blk];
                let mut u = AccE::<{ q::D }>::default();
                let mut v = AccE::<{ q::D }>::default();
                for (t, &xt) in xs.iter().enumerate() {
                    if xt != 0 {
                        u.mac(&self.a[t], xt);
                        v.mac(&self.dd[k * blk + t], xt);
                    }
                }
                s.u.push(u.get());
                s.v.push(q::add(&v.get(), &self.bsum[k]));
            }
            if self.last {
                out.extend(s.u.iter().copied().zip(s.v.iter().copied()));
            }
            let w = &self.wt[j];
            for u in s.u.iter_mut() {
                *u = q::mul(u, w);
            }
            s.gu.resize(size, q::ZERO);
            s.gv.resize(size, q::ZERO);
            for sb in 0..count / span {
                if s.u[sb * span..(sb + 1) * span].iter().all(|u| *u == q::ZERO) {
                    continue;
                }
                for t in 0..span {
                    let p = self.grid.place[t];
                    s.gu[p] = s.u[sb * span + t];
                    s.gv[p] = s.v[sb * span + t];
                }
                self.grid.extend(&mut s.gu);
                self.grid.extend(&mut s.gv);
                for (acc, (u, v)) in s.acc.iter_mut().zip(s.gu.iter().zip(&s.gv)) {
                    acc.mac(u, v);
                }
            }
        }
        out
    }

    #[cfg(feature = "avx512")]
    // The pass on one row's layer input x.
    fn kernel(&self, j: usize, x: &[u64], s: &mut Kernel) -> Vec<XP> {
        if let Some((k, coefficients)) = &self.packed {
            return self.packed_kernel(*k, coefficients, j, x, s);
        }
        let width = self.b.len();
        let size = self.grid.size;
        let span = 1usize << self.h;
        if s.acc.len() != size {
            s.acc = vec![Dot::default(); size];
        }
        let mut out = vec![];
        if self.r == 0 {
            // Base-field inputs: u = x and v = b + d x per column.
            s.row.clear();
            s.row.resize(size, AccE::default());
            s.gb.resize(size, 0);
            s.gv.resize(size, q::ZERO);
            for blk in 0..width / span {
                let xs = &x[blk * span..(blk + 1) * span];
                // A block of zero inputs has u = 0 on the whole grid.
                if !self.last && xs.iter().all(|&v| v == 0) {
                    continue;
                }
                for (t, &xt) in xs.iter().enumerate() {
                    let i = blk * span + t;
                    let mut v = AccE::<{ q::D }>::default();
                    for k in 0..q::D {
                        v.0[k] = Acc::new(self.b[i][k]);
                    }
                    v.mac(&self.d[i], xt);
                    let v = v.get();
                    let p = self.grid.place[t];
                    s.gb[p] = xt;
                    s.gv[p] = v;
                    if self.last {
                        let mut u = q::ZERO;
                        u[0] = xt;
                        out.push((u, v));
                    }
                }
                self.grid.extend_base(&mut s.gb);
                self.grid.extend(&mut s.gv);
                for (acc, (v, &u)) in s.row.iter_mut().zip(s.gv.iter().zip(&s.gb)) {
                    acc.mac(v, u);
                }
            }
            let w = &self.wt[j];
            for (acc, r) in s.acc.iter_mut().zip(&s.row) {
                acc.mac(&r.get(), w);
            }
        } else {
            let blk = 1usize << self.r;
            let count = width / blk;
            s.u.clear();
            s.v.clear();
            for k in 0..count {
                let xs = &x[k * blk..(k + 1) * blk];
                let mut u = AccE::<{ q::D }>::default();
                let mut v = AccE::<{ q::D }>::default();
                for (t, &xt) in xs.iter().enumerate() {
                    if xt != 0 {
                        u.mac(&self.a[t], xt);
                        v.mac(&self.dd[k * blk + t], xt);
                    }
                }
                s.u.push(u.get());
                s.v.push(q::add(&v.get(), &self.bsum[k]));
            }
            if self.last {
                out.extend(s.u.iter().copied().zip(s.v.iter().copied()));
            }
            let w = &self.wt[j];
            for u in s.u.iter_mut() {
                *u = q::mul(u, w);
            }
            s.gu.resize(size, q::ZERO);
            s.gv.resize(size, q::ZERO);
            for sb in 0..count / span {
                if s.u[sb * span..(sb + 1) * span].iter().all(|u| *u == q::ZERO) {
                    continue;
                }
                for t in 0..span {
                    let p = self.grid.place[t];
                    s.gu[p] = s.u[sb * span + t];
                    s.gv[p] = s.v[sb * span + t];
                }
                self.grid.extend(&mut s.gu);
                self.grid.extend(&mut s.gv);
                for (acc, (u, v)) in s.acc.iter_mut().zip(s.gu.iter().zip(&s.gv)) {
                    acc.mac(u, v);
                }
            }
        }
        out
    }
}

#[cfg(feature = "avx512")]
// The products of the first `count` grids, which are then free again.
fn flush(
    k: Kernels,
    steps: &[(u32, u32, u32)],
    count: &mut usize,
    grids: &mut [[Line; GRIDS]],
    sums: &mut [CellSums],
    added: &mut usize,
) {
    if *added + *count > SETTLE {
        k.settle(sums);
        *added = 0;
    }
    k.grid_cells(steps, *count, grids, sums);
    *added += *count;
    *count = 0;
}

#[cfg(not(feature = "avx512"))]
/// reduce_replayed with grouped passes. Same messages, coins and output
/// as replay.rs and reduce_paced.
pub(crate) async fn reduce_grouped<F: Fn(&[u64]) -> (Vec<u64>, Vec<u64>)>(
    m: &Machine,
    rows: &Rows<'_, F>,
    groups: ReplayGroups,
    wire: &[E],
    rho: E,
    coins: &mut Coins,
    dst: &mut Vec<u8>,
    clock: &mut Pace,
) -> Reduction {
    let n = rows.plan.n;
    let mut red = Reduction {
        h: E::ZERO,
        prev: vec![],
        out: wire.to_vec(),
        top: E::ZERO,
        bias: E::ZERO,
        last: E::ZERO,
    };
    for (k, layer) in m.layers.iter().enumerate().rev() {
        let top = k + 1 == m.layers.len();
        let (bias, b, d) = layer.scatter(&red.out);
        red.out = Vec::new();
        let mut t = if top {
            let mut power = E::ONE;
            let weight = rows.costs.as_ref().map(|c| clock.set_weight(c.top));
            let timer = rows.trace.start();
            rows.scan_fold(
                clock,
                |_, row, next, _: &mut ()| {
                    let live = next.len();
                    weighted(&wire[..live], next) + weighted(&wire[live..], &row[live..]) - bias
                },
                |_, v: E| {
                    red.top += power * v;
                    power *= rho;
                },
            )
            .await;
            if let Some(w) = weight {
                let c = clock.set_weight(w);
                rows.trace.add("top scan row", timer, c * n);
            }
            red.bias = bias;
            coins.send(dst, 210, &[red.top]);
            red.top
        } else {
            red.h - bias
        };
        let weights = if top { geom(rho, n) } else { basis(&red.prev) };
        let wt = q::vec(&weights);
        drop(weights);
        let (bx, dx) = (q::vec(&b), q::vec(&d));
        let width = layer.input;
        let mut bits: Vec<E> = vec![];
        let mut pairs: Vec<Pair> = vec![];
        let schedule = groups.schedule(lg(width));
        for (p, &h) in schedule.iter().enumerate() {
            let r = bits.len();
            let last = p + 1 == schedule.len();
            let (a, dd, bsum) = if r == 0 {
                (vec![], vec![], vec![])
            } else {
                let a = q::basis(&q::vec(&bits));
                let dd: Vec<X> = dx
                    .iter()
                    .enumerate()
                    .map(|(i, v)| q::mul(v, &a[i % a.len()]))
                    .collect();
                let bsum = bx.chunks_exact(a.len()).map(|ch| q::dot(ch, &a)).collect();
                (a, dd, bsum)
            };
            let pass = Pass {
                prefix: &m.layers[..k],
                b: &bx,
                d: &dx,
                wt: &wt,
                grid: Grid::new(h),
                h,
                r,
                last,
                a,
                dd,
                bsum,
            };
            let span = 1usize << h;
            let timer = std::time::Instant::now();
            let mut kept: Vec<XP> = if last {
                Vec::with_capacity(n * span)
            } else {
                vec![]
            };
            let weight = rows.costs.as_ref().map(|c| clock.set_weight(c.layer[k][p]));
            let ptimer = rows.trace.start();
            let states = if rows.parallel() {
                // Ranges of MARK rows from checkpoints, prefixes in batches.
                let per = 4 * rayon::current_num_threads().max(1);
                rows.scan_ranges(
                    clock,
                    MARK,
                    per,
                    |_, range, s: &mut Work| {
                        if n >= SPAN_8 {
                            pass.range::<8>(range, s)
                        } else {
                            pass.range::<4>(range, s)
                        }
                    },
                    |t0, outs: Vec<Vec<XP>>| {
                        if last {
                            assert_eq!(kept.len(), t0 * span);
                            kept.extend(outs.into_iter().flatten());
                        }
                    },
                )
                .await
            } else {
                rows.scan_fold(
                    clock,
                    |j, row, _, s: &mut Work| pass.row(j, row, s),
                    |j, out: Vec<XP>| {
                        if last {
                            assert_eq!(kept.len(), j * span);
                            kept.extend(out);
                        }
                    },
                )
                .await
            };
            let mut table = vec![q::ZERO; pass.grid.size];
            for s in &states {
                for (x, acc) in table.iter_mut().zip(&s.k.acc) {
                    *x = q::add(x, &acc.get::<{ q::W }>());
                }
            }
            drop(states);
            if std::env::var_os("IVC17_GROUP_TIMES").is_some() {
                eprintln!(
                    "[group] layer {k} pass {p} r {r} h {h} last {last}: {:.3} s",
                    timer.elapsed().as_secs_f64()
                );
            }
            let table = q::back(&table);
            let mut z = vec![];
            for s in 0..h {
                let (c, l) = group_message(&table, h, s, &z);
                let zs = message(coins, dst, 211, c, l);
                z.push(zs);
                bits.push(zs);
                t = wire_eval(t, zs, c, l);
            }
            if last {
                let e = q::basis(&q::vec(&z));
                pairs = kept
                    .par_chunks_exact(span)
                    .map(|row| {
                        let (mut x, mut y) = (Dot::<{ q::D }>::default(), Dot::<{ q::D }>::default());
                        for ((u, v), w) in row.iter().zip(&e) {
                            x.mac(u, w);
                            y.mac(v, w);
                        }
                        (q::to(x.get::<{ q::W }>()), q::to(y.get::<{ q::W }>()))
                    })
                    .collect();
            }
            if let Some(w) = weight {
                let c = clock.set_weight(w);
                rows.trace.add(&format!("layer {k} pass {p}"), ptimer, c * n);
            }
        }
        drop(wt);
        assert_eq!(pairs.len(), n);
        let mut time = vec![];
        let mut r = rho;
        for i in 0..lg(n) {
            let count = pairs.len() / 2;
            let suffix = if top {
                geom(r * r, count)
            } else {
                basis(&red.prev[i + 1..])
            };
            let mut c = E::ZERO;
            let mut l = E::ZERO;
            for (p, &w) in pairs.chunks_exact(2).zip(&suffix) {
                c += w
                    * (if top {
                        product(p[1])
                    } else {
                        product(p[1]) - product(p[0])
                    });
                l += w * leading(p[0], p[1]);
            }
            let z = message(coins, dst, 212, c, l);
            time.push(z);
            t = time_eval(t, z, if top { r } else { red.prev[i] }, top, c, l);
            for j in 0..count {
                pairs[j] = fold(pairs[2 * j], pairs[2 * j + 1], z)
            }
            pairs.truncate(count);
            r *= r;
        }
        (red.h, red.out, red.last) = finish_layer(pairs[0], t, basis(&bits), &b, &d, coins, dst);
        red.prev = time;
    }
    red
}

#[cfg(feature = "avx512")]
/// reduce_replayed with grouped passes. Same messages, coins and output
/// as replay.rs and reduce_paced.
pub(crate) async fn reduce_grouped<F: Fn(&[u64]) -> (Vec<u64>, Vec<u64>)>(
    m: &Machine,
    rows: &Rows<'_, F>,
    groups: ReplayGroups,
    wire: &[E],
    rho: E,
    coins: &mut Coins,
    dst: &mut Vec<u8>,
    clock: &mut Pace,
) -> Reduction {
    let n = rows.plan.n;
    let mut red = Reduction {
        h: E::ZERO,
        prev: vec![],
        out: wire.to_vec(),
        top: E::ZERO,
        bias: E::ZERO,
        last: E::ZERO,
    };
    for (k, layer) in m.layers.iter().enumerate().rev() {
        let top = k + 1 == m.layers.len();
        let (bias, b, d) = layer.scatter(&red.out);
        red.out = Vec::new();
        let mut t = if top {
            let mut power = E::ONE;
            let weight = rows.costs.as_ref().map(|c| clock.set_weight(c.top));
            let timer = rows.trace.start();
            rows.scan_fold(
                clock,
                |_, row, next, _: &mut ()| {
                    let live = next.len();
                    weighted(&wire[..live], next) + weighted(&wire[live..], &row[live..]) - bias
                },
                |_, v: E| {
                    red.top += power * v;
                    power *= rho;
                },
            )
            .await;
            if let Some(w) = weight {
                let c = clock.set_weight(w);
                rows.trace.add("top scan row", timer, c * n);
            }
            red.bias = bias;
            coins.send(dst, 210, &[red.top]);
            red.top
        } else {
            red.h - bias
        };
        let weights = if top { geom(rho, n) } else { basis(&red.prev) };
        let wt = q::vec(&weights);
        drop(weights);
        let (bx, dx) = (q::vec(&b), q::vec(&d));
        let width = layer.input;
        let mut bits: Vec<E> = vec![];
        let mut pairs: Vec<Pair> = vec![];
        let schedule = groups.schedule(lg(width));
        for (p, &h) in schedule.iter().enumerate() {
            let r = bits.len();
            let last = p + 1 == schedule.len();
            let (a, dd, bsum) = if r == 0 {
                (vec![], vec![], vec![])
            } else {
                let a = q::basis(&q::vec(&bits));
                let dd: Vec<X> = dx
                    .iter()
                    .enumerate()
                    .map(|(i, v)| q::mul(v, &a[i % a.len()]))
                    .collect();
                let bsum = bx.chunks_exact(a.len()).map(|ch| q::dot(ch, &a)).collect();
                (a, dd, bsum)
            };
            let pass = Pass {
                prefix: &m.layers[..k],
                b: &bx,
                d: &dx,
                wt: &wt,
                grid: Grid::new(h),
                h,
                r,
                last,
                a,
                dd,
                bsum,
                packed: None,
            }
            .pack(simd::kernels());
            let span = 1usize << h;
            let timer = std::time::Instant::now();
            let mut kept: Vec<XP> = if last {
                Vec::with_capacity(n * span)
            } else {
                vec![]
            };
            let weight = rows.costs.as_ref().map(|c| clock.set_weight(c.layer[k][p]));
            let ptimer = rows.trace.start();
            let states = if rows.parallel() {
                // Ranges of MARK rows from checkpoints, prefixes in batches.
                let per = 4 * rayon::current_num_threads().max(1);
                rows.scan_ranges(
                    clock,
                    MARK,
                    per,
                    |_, range, s: &mut Work| {
                        if n >= SPAN_8 {
                            pass.range::<8>(range, s)
                        } else {
                            pass.range::<4>(range, s)
                        }
                    },
                    |t0, outs: Vec<Vec<XP>>| {
                        if last {
                            assert_eq!(kept.len(), t0 * span);
                            kept.extend(outs.into_iter().flatten());
                        }
                    },
                )
                .await
            } else {
                rows.scan_fold(
                    clock,
                    |j, row, _, s: &mut Work| pass.row(j, row, s),
                    |j, out: Vec<XP>| {
                        if last {
                            assert_eq!(kept.len(), j * span);
                            kept.extend(out);
                        }
                    },
                )
                .await
            };
            let mut table = vec![q::ZERO; pass.grid.size];
            for s in &states {
                s.k.add_to(&mut table);
            }
            drop(states);
            if std::env::var_os("IVC17_GROUP_TIMES").is_some() {
                eprintln!(
                    "[group] layer {k} pass {p} r {r} h {h} last {last}: {:.3} s",
                    timer.elapsed().as_secs_f64()
                );
            }
            let table = q::back(&table);
            let mut z = vec![];
            for s in 0..h {
                let (c, l) = group_message(&table, h, s, &z);
                let zs = message(coins, dst, 211, c, l);
                z.push(zs);
                bits.push(zs);
                t = wire_eval(t, zs, c, l);
            }
            if last {
                let e = q::basis(&q::vec(&z));
                pairs = kept
                    .par_chunks_exact(span)
                    .map(|row| {
                        let (mut x, mut y) = (Dot::<{ q::D }>::default(), Dot::<{ q::D }>::default());
                        for ((u, v), w) in row.iter().zip(&e) {
                            x.mac(u, w);
                            y.mac(v, w);
                        }
                        (q::to(x.get::<{ q::W }>()), q::to(y.get::<{ q::W }>()))
                    })
                    .collect();
            }
            if let Some(w) = weight {
                let c = clock.set_weight(w);
                rows.trace.add(&format!("layer {k} pass {p}"), ptimer, c * n);
            }
        }
        drop(wt);
        assert_eq!(pairs.len(), n);
        let mut time = vec![];
        let mut r = rho;
        for i in 0..lg(n) {
            let count = pairs.len() / 2;
            let suffix = if top {
                geom(r * r, count)
            } else {
                basis(&red.prev[i + 1..])
            };
            let mut c = E::ZERO;
            let mut l = E::ZERO;
            for (p, &w) in pairs.chunks_exact(2).zip(&suffix) {
                c += w
                    * (if top {
                        product(p[1])
                    } else {
                        product(p[1]) - product(p[0])
                    });
                l += w * leading(p[0], p[1]);
            }
            let z = message(coins, dst, 212, c, l);
            time.push(z);
            t = time_eval(t, z, if top { r } else { red.prev[i] }, top, c, l);
            for j in 0..count {
                pairs[j] = fold(pairs[2 * j], pairs[2 * j + 1], z)
            }
            pairs.truncate(count);
            r *= r;
        }
        (red.h, red.out, red.last) = finish_layer(pairs[0], t, basis(&bits), &b, &d, coins, dst);
        red.prev = time;
    }
    red
}

#[cfg(not(feature = "avx512"))]
/// Benchmark support (not part of the prover): single-thread time per row
/// of each pass kernel of the default schedule for layer k, on the layer-k
/// inputs of the given rows, with pseudo-random b, d, weights and
/// challenges. Returns (r, h, microseconds per row).
#[doc(hidden)]
pub fn bench_kernels(m: &Machine, rows: &[Vec<u64>], k: usize, groups: ReplayGroups) -> Vec<(usize, usize, f64)> {
    let layer = &m.layers[k];
    let width = layer.input;
    let mut scratch = Scratch::default();
    let inputs: Vec<Vec<u64>> = rows
        .iter()
        .map(|r| scratch.layer_input(&m.layers[..k], r).to_vec())
        .collect();
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed % crate::MOD
    };
    let mut x4 = || -> X { std::array::from_fn(|_| next()) };
    let bx: Vec<X> = (0..width).map(|_| x4()).collect();
    let dx: Vec<X> = (0..width).map(|_| x4()).collect();
    let wt: Vec<X> = (0..rows.len()).map(|_| x4()).collect();
    let mut bits: Vec<X> = vec![];
    let mut out = vec![];
    let schedule = groups.schedule(lg(width));
    for (p, &h) in schedule.iter().enumerate() {
        let r = bits.len();
        let (a, dd, bsum) = if r == 0 {
            (vec![], vec![], vec![])
        } else {
            let a = q::basis(&bits);
            let dd = dx.iter().enumerate().map(|(i, v)| q::mul(v, &a[i % a.len()])).collect();
            let bsum = bx.chunks_exact(a.len()).map(|ch| q::dot(ch, &a)).collect();
            (a, dd, bsum)
        };
        let pass = Pass {
            prefix: &[],
            b: &bx,
            d: &dx,
            wt: &wt,
            grid: Grid::new(h),
            h,
            r,
            last: p + 1 == schedule.len(),
            a,
            dd,
            bsum,
        };
        let mut kern = Kernel::default();
        let t = std::time::Instant::now();
        let mut keep = 0usize;
        for (j, x) in inputs.iter().enumerate() {
            keep += pass.kernel(j, x, &mut kern).len();
        }
        out.push((r, h, t.elapsed().as_secs_f64() * 1e6 / rows.len() as f64));
        std::hint::black_box(keep);
        for _ in 0..h {
            bits.push(x4());
        }
    }
    out
}

#[cfg(feature = "avx512")]
/// Benchmark support (not part of the prover): single-thread time per row
/// of each pass kernel of the default schedule for layer k, on the layer-k
/// inputs of the given rows, with pseudo-random b, d, weights and
/// challenges. Returns (r, h, microseconds per row).
#[doc(hidden)]
pub fn bench_kernels(m: &Machine, rows: &[Vec<u64>], k: usize, groups: ReplayGroups) -> Vec<(usize, usize, f64)> {
    let layer = &m.layers[k];
    let width = layer.input;
    let mut scratch = Scratch::default();
    let inputs: Vec<Vec<u64>> = rows
        .iter()
        .map(|r| scratch.layer_input(&m.layers[..k], r).to_vec())
        .collect();
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed % crate::MOD
    };
    let mut x4 = || -> X { std::array::from_fn(|_| next()) };
    let bx: Vec<X> = (0..width).map(|_| x4()).collect();
    let dx: Vec<X> = (0..width).map(|_| x4()).collect();
    let wt: Vec<X> = (0..rows.len()).map(|_| x4()).collect();
    let mut bits: Vec<X> = vec![];
    let mut out = vec![];
    let schedule = groups.schedule(lg(width));
    for (p, &h) in schedule.iter().enumerate() {
        let r = bits.len();
        let (a, dd, bsum) = if r == 0 {
            (vec![], vec![], vec![])
        } else {
            let a = q::basis(&bits);
            let dd = dx.iter().enumerate().map(|(i, v)| q::mul(v, &a[i % a.len()])).collect();
            let bsum = bx.chunks_exact(a.len()).map(|ch| q::dot(ch, &a)).collect();
            (a, dd, bsum)
        };
        let pass = Pass {
            prefix: &[],
            b: &bx,
            d: &dx,
            wt: &wt,
            grid: Grid::new(h),
            h,
            r,
            last: p + 1 == schedule.len(),
            a,
            dd,
            bsum,
            packed: None,
        }
        .pack(simd::kernels());
        let mut kern = Kernel::default();
        let t = std::time::Instant::now();
        let mut keep = 0usize;
        for (j, x) in inputs.iter().enumerate() {
            keep += pass.kernel(j, x, &mut kern).len();
        }
        out.push((r, h, t.elapsed().as_secs_f64() * 1e6 / rows.len() as f64));
        std::hint::black_box(keep);
        for _ in 0..h {
            bits.push(x4());
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schedules_cover_every_round() {
        for g in [
            ReplayGroups::DEFAULT,
            ReplayGroups { first: 1, mid: 1, last: 1 },
            ReplayGroups { first: 2, mid: 3, last: 1 },
            ReplayGroups { first: 3, mid: 7, last: 5 },
        ] {
            for m in 0..20 {
                let s = g.schedule(m);
                assert_eq!(s.iter().sum::<usize>(), m);
                assert!(s.iter().all(|&h| h <= g.first.max(g.mid).max(g.last)));
                assert!(m == 0 || s.iter().all(|&h| h >= 1));
                assert_eq!(s.len(), g.passes(1 << m));
            }
        }
        assert_eq!(ReplayGroups::DEFAULT.schedule(14), vec![4, 6, 4]);
        assert_eq!(ReplayGroups::DEFAULT.schedule(13), vec![4, 5, 4]);
        assert_eq!(ReplayGroups::DEFAULT.schedule(11), vec![4, 3, 4]);
        assert_eq!(ReplayGroups::DEFAULT.schedule(4), vec![4]);
        assert_eq!(ReplayGroups::DEFAULT.schedule(0), vec![0]);
    }

    #[cfg(feature = "avx512")]
    // Every pass of the schedules on rows like those of the SHA-256 layers:
    // the packed kernels give the table and the kept pairs of the scalar one.
    #[test]
    fn packed_kernels_match_scalar() {
        let Some(kernels) = simd::test_kernels().filter(|_| q::D == 4) else {
            return;
        };
        let mut seed = 0x71_2345u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed >> 2
        };
        let mut packed_passes = 0;
        for (m, groups, rows) in [
            (1usize, ReplayGroups::DEFAULT, 3usize),
            (4, ReplayGroups::DEFAULT, 5),
            (5, ReplayGroups::DEFAULT, 40),
            (6, ReplayGroups { first: 1, mid: 1, last: 1 }, 6),
            (8, ReplayGroups { first: 3, mid: 2, last: 2 }, 300),
            (11, ReplayGroups::DEFAULT, 70),
            (13, ReplayGroups { first: 2, mid: 6, last: 4 }, 5),
            (13, ReplayGroups::DEFAULT, 9),
            (14, ReplayGroups::DEFAULT, 9),
        ] {
            let width = 1usize << m;
            // The last sixteenth of the columns is a zero tail.
            let used = width - width / 16;
            let mut ext = |i: usize| -> X { std::array::from_fn(|_| if i < used { next() % MOD } else { 0 }) };
            let b: Vec<X> = (0..width).map(&mut ext).collect();
            let d: Vec<X> = (0..width).map(&mut ext).collect();
            let wt: Vec<X> = (0..rows).map(|_| ext(0)).collect();
            let challenges: Vec<X> = (0..m).map(|_| ext(0)).collect();
            let inputs: Vec<Vec<u64>> = (0..rows)
                .map(|row| {
                    (0..width)
                        .map(|i| match i {
                            _ if i >= used || row == 1 => 0,
                            _ if next() % 700 == 0 => next() % MOD,
                            _ => {
                                let bound = [8, 8, 1 << 18, 1 << 30, 1 << 38][i / 3 % 5];
                                crate::gl::sub(next() % (2 * bound), bound)
                            }
                        })
                        .collect()
                })
                .collect();
            let mut bits: Vec<X> = vec![];
            let schedule = groups.schedule(m);
            for (p, &h) in schedule.iter().enumerate() {
                let r = bits.len();
                let last = p + 1 == schedule.len();
                let run = |kernels: Option<Kernels>| {
                    let a = q::basis(&bits);
                    let pass = Pass {
                        prefix: &[],
                        b: &b,
                        d: &d,
                        wt: &wt,
                        grid: Grid::new(h),
                        h,
                        r,
                        last,
                        dd: d.iter().enumerate().map(|(i, v)| q::mul(v, &a[i % a.len()])).collect(),
                        bsum: b.chunks_exact(a.len()).map(|b| q::dot(b, &a)).collect(),
                        a,
                        packed: None,
                    }
                    .pack(kernels);
                    let mut k = Kernel::default();
                    let out: Vec<Vec<XP>> = inputs.iter().enumerate().map(|(j, x)| pass.kernel(j, x, &mut k)).collect();
                    let mut table = vec![q::ZERO; pass.grid.size];
                    k.add_to(&mut table);
                    (table, out, pass.packed.is_some())
                };
                let (table, out, _) = run(None);
                let (packed_table, packed_out, packed) = run(Some(kernels));
                assert_eq!(packed_table, table, "width 2^{m} pass {p}");
                assert_eq!(packed_out, out, "width 2^{m} pass {p}");
                packed_passes += usize::from(packed);
                bits.extend(&challenges[r..r + h]);
            }
        }
        assert!(packed_passes >= 20, "{packed_passes}");
    }

    // The grid messages equal the direct round sums of a product of two
    // multilinear tables, for every round of a group.
    #[test]
    fn grid_messages_match_direct_sums() {
        let mut seed = 0x1234_5678u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % crate::MOD
        };
        for h in 0..=4 {
            let grid = Grid::new(h);
            let blocks = 3;
            let u: Vec<X> = (0..blocks << h).map(|_| -> X { std::array::from_fn(|_| next()) }).collect();
            let v: Vec<X> = (0..blocks << h).map(|_| -> X { std::array::from_fn(|_| next()) }).collect();
            let mut table = vec![Dot::<{ q::D }>::default(); grid.size];
            for sb in 0..blocks {
                let mut gu = vec![q::ZERO; grid.size];
                let mut gv = vec![q::ZERO; grid.size];
                for t in 0..1 << h {
                    gu[grid.place[t]] = u[(sb << h) + t];
                    gv[grid.place[t]] = v[(sb << h) + t];
                }
                grid.extend(&mut gu);
                grid.extend(&mut gv);
                for g in 0..grid.size {
                    table[g].mac(&gu[g], &gv[g]);
                }
            }
            let table: Vec<E> = table.iter().map(|d| q::to(d.get::<{ q::W }>())).collect();
            // Direct: fold the pairs round by round.
            let mut pu: Vec<E> = q::back(&u);
            let mut pv: Vec<E> = q::back(&v);
            let mut z = vec![];
            for s in 0..h {
                let (mut c, mut l) = (E::ZERO, E::ZERO);
                for i in (0..pu.len()).step_by(2) {
                    c += pu[i] * pv[i];
                    l += (pu[i + 1] - pu[i]) * (pv[i + 1] - pv[i]);
                }
                assert_eq!(group_message(&table, h, s, &z), (c, l), "h {h} s {s}");
                let zs = q::to(std::array::from_fn(|_| next()));
                z.push(zs);
                // Fold bit s, which is now the lowest remaining bit.
                for i in 0..pu.len() / 2 {
                    pu[i] = pu[2 * i] + zs * (pu[2 * i + 1] - pu[2 * i]);
                    pv[i] = pv[2 * i] + zs * (pv[2 * i + 1] - pv[2 * i]);
                }
                pu.truncate(pu.len() / 2);
                pv.truncate(pv.len() / 2);
            }
        }
    }
}
