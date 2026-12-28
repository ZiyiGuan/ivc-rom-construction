#[cfg(feature = "avx512")]
use crate::simd::{self, Packed};
use crate::*;
use rayon::prelude::*;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;

// Deep packed traces keep the input of each group of layers. The reverse
// pass regenerates one group at a time. Layer zero always stays dense.
const CHECKPOINT_STRIDE: usize = 32;

// Lossless scratch representation for small signed hidden cells.
// Inputs and external states always stay in canonical u64 representation.
fn pack_word(chunk: &[u64]) -> u64 {
    let mut word = 0;
    for (i, &x) in chunk.iter().enumerate() {
        let v = if x >= MOD - 8 { x - (MOD - 8) } else { x + 8 };
        assert!(v < 16 && x < MOD, "hidden value out of packed range");
        word |= v << (4 * i);
    }
    word
}

fn pack_row(dst: &mut Vec<u64>, values: &[u64]) {
    assert_eq!(values.len() % 16, 0);
    dst.extend(values.chunks_exact(16).map(pack_word));
}

fn unpack_into(values: &[u64], out: &mut Vec<u64>) {
    out.clear();
    for &word in values {
        for i in 0..16 {
            let v = (word >> (4 * i)) & 15;
            out.push(if v < 8 { v + (MOD - 8) } else { v - 8 });
        }
    }
}

pub(crate) fn unpack_row(values: &[u64]) -> Vec<u64> {
    let mut out = Vec::with_capacity(values.len() * 16);
    unpack_into(values, &mut out);
    out
}

#[cfg(feature = "avx512")]
/// A vector of len words in the memory of `old` if that is large enough.
/// The content is arbitrary: callers write every word.
pub(crate) fn reuse(mut old: Vec<u64>, len: usize) -> Vec<u64> {
    if old.len() >= len {
        old.truncate(len);
        old
    } else {
        drop(old);
        vec![0; len]
    }
}

#[cfg(feature = "avx512")]
/// The cells of a row that its nibble codes cannot hold, and their values.
type Others = (Vec<u32>, Vec<u64>);

#[cfg(feature = "avx512")]
// The nibble codes of 16 cells, the first with index `at`, as in pack_word.
// A cell outside -8..8 gets code 8 (zero) and is added to others.
fn encode(cells: impl Iterator<Item = u64>, at: usize, others: &mut Others) -> u64 {
    let mut word = 0;
    for (i, x) in cells.enumerate() {
        let code = if x < 8 {
            x + 8
        } else if (MOD - 8..MOD).contains(&x) {
            x - (MOD - 8)
        } else {
            others.0.push((at + i) as u32);
            others.1.push(x);
            8
        };
        word |= code << (4 * i);
    }
    word
}

#[cfg(feature = "avx512")]
/// One worker's buffers for Machine::restore: for one row, and for eight
/// interleaved ones.
#[derive(Default)]
struct RowBuffers {
    one: [Vec<u64>; 3],
    v: Vec<[u64; 8]>,
    y: Vec<[u64; 8]>,
    scratch: fast::BatchScratch<8>,
}

/// A bias followed by triples of input index, linear and quadratic coefficients.
pub type SparseRow = (u64, Vec<(usize, u64, u64)>);

#[derive(Debug, Clone)]
pub struct Layer {
    pub(crate) input: usize,
    pub(crate) fast: fast::Compiled,
    bias: Vec<u64>,
    offset: Vec<usize>,
    edges: Vec<(usize, u64, u64)>,
}
impl Layer {
    /// Each output has a constant and (input, linear, square) triples.
    pub fn new(input: usize, rows: Vec<SparseRow>) -> Self {
        assert!(
            input.is_power_of_two()
                && rows.len().is_power_of_two()
                && input <= 1 << 30
                && rows.len() <= 1 << 30
        );
        let mut l = Self {
            input,
            fast: fast::Compiled::default(),
            bias: vec![],
            offset: vec![0],
            edges: vec![],
        };
        for (bias, es) in rows {
            assert!(bias < MOD);
            l.bias.push(bias);
            let mut sorted = BTreeMap::new();
            for (i, x, y) in es {
                assert!(i < input && x < MOD && y < MOD);
                let (u, v) = sorted.entry(i).or_insert((0, 0));
                *u = add(*u, x);
                *v = add(*v, y);
            }
            for (i, (x, y)) in sorted {
                if x != 0 || y != 0 {
                    l.edges.push((i, x, y));
                }
            }
            l.offset.push(l.edges.len());
        }
        l.fast = fast::Compiled::new(input, &l.bias, &l.offset, &l.edges);
        l
    }
    pub(crate) fn sparse_rows(&self) -> Vec<SparseRow> {
        self.bias
            .iter()
            .enumerate()
            .map(|(j, &c)| (c, self.edges[self.offset[j]..self.offset[j + 1]].to_vec()))
            .collect()
    }
    pub fn input(&self) -> usize {
        self.input
    }
    pub fn output(&self) -> usize {
        self.bias.len()
    }
    pub fn scatter(&self, out: &[E]) -> (E, Vec<E>, Vec<E>) {
        self.fast.scatter(out)
    }
    fn describe(&self, dst: &mut Vec<u64>) {
        dst.push(self.output() as u64);
        for (j, &bias) in self.bias.iter().enumerate() {
            dst.push(bias);
            let count = dst.len();
            dst.push(0);
            for &(i, x, y) in &self.edges[self.offset[j]..self.offset[j + 1]] {
                for (k, c) in [x, y].into_iter().enumerate() {
                    if c != 0 {
                        dst.extend([(2 * i + k) as u64, c]);
                        dst[count] += 1;
                    }
                }
            }
        }
    }
}
#[derive(Clone)]
pub struct Machine {
    pub(crate) g: usize,
    pub(crate) layers: Vec<Layer>,
    pub(crate) id: Hash,
    pub(crate) group: usize,
    descriptor: Vec<u64>,
    width: usize,
}
impl Machine {
    pub fn state_width(&self) -> usize {
        self.g
    }
    /// Public width sequence including the input and output vectors.
    pub fn widths(&self) -> Vec<usize> {
        std::iter::once(self.g)
            .chain(self.layers.iter().map(Layer::output))
            .collect()
    }
    /// Length of the canonical public circuit, in 64-bit words.
    pub fn descriptor_words(&self) -> usize {
        self.descriptor.len()
    }
    pub fn depth(&self) -> usize {
        self.layers.len()
    }
    /// Public rows of layer k, as in Layer::new, with repeated inputs merged.
    pub fn layer_rows(&self, k: usize) -> Vec<SparseRow> {
        self.layers[k].sparse_rows()
    }

    #[cfg(not(feature = "avx512"))]
    /// Benchmark support (not part of the prover): evaluate layers 0..k on
    /// every row, one row at a time (batch 1) or batch rows at a time
    /// (2, 4, 8 or 16) with Compiled::run_batch, and return a checksum of
    /// the layer-k inputs. Both give the same checksum.
    #[doc(hidden)]
    pub fn bench_prefix(&self, rows: &[Vec<u64>], k: usize, batch: usize) -> u64 {
        fn batched<const R: usize>(m: &Machine, rows: &[Vec<u64>], k: usize) -> u64 {
            let mut sum = 0u64;
            let (mut v, mut y, mut sc) = (vec![], vec![], vec![]);
            for group in rows.chunks_exact(R) {
                v.clear();
                v.extend((0..m.g).map(|i| std::array::from_fn::<u64, R, _>(|r| group[r][i])));
                for l in &m.layers[..k] {
                    y.resize(l.output(), [0u64; R]);
                    l.fast.run_batch::<R>(&v, &mut y, &mut sc);
                    std::mem::swap(&mut v, &mut y);
                }
                for c in &v {
                    for &x in c {
                        sum = sum.wrapping_add(x);
                    }
                }
            }
            sum
        }
        match batch {
            1 => {
                let mut sum = 0u64;
                let (mut v, mut y, mut sc) = (vec![], vec![], vec![]);
                for row in rows {
                    v.clear();
                    v.extend_from_slice(row);
                    for l in &self.layers[..k] {
                        y.resize(l.output(), 0);
                        l.fast.run(&v, &mut y, &mut sc);
                        std::mem::swap(&mut v, &mut y);
                    }
                    sum = v.iter().fold(sum, |s, &x| s.wrapping_add(x));
                }
                sum
            }
            2 => batched::<2>(self, rows, k),
            4 => batched::<4>(self, rows, k),
            8 => batched::<8>(self, rows, k),
            16 => batched::<16>(self, rows, k),
            _ => panic!("batch"),
        }
    }

    #[cfg(feature = "avx512")]
    /// Benchmark support (not part of the prover): evaluate layers 0..k on
    /// every row, one row at a time (batch 1) or batch rows at a time
    /// (2, 4, 8 or 16) with Compiled::run_batch, and return a checksum of
    /// the layer-k inputs. Both give the same checksum.
    #[doc(hidden)]
    pub fn bench_prefix(&self, rows: &[Vec<u64>], k: usize, batch: usize) -> u64 {
        fn batched<const R: usize>(m: &Machine, rows: &[Vec<u64>], k: usize) -> u64 {
            let mut sum = 0u64;
            let (mut v, mut y, mut sc) = (vec![], vec![], Default::default());
            for group in rows.chunks_exact(R) {
                v.clear();
                v.extend((0..m.g).map(|i| std::array::from_fn::<u64, R, _>(|r| group[r][i])));
                for l in &m.layers[..k] {
                    y.resize(l.output(), [0u64; R]);
                    l.fast.run_batch::<R>(&mut v, &mut y, &mut sc);
                    std::mem::swap(&mut v, &mut y);
                }
                for c in &v {
                    for &x in c {
                        sum = sum.wrapping_add(x);
                    }
                }
            }
            sum
        }
        match batch {
            1 => {
                let mut sum = 0u64;
                let (mut v, mut y, mut sc) = (vec![], vec![], vec![]);
                for row in rows {
                    v.clear();
                    v.extend_from_slice(row);
                    for l in &self.layers[..k] {
                        y.resize(l.output(), 0);
                        l.fast.run(&v, &mut y, &mut sc);
                        std::mem::swap(&mut v, &mut y);
                    }
                    sum = v.iter().fold(sum, |s, &x| s.wrapping_add(x));
                }
                sum
            }
            2 => batched::<2>(self, rows, k),
            4 => batched::<4>(self, rows, k),
            8 => batched::<8>(self, rows, k),
            16 => batched::<16>(self, rows, k),
            _ => panic!("batch"),
        }
    }

    /// Benchmark support: the input of layer k on one row.
    #[doc(hidden)]
    pub fn bench_input(&self, row: &[u64], k: usize) -> Vec<u64> {
        let (mut v, mut y, mut sc) = (row.to_vec(), vec![], vec![]);
        for l in &self.layers[..k] {
            y.resize(l.output(), 0);
            l.fast.run(&v, &mut y, &mut sc);
            std::mem::swap(&mut v, &mut y);
        }
        v
    }

    pub fn new(layers: Vec<Layer>) -> Self {
        assert!(!layers.is_empty());
        let g = layers[0].input;
        let mut d = vec![g as u64, layers.len() as u64];
        let mut last = g;
        let mut width = g;
        for l in &layers {
            assert_eq!(last, l.input);
            last = l.output();
            width = width.max(last);
            l.describe(&mut d);
        }
        assert_eq!(last, g);
        Self {
            g,
            layers,
            id: [0; 32],
            group: 0,
            descriptor: d,
            width,
        }
        .grouped(0)
    }
    pub fn grouped(mut self, bits: usize) -> Self {
        assert!(bits <= 16);
        self.group = bits;
        self.id = digest(&[
            b"S17WIR01",
            &(bits as u64).to_le_bytes(),
            &words(&self.descriptor),
        ]);
        self
    }
    pub fn fixture(g: usize, w: usize, h: usize, fanin: usize) -> Self {
        assert!(
            w >= g
                && w.is_power_of_two()
                && g.is_power_of_two()
                && h > 0
                && fanin > 0
                && fanin <= w
        );
        let mut key = 0x55572u64;
        let mut next = || {
            key ^= key << 13;
            key ^= key >> 7;
            key ^= key << 17;
            key % (MOD - 1) + 1
        };
        let mut layers = vec![];
        for r in 0..=h {
            let m = if r == 0 { g } else { w };
            let out = if r == h { g } else { w };
            let count = if r == h { w / g } else { fanin.min(m) };
            let mut rows = vec![];
            for j in 0..out {
                let c = next();
                let mut edges = vec![];
                for a in 0..count {
                    let i = if r == h {
                        j + a * g
                    } else {
                        (3 * j + a * (2 * r + 1) + r) & (m - 1)
                    };
                    edges.push((i, next(), next()));
                }
                rows.push((c, edges));
            }
            layers.push(Layer::new(m, rows));
        }
        Self::new(layers)
    }
    pub fn run(&self, x: &[u64], n: usize) -> Vec<u64> {
        self.trajectory(x, n, false).0
    }
    pub fn trajectory(&self, x: &[u64], n: usize, trace: bool) -> (Vec<u64>, Vec<Vec<u64>>) {
        self.trajectory_storage(x, n, trace, false)
    }
    pub(crate) fn trajectory_storage(
        &self,
        x: &[u64],
        n: usize,
        trace: bool,
        packed: bool,
    ) -> (Vec<u64>, Vec<Vec<u64>>) {
        pace::now(self.trajectory_paced(x, n, trace, packed, &mut Pace::unlimited()))
    }
    pub(crate) async fn trajectory_paced(
        &self,
        x: &[u64],
        n: usize,
        trace: bool,
        packed: bool,
        clock: &mut Pace,
    ) -> (Vec<u64>, Vec<Vec<u64>>) {
        assert_eq!(x.len(), self.g);
        assert!(x.iter().all(|&v| v < MOD));
        let retain = |i: usize| !packed || self.depth() <= 400 || i % CHECKPOINT_STRIDE == 0;
        let mut rows = if trace {
            self.layers
                .iter()
                .enumerate()
                .map(|(i, l)| {
                    if retain(i) {
                        Vec::with_capacity(n * l.input / if packed && i > 0 { 16 } else { 1 })
                    } else {
                        Vec::new()
                    }
                })
                .collect::<Vec<_>>()
        } else {
            vec![]
        };
        let mut v = vec![0; self.width];
        v[..self.g].copy_from_slice(x);
        let mut y = vec![0; self.width];
        let mut scratch = vec![];
        for _ in 0..n {
            clock.charge(pace::FORWARD).await;
            for (r, l) in self.layers.iter().enumerate() {
                if trace && retain(r) {
                    if packed && r > 0 {
                        pack_row(&mut rows[r], &v[..l.input]);
                    } else {
                        rows[r].extend_from_slice(&v[..l.input]);
                    }
                }
                l.fast.run(&v, &mut y, &mut scratch);
                std::mem::swap(&mut v, &mut y);
            }
        }
        v.truncate(self.g);
        (v, rows)
    }

    // Deep circuits retain a packed checkpoint every 32 layers.
    // Shallow circuits may have arbitrary-field values during decoding.
    // Skip their non-packable inputs and regenerate just those when needed.
    pub(crate) fn cut_starts(&self, trace: &mut [Vec<u64>], row: &[u64], t: usize) {
        trace[0].extend_from_slice(row);
        let deep = self.depth() > CHECKPOINT_STRIDE;
        // A shallow circuit keeps a hidden input only if every earlier row
        // kept it. Once row 0 has dropped all of them (none is packable, as
        // for the native SHA-256 circuit), restore_cut rebuilds every hidden
        // input from the committed rows and the evaluations below would be
        // discarded. Proof bytes are unchanged.
        if !deep && t > 0 && trace[1..].iter().all(|v| v.is_empty()) {
            return;
        }
        let mut v = vec![0; self.width];
        v[..self.g].copy_from_slice(row);
        let mut y = vec![0; self.width];
        let mut scratch = vec![];
        for (k, l) in self.layers.iter().enumerate().take(self.depth() - 1) {
            l.fast.run(&v, &mut y, &mut scratch);
            std::mem::swap(&mut v, &mut y);
            let i = k + 1;
            let values = &v[..l.output()];
            if deep {
                if i % CHECKPOINT_STRIDE == 0 {
                    pack_row(&mut trace[i], values);
                }
            } else if t == 0 || !trace[i].is_empty() {
                if values.len() % 16 == 0 && values.iter().all(|&x| x < 8 || x >= MOD - 8) {
                    pack_row(&mut trace[i], values);
                } else {
                    trace[i] = Vec::new();
                }
            }
        }
    }

    #[cfg(not(feature = "avx512"))]
    pub(crate) fn restore_cut(&self, trace: &mut [Vec<u64>], n: usize, k: usize) {
        if self.depth() <= CHECKPOINT_STRIDE && trace[k].is_empty() {
            let width = self.layers[k].input;
            let mut dst = vec![0; n * width];
            trace[0]
                .par_chunks_exact(self.g)
                .zip_eq(dst.par_chunks_exact_mut(width))
                .for_each_init(
                    || (vec![0; self.width], vec![0; self.width], vec![]),
                    |(v, y, scratch), (row, out)| {
                        v[..self.g].copy_from_slice(row);
                        for l in &self.layers[..k] {
                            l.fast.run(v, y, scratch);
                            std::mem::swap(v, y);
                        }
                        out.copy_from_slice(&v[..width]);
                    },
                );
            trace[k] = dst;
        } else {
            if trace[k].is_empty() {
                self.restore_packed_block(trace, n, k);
            }
            trace[k] = unpack_row(&trace[k]);
        }
    }

    #[cfg(feature = "avx512")]
    /// Rebuild the input of layer k, for a shallow circuit in the given
    /// memory.
    pub(crate) fn restore_cut(&self, trace: &mut [Vec<u64>], n: usize, k: usize, memory: Vec<u64>) {
        if self.depth() <= CHECKPOINT_STRIDE && trace[k].is_empty() {
            let mut dst = reuse(memory, n * self.layers[k].input);
            self.restore_rows(&trace[0], k, &mut dst);
            trace[k] = dst;
        } else {
            if trace[k].is_empty() {
                self.restore_packed_block(trace, n, k);
            }
            trace[k] = unpack_row(&trace[k]);
        }
    }

    #[cfg(feature = "avx512")]
    /// Rows per call of restore: eight if the packed kernels evaluate them.
    fn restore_batch(&self) -> usize {
        if simd::kernels().is_some() {
            8
        } else {
            1
        }
    }
    #[cfg(feature = "avx512")]
    // The input of layer k on each of the given committed rows, into out.
    // With `codes`, also the nibble codes of the input of layer k - 1, and
    // per row the cells and values those codes cannot hold.
    fn restore(
        &self,
        b: &mut RowBuffers,
        rows: &[u64],
        k: usize,
        out: &mut [u64],
        mut codes: Option<&mut [u64]>,
    ) -> Vec<Others> {
        let width = self.layers[k].input;
        let kept = self.layers[k - 1].input;
        if let Some(s) = simd::kernels().filter(|_| rows.len() == 8 * self.g) {
            let RowBuffers { v, y, scratch, .. } = b;
            v.resize(self.width, [0; 8]);
            y.resize(self.width, [0; 8]);
            let mut others = vec![];
            s.gather(rows, &mut v[..self.g]);
            for (i, l) in self.layers[..k].iter().enumerate() {
                if let Some(codes) = codes.as_deref_mut().filter(|_| i + 1 == k) {
                    others = vec![Others::default(); 8];
                    for (c, cells) in v[..kept].chunks_exact(16).enumerate() {
                        for (r, others) in others.iter_mut().enumerate() {
                            codes[r * kept / 16 + c] = encode(cells.iter().map(|x| x[r]), 16 * c, others);
                        }
                    }
                }
                l.fast.run_batch(v, y, scratch);
                std::mem::swap(v, y);
            }
            s.spread(&v[..width], out);
            return others;
        }
        let [v, y, scratch] = &mut b.one;
        v.resize(self.width, 0);
        y.resize(self.width, 0);
        let mut all = vec![];
        for (r, (row, out)) in rows.chunks_exact(self.g).zip(out.chunks_exact_mut(width)).enumerate() {
            v[..self.g].copy_from_slice(row);
            for (i, l) in self.layers[..k].iter().enumerate() {
                if let Some(codes) = codes.as_deref_mut().filter(|_| i + 1 == k) {
                    let codes = &mut codes[r * kept / 16..(r + 1) * kept / 16];
                    let mut others = Others::default();
                    for (c, (code, cells)) in codes.iter_mut().zip(v[..kept].chunks_exact(16)).enumerate() {
                        *code = encode(cells.iter().copied(), 16 * c, &mut others);
                    }
                    all.push(others);
                }
                l.fast.run(v, y, scratch);
                std::mem::swap(v, y);
            }
            out.copy_from_slice(&v[..width]);
        }
        all
    }

    #[cfg(not(feature = "avx512"))]
    /// restore_cut's evaluation for one chunk of committed rows: the input
    /// of layer k of every row (bounded-step prover, shallow circuits).
    pub(crate) fn restore_rows(&self, rows: &[u64], k: usize, out: &mut [u64]) {
        let width = self.layers[k].input;
        rows.par_chunks_exact(self.g)
            .zip_eq(out.par_chunks_exact_mut(width))
            .for_each_init(
                || (vec![0; self.width], vec![0; self.width], vec![]),
                |(v, y, scratch), (row, out)| {
                    v[..self.g].copy_from_slice(row);
                    for l in &self.layers[..k] {
                        l.fast.run(v, y, scratch);
                        std::mem::swap(v, y);
                    }
                    out.copy_from_slice(&v[..width]);
                },
            );
    }
    #[cfg(feature = "avx512")]
    /// restore_cut's evaluation for some committed rows: the input of layer
    /// k of every row (shallow circuits).
    pub(crate) fn restore_rows(&self, rows: &[u64], k: usize, out: &mut [u64]) {
        let per = self.restore_batch();
        rows.par_chunks(per * self.g)
            .zip_eq(out.par_chunks_mut(per * self.layers[k].input))
            .for_each_init(RowBuffers::default, |b, (rows, out)| {
                self.restore(b, rows, k, out, None);
            });
    }
    /// Whether restore_cut_keeping keeps the input of layer k - 1 while it
    /// restores layer k, and whether restore_rows applies (bounded prover).
    pub(crate) fn keeps(&self, trace: &[Vec<u64>], k: usize) -> bool {
        let shallow = self.depth() <= CHECKPOINT_STRIDE;
        shallow && k >= 2 && k + 1 == self.depth() && trace[k].is_empty() && self.layers[k - 1].input % 16 == 0
    }
    pub(crate) fn restores_from_rows(&self, trace: &[Vec<u64>], k: usize) -> bool {
        self.depth() <= CHECKPOINT_STRIDE && trace[k].is_empty()
    }
    #[cfg(not(feature = "avx512"))]
    /// restore_cut_keeping's evaluation for one chunk of committed rows:
    /// the input of layer k, the nibble codes of the input of layer k - 1,
    /// and per row the cells and values those codes cannot hold.
    pub(crate) fn restore_keep_rows(
        &self,
        rows: &[u64],
        k: usize,
        dst: &mut [u64],
        nibbles: &mut [u64],
    ) -> Vec<(Vec<u32>, Vec<u64>)> {
        let width = self.layers[k].input;
        let wp = self.layers[k - 1].input;
        rows.par_chunks_exact(self.g)
            .zip_eq(dst.par_chunks_exact_mut(width))
            .zip_eq(nibbles.par_chunks_exact_mut(wp / 16))
            .map_init(
                || (vec![0; self.width], vec![0; self.width], vec![]),
                |(v, y, scratch), ((row, out), nib)| {
                    v[..self.g].copy_from_slice(row);
                    for l in &self.layers[..k - 1] {
                        l.fast.run(v, y, scratch);
                        std::mem::swap(v, y);
                    }
                    let (mut at, mut values) = (vec![], vec![]);
                    for (c, (word, chunk)) in nib.iter_mut().zip(v[..wp].chunks_exact(16)).enumerate() {
                        let mut w = 0;
                        for (i, &x) in chunk.iter().enumerate() {
                            let code = if x < 8 {
                                x + 8
                            } else if (MOD - 8..MOD).contains(&x) {
                                x - (MOD - 8)
                            } else {
                                at.push((16 * c + i) as u32);
                                values.push(x);
                                8
                            };
                            w |= code << (4 * i);
                        }
                        *word = w;
                    }
                    self.layers[k - 1].fast.run(v, y, scratch);
                    std::mem::swap(v, y);
                    out.copy_from_slice(&v[..width]);
                    (at, values)
                },
            )
            .collect()
    }
    #[cfg(feature = "avx512")]
    /// restore_cut_keeping's evaluation for some committed rows: the input
    /// of layer k, the nibble codes of the input of layer k - 1, and per row
    /// the cells and values those codes cannot hold.
    pub(crate) fn restore_keep_rows(
        &self,
        rows: &[u64],
        k: usize,
        dst: &mut [u64],
        nibbles: &mut [u64],
    ) -> Vec<Others> {
        let per = self.restore_batch();
        rows.par_chunks(per * self.g)
            .zip_eq(dst.par_chunks_mut(per * self.layers[k].input))
            .zip_eq(nibbles.par_chunks_mut(per * self.layers[k - 1].input / 16))
            .map_init(RowBuffers::default, |b, ((rows, out), codes)| {
                self.restore(b, rows, k, out, Some(codes))
            })
            .flatten_iter()
            .collect()
    }
    #[cfg(not(feature = "avx512"))]
    /// The Kept of restore_cut_keeping from the parts of restore_keep_rows
    /// for all n rows in order, or None if it would not save memory.
    pub(crate) fn kept_from(
        &self,
        n: usize,
        k: usize,
        nibbles: Vec<u64>,
        rows: Vec<(Vec<u32>, Vec<u64>)>,
    ) -> Option<Kept> {
        let wp = self.layers[k - 1].input;
        let others: usize = rows.iter().map(|r| r.0.len()).sum();
        if 12 * others > 3 * n * wp {
            return None;
        }
        let mut offsets = Vec::with_capacity(n + 1);
        offsets.push(0);
        let mut at = Vec::with_capacity(others);
        let mut values = Vec::with_capacity(others);
        for (a, v) in rows {
            at.extend(a);
            values.extend(v);
            offsets.push(at.len());
        }
        Some(Kept {
            k: k - 1,
            width: wp,
            nibbles,
            offsets,
            at,
            values,
        })
    }
    #[cfg(feature = "avx512")]
    /// The Kept of restore_cut_keeping from the parts of restore_keep_rows
    /// for all n rows in order, or None if it would not save memory.
    pub(crate) fn kept_from(
        &self,
        n: usize,
        k: usize,
        nibbles: Vec<u64>,
        rows: Vec<Others>,
    ) -> Option<Kept> {
        let wp = self.layers[k - 1].input;
        let others: usize = rows.iter().map(|r| r.0.len()).sum();
        if 12 * others > 3 * n * wp {
            return None;
        }
        let mut offsets = Vec::with_capacity(n + 1);
        offsets.push(0);
        let mut at = Vec::with_capacity(others);
        let mut values = Vec::with_capacity(others);
        for (a, v) in rows {
            at.extend(a);
            values.extend(v);
            offsets.push(at.len());
        }
        Some(Kept {
            k: k - 1,
            width: wp,
            nibbles,
            offsets,
            at,
            values,
        })
    }

    #[cfg(not(feature = "avx512"))]
    /// restore_cut(k) for the top layer of a shallow circuit, which passes
    /// through the input of layer k - 1 on every row: keep that input in
    /// compact form (signed nibbles plus a list of the other values), so the
    /// next restore copies it back instead of evaluating layers 0..k-2
    /// again (for the native SHA-256 circuit, 252K of the 626K restore edges
    /// per row). The copy is lossless. It is dropped when the values do not
    /// compress to at most about half of the u64 storage.
    pub(crate) fn restore_cut_keeping(
        &self,
        trace: &mut [Vec<u64>],
        n: usize,
        k: usize,
    ) -> Option<Kept> {
        let shallow = self.depth() <= CHECKPOINT_STRIDE;
        if !(shallow && k >= 2 && k + 1 == self.depth() && trace[k].is_empty())
            || self.layers[k - 1].input % 16 != 0
        {
            self.restore_cut(trace, n, k);
            return None;
        }
        let width = self.layers[k].input;
        let wp = self.layers[k - 1].input;
        let mut dst = vec![0; n * width];
        let mut nibbles = vec![0u64; n * wp / 16];
        let rows: Vec<(Vec<u32>, Vec<u64>)> = trace[0]
            .par_chunks_exact(self.g)
            .zip_eq(dst.par_chunks_exact_mut(width))
            .zip_eq(nibbles.par_chunks_exact_mut(wp / 16))
            .map_init(
                || (vec![0; self.width], vec![0; self.width], vec![]),
                |(v, y, scratch), ((row, out), nib)| {
                    v[..self.g].copy_from_slice(row);
                    for l in &self.layers[..k - 1] {
                        l.fast.run(v, y, scratch);
                        std::mem::swap(v, y);
                    }
                    let (mut at, mut values) = (vec![], vec![]);
                    for (c, (word, chunk)) in nib.iter_mut().zip(v[..wp].chunks_exact(16)).enumerate() {
                        let mut w = 0;
                        for (i, &x) in chunk.iter().enumerate() {
                            let code = if x < 8 {
                                x + 8
                            } else if (MOD - 8..MOD).contains(&x) {
                                x - (MOD - 8)
                            } else {
                                at.push((16 * c + i) as u32);
                                values.push(x);
                                8
                            };
                            w |= code << (4 * i);
                        }
                        *word = w;
                    }
                    self.layers[k - 1].fast.run(v, y, scratch);
                    std::mem::swap(v, y);
                    out.copy_from_slice(&v[..width]);
                    (at, values)
                },
            )
            .collect();
        trace[k] = dst;
        let others: usize = rows.iter().map(|r| r.0.len()).sum();
        if 12 * others > 3 * n * wp {
            return None;
        }
        let mut offsets = Vec::with_capacity(n + 1);
        offsets.push(0);
        let mut at = Vec::with_capacity(others);
        let mut values = Vec::with_capacity(others);
        for (a, v) in rows {
            at.extend(a);
            values.extend(v);
            offsets.push(at.len());
        }
        Some(Kept {
            k: k - 1,
            width: wp,
            nibbles,
            offsets,
            at,
            values,
        })
    }

    #[cfg(feature = "avx512")]
    /// restore_cut(k) for the top layer of a shallow circuit, which passes
    /// through the input of layer k - 1 on every row: keep that input in
    /// compact form (signed nibbles plus a list of the other values), so the
    /// next restore copies it back instead of evaluating layers 0..k-2
    /// again (for the native SHA-256 circuit, 252K of the 626K restore edges
    /// per row). The copy is lossless. It is dropped when the values do not
    /// compress to at most about half of the u64 storage.
    pub(crate) fn restore_cut_keeping(
        &self,
        trace: &mut [Vec<u64>],
        n: usize,
        k: usize,
        memory: Vec<u64>,
    ) -> Option<Kept> {
        let shallow = self.depth() <= CHECKPOINT_STRIDE;
        if !(shallow && k >= 2 && k + 1 == self.depth() && trace[k].is_empty())
            || self.layers[k - 1].input % 16 != 0
        {
            self.restore_cut(trace, n, k, memory);
            return None;
        }
        let mut dst = reuse(memory, n * self.layers[k].input);
        let mut nibbles = vec![0u64; n * self.layers[k - 1].input / 16];
        let rows = self.restore_keep_rows(&trace[0], k, &mut dst, &mut nibbles);
        trace[k] = dst;
        self.kept_from(n, k, nibbles, rows)
    }

    // Rebuild missing layer inputs up to and including `last`. Once the
    // checkpoint is known, all n time rows evolve independently within
    // this group. Each worker needs only one row of unpacked scratch.
    pub(crate) fn restore_packed_block(&self, trace: &mut [Vec<u64>], n: usize, last: usize) {
        let first = last - last % CHECKPOINT_STRIDE;
        assert!(first < last && !trace[first].is_empty());
        for i in first..last {
            let l = &self.layers[i];
            let stride = if i == 0 { l.input } else { l.input / 16 };
            let width = l.output();
            assert_eq!(width % 16, 0);
            let (past, rest) = trace.split_at_mut(i + 1);
            let src = &past[i];
            let dst = &mut rest[0];
            assert_eq!(src.len(), n * stride);
            assert!(dst.is_empty());
            dst.resize(n * (width / 16), 0);
            src.par_chunks_exact(stride)
                .zip_eq(dst.par_chunks_exact_mut(width / 16))
                .with_min_len(32)
                .for_each_init(
                    || (Vec::new(), vec![0; width], Vec::new()),
                    |(decoded, y, scratch), (row, out)| {
                        let x = if i == 0 {
                            row
                        } else {
                            unpack_into(row, decoded);
                            decoded.as_slice()
                        };
                        l.fast.run(x, y, scratch);
                        for (word, chunk) in out.iter_mut().zip(y.chunks_exact(16)) {
                            *word = pack_word(chunk);
                        }
                    },
                );
        }
    }
}
/// A layer input kept between two restores of a cut (see
/// restore_cut_keeping): 4-bit signed codes as in pack_word, with code 8
/// (zero) at the cells listed in `at`, whose values are in `values`.
pub(crate) struct Kept {
    pub(crate) k: usize,
    width: usize,
    nibbles: Vec<u64>,
    offsets: Vec<usize>,
    at: Vec<u32>,
    values: Vec<u64>,
}
impl Kept {
    pub(crate) fn width(&self) -> usize {
        self.width
    }
    /// unpack for the rows t0, t0 + 1, ... that fill out (bounded prover).
    pub(crate) fn unpack_rows(&self, t0: usize, out: &mut [u64]) {
        let width = self.width;
        let rows = out.len() / width;
        out.par_chunks_exact_mut(width)
            .zip_eq(self.nibbles[t0 * width / 16..(t0 + rows) * width / 16].par_chunks_exact(width / 16))
            .enumerate()
            .for_each(|(r, (row, nib))| {
                let t = t0 + r;
                for (chunk, &word) in row.chunks_exact_mut(16).zip(nib) {
                    for (i, x) in chunk.iter_mut().enumerate() {
                        let v = (word >> (4 * i)) & 15;
                        *x = if v < 8 { v + (MOD - 8) } else { v - 8 };
                    }
                }
                let (lo, hi) = (self.offsets[t], self.offsets[t + 1]);
                for (&i, &x) in self.at[lo..hi].iter().zip(&self.values[lo..hi]) {
                    row[i as usize] = x;
                }
            });
    }
    #[cfg(not(feature = "avx512"))]
    pub(crate) fn unpack(&self, n: usize) -> Vec<u64> {
        let width = self.width;
        assert_eq!(self.nibbles.len() * 16, n * width);
        let mut out = vec![0u64; n * width];
        out.par_chunks_exact_mut(width)
            .zip_eq(self.nibbles.par_chunks_exact(width / 16))
            .enumerate()
            .for_each(|(t, (row, nib))| {
                for (chunk, &word) in row.chunks_exact_mut(16).zip(nib) {
                    for (i, x) in chunk.iter_mut().enumerate() {
                        let v = (word >> (4 * i)) & 15;
                        *x = if v < 8 { v + (MOD - 8) } else { v - 8 };
                    }
                }
                let (lo, hi) = (self.offsets[t], self.offsets[t + 1]);
                for (&i, &x) in self.at[lo..hi].iter().zip(&self.values[lo..hi]) {
                    row[i as usize] = x;
                }
            });
        out
    }
    #[cfg(feature = "avx512")]
    pub(crate) fn unpack(&self, n: usize, memory: Vec<u64>) -> Vec<u64> {
        let width = self.width;
        assert_eq!(self.nibbles.len() * 16, n * width);
        let mut out = reuse(memory, n * width);
        out.par_chunks_exact_mut(width)
            .zip_eq(self.nibbles.par_chunks_exact(width / 16))
            .enumerate()
            .for_each(|(t, (row, nib))| {
                for (chunk, &word) in row.chunks_exact_mut(16).zip(nib) {
                    for (i, x) in chunk.iter_mut().enumerate() {
                        let v = (word >> (4 * i)) & 15;
                        *x = if v < 8 { v + (MOD - 8) } else { v - 8 };
                    }
                }
                let (lo, hi) = (self.offsets[t], self.offsets[t + 1]);
                for (&i, &x) in self.at[lo..hi].iter().zip(&self.values[lo..hi]) {
                    row[i as usize] = x;
                }
            });
        out
    }
}

/// Trusted public setup, never decoded from a proof. Header preprocessing
/// caches only the prefix of the ordinary selective initialization call.
pub struct Installed<'a> {
    pub(crate) m: &'a Machine,
    pub(crate) a: &'a Plan,
    initial: Sha256,
    // Proof-of-work nonces in one certificate body, zero without grinding.
    pub(crate) nonce_bytes: usize,
    // Header version 6 appends the span start after the cached prefix.
    pub(crate) spans: bool,
    // Node rule of every packed tree (version 6 binds it in the header).
    pub(crate) rule: auth::Rule,
}
impl<'a> Installed<'a> {
    pub fn new(m: &'a Machine, a: &'a Plan) -> Self {
        Self::setup(m, a, None, None)
    }
    pub(crate) fn setup(
        m: &'a Machine,
        a: &'a Plan,
        live: Option<usize>,
        terminal: Option<Stretch>,
    ) -> Self {
        Self::setup_symbols(m, a, live, terminal, 2)
    }
    /// As setup, for live coordinates ranging over 0..symbols. Binary
    /// states keep the original header word for word. Any other alphabet
    /// is only available with a fixed endpoint. Its header has a separate
    /// version and also binds the alphabet size.
    pub(crate) fn setup_symbols(
        m: &'a Machine,
        a: &'a Plan,
        live: Option<usize>,
        terminal: Option<Stretch>,
        symbols: u64,
    ) -> Self {
        assert!(symbols == 2 || (symbols == 16 && live.is_some() && terminal.is_some()));
        let (g, n, l, b) = (a.g, a.n, a.l, a.b);
        assert!(g == m.g && n.is_power_of_two() && n <= (1usize << 40) / m.width && n >= 2);
        assert!(l.is_power_of_two() && l >= g.max(2) && l <= n * g && n * g / l <= 1 << 24);
        let check = |len: usize, b: usize, u: usize| {
            assert!(
                b.is_power_of_two()
                    && b >= 4
                    && len <= (1usize << 32) / b
                    && u > 0
                    && u <= 4096
                    && u <= len * b
            )
        };
        check(l, b, a.u);
        open::quadpack_field(a);
        let mut d = vec![
            0x53454c5100000001,
            n as u64,
            l as u64,
            b as u64,
            a.u as u64,
            n as u64,
            a.layers.len() as u64,
            m.descriptor.len() as u64,
            if a.layers.is_empty() { 3 } else { 1 },
        ];
        let mut len = l;
        for s in &a.layers {
            assert!(
                s.expansion >= 4
                    && s.radix.saturating_sub(1) <= (u32::MAX as usize - 64) / 64
                    && s.radix.is_power_of_two()
                    && s.radix >= 2
                    && s.radix <= len / 2
                    && len <= (1usize << 32) / s.expansion
            );
            len /= s.radix;
            check(len, s.expansion, s.u);
            d.extend([s.expansion as u64, s.radix as u64, s.u as u64]);
        }
        assert!(len <= (u32::MAX as usize - 64) / 32);
        let mut nonce_bytes = 0;
        if let Some(width) = live {
            assert!(width > 0 && width < g);
            d[0] = 0x4355545100000002;
            d.push(width as u64);
            if let Some(s) = terminal {
                if s.bits == 0 {
                    let rounds = s.rounds;
                    assert!(rounds.is_power_of_two() && rounds <= 65536);
                    d[0] = 0x4355545100000003;
                    d.push(rounds as u64);
                    if symbols != 2 {
                        d[0] = 0x4355545100000004;
                        d.push(symbols);
                    }
                } else {
                    // Grinding replaces the chain under its own version,
                    // which leaves every earlier header unchanged. Each
                    // version has one layout: this one binds z and the
                    // alphabet size, for binary and nibble states alike.
                    assert!(s.rounds == 1 && s.bits <= grind::MAX_BITS);
                    d[0] = 0x4355545100000005;
                    d.extend([s.bits as u64, symbols]);
                    nonce_bytes = s.nonce_bytes(a);
                }
            }
        } else {
            assert!(terminal.is_none());
        }
        // Another extension field gets its own version words with the
        // same layouts (field::VERSION_FIELD, zero for the quartic field).
        d[0] |= VERSION_FIELD;
        assert!(d.len() + m.descriptor.len() + 2 * g <= (u32::MAX as usize - 24) / 8);
        d.extend_from_slice(&m.descriptor);
        Self {
            m,
            a,
            initial: transcript::initial(&words(&d), g),
            nonce_bytes,
            spans: false,
            rule: auth::Rule::Short,
        }
    }
    /// Statement header version 6, for fixed-endpoint grinding
    /// certificates only. One layout binds the plan this certificate is
    /// assigned, the live width, z, the alphabet size, the node rule of
    /// every packed tree and the raw-tree identifier rule (rule 1: raw id
    /// 2^40 (1 + lg n) + s). The span start s itself is appended after the
    /// cached prefix by `coins_at`. Versions 1 to 5 are untouched.
    pub(crate) fn setup_v6(
        m: &'a Machine,
        a: &'a Plan,
        live: usize,
        terminal: Stretch,
        symbols: u64,
        node_rule: u64,
    ) -> Self {
        assert!(symbols == 2 || symbols == 16);
        assert!(node_rule == 1 || node_rule == 2);
        assert!(terminal.bits > 0 && terminal.rounds == 1 && terminal.bits <= grind::MAX_BITS);
        assert!(!a.layers.is_empty(), "version 6 plans have at least one switch");
        // Reuse every structural check of the installed setup.
        let base = Self::setup_symbols(m, a, Some(live), Some(terminal), symbols);
        let g = a.g;
        let mut d = vec![
            0x4355545100000006,
            a.n as u64,
            a.l as u64,
            a.b as u64,
            a.u as u64,
            a.n as u64,
            a.layers.len() as u64,
            m.descriptor.len() as u64,
            1,
        ];
        // The extension degree (0 in the quartic build), as in setup_symbols.
        d[0] |= VERSION_FIELD;
        for s in &a.layers {
            d.extend([s.expansion as u64, s.radix as u64, s.u as u64]);
        }
        d.extend([live as u64, terminal.bits as u64, symbols, node_rule, 1]);
        assert!(d.len() + m.descriptor.len() + 2 * g + 1 <= (u32::MAX as usize - 24) / 8);
        d.extend_from_slice(&m.descriptor);
        Self {
            m,
            a,
            initial: transcript::initial_spans(&words(&d), g),
            nonce_bytes: base.nonce_bytes,
            spans: true,
            rule: if node_rule == 2 {
                auth::Rule::Full
            } else {
                auth::Rule::Short
            },
        }
    }
    pub fn coins(&self, x: &[u64], y: &[u64]) -> Coins {
        assert!(!self.spans, "version 6 binds the span start");
        assert_eq!(x.len(), self.a.g);
        assert_eq!(y.len(), self.a.g);
        #[cfg(feature = "meter")]
        crate::meter::count(&crate::meter::HASH);
        let mut h = self.initial.clone();
        h.update(words(x));
        h.update(words(y));
        Coins {
            state: h.finalize().into(),
        }
    }
    /// Version 6 statement initializer: header prefix, LE64(s), x, y.
    pub fn coins_at(&self, s: u64, x: &[u64], y: &[u64]) -> Coins {
        assert!(self.spans, "only version 6 binds a span start");
        assert!(s < 1u64 << 40);
        assert_eq!(x.len(), self.a.g);
        assert_eq!(y.len(), self.a.g);
        #[cfg(feature = "meter")]
        crate::meter::count(&crate::meter::HASH);
        let mut h = self.initial.clone();
        h.update(s.to_le_bytes());
        h.update(words(x));
        h.update(words(y));
        Coins {
            state: h.finalize().into(),
        }
    }
}

// Generate only the input columns needed for a tile. Its starting states
// have already been computed, so the output layer is never rerun.
impl Machine {
    pub(crate) fn hidden_rows(&self, starts: &[u64]) -> Vec<Vec<u64>> {
        let n = starts.len() / self.g;
        let mut rows = vec![starts.to_vec()];
        let mut scratch = vec![];
        for l in self.layers.iter().take(self.layers.len() - 1) {
            let mut next = vec![0; n * l.output()];
            for (x, y) in rows
                .last()
                .unwrap()
                .chunks_exact(l.input)
                .zip(next.chunks_exact_mut(l.output()))
            {
                l.fast.run(x, y, &mut scratch);
            }
            rows.push(next);
        }
        rows
    }
}

impl Machine {
    pub(crate) fn starts(&self, x: &[u64], n: usize) -> (Vec<u64>, Vec<u64>) {
        assert!(x.len() == self.g && x.iter().all(|&v| v < MOD));
        let mut starts = Vec::with_capacity(n * self.g);
        let mut v = vec![0; self.width];
        let mut y = vec![0; self.width];
        let mut scratch = vec![];
        v[..self.g].copy_from_slice(x);
        for _ in 0..n {
            starts.extend_from_slice(&v[..self.g]);
            for l in &self.layers {
                l.fast.run(&v, &mut y, &mut scratch);
                std::mem::swap(&mut v, &mut y);
            }
        }
        v.truncate(self.g);
        (v, starts)
    }
}

#[cfg(test)]
impl Machine {
    /// Test helper: this machine's layers under another machine's public
    /// identity (id and descriptor), as a cheating prover would claim it.
    pub(crate) fn disguised_as(mut self, public: &Machine) -> Machine {
        assert_eq!((self.g, self.group, self.width), (public.g, public.group, public.width));
        self.id = public.id;
        self.descriptor = public.descriptor.clone();
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Keep the public descriptor, preprocessing and hash domains identical.
    // The test prover evaluates a different transition and constructs entirely
    // consistent commitments, paths, challenges, messages and batch appendix
    // for it. Rejection must come from the verifier's own wiring equation.
    #[test]
    fn wrong_transition_with_consistent_authentication() {
        let x = [7, 8, 9, 10];
        let a = open::field_plan(Plan {
            n: 32,
            g: 4,
            l: 32,
            b: 4,
            u: 7,
            layers: vec![],
        });
        let mut rejections = 0;
        for group in [0, 3, 6] {
            let public = Machine::fixture(a.g, 32, 3, 3).grouped(group);
            for r in 0..public.depth() {
                for term in 0..3 {
                    let mut wrong = public.clone();
                    let layer = &mut wrong.layers[r];
                    let mut edges = layer.edges.clone();
                    let mut bias = layer.bias.clone();
                    let dst = match term {
                        0 => &mut bias[0],
                        1 => &mut edges[0].1,
                        _ => &mut edges[0].2,
                    };
                    *dst = add(*dst, 1);
                    layer.fast = fast::Compiled::new(layer.input, &bias, &layer.offset, &edges);
                    assert_eq!(wrong.id, public.id);
                    assert_eq!(wrong.descriptor, public.descriptor);

                    let c = JointSpan::new(&wrong, &a, 4);
                    let verifier = JointSpan::new(&public, &a, 4);
                    let mut job = c.begin(&x, 8);
                    for t in 2..=a.n {
                        job.advance(&c, true);
                        if ![8, 15, a.n].contains(&t) {
                            continue;
                        }
                        let proof = job.publish(&c);
                        let y = wrong.run(&x, t);
                        assert_ne!(public.run(&x, t), y);
                        c.verify_prefix(&x, t, 8, &y, &proof, true).unwrap();
                        let core = &proof[..8 * a.g + c.bytes(false)];
                        assert_eq!(
                            verifier.verify_prefix(&x, t, 8, &y, core, false),
                            Err("joint sum")
                        );
                        assert_eq!(
                            verifier.verify_prefix(&x, t, 8, &y, &proof, true),
                            Err("joint batch residual")
                        );
                        rejections += 2;
                    }

                    let c = Chain::new(&wrong, &a, 8, 4);
                    let verifier = Chain::new(&public, &a, 8, 4);
                    let y = wrong.run(&x, c.horizon());
                    assert_ne!(y, public.run(&x, c.horizon()));
                    for mode in [Mode::Plain, Mode::Flat, Mode::Online] {
                        let mut state = c.begin(&x, mode);
                        let mut proof = vec![];
                        for _ in 0..c.horizon() {
                            proof = state.step(&c);
                        }
                        c.verify(&x, c.horizon(), &y, mode, &proof).unwrap();
                        let expected = if mode == Mode::Plain {
                            "wiring residual"
                        } else {
                            "batch residual"
                        };
                        assert_eq!(
                            verifier.verify(&x, c.horizon(), &y, mode, &proof),
                            Err(expected)
                        );
                        rejections += 1;
                    }
                }
            }
        }
        assert_eq!(rejections, 324);
    }
}

#[cfg(test)]
mod cut_starts_tests {
    use super::*;

    // Machine::cut_starts before the early exit, word for word.
    fn reference(m: &Machine, trace: &mut [Vec<u64>], row: &[u64], t: usize) {
        trace[0].extend_from_slice(row);
        let deep = m.depth() > CHECKPOINT_STRIDE;
        let mut v = vec![0; m.width];
        v[..m.g].copy_from_slice(row);
        let mut y = vec![0; m.width];
        let mut scratch = vec![];
        for (k, l) in m.layers.iter().enumerate().take(m.depth() - 1) {
            l.fast.run(&v, &mut y, &mut scratch);
            std::mem::swap(&mut v, &mut y);
            let i = k + 1;
            let values = &v[..l.output()];
            if deep {
                if i % CHECKPOINT_STRIDE == 0 {
                    pack_row(&mut trace[i], values);
                }
            } else if t == 0 || !trace[i].is_empty() {
                if values.len() % 16 == 0 && values.iter().all(|&x| x < 8 || x >= MOD - 8) {
                    pack_row(&mut trace[i], values);
                } else {
                    trace[i] = Vec::new();
                }
            }
        }
    }

    // Width 16: differences of neighbours (small), a large affine map
    // (never packable) and the identity.
    fn layer(kind: usize) -> Layer {
        let rows = (0..16)
            .map(|j| match kind {
                0 => (0, vec![((j + 1) % 16, 1, 0), (j, MOD - 1, 0)]),
                1 => (12_345_678_901, vec![(j, 3, 0)]),
                _ => (0, vec![(j, 1, 0)]),
            })
            .collect();
        Layer::new(16, rows)
    }

    #[test]
    fn early_exit_keeps_the_retained_trace() {
        let machines = [
            Machine::fixture(16, 16, 3, 3),
            Machine::new(vec![layer(0), layer(0), layer(0), layer(2)]),
            Machine::new(vec![layer(0), layer(1), layer(0), layer(2)]),
            Machine::new(vec![layer(1), layer(0), layer(2)]),
            Machine::new(vec![layer(2)]),
        ];
        for (mi, m) in machines.iter().enumerate() {
            // Binary rows, then one row whose differences leave -8..7.
            for spoil in [None, Some(0), Some(3)] {
                let mut fast = vec![vec![]; m.depth()];
                let mut slow = vec![vec![]; m.depth()];
                for t in 0..8u64 {
                    let row: Vec<u64> = (0..16u64)
                        .map(|i| {
                            if spoil == Some(t) && i == 5 {
                                9
                            } else {
                                (t * 7 + i * i) % 3 % 2
                            }
                        })
                        .collect();
                    m.cut_starts(&mut fast, &row, t as usize);
                    reference(m, &mut slow, &row, t as usize);
                    assert_eq!(fast, slow, "machine {mi} spoil {spoil:?} row {t}");
                }
            }
        }
    }
}

#[cfg(test)]
mod kept_tests {
    use super::*;
    #[cfg(not(feature = "avx512"))]
    #[test]
    fn kept_input_equals_restored_input() {
        // Three hidden layers of width 32 on a 16-wide state: small values,
        // then large ones, then a mix (exceptions at chosen cells).
        let small = |w: usize, out: usize| {
            Layer::new(
                w,
                (0..out)
                    .map(|j| (0, vec![((j + 1) % w, 1, 0), (j % w, MOD - 1, 0)]))
                    .collect(),
            )
        };
        let mixed = |w: usize, out: usize| {
            Layer::new(
                w,
                (0..out)
                    .map(|j| {
                        if j % 7 == 3 {
                            (1 << 40, vec![(j % w, 5, 3)])
                        } else {
                            (0, vec![(j % w, 1, 0), ((j + 2) % w, MOD - 1, 0)])
                        }
                    })
                    .collect(),
            )
        };
        for m in [
            Machine::new(vec![small(16, 32), mixed(32, 32), small(32, 32), mixed(32, 16)]),
            Machine::new(vec![mixed(16, 32), mixed(32, 32), mixed(32, 16)]),
            Machine::fixture(16, 32, 3, 3),
        ] {
            let n = 64;
            let rows: Vec<u64> = (0..n * 16).map(|i| (i as u64 * 7 + i as u64 / 5) % 4).collect();
            let k = m.depth() - 1;
            let mut plain = vec![vec![]; m.depth()];
            plain[0] = rows.clone();
            let mut kept = plain.clone();
            m.restore_cut(&mut plain, n, k);
            let c = m.restore_cut_keeping(&mut kept, n, k);
            assert_eq!(plain[k], kept[k]);
            plain[k] = vec![];
            m.restore_cut(&mut plain, n, k - 1);
            if let Some(c) = c {
                assert_eq!(c.k, k - 1);
                assert_eq!(c.unpack(n), plain[k - 1]);
            }
        }
    }
    #[cfg(feature = "avx512")]
    #[test]
    fn kept_input_equals_restored_input() {
        // Three hidden layers of width 32 on a 16-wide state: small values,
        // then large ones, then a mix (exceptions at chosen cells).
        let small = |w: usize, out: usize| {
            Layer::new(
                w,
                (0..out)
                    .map(|j| (0, vec![((j + 1) % w, 1, 0), (j % w, MOD - 1, 0)]))
                    .collect(),
            )
        };
        let mixed = |w: usize, out: usize| {
            Layer::new(
                w,
                (0..out)
                    .map(|j| {
                        if j % 7 == 3 {
                            (1 << 40, vec![(j % w, 5, 3)])
                        } else {
                            (0, vec![(j % w, 1, 0), ((j + 2) % w, MOD - 1, 0)])
                        }
                    })
                    .collect(),
            )
        };
        for m in [
            Machine::new(vec![small(16, 32), mixed(32, 32), small(32, 32), mixed(32, 16)]),
            Machine::new(vec![mixed(16, 32), mixed(32, 32), mixed(32, 16)]),
            Machine::fixture(16, 32, 3, 3),
        ] {
            let n = 64;
            let rows: Vec<u64> = (0..n * 16).map(|i| (i as u64 * 7 + i as u64 / 5) % 4).collect();
            let k = m.depth() - 1;
            let mut plain = vec![vec![]; m.depth()];
            plain[0] = rows.clone();
            let mut kept = plain.clone();
            m.restore_cut(&mut plain, n, k, vec![]);
            // Stale memory, longer than needed, must not matter.
            let stale = vec![u64::MAX; n * m.layers[k].input + 5];
            let c = m.restore_cut_keeping(&mut kept, n, k, stale.clone());
            assert_eq!(plain[k], kept[k]);
            plain[k] = vec![];
            m.restore_cut(&mut plain, n, k - 1, stale);
            if let Some(c) = c {
                assert_eq!(c.k, k - 1);
                let stale = vec![u64::MAX; plain[k - 1].len() + 3];
                assert_eq!(c.unpack(n, stale), plain[k - 1]);
            }
        }
    }
}

#[cfg(test)]
mod packed_trace_tests {
    use super::*;

    #[test]
    fn deep_packed_trace_matches_dense() {
        // Changing widths, a dense external row narrower than one packed
        // word, signed differences and a final incomplete checkpoint group.
        let a = open::field_plan(Plan {
            n: 128,
            g: 4,
            l: 32,
            b: 4,
            u: 7,
            layers: vec![],
        });
        let x = [1, 0, 1, 1];
        let mut layers = vec![];
        let mut width = a.g;
        for i in 0..418 {
            let next = if i == 417 { a.g } else { 16 << (i % 3) };
            let rows = (0..next)
                .map(|j| {
                    let k = (j + 1) % width;
                    if i % 2 == 0 {
                        (0, vec![(k, 1, 0), (j % width, MOD - 1, 0)])
                    } else {
                        (
                            u64::from(j == 0),
                            vec![(k, 0, if j == 0 { MOD - 1 } else { 1 })],
                        )
                    }
                })
                .collect();
            layers.push(Layer::new(width, rows));
            width = next;
        }
        let m = Machine::new(layers).grouped(6);
        let (_, trace) = m.trajectory_storage(&x, a.n, true, true);
        assert_eq!(trace[0].len(), a.n * a.g);
        for (i, row) in trace.iter().enumerate().skip(1) {
            if i % CHECKPOINT_STRIDE == 0 {
                assert_eq!(row.len() * 16, a.n * m.layers[i].input());
            } else {
                assert_eq!(row.capacity(), 0);
            }
        }
        let inst = Installed::new(&m, &a);
        let dense = inst.prove(&x);
        let packed = inst.prove_packed(&x);
        // Poll manually with a budget smaller than a single forward
        // step, a non-divisor, exact halves, and a single-poll budget.
        use std::future::Future;
        use std::task::{Context, Poll, Waker};
        let work = m.packed_ticks(a.n);
        for rate in [73, 1523, work / 2, work, work + 1] {
            let mut pace = Pace::new(rate);
            let mut task = std::pin::pin!(inst.prove_paced(&x, &mut pace));
            let mut cx = Context::from_waker(Waker::noop());
            for _ in 1..work.div_ceil(rate) {
                assert!(task.as_mut().poll(&mut cx).is_pending());
            }
            let Poll::Ready(resumed) = task.as_mut().poll(&mut cx) else {
                panic!("did not meet deadline");
            };
            assert_eq!(resumed.end, packed.end);
            assert_eq!(resumed.starts, packed.starts);
            assert_eq!(resumed.index, packed.index);
            assert!(resumed.common == packed.common);
        }
        assert_eq!(dense.end, packed.end);
        assert_eq!(dense.starts, packed.starts);
        assert_eq!(dense.index, packed.index);
        assert!(dense.common == packed.common);
        for j in [1, 32, a.n] {
            let y = m.run(&x, j);
            let proof = packed.proof(&a, j);
            assert!(proof == dense.proof(&a, j));
            inst.record(&x, j, &y, &proof).unwrap().check(&m).unwrap();
        }
    }

    #[test]
    fn signed_cell_round_trip() {
        let mut values = Vec::new();
        for rotation in 0..16 {
            for i in 0..16 {
                let code = (i + rotation) % 16;
                values.push(if code < 8 { MOD - 8 + code } else { code - 8 });
            }
        }
        let mut words = vec![];
        pack_row(&mut words, &values);
        assert_eq!(words.len() * 16, values.len());
        assert_eq!(unpack_row(&words), values);
        for invalid in [8, MOD - 9, MOD, u64::MAX] {
            assert!(std::panic::catch_unwind(|| pack_row(&mut vec![], &[invalid; 16])).is_err());
        }
    }
}
