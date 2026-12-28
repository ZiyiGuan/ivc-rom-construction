//! Selective quadratic proof, from the raw state commitment to its last opening.
//! The verifier checks all openings and returns the linear residual in the
//! one unknown starting target and the last wire vector. No wiring is read.
use crate::auth::cache::{Cache, CacheOf};
use crate::gl::{self, ext};
use crate::ntt;
#[cfg(test)]
use crate::field::{word, Base};
use crate::stretch::Stretch;
use crate::*;
#[cfg(test)]
use ark_poly::{EvaluationDomain, Radix2EvaluationDomain};
pub mod deadlines;
mod joint;
mod replay;
pub mod shared;
pub(crate) use shared::SharedRaw;
pub use joint::{joint_prove, joint_verify, Joint};
use rayon::prelude::*;
pub(crate) use replay::raw_replayed;

pub struct Opening<'a> {
    pub a: &'a Plan,
    pub prev: &'a [E],
    pub wire: &'a [E],
    pub rho: E,
    pub zeta: E,
    pub claim: &'a Boundary,
}

fn reciprocal(x: u64) -> u64 {
    power(x, (MOD - 2) as usize)
}

type Tree = (Hash, Vec<u8>, Vec<Vec<u8>>);

/// Public tree parameters of a certificate: the node rule of every packed
/// tree and the identifier of its raw tree. The installed profiles use
/// short tags and raw id 1 (`Trees::default()`). Header version 6 uses
/// raw id 2^40 (1 + lg n) + s for the span (s, s + n].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Trees {
    pub rule: auth::Rule,
    pub raw_id: usize,
}
impl Default for Trees {
    fn default() -> Self {
        Self {
            rule: auth::Rule::Short,
            raw_id: 1,
        }
    }
}
impl Trees {
    /// Raw tree identifier of id rule 1: 2^40 (1 + lg n) + s, s < 2^40.
    pub fn span_id(n: usize, s: usize) -> usize {
        assert!(n.is_power_of_two() && (s as u64) < 1u64 << 40);
        ((1 + lg(n)) << 40) + s
    }
}

/// A streamed tree under either node rule.
pub(crate) enum AnyStream {
    Short(auth::Stream),
    Full(auth::StreamOf<auth::Full>),
}
impl AnyStream {
    pub(crate) fn new(
        rule: auth::Rule,
        id: usize,
        u: usize,
        l: usize,
        b: usize,
        width: usize,
        ids: &[usize],
    ) -> Self {
        match rule {
            auth::Rule::Short => Self::Short(auth::Stream::new(id, u, l, b, width, ids)),
            auth::Rule::Full => Self::Full(auth::StreamOf::new(id, u, l, b, width, ids)),
        }
    }
    fn advance<F: Fn(usize) -> Vec<u8> + Sync>(&mut self, count: usize, emit: F) {
        match self {
            Self::Short(s) => s.advance(count, emit),
            Self::Full(s) => s.advance(count, emit),
        }
    }
    fn retained(&self) -> usize {
        match self {
            Self::Short(s) => s.retained(),
            Self::Full(s) => s.retained(),
        }
    }
    pub(crate) fn next_shift(&self) -> usize {
        match self {
            Self::Short(s) => s.next_shift(),
            Self::Full(s) => s.next_shift(),
        }
    }
    pub(crate) fn push_coset_with(&mut self, fill: impl Fn(usize, &mut [u8]) + Sync) {
        match self {
            Self::Short(s) => s.push_coset_with(fill),
            Self::Full(s) => s.push_coset_with(fill),
        }
    }
    pub(crate) fn finish(self) -> Tree {
        match self {
            Self::Short(s) => s.finish(),
            Self::Full(s) => s.finish(),
        }
    }
}

/// A retained (cached) tree under either node rule.
pub(crate) enum AnyCache {
    Short(Cache),
    Full(CacheOf<auth::Full>),
}
impl AnyCache {
    pub(crate) fn new(rule: auth::Rule, id: usize, u: usize, l: usize, b: usize, width: usize) -> Self {
        match rule {
            auth::Rule::Short => Self::Short(Cache::new(id, u, l, b, width)),
            auth::Rule::Full => Self::Full(CacheOf::new(id, u, l, b, width)),
        }
    }
    fn advance<F: Fn(usize) -> Vec<u8> + Sync>(&mut self, count: usize, emit: F) {
        match self {
            Self::Short(c) => c.advance(count, emit),
            Self::Full(c) => c.advance(count, emit),
        }
    }
    pub(crate) fn root(&self) -> Hash {
        match self {
            Self::Short(c) => c.root(),
            Self::Full(c) => c.root(),
        }
    }
    fn open(self, ids: &[usize]) -> Tree {
        match self {
            Self::Short(c) => c.open(ids),
            Self::Full(c) => c.open(ids),
        }
    }
    pub(crate) fn open_ref(&self, ids: &[usize]) -> Tree {
        match self {
            Self::Short(c) => c.open_ref(ids),
            Self::Full(c) => c.open_ref(ids),
        }
    }
    pub(crate) fn open_recomputed(&self, ids: &[usize], leaves: Vec<Vec<u8>>) -> Tree {
        match self {
            Self::Short(c) => c.open_recomputed(ids, leaves),
            Self::Full(c) => c.open_recomputed(ids, leaves),
        }
    }
    pub(crate) fn drop_payloads(&mut self) {
        match self {
            Self::Short(c) => c.drop_payloads(),
            Self::Full(c) => c.drop_payloads(),
        }
    }
    pub(crate) fn tag_bytes(&self) -> usize {
        match self {
            Self::Short(c) => c.tag_bytes(),
            Self::Full(c) => c.tag_bytes(),
        }
    }
    pub(crate) fn retained(&self) -> usize {
        match self {
            Self::Short(c) => c.retained(),
            Self::Full(c) => c.retained(),
        }
    }
}

fn raw_tree(a: &Plan, ids: &[usize]) -> auth::Stream {
    auth::Stream::new(1, a.u, a.l, a.b, 8 * (a.n * a.g / a.l), ids)
}
fn raw_tree_with(t: Trees, a: &Plan, ids: &[usize]) -> AnyStream {
    AnyStream::new(t.rule, t.raw_id, a.u, a.l, a.b, 8 * (a.n * a.g / a.l), ids)
}

// The same cosets feed either a streaming tree or a retained tree.
trait Sink {
    fn emit<F: Fn(usize) -> Vec<u8> + Sync>(&mut self, count: usize, produce: F);
}
impl Sink for auth::Stream {
    fn emit<F: Fn(usize) -> Vec<u8> + Sync>(&mut self, count: usize, produce: F) {
        self.advance(count, produce)
    }
}
impl Sink for Cache {
    fn emit<F: Fn(usize) -> Vec<u8> + Sync>(&mut self, count: usize, produce: F) {
        self.advance(count, produce)
    }
}
impl Sink for AnyStream {
    fn emit<F: Fn(usize) -> Vec<u8> + Sync>(&mut self, count: usize, produce: F) {
        self.advance(count, produce)
    }
}
impl Sink for AnyCache {
    fn emit<F: Fn(usize) -> Vec<u8> + Sync>(&mut self, count: usize, produce: F) {
        self.advance(count, produce)
    }
}
// Little-endian bytes of a word matrix, converted in parallel chunks.
fn le_bytes(words: &[u64]) -> Vec<u8> {
    let mut out = vec![0u8; 8 * words.len()];
    out.par_chunks_mut(8 * 4096)
        .zip(words.par_chunks(4096))
        .for_each(|(dst, src)| {
            for (d, x) in dst.chunks_exact_mut(8).zip(src) {
                d.copy_from_slice(&x.to_le_bytes());
            }
        });
    out
}
// The h blocks of l consecutive starts are h polynomials. Leaf k of the
// coset with shift w^t holds their evaluations at w^t r^k, r = rootof(l),
// block by block: one batched coset FFT with the h blocks as lanes.
fn advance_raw(tree: &mut impl Sink, a: &Plan, starts: &[u64], count: usize) {
    advance_raw_split(tree, a, starts, count, ONE_AT_A_TIME)
}
// Cosets whose payload has at least this many bytes are generated one per
// call. Their transform (ntt::coset_rows) and byte conversion already use
// every worker, and each holds a word matrix as large as its payload until
// the payload is written. Cache and Stream generate the cosets of one call
// in parallel, which kept up to one such matrix per worker alive (about
// 0.6 GiB more peak footprint at 8,192 rows on an idle machine); one coset
// per call keeps at most one. Smaller cosets keep the parallel batch. The
// split changes no byte: every payload and tag is a function of its
// position only.
const ONE_AT_A_TIME: usize = 4 << 20;
#[cfg(not(feature = "avx512"))]
fn advance_raw_split(
    tree: &mut impl Sink,
    a: &Plan,
    starts: &[u64],
    count: usize,
    one_at_a_time: usize,
) {
    assert_eq!(starts.len(), a.n * a.g);
    let (l, b) = (a.l, a.b);
    let h = starts.len() / l;
    let tw = ntt::twiddles(l);
    let w = rootof(l * b);
    let produce = |t: usize| {
        let rows = ntt::coset_rows(l, h, power(w, t), &tw, |i, row| {
            for (j, x) in row.iter_mut().enumerate() {
                *x = starts[j * l + i];
            }
        });
        le_bytes(&rows)
    };
    if 8 * starts.len() >= one_at_a_time {
        for _ in 0..count {
            tree.emit(1, &produce);
        }
    } else {
        tree.emit(count, produce);
    }
}
#[cfg(feature = "avx512")]
fn advance_raw_split(
    tree: &mut impl Sink,
    a: &Plan,
    starts: &[u64],
    count: usize,
    one_at_a_time: usize,
) {
    assert_eq!(starts.len(), a.n * a.g);
    let (l, b) = (a.l, a.b);
    let h = starts.len() / l;
    let tw = ntt::twiddles(l);
    let w = rootof(l * b);
    let blocks = ntt::Blocks { words: starts, len: l };
    // The word matrices of finished cosets, for the next ones.
    let spare = std::sync::Mutex::new(Vec::<Vec<u64>>::new());
    let produce = |t: usize| {
        let mut rows = spare.lock().unwrap().pop().unwrap_or_default();
        ntt::coset_rows_into(&mut rows, l, h, power(w, t), &tw, &blocks);
        let bytes = le_bytes(&rows);
        spare.lock().unwrap().push(rows);
        bytes
    };
    if 8 * starts.len() >= one_at_a_time {
        for _ in 0..count {
            tree.emit(1, &produce);
        }
    } else {
        tree.emit(count, produce);
    }
}
#[cfg(test)]
fn advance_raw_reference(tree: &mut impl Sink, a: &Plan, starts: &[u64], count: usize) {
    assert_eq!(starts.len(), a.n * a.g);
    let (l, b) = (a.l, a.b);
    let h = starts.len() / l;
    let plan = Radix2EvaluationDomain::<Base>::new(l).unwrap();
    let w = rootof(l * b);
    tree.emit(count, |t| {
        let coset = plan.get_coset(Base::from(power(w, t))).unwrap();
        let mut payload = vec![0; 8 * h * l];
        let mut v = Vec::with_capacity(l);
        for (j, block) in starts.chunks_exact(l).enumerate() {
            v.clear();
            v.extend(block.iter().copied().map(Base::from));
            coset.fft_in_place(&mut v);
            for (k, &y) in v.iter().enumerate() {
                let y = word(y);
                let start = 8 * (k * h + j);
                payload[start..start + 8].copy_from_slice(&y.to_le_bytes());
            }
        }
        payload
    })
}
pub(crate) struct CachedCommit(pub(crate) AnyCache);
impl CachedCommit {
    #[allow(dead_code)]
    pub fn new(a: &Plan) -> Self {
        Self::with_trees(a, Trees::default())
    }
    pub fn with_trees(a: &Plan, t: Trees) -> Self {
        Self(AnyCache::new(t.rule, t.raw_id, a.u, a.l, a.b, 8 * (a.n * a.g / a.l)))
    }
    pub fn advance(&mut self, a: &Plan, starts: &[u64], count: usize) {
        advance_raw(&mut self.0, a, starts, count);
    }
    pub fn root(&self) -> Hash {
        self.0.root()
    }
    #[cfg(not(feature = "avx512"))]
    /// Bounded-step prover: lanes j0..j1 (raw blocks) of the raw code's
    /// coset in payload slot `slot` (the cached tree fills slots in order),
    /// written into words, the coset's [l][h] word matrix in leaf order.
    /// The values are those advance computes for all lanes at once.
    pub(crate) fn coset_lanes(a: &Plan, starts: &[u64], slot: usize, j0: usize, j1: usize, words: &mut [u64]) {
        let (l, b) = (a.l, a.b);
        let h = starts.len() / l;
        assert!(j0 < j1 && j1 <= h && words.len() == l * h);
        let t = ntt::reverse(slot, b.trailing_zeros() as usize);
        let tw = ntt::twiddles(l);
        let shift = power(rootof(l * b), t);
        let part = ntt::coset_rows(l, j1 - j0, shift, &tw, |i, row| {
            for (j, x) in row.iter_mut().enumerate() {
                *x = starts[(j0 + j) * l + i];
            }
        });
        words
            .par_chunks_exact_mut(h)
            .zip(part.par_chunks_exact(j1 - j0))
            .for_each(|(dst, src)| dst[j0..j1].copy_from_slice(src));
    }
    #[cfg(feature = "avx512")]
    /// Bounded-step prover: lanes j0..j1 (raw blocks) of the raw code's
    /// coset in payload slot `slot` (the cached tree fills slots in order),
    /// written into words, the coset's [l][h] word matrix in leaf order.
    /// The values are those advance computes for all lanes at once.
    pub(crate) fn coset_lanes(a: &Plan, starts: &[u64], slot: usize, j0: usize, j1: usize, words: &mut [u64]) {
        let (l, b) = (a.l, a.b);
        let h = starts.len() / l;
        assert!(j0 < j1 && j1 <= h && words.len() == l * h);
        let t = ntt::reverse(slot, b.trailing_zeros() as usize);
        let tw = ntt::twiddles(l);
        let shift = power(rootof(l * b), t);
        let blocks = ntt::Blocks {
            words: &starts[j0 * l..j1 * l],
            len: l,
        };
        let part = ntt::coset_rows(l, j1 - j0, shift, &tw, &blocks);
        words
            .par_chunks_exact_mut(h)
            .zip(part.par_chunks_exact(j1 - j0))
            .for_each(|(dst, src)| dst[j0..j1].copy_from_slice(src));
    }
    /// Bounded-step prover: the next coset from its complete word matrix.
    pub(crate) fn push_words(&mut self, words: &[u64]) {
        self.0.advance(1, |_| le_bytes(words));
    }
}
pub struct Commit(auth::Stream);
impl Commit {
    pub fn new(a: &Plan) -> Self {
        Self(raw_tree(a, &[]))
    }
    pub fn advance(&mut self, a: &Plan, starts: &[u64], count: usize) {
        advance_raw(&mut self.0, a, starts, count);
    }
    pub fn retained(&self) -> usize {
        self.0.retained()
    }
    pub fn finish(self) -> Hash {
        self.0.finish().0
    }
}
/// Streamed raw commitment under either node rule (second sweep).
pub(crate) struct CommitWith(AnyStream);
impl CommitWith {
    pub fn new(a: &Plan, t: Trees) -> Self {
        Self(raw_tree_with(t, a, &[]))
    }
    pub fn advance(&mut self, a: &Plan, starts: &[u64], count: usize) {
        advance_raw(&mut self.0, a, starts, count);
    }
    pub fn finish(self) -> Hash {
        self.0.finish().0
    }
}
fn original(a: &Plan, starts: &[u64], ids: &[usize]) -> Tree {
    let mut tree = raw_tree(a, ids);
    advance_raw(&mut tree, a, starts, a.b);
    tree.finish()
}
pub fn commit(a: &Plan, starts: &[u64]) -> Hash {
    assert_eq!(starts.len(), a.n * a.g);
    original(a, starts, &[]).0
}

fn switch_tree(rule: auth::Rule, layer: &Switch, i: usize, len: usize, ids: &[usize]) -> AnyStream {
    AnyStream::new(
        rule,
        1000 + i,
        layer.u,
        len / layer.radix,
        layer.expansion,
        EXT_BYTES * layer.radix,
        ids,
    )
}
#[cfg(not(feature = "avx512"))]
// Leaf j of a switched coset holds the evaluations j, j + l, ..., j +
// (r-1) l, each as DEG words. The DEG coefficients are the FFT lanes.
fn advance_switch(tree: &mut impl Sink, layer: &Switch, f: &[E], count: usize) {
    let (r, b, l) = (layer.radix, layer.expansion, f.len() / layer.radix);
    let len = f.len();
    let w = rootof(len * b);
    let tw = ntt::twiddles(len);
    // The coefficients are read from f on each coset: a copy would be as
    // large as f, the transform and the leaf bytes.
    tree.emit(count, |t| {
        let y = ntt::coset_rows(len, ext::D, power(w, t), &tw, |i, row| {
            row.copy_from_slice(&f[i].coeffs());
        });
        let mut bytes = vec![0u8; EXT_BYTES * len];
        bytes
            .par_chunks_mut(EXT_BYTES * r)
            .enumerate()
            .with_min_len(64)
            .for_each(|(j, leaf)| {
                for (d, cell) in leaf.chunks_exact_mut(EXT_BYTES).enumerate() {
                    let k = j + d * l;
                    for (c, x) in cell.chunks_exact_mut(8).enumerate() {
                        x.copy_from_slice(&y[ext::D * k + c].to_le_bytes());
                    }
                }
            });
        bytes
    })
}
#[cfg(feature = "avx512")]
// Leaf j of a switched coset holds the evaluations j, j + l, ..., j +
// (r-1) l, each as DEG words. The DEG coefficients are the FFT lanes.
fn advance_switch(tree: &mut impl Sink, layer: &Switch, f: &[E], count: usize) {
    let (r, b, l) = (layer.radix, layer.expansion, f.len() / layer.radix);
    let len = f.len();
    let w = rootof(len * b);
    let tw = ntt::twiddles(len);
    // The coefficients are read from f on each coset: a copy would be as
    // large as f, the transform and the leaf bytes.
    let spare = std::sync::Mutex::new(Vec::<Vec<u64>>::new());
    tree.emit(count, |t| {
        let mut y = spare.lock().unwrap().pop().unwrap_or_default();
        ntt::coset_rows_into(&mut y, len, ext::D, power(w, t), &tw, f);
        let mut bytes = vec![0u8; EXT_BYTES * len];
        bytes
            .par_chunks_mut(EXT_BYTES * r)
            .enumerate()
            .with_min_len(64)
            .for_each(|(j, leaf)| {
                for (d, cell) in leaf.chunks_exact_mut(EXT_BYTES).enumerate() {
                    let k = j + d * l;
                    for (c, x) in cell.chunks_exact_mut(8).enumerate() {
                        x.copy_from_slice(&y[ext::D * k + c].to_le_bytes());
                    }
                }
            });
        spare.lock().unwrap().push(y);
        bytes
    })
}
/// Switched cosets of at most this many bytes may be generated several at
/// a time (advance_switch_stream, Pending::switch_batch).
const SMALL_COSET: usize = 2 << 20;
#[cfg(not(feature = "avx512"))]
// advance_switch on a streaming tree: each coset's leaves are serialized
// on demand from the transform, without a coset-sized byte array. The
// twiddles of the level are kept in tw between calls.
fn advance_switch_stream(
    tree: &mut AnyStream,
    layer: &Switch,
    f: &[E],
    count: usize,
    tw: &mut Vec<u64>,
) {
    let (r, b, l) = (layer.radix, layer.expansion, f.len() / layer.radix);
    let len = f.len();
    let w = rootof(len * b);
    if count > 1 && EXT_BYTES * len <= SMALL_COSET {
        // Small cosets: several at once on the workers, as in the stored
        // provers.
        advance_switch(tree, layer, f, count);
        return;
    }
    if tw.len() != (len / 2).max(1) {
        *tw = ntt::twiddles(len);
    }
    for _ in 0..count {
        let y = ntt::coset_rows(len, ext::D, power(w, tree.next_shift()), tw, |i, row| {
            row.copy_from_slice(&f[i].coeffs());
        });
        tree.push_coset_with(|k, leaf| {
            for (d, cell) in leaf.chunks_exact_mut(EXT_BYTES).enumerate() {
                let i = k + d * l;
                for (c, x) in cell.chunks_exact_mut(8).enumerate() {
                    x.copy_from_slice(&y[ext::D * i + c].to_le_bytes());
                }
            }
        });
        assert_eq!(r * l, len);
    }
}
#[cfg(feature = "avx512")]
// advance_switch on a streaming tree: each coset's leaves are serialized
// on demand from the transform, without a coset-sized byte array. The
// twiddles of the level are kept in tw between calls.
fn advance_switch_stream(
    tree: &mut AnyStream,
    layer: &Switch,
    f: &[E],
    count: usize,
    tw: &mut Vec<u64>,
) {
    let (r, b, l) = (layer.radix, layer.expansion, f.len() / layer.radix);
    let len = f.len();
    let w = rootof(len * b);
    if count > 1 && EXT_BYTES * len <= SMALL_COSET {
        // Small cosets: several at once on the workers, as in the stored
        // provers.
        advance_switch(tree, layer, f, count);
        return;
    }
    if tw.len() != ntt::twiddle_words(len) {
        *tw = ntt::twiddles(len);
    }
    let mut y = vec![];
    for _ in 0..count {
        ntt::coset_rows_into(&mut y, len, ext::D, power(w, tree.next_shift()), tw, f);
        tree.push_coset_with(|k, leaf| {
            for (d, cell) in leaf.chunks_exact_mut(EXT_BYTES).enumerate() {
                let i = k + d * l;
                for (c, x) in cell.chunks_exact_mut(8).enumerate() {
                    x.copy_from_slice(&y[ext::D * i + c].to_le_bytes());
                }
            }
        });
        assert_eq!(r * l, len);
    }
}
#[cfg(test)]
fn advance_switch_reference(tree: &mut impl Sink, layer: &Switch, f: &[E], count: usize) {
    let (r, b, l) = (layer.radix, layer.expansion, f.len() / layer.radix);
    let plan = Radix2EvaluationDomain::<Base>::new(f.len()).unwrap();
    let w = rootof(f.len() * b);
    tree.emit(count, |t| {
        let y = plan.get_coset(Base::from(power(w, t))).unwrap().fft(f);
        let mut bytes = Vec::with_capacity(EXT_BYTES * f.len());
        for j in 0..l {
            for d in 0..r {
                bytes.extend_from_slice(&y[j + d * l].bytes());
            }
        }
        bytes
    })
}

fn write_open(dst: &mut Vec<u8>, (_, siblings, selected): Tree, omit_words: usize) {
    for leaf in selected {
        if omit_words == 0 {
            dst.extend_from_slice(&leaf);
            continue;
        }
        let read = |i: usize| u64::from_le_bytes(leaf[i * 8..i * 8 + 8].try_into().unwrap());
        for j in omit_words..leaf.len() / 8 {
            dst.extend_from_slice(&sub(read(j), read(j % omit_words)).to_le_bytes());
        }
    }
    dst.extend_from_slice(&siblings);
}

// The zero-switch raw format (quadpack: block_coin, Solver and the
// difference format of the raw leaves) recovers
// four base entries per opening. Its sampler and rank argument are for the
// quartic field only, so any other field needs at least one switch.
pub(crate) fn quadpack_field(a: &Plan) {
    assert!(
        DEG == 4 || !a.layers.is_empty(),
        "the zero-switch raw format needs the quartic field"
    );
}

/// Test plans written without switches get one switch in builds whose
/// field cannot use the zero-switch raw format (quadpack_field).
#[cfg(test)]
pub(crate) fn field_plan(mut a: Plan) -> Plan {
    if DEG != 4 && a.layers.is_empty() {
        a.layers.push(Switch {
            expansion: 4,
            radix: 2,
            u: 5,
        });
    }
    a
}

fn block_coin(coins: &Coins, z: &[E], quadpack: bool) -> E {
    if !quadpack || z.len() >= 2 {
        return coins.scalar(0);
    }
    let mut digits = [0; 4];
    for j in 0..2 {
        let h = coins.expand(3, 0, j);
        for (k, d) in h.chunks_exact(16).enumerate() {
            let index = 2 * j + k;
            let offset = (index == 1) as u64;
            digits[index] = offset
                + (u128::from_le_bytes(d.try_into().unwrap()) % ((MOD - offset) as u128)) as u64;
        }
    }
    if z.is_empty() {
        // Quartic only (quadpack_field): the first DEG = 4 digits.
        return E::from_coeffs(std::array::from_fn(|i| digits[i]));
    }
    let [a, r, e, d] = digits;
    let mut parts = z[0].coeffs();
    parts[0] = 0;
    let beta = E::from_coeffs(parts);
    let square = beta * beta;
    let c0 = add(square.coeffs()[0], square.coeffs()[0]);
    let (b, c) = if d == 0 {
        (e, r)
    } else {
        (add(mul(d, sub(mul(e, e), c0)), r), mul(d, e))
    };
    E::from(a) + beta * b + square * c + square * beta * d
}

/// Invert the four-column system for recovering unopened origins.
/// For H=1,2 retain the consistency equations from unused rows too.
struct Solver {
    width: usize,
    matrix: [[u64; 8]; 4],
}
impl Solver {
    fn new(mix: &[E]) -> Res<Self> {
        let width = mix.len().min(4);
        let mut matrix = [[0; 8]; 4];
        for (i, row) in matrix.iter_mut().enumerate() {
            row[i + 4] = 1;
            for (j, w) in mix.iter().enumerate() {
                row[j % width] = add(row[j % width], w.coeffs()[i]);
            }
        }
        for c in 0..width {
            let pivot = (c..4)
                .find(|&r| matrix[r][c] != 0)
                .ok_or("dependent recovery columns")?;
            matrix.swap(c, pivot);
            let scale = reciprocal(matrix[c][c]);
            for y in &mut matrix[c] {
                *y = mul(*y, scale);
            }
            let pivot = matrix[c];
            for (i, row) in matrix.iter_mut().enumerate() {
                if i == c {
                    continue;
                }
                let x = row[c];
                for (y, d) in row.iter_mut().zip(pivot) {
                    *y = sub(*y, mul(d, x));
                }
            }
        }
        Ok(Self { width, matrix })
    }
    fn restore(&self, leaf: &mut [u64], mix: &[E], mut expected: E) -> Res<()> {
        for (&x, &w) in leaf.iter().zip(mix).skip(self.width) {
            expected -= w * x;
        }
        let mut origin = [0; 4];
        for (i, row) in self.matrix.iter().enumerate() {
            for (&k, x) in row[4..].iter().zip(expected.coeffs()) {
                origin[i] = add(origin[i], mul(k, x));
            }
            if i >= self.width && origin[i] != 0 {
                return Err("inconsistent original evaluation");
            }
        }
        for (i, x) in leaf.iter_mut().enumerate() {
            *x = add(*x, origin[i % self.width]);
        }
        Ok(())
    }
}

// Split the coefficient array into four products across block index and
// low position. In term 1 replace the missing shifted time-zero row by
// the initial-state check. Keeping shifts separate avoids division by rho.
fn block_weights(o: &Opening<'_>, out: &[E]) -> (Vec<[E; 4]>, Vec<[E; 4]>) {
    let (n, g, l) = (o.a.n, o.a.g, o.a.l);
    let h = n * g / l;
    let m = l / g;
    let shift = o.zeta * o.zeta;
    let init = shift * o.zeta;
    let folded = init * o.zeta.pow(g);
    let (low, high) = o.prev.split_at(lg(m));
    let (ql, qh) = o.claim.time.split_at(lg(m));
    let mut left = vec![[E::ZERO; 4]; h];
    let mut right = vec![[E::ZERO; 4]; l];
    let stride = o.rho.pow(m);
    let mut x = shift * o.rho.pow(m - 1);
    for ((a, u), v) in left.iter_mut().zip(basis(high)).zip(basis(qh)) {
        a[0] = u;
        a[3] = v;
    }
    left[0][1] = E::ONE;
    for a in &mut left[1..] {
        a[2] = x;
        x *= stride;
    }
    let anchor = geom(o.zeta, g);
    let col = geom(o.claim.theta, g);
    let mut p = shift;
    let mut power = E::ONE;
    for (t, ((row, u), v)) in right
        .chunks_exact_mut(g)
        .zip(basis(low))
        .zip(basis(ql))
        .enumerate()
    {
        let coeff = folded * v;
        for (j, b) in row.iter_mut().enumerate() {
            b[0] = u * out[j];
            b[1] = if t == 0 {
                init * anchor[j]
            } else {
                p * o.wire[j]
            };
            b[2] = power * o.wire[j];
            b[3] = coeff * col[j];
        }
        if t > 0 {
            p *= o.rho;
        }
        power *= o.rho;
    }
    (left, right)
}

// A single geometric sum handles both the live transition and all
// auxiliary definitions. Only the live prefix contributes to the index.
pub(crate) fn cut_weights(o: &Opening<'_>, out: &[E], live: usize) -> (Vec<[E; 4]>, Vec<[E; 4]>) {
    let (g, l) = (o.a.g, o.a.l);
    let m = l / g;
    let (low, high) = o.prev.split_at(lg(m));
    // An endpoint-only proof makes no claim about the selective index.
    let indexed = !o.claim.time.is_empty();
    let (ql, qh) = if indexed {
        o.claim.time.split_at(lg(m))
    } else {
        (&[][..], &[][..])
    };
    let s = o.zeta * o.zeta;
    let mut w = s;
    let stride = o.rho.pow(m);
    let left = basis(high)
        .into_iter()
        .zip(if indexed {
            basis(qh)
        } else {
            vec![E::ZERO; g * o.a.n / l]
        })
        .map(|(p, q)| {
            let row = [p, w, E::ZERO, q];
            w *= stride;
            row
        })
        .collect();
    let col = geom(o.claim.theta, live);
    let mut right = Vec::with_capacity(l);
    let mut power = E::ONE;
    for (p, q) in basis(low)
        .into_iter()
        .zip(if indexed { basis(ql) } else { vec![E::ZERO; m] })
    {
        let coeff = s * o.zeta * q;
        let next = power * o.rho;
        for j in 0..g {
            let (shift, index) = if j < live {
                (power, coeff * col[j])
            } else {
                (next, E::ZERO)
            };
            right.push([p * out[j], shift * o.wire[j], E::ZERO, index]);
        }
        power = next;
    }
    (left, right)
}

/// The coefficient weights of cut_weights as four rank-one terms: entry
/// t g + j of right is [rows[k][t] cols[k][j]; k < 4] (term 2 is zero).
/// The replay prover keeps these O(L/g + g) factors instead of the 4L
/// weights and the L-entry vector w until the first switch fold.
pub(crate) struct RankOne {
    pub rows: [Vec<E>; 4],
    pub cols: [Vec<E>; 4],
}
impl RankOne {
    // w = right . top, in words.
    pub(crate) fn words(&self) -> Vec<ext::X> {
        let g = self.cols[0].len();
        let cols: Vec<[ext::X; 4]> = (0..g)
            .map(|j| std::array::from_fn(|k| ext::of(self.cols[k][j])))
            .collect();
        let rows: Vec<[ext::X; 4]> = (0..self.rows[0].len())
            .map(|t| std::array::from_fn(|k| ext::of(self.rows[k][t])))
            .collect();
        let mut w = vec![ext::ZERO; g * rows.len()];
        w.par_chunks_mut(g).zip(&rows).for_each(|(seg, r)| {
            for (y, c) in seg.iter_mut().zip(&cols) {
                let mut s = gl::Dot::<{ ext::D }>::default();
                for k in 0..4 {
                    s.mac(&r[k], &c[k]);
                }
                *y = s.get::<{ ext::W }>();
            }
        });
        w
    }
    // dot(f, right . top).
    fn dot(&self, f: &[E]) -> E {
        let g = self.cols[0].len();
        let cols: Vec<[ext::X; 4]> = (0..g)
            .map(|j| std::array::from_fn(|k| ext::of(self.cols[k][j])))
            .collect();
        let parts: Vec<ext::X> = f
            .par_chunks_exact(g)
            .enumerate()
            .map(|(t, seg)| {
                let mut d = [gl::Dot::<{ ext::D }>::default(); 4];
                for (x, c) in seg.iter().zip(&cols) {
                    let x = ext::of(*x);
                    for k in 0..4 {
                        d[k].mac(&x, &c[k]);
                    }
                }
                let mut s = gl::Dot::<{ ext::D }>::default();
                for k in 0..4 {
                    s.mac(&d[k].get::<{ ext::W }>(), &ext::of(self.rows[k][t]));
                }
                s.get::<{ ext::W }>()
            })
            .collect();
        ext::to(parts.iter().fold(ext::ZERO, |a, p| ext::add(&a, p)))
    }
}

// cut_weights as rank-one factors: (left, rows, cols) with the same left.
pub(crate) fn cut_rank(o: &Opening<'_>, out: &[E], live: usize) -> (Vec<[E; 4]>, RankOne) {
    let (g, l) = (o.a.g, o.a.l);
    let m = l / g;
    let (low, high) = o.prev.split_at(lg(m));
    let indexed = !o.claim.time.is_empty();
    let (ql, qh) = if indexed {
        o.claim.time.split_at(lg(m))
    } else {
        (&[][..], &[][..])
    };
    let s = o.zeta * o.zeta;
    let mut w = s;
    let stride = o.rho.pow(m);
    let left = basis(high)
        .into_iter()
        .zip(if indexed {
            basis(qh)
        } else {
            vec![E::ZERO; g * o.a.n / l]
        })
        .map(|(p, q)| {
            let row = [p, w, E::ZERO, q];
            w *= stride;
            row
        })
        .collect();
    let col = geom(o.claim.theta, live);
    let coeff: Vec<E> = if indexed {
        basis(ql).into_iter().map(|q| s * o.zeta * q).collect()
    } else {
        vec![E::ZERO; m]
    };
    let rows = [basis(low), geom(o.rho, m), vec![E::ZERO; m], coeff];
    let cols = [
        out[..g].to_vec(),
        (0..g)
            .map(|j| if j < live { o.wire[j] } else { o.rho * o.wire[j] })
            .collect(),
        vec![E::ZERO; g],
        (0..g).map(|j| if j < live { col[j] } else { E::ZERO }).collect(),
    ];
    (left, RankOne { rows, cols })
}

// w[i] += y x^i for an extension point x, in words.
fn insert_words(w: &mut [ext::X], x: &ext::X, y: &ext::X) {
    let mut p = *y;
    for v in w {
        *v = ext::add(v, &p);
        p = ext::mul(&p, x);
    }
}
// w[i] += sum_k y_k x_k^i for base-field points x_k, in parallel chunks of
// i with one running power per point.
fn insert_base_words(w: &mut [ext::X], xs: &[u64], ys: &[ext::X]) {
    const CHUNK: usize = 4096;
    w.par_chunks_mut(CHUNK).enumerate().for_each(|(c, chunk)| {
        let mut p: Vec<u64> = xs.iter().map(|&x| power(x, c * CHUNK)).collect();
        for v in chunk {
            let mut acc = gl::AccE::<{ ext::D }>::default();
            for (pk, (&x, y)) in p.iter_mut().zip(xs.iter().zip(ys)) {
                acc.mac(y, *pk);
                *pk = gl::mul(*pk, x);
            }
            *v = ext::add(v, &acc.get());
        }
    });
}
fn dot_words(a: &[E], b: &[E]) -> E {
    assert_eq!(a.len(), b.len());
    let parts: Vec<ext::X> = a
        .par_chunks(4096)
        .zip(b.par_chunks(4096))
        .map(|(x, y)| {
            let mut s = gl::Dot::<{ ext::D }>::default();
            for (u, v) in x.iter().zip(y) {
                s.mac(&ext::of(*u), &ext::of(*v));
            }
            s.get::<{ ext::W }>()
        })
        .collect();
    ext::to(parts.iter().fold(ext::ZERO, |s, p| ext::add(&s, p)))
}

// eval on a word copy of f, with the base-field fast path.
fn eval_words(f: &[ext::X], x: E) -> E {
    let c = x.coeffs();
    ext::to(if c[1..] == [0; ext::D - 1] {
        ext::eval_base(f, c[0])
    } else {
        ext::eval(f, &c)
    })
}
fn eval(f: &[E], x: E) -> E {
    if x.coeffs()[1..] == [0; DEG - 1] {
        f.iter().rev().fold(E::ZERO, |a, &b| a * x.coeffs()[0] + b)
    } else {
        f.iter().rev().fold(E::ZERO, |a, &b| a * x + b)
    }
}
fn tag(i: usize, phase: u64) -> u64 {
    1000 + 5 * i as u64 + phase
}
#[cfg(test)]
fn insert(w: &mut [E], x: E, mut y: E) {
    if x.coeffs()[1..] == [0; DEG - 1] {
        for v in w {
            *v += y;
            y = y * x.coeffs()[0];
        }
    } else {
        for v in w {
            *v += y;
            y *= x;
        }
    }
}
fn fold_vector(v: &mut Vec<E>, powers: &[E]) {
    *v = folded_vector(v, powers);
}
fn folded_vector(v: &[E], powers: &[E]) -> Vec<E> {
    let r = powers.len();
    let pw = ext::vec(powers);
    v.par_chunks_exact(r)
        .map(|chunk| {
            let mut s = gl::Dot::<{ ext::D }>::default();
            for (x, p) in chunk.iter().zip(&pw) {
                s.mac(&ext::of(*x), p);
            }
            ext::to(s.get::<{ ext::W }>())
        })
        .collect()
}
// folded_vector on a word copy.
fn folded_words(v: &[ext::X], powers: &[E]) -> Vec<E> {
    let r = powers.len();
    let pw = ext::vec(powers);
    v.par_chunks_exact(r)
        .map(|chunk| {
            let mut s = gl::Dot::<{ ext::D }>::default();
            for (x, p) in chunk.iter().zip(&pw) {
                s.mac(x, p);
            }
            ext::to(s.get::<{ ext::W }>())
        })
        .collect()
}
// fold_polynomial with w as words.
fn fold_polynomial_words(f: &[E], w: &[ext::X], r: usize) -> Vec<E> {
    let parts: Vec<Vec<ext::X>> = f
        .par_chunks(r * 256)
        .zip(w.par_chunks(r * 256))
        .map(|(fs, ws)| {
            let mut a = vec![gl::Dot::<{ ext::D }>::default(); 2 * r - 1];
            for (fp, wx) in fs.chunks_exact(r).zip(ws.chunks_exact(r)) {
                let fx = ext::vec(fp);
                for (i, u) in fx.iter().enumerate() {
                    for (j, v) in wx.iter().rev().enumerate() {
                        a[i + j].mac(u, v);
                    }
                }
            }
            a.iter().map(|s| s.get::<{ ext::W }>()).collect()
        })
        .collect();
    let mut a = vec![ext::ZERO; 2 * r - 1];
    for p in parts {
        for (x, y) in a.iter_mut().zip(&p) {
            *x = ext::add(x, y);
        }
    }
    ext::back(&a)
}
// The 2r - 1 coefficients of sum over chunks of (f chunk) x (reversed w
// chunk), each reduced once.
#[cfg(test)]
fn fold_polynomial(f: &[E], w: &[E], r: usize) -> Vec<E> {
    let parts: Vec<Vec<ext::X>> = f
        .par_chunks(r * 256)
        .zip(w.par_chunks(r * 256))
        .map(|(fs, ws)| {
            let mut a = vec![gl::Dot::<{ ext::D }>::default(); 2 * r - 1];
            for (fp, wp) in fs.chunks_exact(r).zip(ws.chunks_exact(r)) {
                let fx = ext::vec(fp);
                let wx = ext::vec(wp);
                for (i, u) in fx.iter().enumerate() {
                    for (j, v) in wx.iter().rev().enumerate() {
                        a[i + j].mac(u, v);
                    }
                }
            }
            a.iter().map(|s| s.get::<{ ext::W }>()).collect()
        })
        .collect();
    let mut a = vec![ext::ZERO; 2 * r - 1];
    for p in parts {
        for (x, y) in a.iter_mut().zip(&p) {
            *x = ext::add(x, y);
        }
    }
    ext::back(&a)
}
#[cfg(test)]
fn fold_polynomial_reference(f: &[E], w: &[E], r: usize) -> Vec<E> {
    let mut a = vec![E::ZERO; 2 * r - 1];
    for (fp, wp) in f.chunks_exact(r).zip(w.chunks_exact(r)) {
        for (i, &u) in fp.iter().enumerate() {
            for (j, &v) in wp.iter().rev().enumerate() {
                a[i + j] += u * v;
            }
        }
    }
    a
}

/// An honest prover can pause after each summarized block, mixed block,
/// or committed/opened coset. The plan and raw starts remain with the
/// caller. All proof-specific state is owned by this object.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Phase {
    Summary,
    Mix,
    SwitchRoot,
    SwitchOpen,
    RawOpen,
    Done,
}

/// Units of a cached opening (Pending::next_unit).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Unit {
    Summary,
    Mix,
    SwitchRoot,
    Open,
    RawOpen,
}

struct Inputs {
    live: Option<usize>,
    prev: Vec<E>,
    wire: Vec<E>,
    rho: E,
    zeta: E,
    claim: Boundary,
    out: Vec<E>,
}

// At most two full trees overlap. The first switch discloses the
// sampled raw values before the next root is built.
struct Saved {
    current: Option<AnyCache>,
    previous: Option<AnyCache>,
}
pub struct Pending {
    saved: Option<Box<Saved>>,
    stretch: Stretch,
    phase: Phase,
    remaining: usize,
    i: usize,
    offset: usize,
    inputs: Option<Box<Inputs>>,
    sums: Vec<[E; 4]>,
    mix: Vec<E>,
    f: Vec<E>,
    w: Vec<E>,
    previous: Vec<E>,
    target: E,
    point: E,
    value: E,
    coins: Coins,
    dst: Vec<u8>,
    tree: Option<Box<AnyStream>>,
    ids: Vec<usize>,
    raw_ids: Vec<usize>,
    insert_at: usize,
    trees: Trees,
    // A shared test: the raw trees opened at the first switch's positions.
    shared: Option<Vec<SharedRaw>>,
    // Keep the raw tree's tags after its opening (a later shared test
    // opens it again), and the tag arrays kept so far, in cover order.
    keep_raw: bool,
    kept: Vec<Option<AnyCache>>,
    // Replay only: w as rank-one factors until the first switch fold.
    rank: Option<Box<RankOne>>,
    // Twiddles of the current switched length (streaming trees).
    tw: Vec<u64>,
    // The block summary's weights between summarize calls (computed once
    // when the summary is advanced in several calls, as the bounded prover
    // does; a single call computes and drops them as before).
    weights: Option<Box<(Vec<[E; 4]>, Vec<[E; 4]>)>>,
}

impl Pending {
    pub fn new(o: &Opening<'_>, out: &[E], target: E, coins: Coins) -> Self {
        Self::with_live(o, out, target, coins, None)
    }
    pub(crate) fn with_live(
        o: &Opening<'_>,
        out: &[E],
        target: E,
        coins: Coins,
        live: Option<usize>,
    ) -> Self {
        let a = o.a;
        let inputs = Inputs {
            live,
            prev: o.prev.to_vec(),
            wire: o.wire.to_vec(),
            rho: o.rho,
            zeta: o.zeta,
            claim: o.claim.clone(),
            out: out.to_vec(),
        };
        let mut job = Self::empty(a, target, coins);
        job.inputs = Some(Box::new(inputs));
        job.remaining += 2 * (a.n * a.g / a.l);
        job
    }
    fn empty(a: &Plan, target: E, coins: Coins) -> Self {
        quadpack_field(a);
        Self {
            saved: None,
            stretch: Stretch::chain(1),
            phase: Phase::Summary,
            i: 0,
            offset: 0,
            remaining: 2 * a.layers.iter().map(|l| l.expansion).sum::<usize>() + a.b,
            inputs: None,
            sums: Vec::new(),
            mix: Vec::new(),
            f: Vec::new(),
            w: Vec::new(),
            previous: Vec::new(),
            target,
            point: E::ZERO,
            value: E::ZERO,
            coins,
            dst: Vec::new(),
            tree: None,
            ids: Vec::new(),
            raw_ids: Vec::new(),
            insert_at: 0,
            trees: Trees::default(),
            shared: None,
            keep_raw: false,
            kept: Vec::new(),
            rank: None,
            tw: Vec::new(),
            weights: None,
        }
    }
    /// Use these tree parameters (node rule and raw id) for every tree
    /// this opening builds or opens. Call before any work is done.
    pub(crate) fn with_trees(mut self, t: Trees) -> Self {
        assert!(self.tree.is_none() && self.saved.is_none());
        self.trees = t;
        self
    }
    /// After the cached raw tree has been opened, keep its tag array
    /// (payloads dropped) for a later shared test. Needs a cached tree.
    pub(crate) fn keep_raw(&mut self) {
        assert!(self.saved.is_some());
        self.keep_raw = true;
    }
    /// The switch chain of a shared test, entered after its block rounds:
    /// f and w are the mixed row and weight vectors of length L, dst holds
    /// the block-round bytes, and every tree is retained (cached prover).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn after_blocks(
        a: &Plan,
        f: Vec<E>,
        w: Vec<E>,
        target: E,
        coins: Coins,
        dst: Vec<u8>,
        stretch: Stretch,
        rule: auth::Rule,
        raws: Vec<SharedRaw>,
    ) -> Self {
        assert!(!a.layers.is_empty() && f.len() == a.l && w.len() == a.l);
        let mut job = Self::empty(a, target, coins);
        job.trees = Trees {
            rule,
            raw_id: usize::MAX,
        };
        job.stretch = stretch;
        job.saved = Some(Box::new(Saved {
            current: None,
            previous: None,
        }));
        // Switch roots take one unit per coset; each cached opening and
        // the final raw phase take one unit.
        job.remaining = a.layers.iter().map(|l| l.expansion).sum::<usize>() + a.layers.len() + 1;
        job.dst = dst;
        job.f = f;
        job.w = w;
        job.shared = Some(raws);
        job.phase = Phase::Mix;
        job.start_level(a);
        job
    }
    /// after_blocks for the replayed (low-memory) shared prover: the same
    /// switch chain on streaming trees (each switched tree is hashed twice,
    /// as in finish_replayed), and no raw tree is held. The k raw trees are
    /// regenerated after the last switch and written with finish_raws.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn after_blocks_streaming(
        a: &Plan,
        f: Vec<E>,
        w: Vec<E>,
        target: E,
        coins: Coins,
        dst: Vec<u8>,
        stretch: Stretch,
        rule: auth::Rule,
    ) -> Self {
        assert!(!a.layers.is_empty() && f.len() == a.l && w.len() == a.l);
        let mut job = Self::empty(a, target, coins);
        job.trees = Trees {
            rule,
            raw_id: usize::MAX,
        };
        job.stretch = stretch;
        job.dst = dst;
        job.f = f;
        job.w = w;
        job.phase = Phase::Mix;
        job.start_level(a);
        job
    }
    /// Replayed shared prover: the positions of the raw trees (known once
    /// every switch is done).
    pub(crate) fn raw_positions(&self) -> &[usize] {
        assert!(self.phase == Phase::RawOpen && self.saved.is_none());
        &self.raw_ids
    }
    /// Replayed shared prover: write the k raw openings, in cover order, at
    /// the point where the cached shared prover writes them.
    pub(crate) fn finish_raws(&mut self, a: &Plan, trees: Vec<Tree>) {
        assert!(self.phase == Phase::RawOpen && self.remaining == a.b && !a.layers.is_empty());
        self.remaining -= a.b;
        let suffix = self.dst.split_off(self.insert_at);
        for tree in trees {
            write_open(&mut self.dst, tree, 0);
        }
        self.dst.extend_from_slice(&suffix);
        self.phase = Phase::Done;
    }
    /// As finish, also returning the kept tag arrays in cover order.
    pub(crate) fn finish_kept(self) -> (Coins, Vec<u8>, Vec<Option<AnyCache>>) {
        assert!(self.remaining == 0 && self.phase == Phase::Done);
        (self.coins, self.dst, self.kept)
    }
    pub(crate) fn terminal(&mut self, a: &Plan, stretch: Stretch, raw: Option<CachedCommit>) {
        self.stretch = stretch;
        if let Some(raw) = raw {
            self.saved = Some(Box::new(Saved {
                current: None,
                previous: Some(raw.0),
            }));
            // Each cached opening (including the last one) takes one
            // unit instead of another pass through all cosets.
            self.remaining -= a.b - 1 + a.layers.iter().map(|l| l.expansion - 1).sum::<usize>();
        }
    }
    pub fn remaining(&self) -> usize {
        self.remaining
    }
    pub fn retained(&self) -> usize {
        use std::mem::size_of;
        let inputs = self.inputs.as_ref().map_or(0, |c| {
            size_of::<Inputs>()
                + size_of::<E>()
                    * (c.prev.capacity()
                        + c.wire.capacity()
                        + c.claim.time.capacity()
                        + c.out.capacity())
        });
        let tree = self.tree.as_ref().map_or(0, |t| t.retained());
        size_of::<Self>()
            + inputs
            + self.saved.as_ref().map_or(0, |s| {
                size_of::<Saved>()
                    + s.current
                        .iter()
                        .chain(s.previous.iter())
                        .map(AnyCache::retained)
                        .sum::<usize>()
            })
            + tree
            + self.dst.capacity()
            + size_of::<usize>() * (self.ids.capacity() + self.raw_ids.capacity())
            + size_of::<u64>() * self.tw.capacity()
            + size_of::<E>()
                * (self.sums.capacity() * 4
                    + self.mix.capacity()
                    + self.f.capacity()
                    + self.w.capacity()
                    + self.previous.capacity())
    }
    pub fn finish(self) -> (Coins, Vec<u8>) {
        assert!(self.remaining == 0 && self.phase == Phase::Done);
        (self.coins, self.dst)
    }

    fn weights(&self, a: &Plan) -> (Vec<[E; 4]>, Vec<[E; 4]>) {
        let inputs = self.inputs.as_ref().unwrap();
        let o = Opening {
            a,
            prev: &inputs.prev,
            wire: &inputs.wire,
            rho: inputs.rho,
            zeta: inputs.zeta,
            claim: &inputs.claim,
        };
        match inputs.live {
            None => block_weights(&o, &inputs.out),
            Some(live) => cut_weights(&o, &inputs.out, live),
        }
    }

    // The cut weights as rank-one factors (replay only).
    pub(crate) fn rank_weights(&self, a: &Plan) -> (Vec<[E; 4]>, RankOne) {
        let inputs = self.inputs.as_ref().unwrap();
        let o = Opening {
            a,
            prev: &inputs.prev,
            wire: &inputs.wire,
            rho: inputs.rho,
            zeta: inputs.zeta,
            claim: &inputs.claim,
        };
        cut_rank(&o, &inputs.out, inputs.live.expect("replay proves cuts"))
    }

    // Rebuild the low factors from compact input when a new strip arrives.
    // The high factors matter only in the last slice.
    fn summarize(&mut self, a: &Plan, starts: &[u64]) {
        let (left, right) = match self.weights.take() {
            Some(w) => *w,
            None => self.weights(a),
        };
        // Each summary is four sums of (extension weight) x (base value),
        // reduced once per block.
        let words: Vec<[ext::X; 4]> = right.par_iter().map(|r| r.map(ext::of)).collect();
        let summarize = |block: &[u64]| {
            let mut y = [gl::AccE::<{ ext::D }>::default(); 4];
            for (row, &x) in words.iter().zip(block) {
                for j in 0..4 {
                    y[j].mac(&row[j], x);
                }
            }
            y.map(|acc| ext::to(acc.get()))
        };
        if starts.len() >= 8192 {
            self.sums
                .par_extend(starts.par_chunks_exact(a.l).map(summarize));
        } else {
            self.sums.extend(starts.chunks_exact(a.l).map(summarize));
        }
        if self.sums.len() < left.len() {
            self.weights = Some(Box::new((left, right)));
            return;
        }
        self.fold_sums(a, left, &right);
    }

    /// The next unit of a cached opening (bounded-step prover): its kind,
    /// switch level, and the number of units left in its phase.
    pub(crate) fn next_unit(&self, a: &Plan) -> (Unit, usize, usize) {
        let (unit, level, limit) = match self.phase {
            Phase::Summary => (Unit::Summary, 0, a.n * a.g / a.l),
            Phase::Mix => (Unit::Mix, 0, a.n * a.g / a.l),
            Phase::SwitchRoot => (Unit::SwitchRoot, self.i, a.layers[self.i].expansion),
            Phase::SwitchOpen if self.saved.is_some() => (Unit::Open, self.i, 1),
            Phase::RawOpen if self.saved.is_some() => (Unit::RawOpen, self.i, 1),
            _ => panic!("next_unit is for cached openings"),
        };
        (unit, level, limit - self.offset)
    }

    fn fold_sums(&mut self, a: &Plan, left: Vec<[E; 4]>, right: &[[E; 4]]) {
        let top = self.block_rounds(a, left).map(ext::of);
        self.w = right
            .par_iter()
            .map(|r| {
                let mut s = gl::Dot::<{ ext::D }>::default();
                for (x, y) in r.iter().zip(&top) {
                    s.mac(&ext::of(*x), y);
                }
                ext::to(s.get::<{ ext::W }>())
            })
            .collect();
    }

    // As fold_sums, keeping w = right . top as rank-one factors.
    pub(crate) fn fold_sums_rank(&mut self, a: &Plan, left: Vec<[E; 4]>, mut rank: RankOne) {
        let top = self.block_rounds(a, left);
        for (k, rows) in rank.rows.iter_mut().enumerate() {
            for r in rows.iter_mut() {
                *r *= top[k];
            }
        }
        self.rank = Some(Box::new(rank));
    }

    // The block sumcheck on the summaries; returns the folded left weights.
    fn block_rounds(&mut self, a: &Plan, mut left: Vec<[E; 4]>) -> [E; 4] {
        assert_eq!(self.sums.len(), left.len());
        let mut y = std::mem::take(&mut self.sums);
        let mut z = Vec::new();
        while y.len() > 1 {
            let mut c0 = E::ZERO;
            let mut c2 = E::ZERO;
            for (v, w) in y.chunks_exact(2).zip(left.chunks_exact(2)) {
                for j in 0..4 {
                    c0 += v[0][j] * w[0][j];
                    c2 += (v[1][j] - v[0][j]) * (w[1][j] - w[0][j]);
                }
            }
            self.coins.send(&mut self.dst, 105, &[c0, c2]);
            self.stretch.prove(&mut self.coins, &mut self.dst, 0);
            let u = block_coin(&self.coins, &z, a.layers.is_empty());
            z.push(u);
            self.target = ((u - E::ONE) * c2 + self.target - c0 - c0) * u + c0;
            for v in [&mut y, &mut left] {
                for j in 0..v.len() / 2 {
                    for k in 0..4 {
                        let x = v[2 * j][k];
                        v[j][k] = x + u * (v[2 * j + 1][k] - x);
                    }
                }
                v.truncate(v.len() / 2);
            }
        }
        self.inputs = None;
        self.mix = basis(&z);
        self.f = vec![E::ZERO; a.l];
        self.phase = Phase::Mix;
        left[0]
    }

    fn start_raw(&mut self) {
        self.phase = Phase::RawOpen;
    }

    fn finish_raw(&mut self, a: &Plan, tree: Tree) {
        let omit = if a.layers.is_empty() {
            4.min(a.n * a.g / a.l)
        } else {
            0
        };
        let suffix = self.dst.split_off(self.insert_at);
        write_open(&mut self.dst, tree, omit);
        self.dst.extend_from_slice(&suffix);
        self.phase = Phase::Done;
    }

    fn start_level(&mut self, a: &Plan) {
        match &self.rank {
            Some(r) => assert_eq!(r.dot(&self.f), self.target),
            None => assert_eq!(dot_words(&self.f, &self.w), self.target),
        }
        if let Some(layer) = a.layers.get(self.i) {
            if let Some(s) = &mut self.saved {
                s.current = Some(AnyCache::new(
                    self.trees.rule,
                    1000 + self.i,
                    layer.u,
                    self.f.len() / layer.radix,
                    layer.expansion,
                    EXT_BYTES * layer.radix,
                ));
            } else {
                self.tree = Some(Box::new(switch_tree(
                    self.trees.rule,
                    layer,
                    self.i,
                    self.f.len(),
                    &[],
                )));
            }
            self.phase = Phase::SwitchRoot;
        } else {
            self.coins.send(&mut self.dst, tag(self.i, 4), &self.f);
            self.stretch.prove(&mut self.coins, &mut self.dst, 2);
            if self.i == 0 {
                self.insert_at = self.dst.len();
                self.raw_ids = self.coins.positions(a.b * a.l, a.u);
                self.start_raw();
            } else {
                let layer = &a.layers[self.i - 1];
                let ids = self
                    .coins
                    .positions(layer.expansion * self.f.len(), layer.u);
                if self.saved.is_some() {
                    self.ids = ids;
                } else {
                    self.tree = Some(Box::new(switch_tree(
                        self.trees.rule,
                        layer,
                        self.i - 1,
                        self.previous.len(),
                        &ids,
                    )));
                }
                self.phase = Phase::SwitchOpen;
            }
            self.f = Vec::new();
            self.w = Vec::new();
        }
    }

    fn after_root(&mut self, a: &Plan, root: Hash) {
        let i = self.i;
        self.dst.extend_from_slice(&root);
        self.coins.bind(tag(i, 0), &root);
        self.point = self.coins.scalar(0);
        self.value = ext::to(ext::eval(&ext::vec(&self.f), &ext::of(self.point)));
        self.coins.send(&mut self.dst, tag(i, 1), &[self.value]);
        self.stretch.prove(&mut self.coins, &mut self.dst, 2);
        if i == 0 {
            self.ids = self.coins.positions(a.b * a.l, a.u);
            self.insert_at = self.dst.len();
            if let Some(s) = &mut self.saved {
                if let Some(raws) = self.shared.take() {
                    // Every raw tree of the cover, at the same positions.
                    for raw in raws {
                        let tree = match &raw.starts {
                            None => raw.cache.open_ref(&self.ids),
                            Some(starts) => {
                                let leaves =
                                    shared::recompute_leaves(starts, a.l, a.b, &self.ids);
                                raw.cache.open_recomputed(&self.ids, leaves)
                            }
                        };
                        write_open(&mut self.dst, tree, 0);
                        self.kept.push(raw.keep.then(|| {
                            let mut cache = raw.cache;
                            cache.drop_payloads();
                            cache
                        }));
                    }
                } else if self.keep_raw {
                    let mut raw = s.previous.take().unwrap();
                    write_open(&mut self.dst, raw.open_ref(&self.ids), 0);
                    raw.drop_payloads();
                    self.kept.push(Some(raw));
                } else {
                    write_open(&mut self.dst, s.previous.take().unwrap().open(&self.ids), 0);
                }
                s.previous = s.current.take();
            } else {
                self.raw_ids = self.ids.clone();
            }
            // No later coin depends on the raw authentication bytes.
            // Delay the raw sweep until all switched trees have been opened.
            self.fold_switch(a);
        } else {
            let layer = &a.layers[i - 1];
            self.ids = self
                .coins
                .positions(layer.expansion * self.f.len(), layer.u);
            if self.saved.is_none() {
                self.tree = Some(Box::new(switch_tree(
                    self.trees.rule,
                    layer,
                    i - 1,
                    self.previous.len(),
                    &self.ids,
                )));
            }
            self.phase = Phase::SwitchOpen;
        }
    }

    fn fold_switch(&mut self, a: &Plan) {
        let i = self.i;
        let b = if i == 0 {
            a.b
        } else {
            a.layers[i - 1].expansion
        };
        let r = a.layers[i].radix;
        let omega = rootof(self.f.len() * b);
        let xs: Vec<u64> = self.ids.iter().map(|&j| power(omega, j)).collect();
        self.ids = Vec::new();
        let fw = ext::vec(&self.f);
        let values: Vec<E> = xs
            .par_iter()
            .map(|&x| ext::to(ext::eval_base(&fw, x)))
            .collect();
        drop(fw);
        self.coins.bind(tag(i, 2), &fields(&values));
        let chi = self.coins.scalar(0);
        let mut scale = chi;
        // The level's twiddles are not needed again. w is kept as words
        // only until it is folded, and f is folded out of its own copy
        // instead of a clone: at most two vectors of the level's length
        // are live here.
        self.tw = Vec::new();
        let mut ww = match self.rank.take() {
            Some(r) => r.words(),
            None => ext::vec(&std::mem::take(&mut self.w)),
        };
        insert_words(&mut ww, &ext::of(self.point), &ext::of(scale));
        self.target += scale * self.value;
        let mut scales = Vec::with_capacity(xs.len());
        for y in values {
            scale *= chi;
            scales.push(ext::of(scale));
            self.target += scale * y;
        }
        insert_base_words(&mut ww, &xs, &scales);
        let poly = fold_polynomial_words(&self.f, &ww, r);
        assert_eq!(poly[r - 1], self.target);
        let mut buf = fields(&poly[..r - 1]);
        buf.extend(fields(&poly[r..]));
        self.dst.extend_from_slice(&buf);
        self.coins.bind(tag(i, 3), &buf);
        self.stretch.prove(&mut self.coins, &mut self.dst, 1);
        let beta = self.coins.scalar(0);
        self.target = eval(&poly, beta);
        let mut powers = geom(beta, r);
        if self.saved.is_none() {
            let previous = std::mem::take(&mut self.f);
            self.f = folded_vector(&previous, &powers);
            self.previous = previous;
        } else {
            fold_vector(&mut self.f, &powers);
        }
        powers.reverse();
        self.w = folded_words(&ww, &powers);
        drop(ww);
        self.i += 1;
        self.start_level(a);
    }

    /// Replay: how many switched cosets to generate in the next step. Small
    /// cosets go one per worker at a time; large ones one at a time.
    pub(crate) fn switch_batch(&self, a: &Plan) -> usize {
        let (limit, len) = match self.phase {
            Phase::SwitchRoot => (a.layers[self.i].expansion, self.f.len()),
            Phase::SwitchOpen => (a.layers[self.i - 1].expansion, self.previous.len()),
            _ => return 0,
        };
        let left = limit - self.offset;
        if EXT_BYTES * len <= SMALL_COSET {
            left.min(rayon::current_num_threads().max(1))
        } else {
            1
        }
    }

    pub fn advance(&mut self, a: &Plan, starts: &[u64], count: usize) {
        assert!(count <= self.remaining && starts.len() == a.n * a.g);
        self.advance_inner(a, Some(starts), count);
    }

    // The switch phases only need the reduced polynomial. The replay
    // prover drives these phases without holding a complete starts matrix.
    fn advance_inner(&mut self, a: &Plan, starts: Option<&[u64]>, mut count: usize) {
        assert!(count <= self.remaining);
        while count > 0 {
            let phase = self.phase;
            let limit = match phase {
                Phase::Summary | Phase::Mix => a.n * a.g / a.l,
                Phase::SwitchRoot => a.layers[self.i].expansion,
                Phase::SwitchOpen | Phase::RawOpen if self.saved.is_some() => 1,
                Phase::SwitchOpen => a.layers[self.i - 1].expansion,
                Phase::RawOpen => a.b,
                Phase::Done => unreachable!(),
            };
            let lo = self.offset;
            let n = count.min(limit - lo);
            let hi = lo + n;
            self.remaining -= n;
            count -= n;
            self.offset = if hi == limit { 0 } else { hi };
            match phase {
                Phase::Summary => self.summarize(a, &starts.unwrap()[a.l * lo..a.l * hi]),
                Phase::Mix => {
                    let blocks = &starts.unwrap()[a.l * lo..a.l * hi];
                    let alphas = ext::vec(&self.mix[lo..hi]);
                    let l = a.l;
                    self.f
                        .par_chunks_mut(4096)
                        .enumerate()
                        .for_each(|(c, fs)| {
                            for (k, x) in fs.iter_mut().enumerate() {
                                let i = c * 4096 + k;
                                let mut acc = gl::AccE::<{ ext::D }>::default();
                                for (j, alpha) in alphas.iter().enumerate() {
                                    acc.mac(alpha, blocks[j * l + i]);
                                }
                                *x += ext::to(acc.get());
                            }
                        });
                    if hi == limit {
                        self.mix = Vec::new();
                        self.start_level(a);
                    }
                }
                Phase::SwitchRoot => {
                    if let Some(s) = &mut self.saved {
                        advance_switch(s.current.as_mut().unwrap(), &a.layers[self.i], &self.f, n);
                    } else {
                        advance_switch_stream(
                            self.tree.as_deref_mut().unwrap(),
                            &a.layers[self.i],
                            &self.f,
                            n,
                            &mut self.tw,
                        );
                    }
                    if hi == limit {
                        let root = match &self.saved {
                            Some(s) => s.current.as_ref().unwrap().root(),
                            None => self.tree.take().unwrap().finish().0,
                        };
                        self.after_root(a, root);
                    }
                }
                Phase::SwitchOpen => {
                    if self.saved.is_none() {
                        advance_switch_stream(
                            self.tree.as_deref_mut().unwrap(),
                            &a.layers[self.i - 1],
                            &self.previous,
                            n,
                            &mut self.tw,
                        );
                    }
                    if hi == limit {
                        self.previous = Vec::new();
                        let last = self.i == a.layers.len();
                        let tree = if let Some(s) = &mut self.saved {
                            let tree = s.previous.take().unwrap().open(&self.ids);
                            s.previous = s.current.take();
                            tree
                        } else {
                            self.tree.take().unwrap().finish()
                        };
                        write_open(&mut self.dst, tree, if last { DEG } else { 0 });
                        if last {
                            self.start_raw();
                        } else {
                            self.fold_switch(a);
                        }
                    }
                }
                Phase::RawOpen => {
                    if let Some(s) = &mut self.saved {
                        if a.layers.is_empty() {
                            write_open(
                                &mut self.dst,
                                s.previous.take().unwrap().open(&self.raw_ids),
                                4.min(a.n * a.g / a.l),
                            );
                        }
                        self.phase = Phase::Done;
                        continue;
                    }
                    if lo == 0 {
                        let ids = std::mem::take(&mut self.raw_ids);
                        self.tree = Some(Box::new(raw_tree_with(self.trees, a, &ids)));
                    }
                    advance_raw(self.tree.as_deref_mut().unwrap(), a, starts.unwrap(), n);
                    if hi == limit {
                        let tree = self.tree.take().unwrap().finish();
                        self.finish_raw(a, tree);
                    }
                }
                Phase::Done => unreachable!(),
            }
        }
    }
}

pub fn prove(
    o: &Opening<'_>,
    starts: &[u64],
    out: &[E],
    target: E,
    coins: &mut Coins,
    dst: &mut Vec<u8>,
) {
    let mut pending = Pending::new(o, out, target, coins.clone());
    pending.advance(o.a, starts, pending.remaining());
    let (end, proof) = pending.finish();
    *coins = end;
    dst.extend_from_slice(&proof);
}

/// Contract the original weights against the terminal polynomial, in
/// O(H + G + terminal length) arithmetic. Reverse radix powers factor
/// over low bits, on columns first, then on time coordinates. Return the
/// constant part and the transpose at the unknown vector 'out'.
fn contract(o: &Opening<'_>, shift: E, mix: &[E], bits: &[E], terminal: &[E]) -> (E, Vec<E>) {
    contract_inner(o, shift, mix, bits, terminal, None)
}
pub(crate) fn contract_inner(
    o: &Opening<'_>,
    shift: E,
    mix: &[E],
    bits: &[E],
    terminal: &[E],
    live: Option<usize>,
) -> (E, Vec<E>) {
    let (g, l) = (o.a.g, o.a.l);
    let m = l / g;
    let cg = bits.len().min(lg(g));
    let width = g >> cg;
    let mut cw = vec![E::ONE];
    for &x in &bits[..cg] {
        let n = cw.len();
        cw.extend_from_within(..n);
        for y in &mut cw[..n] {
            *y *= x;
        }
    }
    let row_bits = &bits[cg..];
    let d = row_bits.len();
    let rows = m >> d;
    let init = shift * o.zeta;
    let folded = init * o.zeta.pow(g);

    let collapse = |time: &[E]| {
        let (low, high) = time.split_at(lg(m));
        let mut scale = dot(mix, &basis(high));
        for (&x, &z) in row_bits.iter().zip(low) {
            scale *= x * (E::ONE - z) + z;
        }
        let mut v = basis(&low[d..]);
        for y in &mut v {
            *y *= scale;
        }
        v
    };
    let prev = collapse(o.prev);
    let path = if live.is_some() && o.claim.time.is_empty() {
        vec![E::ZERO; rows]
    } else {
        collapse(&o.claim.time)
    };
    let mut coeff = vec![E::ZERO; width];
    let mut anchor = vec![E::ZERO; width];
    let mut wire = vec![E::ZERO; width];
    let mut time = vec![E::ZERO; width];
    let mut zj = init * mix[0] * row_bits.iter().copied().fold(E::ONE, |a, b| a * b);
    let mut theta = if live.is_some() { init } else { folded };
    for (j, &value) in o.wire.iter().enumerate() {
        let pos = j >> cg;
        let factor = cw[j % cw.len()];
        if live.is_none() {
            anchor[pos] += zj * factor;
        }
        if j < live.unwrap_or(g) {
            wire[pos] += value * factor;
            time[pos] += theta * factor;
        } else {
            wire[pos] += o.rho * value * factor;
        }
        zj *= o.zeta;
        theta *= o.claim.theta;
    }
    // Propagate geometric and shifted series together. In particular
    // shifted[x] has coefficient 0 at x=0, 1 at x=1, rho at x=2, ...
    // This expression works without inverting rho or any challenge.
    let mut geometric = E::ONE;
    let mut shifted = E::ZERO;
    let mut step = o.rho;
    let mut step_minus_one = E::ONE;
    for &x in row_bits {
        shifted = shifted * x + step_minus_one * geometric;
        geometric *= step + x;
        step_minus_one *= step;
        step *= step;
    }
    let stride = o.rho.pow(m);
    let high = mix[1..]
        .iter()
        .rev()
        .fold(E::ZERO, |sum, &w| sum * stride + w)
        * shift
        * o.rho.pow(m - 1);
    let mut shift_row = shift * mix[0] * shifted + high * geometric;
    let mut next = geometric * (shift * mix[0] * step_minus_one + high * step);
    if live.is_some() {
        shift_row = shift * geometric * dot(mix, &geom(stride, mix.len()));
        next = shift_row * step;
    }
    let mut constant = dot(&anchor, &terminal[..width]);
    debug_assert_eq!(rows * width, terminal.len());
    for (i, t) in terminal.chunks_exact(width).enumerate() {
        constant += dot(&wire, t) * shift_row + dot(&time, t) * path[i];
        for (u, &y) in coeff.iter_mut().zip(t) {
            *u += y * prev[i];
        }
        shift_row = next;
        next *= step;
    }
    (
        constant,
        (0..g).map(|j| cw[j % cw.len()] * coeff[j >> cg]).collect(),
    )
}

fn fiber_value(mut v: Vec<E>, n: usize, j: usize, mut beta: E) -> E {
    let r = v.len();
    let mut x = power(reciprocal(rootof(n * r)), j);
    let mut step = reciprocal(rootof(r));
    let mut m = r / 2;
    while m != 0 {
        let mut y = x;
        for i in 0..m {
            let (a, b) = (v[i], v[i + m]);
            v[i] = a + b + beta * ((a - b) * y);
            y = mul(y, step);
        }
        x = mul(x, x);
        step = mul(step, step);
        beta *= beta;
        m /= 2;
    }
    v[0] * reciprocal(r as u64)
}

/// A final opening only transmits differences. In that case every
/// payload is restored using its claimed evaluation before hashing.
#[allow(clippy::too_many_arguments)]
fn read_values(
    a: &Plan,
    mix: &[E],
    old: Hash,
    i: usize,
    n: usize,
    ids: &[usize],
    beta: E,
    expected: Option<&[E]>,
    src: &mut Reader<'_>,
    trees: Trees,
) -> Res<Vec<E>> {
    let mut leaves = Vec::with_capacity(ids.len());
    let mut values = Vec::with_capacity(ids.len());
    let id = if i == 0 { trees.raw_id } else { 1000 + i - 1 };
    if i == 0 {
        let solver = if expected.is_some() {
            Some(Solver::new(mix)?)
        } else {
            None
        };
        let skip = solver.as_ref().map_or(0, |s| s.width);
        for j in 0..ids.len() {
            let mut leaf = vec![0; mix.len()];
            for v in &mut leaf[skip..] {
                *v = src.scalar()?;
            }
            if let (Some(s), Some(ev)) = (&solver, expected) {
                s.restore(&mut leaf, mix, ev[j])?;
            } else {
                values.push(leaf.iter().zip(mix).map(|(&x, &c)| c * x).sum());
            }
            leaves.push(words(&leaf));
        }
    } else {
        let r = a.layers[i - 1].radix;
        for (k, &j) in ids.iter().enumerate() {
            let mut leaf = vec![E::ZERO; r];
            for v in &mut leaf[expected.is_some() as usize..] {
                *v = src.ext()?;
            }
            if let Some(ev) = expected {
                let origin = ev[k] - fiber_value(leaf.clone(), n, j, beta);
                for y in &mut leaf {
                    *y += origin;
                }
                leaves.push(fields(&leaf));
            } else {
                leaves.push(fields(&leaf));
                values.push(fiber_value(leaf, n, j, beta));
            }
        }
    }
    auth::authenticate_rule(trees.rule, id, n, ids.len(), old, ids, &leaves, src)?;
    Ok(values)
}

/// Check the entire opening, except for a residual
/// c + t * target + dot(p,out) that is checked by the wiring argument.
/// The two state variables track a polynomial c+t*target, so we need
/// only one transcript replay even when some slope vanishes.
pub fn verify(
    o: &Opening<'_>,
    root: Hash,
    coins: &mut Coins,
    src: &mut Reader<'_>,
) -> Res<(E, E, Vec<E>)> {
    let Checks {
        c,
        t,
        mix,
        bits,
        end,
    } = verify_opening(o.a, root, coins, src)?;
    let (constant, p) = contract(o, o.zeta * o.zeta, &mix, &bits, &end);
    Ok((c - constant, t, p.into_iter().map(|v| -v).collect()))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn verify_cut(
    o: &Opening<'_>,
    root: Hash,
    coins: &mut Coins,
    src: &mut Reader<'_>,
    live: usize,
    stretch: Stretch,
    marks: &mut Vec<usize>,
    trees: Trees,
) -> Res<(E, E, Vec<E>)> {
    let Checks {
        c,
        t,
        mix,
        bits,
        end,
    } = check_with_rounds(o.a, root, coins, src, stretch, marks, trees)?;
    let (constant, p) = contract_inner(o, o.zeta * o.zeta, &mix, &bits, &end, Some(live));
    Ok((c - constant, t, p.into_iter().map(|v| -v).collect()))
}

// All authentication, switch operations and target propagation are
// independent of whether we check one time basis or a list of tiles.
pub(crate) struct Checks {
    pub c: E,
    pub t: E,
    pub mix: Vec<E>,
    pub bits: Vec<E>,
    pub end: Vec<E>,
}
fn verify_opening(a: &Plan, root: Hash, coins: &mut Coins, src: &mut Reader<'_>) -> Res<Checks> {
    check_with_rounds(
        a,
        root,
        coins,
        src,
        Stretch::chain(1),
        &mut vec![],
        Trees::default(),
    )
}
fn check_with_rounds(
    a: &Plan,
    root: Hash,
    coins: &mut Coins,
    src: &mut Reader<'_>,
    stretch: Stretch,
    marks: &mut Vec<usize>,
    trees: Trees,
) -> Res<Checks> {
    check_chain(
        a,
        RawStage::Solo(root),
        lg(a.n * a.g / a.l),
        coins,
        src,
        stretch,
        marks,
        trees,
    )
}
// The raw stage of an opening: one tree whose leaves hold every block, or
// the k raw trees of a shared test, each with the slots of its blocks.
enum RawStage<'r> {
    Solo(Hash),
    Shared(&'r [shared::SharedTree]),
}
#[allow(clippy::too_many_arguments)]
fn check_chain(
    a: &Plan,
    raw: RawStage<'_>,
    rounds: usize,
    coins: &mut Coins,
    src: &mut Reader<'_>,
    stretch: Stretch,
    marks: &mut Vec<usize>,
    trees: Trees,
) -> Res<Checks> {
    quadpack_field(a);
    let (mut l, mut b, mut u) = (a.l, a.b, a.u);
    let (mut c, mut t) = (E::ZERO, E::ONE);
    let mut z = Vec::new();
    let root = match raw {
        RawStage::Solo(root) => root,
        RawStage::Shared(_) => {
            assert!(!a.layers.is_empty());
            [0; 32]
        }
    };
    for _ in 0..rounds {
        let msg = coins.recv(src, 105, 2)?;
        stretch.check(coins, src, 0, marks)?;
        let x = block_coin(coins, &z, a.layers.is_empty());
        z.push(x);
        c = (c - msg[0] - msg[0] + (x - E::ONE) * msg[1]) * x + msg[0];
        t *= x;
    }
    let mix = basis(&z);
    let mut old = root;
    let mut beta = E::ZERO;
    let mut bits = Vec::new();
    let mut extra: Vec<(E, E)> = Vec::new();
    for (i, layer) in a.layers.iter().enumerate() {
        let r = layer.radix;
        let rt = src.hash()?;
        coins.bind(tag(i, 0), &rt);
        let point = coins.scalar(0);
        let y = coins.recv(src, tag(i, 1), 1)?[0];
        stretch.check(coins, src, 2, marks)?;
        let ids = coins.positions(l * b, u);
        let values = match (&raw, i) {
            (RawStage::Shared(raws), 0) => {
                shared::read_raws(raws, trees.rule, &mix, l * b, &ids, src)?
            }
            _ => read_values(a, &mix, old, i, l * b, &ids, beta, None, src, trees)?,
        };
        old = rt;
        coins.bind(tag(i, 2), &fields(&values));
        let chi = coins.scalar(0);
        let mut scale = chi;
        c += scale * y;
        extra.push((point, scale));
        let omega = rootof(l * b);
        for (&j, v) in ids.iter().zip(values) {
            scale *= chi;
            c += scale * v;
            extra.push((E::from(power(omega, j)), scale));
        }
        let mut poly = coins.recv(src, tag(i, 3), 2 * r - 2)?;
        stretch.check(coins, src, 1, marks)?;
        beta = coins.scalar(0);
        poly.insert(r - 1, c);
        c = eval(&poly, beta);
        t *= beta.pow(r - 1);
        let mut q = beta;
        for _ in 0..lg(r) {
            bits.push(q);
            for (x, s) in &mut extra {
                *s *= q + *x;
                *x *= *x;
            }
            q *= q;
        }
        l /= r;
        b = layer.expansion;
        u = layer.u;
    }
    let end = coins.recv(src, tag(a.layers.len(), 4), l)?;
    stretch.check(coins, src, 2, marks)?;
    let words = ext::vec(&end);
    for (x, s) in extra {
        c -= s * eval_words(&words, x);
    }
    let ids = coins.positions(l * b, u);
    let omega = rootof(l * b);
    let expected: Vec<_> = ids
        .iter()
        .map(|&j| ext::to(ext::eval_base(&words, power(omega, j))))
        .collect();
    read_values(
        a,
        &mix,
        old,
        a.layers.len(),
        l * b,
        &ids,
        beta,
        Some(&expected),
        src,
        trees,
    )?;
    Ok(Checks {
        c,
        t,
        mix,
        bits,
        end,
    })
}

#[cfg(test)]
mod word_parity {
    use super::*;
    #[test]
    fn opening_helpers_match_arkworks() {
        let mut seed = 5u64;
        let mut e = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let c = [seed % MOD, (seed >> 7) % MOD, (seed >> 3) % 977, MOD - 1 - (seed >> 11) % 5];
            E::from_coeffs(std::array::from_fn(|k| c[k]))
        };
        for (len, r) in [(16usize, 2usize), (64, 4), (4096, 16), (8192, 8), (1 << 13, 2)] {
            let f: Vec<E> = (0..len).map(|_| e()).collect();
            let w: Vec<E> = (0..len).map(|_| e()).collect();
            assert_eq!(fold_polynomial(&f, &w, r), fold_polynomial_reference(&f, &w, r));
            assert_eq!(
                fold_polynomial_words(&f, &ext::vec(&w), r),
                fold_polynomial_reference(&f, &w, r)
            );
            assert_eq!(dot_words(&f, &w), dot(&f, &w));
            let powers = geom(e(), r);
            let mut a = f.clone();
            fold_vector(&mut a, &powers);
            let want: Vec<E> = f.chunks_exact(r).map(|c| dot(c, &powers)).collect();
            assert_eq!(a, want);
            // Insertions: one extension point, then base-field points.
            let point = e();
            let xs: Vec<u64> = (0..7).map(|k| power(rootof(len * 4), 3 * k + 1)).collect();
            let ys: Vec<E> = (0..7).map(|_| e()).collect();
            let mut slow = w.clone();
            insert(&mut slow, point, ys[0]);
            for (&x, &y) in xs.iter().zip(&ys) {
                insert(&mut slow, E::from(x), y);
            }
            let mut fast = ext::vec(&w);
            insert_words(&mut fast, &ext::of(point), &ext::of(ys[0]));
            insert_base_words(&mut fast, &xs, &ext::vec(&ys));
            assert_eq!(ext::back(&fast), slow);
            let fw = ext::vec(&f);
            for &x in &xs {
                assert_eq!(ext::to(ext::eval_base(&fw, x)), eval(&f, E::from(x)));
            }
            assert_eq!(ext::to(ext::eval(&fw, &ext::of(point))), eval(&f, point));
            assert_eq!(eval_words(&fw, point), eval(&f, point));
            assert_eq!(eval_words(&fw, E::from(xs[2])), eval(&f, E::from(xs[2])));
        }
    }
}

#[cfg(test)]
mod fft_parity {
    use super::*;
    // The batched coset FFTs give the arkworks trees: same root, payloads
    // and packed siblings, for streaming and cached trees and any split of
    // the cosets into calls.
    #[test]
    fn raw_and_switch_trees_match_arkworks() {
        let mut seed = 0x31337u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for (n, g, l, b, u) in [
            (4usize, 4usize, 16usize, 4usize, 3usize),
            (64, 8, 64, 8, 5),
            (256, 16, 1024, 4, 7),
            (32, 64, 2048, 16, 9),
        ] {
            let a = Plan {
                n,
                g,
                l,
                b,
                u,
                layers: vec![],
            };
            let starts: Vec<u64> = (0..n * g)
                .map(|i| if i % 3 == 0 { next() % 16 } else { next() % MOD })
                .collect();
            let ids = Coins::new(&[n as u8, b as u8]).positions(a.l * a.b, u);
            for split in [1, 2, b] {
                let mut fast = raw_tree(&a, &ids);
                let mut slow = raw_tree(&a, &ids);
                let mut c1 = CachedCommit::new(&a);
                let mut c2 = CachedCommit::new(&a);
                // The same calls with every coset in a call of its own
                // (threshold 0), as for large payloads.
                let mut one = raw_tree(&a, &ids);
                let mut c3 = CachedCommit::new(&a);
                for _ in 0..b / split {
                    advance_raw(&mut fast, &a, &starts, split);
                    advance_raw_reference(&mut slow, &a, &starts, split);
                    advance_raw(&mut c1.0, &a, &starts, split);
                    advance_raw_reference(&mut c2.0, &a, &starts, split);
                    advance_raw_split(&mut one, &a, &starts, split, 0);
                    advance_raw_split(&mut c3.0, &a, &starts, split, 0);
                }
                let (f, s) = (fast.finish(), slow.finish());
                assert_eq!(f, s, "raw n {n} g {g} l {l} b {b}");
                assert_eq!(one.finish(), f);
                assert_eq!(c1.root(), f.0);
                assert_eq!(c3.root(), f.0);
                let reference = c2.0.open(&ids);
                assert_eq!(c1.0.open(&ids), reference);
                assert_eq!(c3.0.open(&ids), reference);
            }
            let f: Vec<E> = (0..l)
                .map(|_| E::from_coeffs(std::array::from_fn(|_| next() % MOD)))
                .collect();
            for (expansion, radix) in [(4usize, 2usize), (8, 4), (16, l.min(16))] {
                let layer = Switch {
                    expansion,
                    radix,
                    u,
                };
                let len = f.len();
                let sids = Coins::new(&[radix as u8]).positions(len / radix * expansion, u);
                for rule in [auth::Rule::Short, auth::Rule::Full] {
                    let mut fast = switch_tree(rule, &layer, 0, len, &sids);
                    let mut slow = switch_tree(rule, &layer, 0, len, &sids);
                    let mut stream = switch_tree(rule, &layer, 0, len, &sids);
                    let mut tw = Vec::new();
                    advance_switch(&mut fast, &layer, &f, expansion / 2);
                    advance_switch(&mut fast, &layer, &f, expansion / 2);
                    advance_switch_reference(&mut slow, &layer, &f, expansion);
                    advance_switch_stream(&mut stream, &layer, &f, 1, &mut tw);
                    advance_switch_stream(&mut stream, &layer, &f, expansion - 1, &mut tw);
                    let reference = slow.finish();
                    assert_eq!(fast.finish(), reference, "switch l {l} e {expansion} r {radix} {rule:?}");
                    assert_eq!(stream.finish(), reference, "stream l {l} e {expansion} r {radix} {rule:?}");
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn gen(j: usize) -> E {
        let x = j as u64;
        crate::from_prefix([x, 7 * x + 3, x + 5, 2 * x + 1])
    }
    fn sample(plan: &Plan, rho: E, check: bool) {
        let (g, n, l) = (plan.g, plan.n, plan.l);
        let starts: Vec<_> = (0..g * n).map(|i| (i * i + 139 + i * 7) as u64).collect();
        let prev: Vec<_> = (0..lg(n)).map(|i| gen(i + 2)).collect();
        let claim = Boundary {
            value: gen(4),
            theta: gen(3),
            time: (0..lg(n)).map(|i| gen(i + 10)).collect(),
        };
        let wire = geom(gen(2), g);
        let out = geom(gen(7), g);
        let o = Opening {
            a: plan,
            prev: &prev,
            wire: &wire,
            rho,
            zeta: gen(11),
            claim: &claim,
        };
        let (left, right) = block_weights(&o, &out);
        let rows = basis(&prev);
        let selected = basis(&claim.time);
        let mut target = E::ZERO;
        for t in 0..n {
            for j in 0..g {
                let pos = t * g + j;
                let weight = rows[t] * out[j]
                    + if t == 0 {
                        o.zeta.pow(3 + j)
                    } else {
                        o.zeta.pow(2) * rho.pow(t - 1) * wire[j]
                    }
                    + selected[t] * o.zeta.pow(3 + g) * claim.theta.pow(j);
                assert_eq!(weight, dot(&left[pos / l], &right[pos % l]));
                target += weight * starts[pos];
            }
        }
        let mut proof = Vec::new();
        let r = commit(plan, &starts);
        let mut coins = Coins::new(&r);
        prove(&o, &starts, &out, target, &mut coins, &mut proof);
        if check {
            let mut raw = Commit::new(plan);
            for _ in 0..plan.b {
                raw.advance(plan, &starts, 1);
            }
            assert_eq!(raw.finish(), r);
            let mut job = Pending::new(&o, &out, target, Coins::new(&r));
            assert_eq!(
                job.remaining(),
                2 * starts.len() / l
                    + 2 * plan.layers.iter().map(|x| x.expansion).sum::<usize>()
                    + plan.b
            );
            job.advance(plan, &starts, 0);
            while job.remaining() > 0 {
                let before = job.remaining();
                job.advance(plan, &starts, 1);
                assert_eq!(before, job.remaining() + 1);
                assert!(job.retained() > 0);
            }
            let (end, result) = job.finish();
            assert_eq!(end.state, coins.state);
            assert_eq!(result, proof);
        }
        let validate = |data: &[u8], answer: E| -> Res<()> {
            let mut cur = Reader::new(data);
            let mut seed = Coins::new(&r);
            let (c, t, p) = verify(&o, r, &mut seed, &mut cur)?;
            if cur.left() != 0 || c + t * answer + dot(&p, &out) != E::ZERO {
                return Err("residual");
            }
            assert_eq!(seed.state, coins.state);
            Ok(())
        };
        validate(&proof, target).unwrap();
        assert!(validate(&proof, target + E::ONE).is_err());
        if check {
            for k in [0, 1, 31, 32, proof.len() / 2, proof.len() - 1] {
                assert!(validate(&proof[..k], target).is_err());
                proof[k] ^= 1;
                assert!(validate(&proof, target).is_err());
                proof[k] ^= 1;
            }
        }
    }

    // Compare both factorizations against the direct, unblocked sum.
    // Folding more than log(g) variables crosses into the time bits.
    #[test]
    fn mixed_contraction() {
        let (n, g, live) = (16, 8, 2);
        for l in [g, 4 * g, n * g] {
            let plan = Plan {
                n,
                g,
                l,
                b: 4,
                u: 7,
                layers: vec![],
            };
            let prev: Vec<_> = (0..lg(n)).map(|i| gen(7 + i)).collect();
            let claim = Boundary {
                value: E::ONE,
                theta: gen(2),
                time: (0..lg(n)).map(|i| gen(17 + i)).collect(),
            };
            let out = geom(gen(5), g);
            let wire = geom(gen(3), g);
            let mix = geom(gen(21), n * g / l);
            let rows = basis(&prev);
            let chosen = basis(&claim.time);
            for rho in [E::ZERO, E::ONE, gen(9)] {
                for zeta in [E::ZERO, gen(4)] {
                    let o = Opening {
                        a: &plan,
                        prev: &prev,
                        wire: &wire,
                        rho,
                        zeta,
                        claim: &claim,
                    };
                    let (left, right) = cut_weights(&o, &out, live);
                    let mut flat = vec![E::ZERO; l];
                    for t in 0..n {
                        for j in 0..g {
                            let pos = t * g + j;
                            let mut weight = rows[t] * out[j]
                                + zeta * zeta * rho.pow(t + usize::from(j >= live)) * wire[j];
                            if j < live {
                                weight += zeta.pow(3) * chosen[t] * claim.theta.pow(j);
                            }
                            assert_eq!(weight, dot(&left[pos / l], &right[pos % l]));
                            flat[pos % l] += weight * mix[pos / l];
                        }
                    }
                    let mut bits = vec![];
                    for i in 0..lg(l) {
                        let end: Vec<_> = (0..flat.len()).map(|j| gen(j + 31)).collect();
                        let (c, p) = contract_inner(&o, zeta * zeta, &mix, &bits, &end, Some(live));
                        assert_eq!(c + dot(&p, &out), dot(&flat, &end));
                        let z = if i == 2 { E::ZERO } else { gen(i + 12) };
                        bits.push(z);
                        flat = flat.chunks_exact(2).map(|v| v[0] * z + v[1]).collect();
                    }
                }
            }
        }
    }

    #[test]
    fn contraction_and_recovery() {
        for g in [1, 4, 16] {
            for l in [16, 64] {
                for h in [1, 2, 4, 8] {
                    let mut plan = Plan {
                        n: h * l / g,
                        g,
                        l,
                        b: 4,
                        u: 9,
                        layers: vec![],
                    };
                    for i in 0..3 {
                        // Zero switches: the quartic-only raw format.
                        for rho in [E::ZERO, E::ONE, gen(16)] {
                            if DEG == 4 || i > 0 {
                                sample(&plan, rho, rho == E::ZERO);
                            }
                        }
                        plan.layers.push(Switch {
                            expansion: if i == 0 { 8 } else { 4 },
                            radix: if i == 0 { 2 } else { 4 },
                            u: 5,
                        });
                    }
                }
            }
        }
    }
}
