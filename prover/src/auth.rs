//! Selective paths and packed short-tag openings in the short17 wire format.
//! Heap addresses are global. Draw order, exponent order, and the order of
//! paths in the wire format differ, including for switched commitments.
use crate::*;
use rayon::prelude::*;
use std::marker::PhantomData;

const SELECTIVE: u64 = 0x03373154524f4853;
const PACKED: u64 = 0x02373154524f4853;
/// Frame word of packed trees whose every node is a full 32-byte SHA-256
/// digest (node rule 2, "SHORT17\x04"). The word puts the node rule into
/// every node address, so short and full trees never share an input.
pub const PACKED_FULL: u64 = 0x04373154524f4853;

/// Node rule of a packed tree: depth-dependent short tags (rule 1, the
/// installed format) or full 32-byte digests (rule 2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rule {
    Short,
    Full,
}
impl Rule {
    /// The node-rule word bound by statement header version 6.
    pub fn word(self) -> u64 {
        match self {
            Rule::Short => 1,
            Rule::Full => 2,
        }
    }
}

/// Tag storage and framing of one node rule. Short tags keep the original
/// 18-byte buffers, so the installed trees use exactly the old memory.
pub trait Kind: Copy + Send + Sync + Default + 'static {
    type Tag: Copy + Send + Sync + Default + PartialEq + std::fmt::Debug + AsRef<[u8]> + AsMut<[u8]>;
    const FRAME: u64;
    const FULL: bool;
    fn tag(h: &Hash) -> Self::Tag;
}
#[derive(Clone, Copy, Debug, Default)]
pub struct Short;
#[derive(Clone, Copy, Debug, Default)]
pub struct Full;
impl Kind for Short {
    type Tag = [u8; 18];
    const FRAME: u64 = PACKED;
    const FULL: bool = false;
    #[inline]
    fn tag(h: &Hash) -> [u8; 18] {
        h[..18].try_into().unwrap()
    }
}
impl Kind for Full {
    type Tag = [u8; 32];
    const FRAME: u64 = PACKED_FULL;
    const FULL: bool = true;
    #[inline]
    fn tag(h: &Hash) -> [u8; 32] {
        *h
    }
}

#[inline]
fn frame<const N: usize, const M: usize>(xs: [u64; N]) -> [u8; M] {
    assert_eq!(M, 8 * N);
    let mut buf = [0; M];
    for (chunk, x) in buf.as_chunks_mut::<8>().0.iter_mut().zip(xs) {
        chunk.copy_from_slice(&x.to_le_bytes());
    }
    buf
}

// A stage authenticates a range of rows. All stages after the first
// omit the one scalar already reconstructed by the previous stage.
struct Stage {
    bits: usize,
    count: usize,
    leaves: usize,
    offset: usize,
    size: usize,
}
struct Layout {
    stages: Vec<Stage>,
    visible: usize,
    private: usize,
}
impl Layout {
    fn new(a: &Plan) -> Self {
        let n = lg(a.n);
        let mut opt = vec![(0, 0, 0); n + 1];
        // Minimize public bytes, then number of stages. On an exact tie
        // consume more low-order time bits at the earlier stage.
        let choose = |opt: &[(usize, usize, usize)], m: usize, raw: bool| {
            let mut best = (usize::MAX, usize::MAX, 0);
            for bits in usize::from(!raw)..=m {
                let full = (if raw { 8 * a.g } else { EXT_BYTES }) << bits;
                if full > u32::MAX as usize - 48 {
                    break;
                }
                let (cost, levels, _) = opt[m - bits];
                let size = full - if raw { 0 } else { EXT_BYTES } + 32 * (m - bits) + cost;
                if (size, levels + 1) <= (best.0, best.1) {
                    best = (size, levels + 1, bits);
                }
            }
            best
        };
        for m in 1..=n {
            opt[m] = choose(&opt, m, false);
        }
        let (visible, levels, mut bits) = choose(&opt, n, true);
        let mut stages = Vec::with_capacity(levels);
        let mut remaining = n;
        let mut private = 0;
        loop {
            remaining -= bits;
            let count = 1 << bits;
            let leaves = 1 << remaining;
            let size = count
                * if stages.is_empty() {
                    8 * a.g
                } else {
                    EXT_BYTES
                };
            stages.push(Stage {
                bits,
                count,
                leaves,
                offset: private,
                size,
            });
            private += size * leaves + 64 * (leaves - 1);
            if remaining == 0 {
                break;
            }
            bits = opt[remaining].2;
        }
        Self {
            stages,
            visible,
            private,
        }
    }
}
pub fn visible(a: &Plan) -> usize {
    Layout::new(a).visible
}

/// Bytes occupied by packed siblings for a validated opening, excluding payloads.
pub fn siblings(n: usize, u: usize) -> usize {
    Domain::<Short>::new(0, n, u, 0)
        .expect("trusted shape")
        .proof_bits()
        .div_ceil(8)
}
/// Sibling bytes under either node rule. Full digests take
/// 32((2^D - u) + u(lg n - D)) bytes, byte-aligned.
pub fn siblings_rule(rule: Rule, n: usize, u: usize) -> usize {
    match rule {
        Rule::Short => siblings(n, u),
        Rule::Full => Domain::<Full>::new(0, n, u, 0)
            .expect("trusted shape")
            .proof_bits()
            .div_ceil(8),
    }
}

fn sel_leaf(level: usize, m: usize, pos: usize, bytes: &[u8]) -> Hash {
    let header: [u8; 48] = frame([
        SELECTIVE,
        1,
        level as u64,
        m as u64,
        pos as u64,
        bytes.len() as u64,
    ]);
    digest(&[&header, bytes])
}
fn sel_parent(level: usize, m: usize, pos: usize, left: &Hash, right: &Hash) -> Hash {
    let header: [u8; 48] = frame([SELECTIVE, 2, level as u64, m as u64, pos as u64, 64]);
    digest(&[&header, left, right])
}
fn empty_claim() -> Boundary {
    Boundary {
        time: Vec::new(),
        theta: E::ZERO,
        value: E::ZERO,
    }
}
fn weights(
    coins: &mut Coins,
    claim: &mut Boundary,
    level: usize,
    root: &Hash,
    bits: usize,
) -> Vec<E> {
    coins.bind(300, root);
    if level == 0 {
        claim.theta = coins.scalar(0);
    }
    let low = claim.time.len();
    claim
        .time
        .extend((0..bits).map(|lane| coins.scalar(lane + usize::from(level == 0))));
    basis(&claim.time[low..])
}
fn project(raw: &[u64], g: usize, theta: E) -> Vec<E> {
    let col = geom(theta, g);
    raw.chunks_exact(g)
        .map(|row| {
            col.iter()
                .zip(row)
                .fold(E::ZERO, |acc, (&c, &v)| acc + c * v)
        })
        .collect()
}

pub fn prepare(a: &Plan, starts: &[u64], coins: &mut Coins) -> (Boundary, Vec<u8>) {
    assert_eq!(starts.len(), a.n * a.g);
    let layout = Layout::new(a);
    let mut index = Vec::with_capacity(layout.private);
    let mut claim = empty_claim();
    let mut previous = Vec::new();
    for (level, s) in layout.stages.iter().enumerate() {
        debug_assert_eq!(index.len(), s.offset);
        if level == 0 {
            for &x in starts {
                index.extend_from_slice(&x.to_le_bytes());
            }
        } else {
            for x in &previous {
                index.extend_from_slice(&E::bytes(*x));
            }
        }
        let m = s.leaves;
        let mut tree = vec![[0; 32]; 2 * m];
        for (j, payload) in index[s.offset..].chunks_exact(s.size).enumerate() {
            tree[m + j] = sel_leaf(level, m, m + j, payload);
        }
        for j in (1..m).rev() {
            tree[j] = sel_parent(level, m, j, &tree[2 * j], &tree[2 * j + 1]);
        }
        index.extend_from_slice(tree[2..].as_flattened());
        let basis = weights(coins, &mut claim, level, &tree[1], s.bits);
        if level == 0 {
            previous = project(starts, a.g, claim.theta);
        }
        for j in 0..m {
            previous[j] = dot(&previous[j * s.count..(j + 1) * s.count], &basis);
        }
        previous.truncate(m);
    }
    debug_assert_eq!(index.len(), layout.private);
    claim.value = previous[0];
    coins.bind(301, &claim.value.bytes());
    (claim, index)
}

pub fn disclose(a: &Plan, index: &[u8], mut j: usize) -> Vec<u8> {
    let layout = Layout::new(a);
    assert!(j < a.n && index.len() == layout.private);
    let mut proof = Vec::with_capacity(layout.visible);
    for (level, s) in layout.stages.iter().enumerate() {
        let skip = j % s.count;
        j >>= s.bits;
        let start = s.offset + j * s.size;
        let group = &index[start..start + s.size];
        if level == 0 {
            proof.extend_from_slice(group);
        } else {
            proof.extend_from_slice(&group[..skip * EXT_BYTES]);
            proof.extend_from_slice(&group[(skip + 1) * EXT_BYTES..]);
        }
        let mut pos = s.leaves + j;
        while pos > 1 {
            let at = s.offset + s.leaves * s.size + ((pos ^ 1) - 2) * 32;
            proof.extend_from_slice(&index[at..at + 32]);
            pos >>= 1;
        }
    }
    debug_assert_eq!(proof.len(), layout.visible);
    proof
}

pub fn recover(
    a: &Plan,
    proof: &[u8],
    mut j: usize,
    coins: &mut Coins,
) -> Res<(Boundary, Vec<u64>)> {
    let layout = Layout::new(a);
    if proof.len() != layout.visible || j >= a.n {
        return Err("selective path dimensions");
    }
    let mut claim = empty_claim();
    let mut r = Reader::new(proof);
    let mut state = Vec::new();
    for (level, s) in layout.stages.iter().enumerate() {
        let skip = j % s.count;
        j >>= s.bits;
        let mut group = Vec::with_capacity(s.count);
        let mut raw = Vec::new();
        let payload = if level == 0 {
            let xs = r.take(s.size)?;
            let mut raw_reader = Reader::new(xs);
            raw.reserve(a.g * s.count);
            for _ in 0..a.g * s.count {
                raw.push(raw_reader.scalar()?);
            }
            state.extend_from_slice(&raw[skip * a.g..(skip + 1) * a.g]);
            std::borrow::Cow::Borrowed(xs)
        } else {
            for k in 0..s.count {
                group.push(if k == skip { claim.value } else { r.ext()? });
            }
            std::borrow::Cow::Owned(fields(&group))
        };
        let mut pos = j + s.leaves;
        let mut h = sel_leaf(level, s.leaves, pos, &payload);
        while pos > 1 {
            let other = r.hash()?;
            let (l, r) = if pos & 1 == 1 {
                (&other, &h)
            } else {
                (&h, &other)
            };
            pos >>= 1;
            h = sel_parent(level, s.leaves, pos, l, r);
        }
        let basis = weights(coins, &mut claim, level, &h, s.bits);
        if level == 0 {
            group = project(&raw, a.g, claim.theta);
        }
        claim.value = dot(&group, &basis);
    }
    if r.left() != 0 {
        return Err("selective path tail");
    }
    coins.bind(301, &claim.value.bytes());
    Ok((claim, state))
}

// Tags are bit prefixes in little-endian order, not big-endian integer truncations.
// Short tags use 18-byte buffers; full digests (node rule 2) use all 32 bytes.

fn reverse(i: usize, bits: usize) -> usize {
    if bits == 0 {
        0
    } else {
        i.reverse_bits() >> (usize::BITS as usize - bits)
    }
}

struct Domain<K: Kind> {
    n: usize,
    u: usize,
    height: usize,
    depth: usize,
    cut: usize,
    width: usize,
    id: usize,
    kind: PhantomData<K>,
}
impl<K: Kind> Domain<K> {
    fn new(id: usize, n: usize, u: usize, width: usize) -> Res<Self> {
        if !n.is_power_of_two()
            || n < 2
            || n as u64 > 1u64 << 32
            || u == 0
            || u > n.min(4096)
            || width > u32::MAX as usize - 56
        {
            return Err("packed dimensions");
        }
        let cut = u.next_power_of_two().max(2);
        Ok(Self {
            n,
            u,
            height: lg(n),
            depth: lg(cut),
            cut,
            width,
            id,
            kind: PhantomData,
        })
    }
    fn bits(&self, level: usize) -> usize {
        if K::FULL {
            return 256;
        }
        let s = 166usize.div_ceil(self.u).min(12) as i32 + self.depth as i32 - level as i32;
        (if s >= 0 {
            132 + s
        } else if s >= -2 {
            131 + s
        } else {
            133 + 2 * s
        })
        .max(88) as usize
    }
    fn proof_bits(&self) -> usize {
        self.bits(self.depth) * (self.cut - self.u)
            + self.u
                * ((self.depth + 1)..=self.height)
                    .map(|l| self.bits(l))
                    .sum::<usize>()
    }
    // Sort heap leaf addresses with their original draw numbers. Every path has
    // a different ancestor at depth D. Until that cut, no siblings are shared.
    fn order(&self, ids: &[usize]) -> Res<Vec<(usize, usize)>> {
        if ids.len() != self.u {
            return Err("packed draw count");
        }
        let mut order = Vec::with_capacity(self.u);
        for (i, &k) in ids.iter().enumerate() {
            if k >= self.n {
                return Err("packed draw out of bounds");
            }
            let j = reverse(k, self.height);
            if i < self.cut / 2 && self.u > 1 && (j >> (self.height - self.depth + 1)) != i {
                return Err("packed parent stratum");
            }
            order.push((self.n + j, i));
        }
        order.sort_unstable();
        let shift = self.height - self.depth;
        if order.windows(2).any(|w| w[0].0 >> shift == w[1].0 >> shift) {
            return Err("overlapping packed strata");
        }
        Ok(order)
    }
    #[inline]
    fn prefix(&self, role: u64, pos: usize) -> [u8; 56] {
        frame([
            K::FRAME,
            role,
            self.id as u64,
            self.u as u64,
            self.n as u64,
            self.width as u64,
            pos as u64,
        ])
    }
    #[inline]
    fn leaf(&self, pos: usize, data: &[u8]) -> K::Tag {
        debug_assert_eq!(data.len(), self.width);
        let h = digest(&[&self.prefix(6, pos), data]);
        K::tag(&h)
    }
    #[inline]
    fn parent(&self, pos: usize, l: &K::Tag, r: &K::Tag, k: usize) -> K::Tag {
        if K::FULL {
            // A 120-byte input: frame, then both 32-byte children.
            let mut data = [0; 120];
            data[..56].copy_from_slice(&self.prefix(7, pos));
            data[56..88].copy_from_slice(l.as_ref());
            data[88..120].copy_from_slice(r.as_ref());
            return K::tag(&hash(&data));
        }
        let (l, r) = (l.as_ref(), r.as_ref());
        let len = k.div_ceil(8);
        let mask = last_mask(k);
        let mut data = [0; 92];
        data[..56].copy_from_slice(&self.prefix(7, pos));
        data[56..74].copy_from_slice(l);
        data[56 + len..74 + len].copy_from_slice(r);
        data[55 + len] &= mask;
        data[55 + 2 * len] &= mask;
        K::tag(&hash(&data[..56 + 2 * len]))
    }
    fn root(&self, children: &[K::Tag]) -> Hash {
        debug_assert_eq!(children.len(), self.cut);
        let k = self.bits(self.depth);
        let len = k.div_ceil(8);
        let mask = last_mask(k);
        let mut frame = Vec::with_capacity(56 + len * self.cut);
        frame.extend_from_slice(&self.prefix(7, 1));
        for tag in children {
            frame.extend_from_slice(&tag.as_ref()[..len]);
            *frame.last_mut().unwrap() &= mask;
        }
        hash(&frame)
    }
}

#[inline]
fn last_mask(k: usize) -> u8 {
    u8::MAX >> (7 - (k - 1) % 8)
}

fn pack<T: AsRef<[u8]>>(buf: &mut [u8], bit: &mut usize, tag: &T, k: usize) {
    let tag = tag.as_ref();
    let offset = *bit % 8;
    let p = &mut buf[*bit / 8..];
    let len = k.div_ceil(8);
    if offset == 0 {
        p[..len].copy_from_slice(&tag[..len]);
        p[len - 1] &= last_mask(k);
    } else {
        let mut carry = p[0];
        for j in 0..len {
            let byte = if j + 1 == len {
                tag[j] & last_mask(k)
            } else {
                tag[j]
            };
            p[j] = carry | (byte << offset);
            carry = byte >> (8 - offset);
        }
        if (k + offset) > 8 * len {
            p[len] = carry;
        }
    }
    *bit += k;
}
fn unpack<T: Default + AsMut<[u8]>>(buf: &[u8], bit: &mut usize, k: usize) -> T {
    let offset = *bit % 8;
    let p = &buf[*bit / 8..];
    let len = k.div_ceil(8);
    let mut out = T::default();
    let tag = out.as_mut();
    if offset == 0 {
        tag[..len].copy_from_slice(&p[..len]);
    } else {
        for j in 0..len - 1 {
            tag[j] = (p[j] >> offset) | (p[j + 1] << (8 - offset));
        }
        tag[len - 1] = p[len - 1] >> offset;
        if (k + offset) > 8 * len {
            tag[len - 1] |= p[len] << (8 - offset);
        }
    }
    tag[len - 1] &= last_mask(k);
    *bit += k;
    out
}

pub fn authenticate(
    id: usize,
    n: usize,
    u: usize,
    root: Hash,
    ids: &[usize],
    selected: &[Vec<u8>],
    reader: &mut Reader<'_>,
) -> Res<()> {
    authenticate_kind::<Short>(id, n, u, root, ids, selected, reader)
}

/// Authenticate under either node rule (see `authenticate`).
#[allow(clippy::too_many_arguments)]
pub fn authenticate_rule(
    rule: Rule,
    id: usize,
    n: usize,
    u: usize,
    root: Hash,
    ids: &[usize],
    selected: &[Vec<u8>],
    reader: &mut Reader<'_>,
) -> Res<()> {
    match rule {
        Rule::Short => authenticate_kind::<Short>(id, n, u, root, ids, selected, reader),
        Rule::Full => authenticate_kind::<Full>(id, n, u, root, ids, selected, reader),
    }
}

fn authenticate_kind<K: Kind>(
    id: usize,
    n: usize,
    u: usize,
    root: Hash,
    ids: &[usize],
    selected: &[Vec<u8>],
    reader: &mut Reader<'_>,
) -> Res<()> {
    if selected.len() != u || selected.is_empty() {
        return Err("packed selected count");
    }
    let d = Domain::<K>::new(id, n, u, selected[0].len())?;
    let mut active = d.order(ids)?;
    let bits = d.proof_bits();
    let siblings = reader.take(bits.div_ceil(8))?;
    if bits % 8 != 0 && siblings[bits / 8] >> (bits % 8) != 0 {
        return Err("nonzero packed tag padding");
    }
    let mut nodes = Vec::with_capacity(u);
    for &(pos, draw) in &active {
        let leaf = &selected[draw];
        if leaf.len() != d.width {
            return Err("packed leaf length");
        }
        nodes.push(d.leaf(pos, leaf));
    }
    let mut bit = 0;
    for l in ((d.depth + 1)..=d.height).rev() {
        let k = d.bits(l);
        for ((pos, _), node) in active.iter_mut().zip(&mut nodes) {
            let sibling: K::Tag = unpack(siblings, &mut bit, k);
            let (left, right) = if *pos & 1 == 1 {
                (&sibling, &*node)
            } else {
                (&*node, &sibling)
            };
            *pos >>= 1;
            *node = d.parent(*pos, left, right, k);
        }
    }
    let mut used = 0;
    let top = (0..d.cut)
        .map(|i| {
            if used < u && active[used].0 == i + d.cut {
                used += 1;
                nodes[used - 1]
            } else {
                unpack(siblings, &mut bit, d.bits(d.depth))
            }
        })
        .collect::<Vec<K::Tag>>();
    if used != u || bit != bits || d.root(&top) != root {
        return Err("packed root mismatch");
    }
    Ok(())
}

// subtree with payload(j) produced by fill(reverse(j), buf) into a
// per-task buffer instead of read from a coset-sized byte array.
fn subtree_with<K: Kind>(
    d: &Domain<K>,
    l: usize,
    b: usize,
    q: usize,
    order: &[(usize, usize)],
    fill: impl Fn(usize, &mut [u8]) + Sync,
) -> Coset<K> {
    let base = (b + q) * l;
    let h = lg(l);
    let start = order.partition_point(|p| p.0 < base);
    let end = order.partition_point(|p| p.0 < base + l);
    let local = &order[start..end];
    let width = d.width;
    let selected = local
        .iter()
        .map(|p| {
            let mut buf = vec![0u8; width];
            fill(reverse(p.0 - base, h), &mut buf);
            buf
        })
        .collect();
    const PARALLEL: usize = 4096;
    // Leaves are filled in natural order, so that fill reads its sources
    // sequentially, and then placed in heap order.
    let leaf = |buf: &mut Vec<u8>, k: usize| {
        fill(k, buf);
        d.leaf(base + reverse(k, h), buf)
    };
    let natural: Vec<_> = if l >= PARALLEL {
        (0..l)
            .into_par_iter()
            .with_min_len(512)
            .map_init(|| vec![0u8; width], leaf)
            .collect()
    } else {
        let mut buf = vec![0u8; width];
        (0..l).map(|k| leaf(&mut buf, k)).collect()
    };
    let mut nodes: Vec<_> = (0..l).map(|j| natural[reverse(j, h)]).collect();
    drop(natural);
    let levels = d.height - d.depth.max(lg(b));
    let mut paths = Vec::with_capacity(local.len() * levels);
    for r in 0..levels {
        let k = d.bits(d.height - r);
        for p in local {
            paths.push(nodes[((p.0 - base) >> r) ^ 1]);
        }
        let half = nodes.len() / 2;
        if half >= PARALLEL {
            let next: Vec<_> = (0..half)
                .into_par_iter()
                .with_min_len(512)
                .map(|j| d.parent((base >> (r + 1)) + j, &nodes[2 * j], &nodes[2 * j + 1], k))
                .collect();
            nodes = next;
        } else {
            for j in 0..half {
                nodes[j] = d.parent((base >> (r + 1)) + j, &nodes[2 * j], &nodes[2 * j + 1], k);
            }
            nodes.truncate(half);
        }
    }
    Coset {
        roots: nodes,
        start,
        selected,
        paths,
    }
}

// A coset q in heap order has exponents reverse(q,lg B)+B*k. Its
// leaf addresses are (B+q)*L+reverse(k,lg L). Keep just one level
// of tags plus selected payloads and sibling paths per worker.
struct Coset<K: Kind> {
    roots: Vec<K::Tag>,
    start: usize,
    selected: Vec<Vec<u8>>,
    paths: Vec<K::Tag>,
}
fn subtree<K: Kind>(
    d: &Domain<K>,
    l: usize,
    b: usize,
    q: usize,
    order: &[(usize, usize)],
    raw: &[u8],
) -> Coset<K> {
    assert_eq!(raw.len(), l * d.width);
    let base = (b + q) * l;
    let h = lg(l);
    let start = order.partition_point(|p| p.0 < base);
    let end = order.partition_point(|p| p.0 < base + l);
    let local = &order[start..end];
    let payload = |j: usize| {
        let k = d.width * reverse(j, h);
        &raw[k..k + d.width]
    };
    let selected = local.iter().map(|p| payload(p.0 - base).to_vec()).collect();
    // A streaming commit often advances one coset per call (Stream::advance
    // then runs on one worker), so large levels hash their nodes in
    // parallel. Every node has the same inputs in either order.
    const PARALLEL: usize = 4096;
    let mut nodes: Vec<_> = if l >= PARALLEL {
        (0..l)
            .into_par_iter()
            .with_min_len(512)
            .map(|j| d.leaf(base + j, payload(j)))
            .collect()
    } else {
        (0..l).map(|j| d.leaf(base + j, payload(j))).collect()
    };
    let levels = d.height - d.depth.max(lg(b));
    let mut paths = Vec::with_capacity(local.len() * levels);
    for r in 0..levels {
        let k = d.bits(d.height - r);
        for p in local {
            paths.push(nodes[((p.0 - base) >> r) ^ 1]);
        }
        let half = nodes.len() / 2;
        if half >= PARALLEL {
            let next: Vec<_> = (0..half)
                .into_par_iter()
                .with_min_len(512)
                .map(|j| d.parent((base >> (r + 1)) + j, &nodes[2 * j], &nodes[2 * j + 1], k))
                .collect();
            nodes = next;
        } else {
            for j in 0..half {
                nodes[j] = d.parent((base >> (r + 1)) + j, &nodes[2 * j], &nodes[2 * j + 1], k);
            }
            nodes.truncate(half);
        }
    }
    Coset {
        roots: nodes,
        start,
        selected,
        paths,
    }
}

/// Coordinates the carry between cosets. The unfinished state excludes
/// the input and all complete subtrees below the wide root.
/// `Stream` is the installed short-tag tree; `StreamOf<Full>` uses full
/// 32-byte digests (node rule 2) with the same wire order.
pub struct StreamOf<K: Kind> {
    d: Domain<K>,
    l: usize,
    b: usize,
    shift_bits: usize,
    next: usize,
    order: Vec<(usize, usize)>,
    slot: Vec<usize>,
    top: Vec<K::Tag>,
    carry: Vec<K::Tag>,
    paths: Vec<K::Tag>,
    selected: Vec<Vec<u8>>,
}
pub type Stream = StreamOf<Short>;
impl<K: Kind> StreamOf<K> {
    pub fn new(id: usize, u: usize, l: usize, b: usize, width: usize, ids: &[usize]) -> Self {
        let d = Domain::<K>::new(id, l * b, u, width).expect("trusted dimensions");
        let shift_bits = lg(b);
        let order = if ids.is_empty() {
            vec![]
        } else {
            d.order(ids).expect("canonical draws")
        };
        let mut slot = vec![u; d.cut];
        for (i, p) in order.iter().enumerate() {
            slot[(p.0 >> (d.height - d.depth)) - d.cut] = i;
        }
        Self {
            top: vec![K::Tag::default(); d.cut],
            carry: vec![K::Tag::default(); shift_bits.saturating_sub(d.depth)],
            paths: vec![K::Tag::default(); (d.height - d.depth) * ids.len()],
            selected: vec![Vec::new(); ids.len()],
            l,
            b,
            shift_bits,
            next: 0,
            order,
            slot,
            d,
        }
    }

    fn push(&mut self, c: Coset<K>) {
        let d = &self.d;
        let q = self.next;
        self.next += 1;
        let count = c.selected.len();
        if count > 0 {
            for (i, a) in c.selected.into_iter().enumerate() {
                self.selected[self.order[c.start + i].1] = a;
            }
            for (i, group) in c.paths.chunks_exact(count).enumerate() {
                let first = i * d.u + c.start;
                self.paths[first..first + count].copy_from_slice(group);
            }
        }
        if self.b <= d.cut {
            let begin = q * c.roots.len();
            self.top[begin..begin + c.roots.len()].copy_from_slice(&c.roots);
            return;
        }
        // There is at most one selected path per cut subtree. Record its
        // sibling whenever the binary carry crosses the corresponding node.
        let mut pos = self.b + q;
        let index = self.slot[q >> (self.shift_bits - d.depth)];
        let mut h = c.roots[0];
        for level in ((d.depth + 1)..=self.shift_bits).rev() {
            let shift = d.height - level;
            if index < d.u && ((self.order[index].0 >> shift) ^ 1) == pos {
                self.paths[shift * d.u + index] = h;
            }
            let left = &mut self.carry[level - d.depth - 1];
            if pos & 1 == 0 {
                *left = h;
                return;
            }
            pos >>= 1;
            h = d.parent(pos, left, &h, d.bits(level));
        }
        self.top[pos - d.cut] = h;
    }

    /// Request exactly count new cosets. The generator may be called on
    /// independent workers, each with its ordinary exponent shift in 0..b.
    pub fn advance<F>(&mut self, count: usize, emit: F)
    where
        F: Fn(usize) -> Vec<u8> + Sync,
    {
        assert!(count <= self.b - self.next);
        let stop = self.next + count;
        let workers = if count > 1 && self.d.n >= 1024 {
            rayon::current_num_threads()
        } else {
            1
        };
        while self.next < stop {
            let end = stop.min(self.next + workers);
            let compute = |q: usize| {
                subtree(
                    &self.d,
                    self.l,
                    self.b,
                    q,
                    &self.order,
                    &emit(reverse(q, self.shift_bits)),
                )
            };
            if self.next + 1 == end {
                self.push(compute(self.next));
            } else {
                let group: Vec<_> = (self.next..end).into_par_iter().map(compute).collect();
                for c in group {
                    self.push(c);
                }
            }
        }
    }
    pub fn done(&self) -> usize {
        self.next
    }
    /// Ordinary exponent of the first evaluation in the next coset.
    pub(crate) fn next_shift(&self) -> usize {
        assert!(self.next < self.b);
        reverse(self.next, self.shift_bits)
    }

    /// The replay prover produces a single complete stripe at a time, with
    /// leaf payloads written on demand: fill(k, buf) writes
    /// the payload of the coset's k-th point (natural order) into buf, so
    /// the coset's bytes are never held at once. Same tags as advance.
    pub(crate) fn push_coset_with(&mut self, fill: impl Fn(usize, &mut [u8]) + Sync) {
        assert!(self.next < self.b);
        self.push(subtree_with(
            &self.d,
            self.l,
            self.b,
            self.next,
            &self.order,
            fill,
        ));
    }

    /// Live stream and its owned buffers, excluding allocator metadata.
    /// Completed cosets release their working memory before returning.
    pub fn retained(&self) -> usize {
        use std::mem::size_of;
        size_of::<Self>()
            + self.order.capacity() * size_of::<(usize, usize)>()
            + self.slot.capacity() * size_of::<usize>()
            + (self.top.capacity() + self.carry.capacity() + self.paths.capacity())
                * size_of::<K::Tag>()
            + self.selected.capacity() * size_of::<Vec<u8>>()
            + self.selected.iter().map(Vec::capacity).sum::<usize>()
    }

    pub fn finish(self) -> (Hash, Vec<u8>, Vec<Vec<u8>>) {
        assert_eq!(self.next, self.b);
        let d = &self.d;
        let root = d.root(&self.top);
        if self.order.is_empty() {
            return (root, vec![], vec![]);
        }
        let bits = d.proof_bits();
        let mut proof = vec![0; bits.div_ceil(8)];
        let mut bit = 0;
        for (i, group) in self.paths.chunks_exact(d.u).enumerate() {
            let k = d.bits(d.height - i);
            for tag in group {
                pack(&mut proof, &mut bit, tag, k);
            }
        }
        for (i, tag) in self.top.iter().enumerate() {
            if self.slot[i] == d.u {
                pack(&mut proof, &mut bit, tag, d.bits(d.depth));
            }
        }
        assert_eq!(bit, bits);
        (root, proof, self.selected)
    }
}

/// Return root, authentication bits only, then complete payloads in draw
/// order. Pass an empty draw list for the first (commitment-only) sweep.
pub fn stream<F: Fn(usize) -> Vec<u8> + Sync>(
    id: usize,
    u: usize,
    l: usize,
    b: usize,
    width: usize,
    ids: &[usize],
    emit: F,
) -> (Hash, Vec<u8>, Vec<Vec<u8>>) {
    let mut s = Stream::new(id, u, l, b, width, ids);
    s.advance(b, emit);
    s.finish()
}

/// Convenience interface for a materialized array in natural exponent order.
pub fn tree(id: usize, u: usize, leaves: &[Vec<u8>], ids: &[usize]) -> (Hash, Vec<u8>) {
    tree_rule(Rule::Short, id, u, leaves, ids)
}

/// As `tree`, under either node rule.
pub fn tree_rule(rule: Rule, id: usize, u: usize, leaves: &[Vec<u8>], ids: &[usize]) -> (Hash, Vec<u8>) {
    fn run<K: Kind>(id: usize, u: usize, leaves: &[Vec<u8>], ids: &[usize]) -> (Hash, Vec<u8>) {
        let width = leaves[0].len();
        let b = (leaves.len() / 512).max(1);
        let l = leaves.len() / b;
        let mut s = StreamOf::<K>::new(id, u, l, b, width, ids);
        s.advance(b, |shift| {
            let mut buf = Vec::with_capacity(l * width);
            for leaf in leaves[shift..].iter().step_by(b) {
                assert_eq!(leaf.len(), width);
                buf.extend_from_slice(leaf);
            }
            buf
        });
        let (root, path, _) = s.finish();
        (root, path)
    }
    match rule {
        Rule::Short => run::<Short>(id, u, leaves, ids),
        Rule::Full => run::<Full>(id, u, leaves, ids),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plan(g: usize, n: usize) -> Plan {
        Plan {
            g,
            n,
            l: g * n,
            b: 4,
            u: 2,
            layers: Vec::new(),
        }
    }

    // Reference checksum from C++ Tree(..., true) and selective::prepare.
    // Append each full root and the hash of its opening (payloads followed
    // by siblings). Then append each final seed, index digest, final scalar
    // and all path digests in order. Hash this concatenation once.
    #[test]
    fn native_reference() {
        let mut aggregate = Vec::new();
        let mut trees = 0;
        let mut paths = 0;
        for bits in 1..=12 {
            let n = 1 << bits;
            let leaves: Vec<_> = (0..n)
                .map(|i| words(&[i as u64, i as u64 + 1, n as u64]))
                .collect();
            for u in [
                1, 2, 3, 5, 7, 8, 9, 17, 31, 32, 33, 76, 101, 509, 704, 1024, 4096,
            ] {
                if u > n {
                    continue;
                }
                let id = 1000 + u;
                let ids = Coins::new(&words(&[id as u64, n as u64, u as u64])).positions(n, u);
                let (root, siblings) = tree(id, u, &leaves, &ids);
                assert_eq!(siblings.len(), super::siblings(n, u));
                let selected: Vec<_> = ids.iter().map(|&j| leaves[j].clone()).collect();
                let mut reader = Reader::new(&siblings);
                authenticate(id, n, u, root, &ids, &selected, &mut reader).unwrap();
                assert_eq!(reader.left(), 0);
                aggregate.extend(root);
                let mut opening = selected.concat();
                opening.extend(siblings);
                aggregate.extend(hash(&opening));
                trees += 1;
            }
        }
        for g in [1, 4, 8, 16, 64] {
            for bits in 0..=10 {
                let n = 1 << bits;
                let plan = plan(g, n);
                let starts: Vec<_> = (0..(g * n) as u64)
                    .map(|i| if i % 2 == 1 { i } else { MOD - 1 - i })
                    .collect();
                let original = Coins::new(&words(&[n as u64, g as u64]));
                let mut coins = original.clone();
                let (claim, index) = prepare(&plan, &starts, &mut coins);
                aggregate.extend(coins.state);
                aggregate.extend(hash(&index));
                aggregate.extend(claim.value.bytes());
                for j in 0..n {
                    let path = disclose(&plan, &index, j);
                    let mut verifier = original.clone();
                    let (recovered, state) = recover(&plan, &path, j, &mut verifier).unwrap();
                    assert_eq!(state, starts[g * j..g * (j + 1)]);
                    assert_eq!(verifier.state, coins.state);
                    assert_eq!(recovered.theta, claim.theta);
                    assert_eq!(recovered.time, claim.time);
                    assert_eq!(recovered.value, claim.value);
                    aggregate.extend(hash(&path));
                    paths += 1;
                }
            }
        }
        eprintln!("{trees} packed trees, {paths} selective paths");
        // The C++ reference is for the quartic field. Selective paths carry
        // extension elements, so other fields only run the checks above.
        if DEG == 4 {
            assert_eq!(
                hash(&aggregate),
                [
                    45, 188, 90, 17, 36, 207, 40, 82, 94, 143, 173, 93, 142, 237, 191, 226, 185,
                    49, 46, 255, 94, 227, 230, 93, 151, 106, 46, 98, 16, 234, 219, 254
                ]
            );
        }
    }

    // Full-digest packed trees (node rule 2). Three fixtures equal an
    // independent model; on a grid of shapes honest openings pass, the
    // sibling length is 32 ((2^D - u) + u (lg n - D)), every sibling bit (up
    // to 4,096 evenly spaced bits) and up to 512 leaf bits are caught, and
    // the node rules do not mix.
    #[test]
    fn full_digest_trees() {
        let hex = |h: &[u8]| h.iter().map(|b| format!("{b:02x}")).collect::<String>();
        let pinned = |n: usize,
                      u: usize,
                      tree: usize,
                      leaves: Vec<Vec<u8>>,
                      ids: &[usize],
                      root_hex: &str,
                      wire_hex: &str,
                      len: usize| {
            assert_eq!(leaves.len(), n);
            let (root, siblings) = tree_rule(Rule::Full, tree, u, &leaves, ids);
            let selected: Vec<_> = ids.iter().map(|&j| leaves[j].clone()).collect();
            let mut wire = selected.concat();
            wire.extend_from_slice(&siblings);
            assert_eq!(hex(&root), root_hex);
            assert_eq!(hex(&hash(&wire)), wire_hex);
            assert_eq!(wire.len(), len);
            let mut r = Reader::new(&siblings);
            authenticate_rule(Rule::Full, tree, n, u, root, ids, &selected, &mut r).unwrap();
            assert_eq!(r.left(), 0);
        };
        pinned(
            32,
            7,
            91,
            (0..32u8).map(|i| vec![i, 3 * i + 1, i ^ 9]).collect(),
            &[4, 10, 21, 31, 27, 6, 24],
            "63163b26a374a25ad3bbd2f675ae350e966852d810e3a08b8f088ebc1c26176d",
            "c5d062dab3f6860f2b60e3519642d8904f44d0e873ff3896e803263b81b18b3a",
            501,
        );
        pinned(
            4096,
            9,
            (13 << 40) + 4096,
            (0..4096usize)
                .map(|i| (0..256usize).map(|j| ((7 * i + 3 * j + 1) % 256) as u8).collect())
                .collect(),
            &[2544, 1132, 3818, 2406, 993, 3677, 2267, 855, 446],
            "8f43fb7b842ee724b833cf75668d848ac161856bca48d109b0ebc4ab5c332783",
            "45d24d234c7330c3b0ab59d3b7f9670bb094889a237b577f41e8adc4eac7f122",
            4832,
        );
        pinned(
            64,
            64,
            1001,
            (0..64u64)
                .map(|i| 0x9e3779b97f4a7c15u64.wrapping_mul(i + 1).to_le_bytes().to_vec())
                .collect(),
            &[
                0, 48, 40, 24, 4, 52, 44, 28, 2, 50, 42, 26, 6, 54, 46, 30, 1, 49, 41, 25, 5, 53, 45,
                29, 3, 51, 43, 27, 7, 55, 47, 31, 58, 33, 21, 11, 63, 36, 18, 14, 57, 35, 23, 8, 60,
                38, 17, 13, 59, 32, 20, 10, 62, 37, 19, 15, 56, 34, 22, 9, 61, 39, 16, 12,
            ],
            "0453720cce00f49fd93fa196df31cf6712a2393301a82ede5ad2cff097465d75",
            "6da5fe025f494be8d257d4dd026eb6d285bee5e34859669930d265be2e997839",
            512,
        );
        let mut cases = 0;
        for v in 5..=12 {
            let n = 1usize << v;
            for width in [8usize, 128, 256] {
                let leaves: Vec<Vec<u8>> = (0..n)
                    .map(|i| (0..width).map(|j| ((i * 31 + j * 7 + width) % 251) as u8).collect())
                    .collect();
                for u in [1, 2, 3, 7, 8, 9, n] {
                    let id = (7usize << 40) + u;
                    let ids = Coins::new(&words(&[id as u64, n as u64, u as u64, width as u64]))
                        .positions(n, u);
                    let (root, siblings) = tree_rule(Rule::Full, id, u, &leaves, &ids);
                    let d = lg(u.next_power_of_two().max(2));
                    assert_eq!(siblings.len(), 32 * ((1 << d) - u + u * (v - d)));
                    assert_eq!(siblings.len(), siblings_rule(Rule::Full, n, u));
                    let selected: Vec<_> = ids.iter().map(|&j| leaves[j].clone()).collect();
                    let check = |rule: Rule, root: Hash, sib: &[u8], sel: &[Vec<u8>]| -> bool {
                        let mut r = Reader::new(sib);
                        authenticate_rule(rule, id, n, u, root, &ids, sel, &mut r).is_ok()
                            && r.left() == 0
                    };
                    assert!(check(Rule::Full, root, &siblings, &selected));
                    let bits = 8 * siblings.len();
                    for i in (0..bits).step_by((bits / 4096).max(1)) {
                        let mut bad = siblings.clone();
                        bad[i / 8] ^= 1 << (i % 8);
                        assert!(!check(Rule::Full, root, &bad, &selected), "sibling bit {i}");
                    }
                    let leaf_bits = 8 * width * u;
                    for i in (0..leaf_bits).step_by((leaf_bits / 512).max(1)) {
                        let mut bad = selected.clone();
                        bad[i / (8 * width)][(i / 8) % width] ^= 1 << (i % 8);
                        assert!(!check(Rule::Full, root, &siblings, &bad), "leaf bit {i}");
                    }
                    if !siblings.is_empty() {
                        assert!(!check(Rule::Full, root, &siblings[..siblings.len() - 1], &selected));
                    }
                    // Mixed node rules: short-tag siblings under rule 2,
                    // 32-byte siblings under rule 1, and either root under
                    // the other rule.
                    let (short_root, short) = tree_rule(Rule::Short, id, u, &leaves, &ids);
                    assert_ne!(short_root, root);
                    assert!(!check(Rule::Full, short_root, &siblings, &selected));
                    assert!(!check(Rule::Short, root, &short, &selected));
                    if !short.is_empty() {
                        assert!(!check(Rule::Full, root, &short, &selected));
                        assert!(!check(Rule::Short, short_root, &siblings, &selected));
                    }
                    cases += 1;
                }
            }
        }
        assert_eq!(cases, 8 * 3 * 7);
    }

    // At the tree level, a raw tree committed under another identifier (the
    // old raw id 1, or a neighbour's span id) or with u - 1 in its frames is
    // not authenticated under the identifier and draw count the verifier
    // derives, whatever siblings are sent.
    #[test]
    fn frames_bind_identifier_and_draw_count() {
        for rule in [Rule::Short, Rule::Full] {
            for (v, width, u) in [(6usize, 16usize, 7usize), (9, 128, 9), (10, 64, 2)] {
                let n = 1usize << v;
                let leaves: Vec<Vec<u8>> = (0..n)
                    .map(|i| (0..width).map(|j| ((i * 13 + j * 5 + 1) % 253) as u8).collect())
                    .collect();
                let id = (5usize << 40) + 4096;
                let ids = Coins::new(&words(&[id as u64, n as u64, u as u64])).positions(n, u);
                let selected: Vec<_> = ids.iter().map(|&j| leaves[j].clone()).collect();
                let accepts = |root: Hash, sib: &[u8]| -> bool {
                    let mut r = Reader::new(sib);
                    authenticate_rule(rule, id, n, u, root, &ids, &selected, &mut r).is_ok()
                        && r.left() == 0
                };
                let (root, honest) = tree_rule(rule, id, u, &leaves, &ids);
                assert!(accepts(root, &honest));
                // Committed under another identifier.
                for other in [1usize, (4usize << 40), (6usize << 40) + 4096, id + 1] {
                    let (bad_root, bad_sib) = tree_rule(rule, other, u, &leaves, &ids);
                    assert_ne!(bad_root, root);
                    assert!(!accepts(bad_root, &bad_sib), "id {other}");
                    assert!(!accepts(bad_root, &honest), "id {other}");
                }
                // Committed with u - 1 in the frames; the u - 1 opening
                // and the honest u siblings both fail against its root.
                let fewer =
                    Coins::new(&words(&[id as u64, n as u64, u as u64 - 1])).positions(n, u - 1);
                let (bad_root, bad_sib) = tree_rule(rule, id, u - 1, &leaves, &fewer);
                assert_ne!(bad_root, root);
                assert!(!accepts(bad_root, &bad_sib));
                assert!(!accepts(bad_root, &honest));
            }
        }
    }

    #[test]
    fn cosets_and_carries() {
        let mut streams = 0;
        let mut slices = 0;
        for n in [2usize, 16, 512, 2048] {
            let width = 3;
            let leaves: Vec<_> = (0..n).map(|i| i.to_le_bytes()[..width].to_vec()).collect();
            for u in [1, 2, 3, 5, 16, 97, n] {
                if u > n {
                    continue;
                }
                let id = 1;
                let ids = Coins::new(&[n as u8, u as u8]).positions(n, u);
                let (root, siblings) = tree(id, u, &leaves, &ids);
                let selected: Vec<_> = ids.iter().map(|&i| leaves[i].clone()).collect();
                for bits in 0..=lg(n) {
                    let l = 1 << bits;
                    let b = n / l;
                    let emit = |shift: usize| {
                        leaves[shift..]
                            .iter()
                            .step_by(b)
                            .flatten()
                            .copied()
                            .collect()
                    };
                    let mut s = Stream::new(id, u, l, b, width, &ids);
                    let first_held = s.retained();
                    while s.done() < b {
                        let count = (1 + (s.done() * 7) % 31).min(b - s.done());
                        s.advance(count, emit);
                        slices += 1;
                    }
                    assert_eq!(s.retained(), first_held + u * width);
                    let (h, path, full) = s.finish();
                    assert_eq!(root, h);
                    assert_eq!(path, siblings);
                    assert_eq!(full, selected);
                    let (h, path, full) = stream(id, u, l, b, width, &[], emit);
                    assert_eq!(root, h);
                    assert!(path.is_empty() && full.is_empty());
                    streams += 2;
                }
            }
        }
        eprintln!("{streams} sweeps, {slices} slices")
    }

    #[test]
    fn strict_decoding() {
        let id = 17;
        let n = 128;
        let u = 5;
        let leaves: Vec<_> = (0..n).map(|i| vec![i as u8]).collect();
        let ids = Coins::new(&[12]).positions(n, u);
        let (root, siblings) = tree(id, u, &leaves, &ids);
        let selected: Vec<_> = ids.iter().map(|&i| leaves[i].clone()).collect();
        let valid = |bytes: &[u8], positions: &[usize], xs: &[Vec<u8>]| {
            authenticate(id, n, u, root, positions, xs, &mut Reader::new(bytes)).is_ok()
        };
        assert!(valid(&siblings, &ids, &selected));
        for i in 0..siblings.len() {
            assert!(!valid(&siblings[..i], &ids, &selected));
        }
        for i in 0..8 * siblings.len() {
            let mut altered = siblings.clone();
            altered[i / 8] ^= 1 << (i % 8);
            assert!(!valid(&altered, &ids, &selected));
        }
        let mut bad = ids.clone();
        bad[u - 1] = bad[0];
        assert!(!valid(&siblings, &bad, &selected));
        bad[u - 1] = n;
        assert!(!valid(&siblings, &bad, &selected));
        let mut altered = selected.clone();
        altered[0][0] ^= 1;
        assert!(!valid(&siblings, &ids, &altered));
        let a = plan(4, 256);
        let mut c = Coins::new(&[]);
        let (_, index) = prepare(&a, &vec![1; a.n * a.g], &mut c);
        let mut path = disclose(&a, &index, 10);
        assert!(recover(&a, &path, a.n, &mut c).is_err());
        assert!(recover(&a, &path[..path.len() - 1], 10, &mut c).is_err());
        path[..8].copy_from_slice(&MOD.to_le_bytes());
        assert!(recover(&a, &path, 10, &mut c).is_err());
    }
}
pub(crate) mod cache;
