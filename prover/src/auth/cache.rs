//! Keep one copy of each emitted coset and every tag from the leaves up
//! to the wide root's children. The committed root can be used immediately.
//! Later openings only read the cache, without any new oracle queries.
use super::{pack, reverse, Domain, Kind, Short};
use crate::{lg, Hash};
use rayon::prelude::*;
use std::mem::size_of;

pub(crate) struct CacheOf<K: Kind> {
    d: Domain<K>,
    shift_bits: usize,
    next: usize,
    payloads: Vec<Vec<u8>>,
    tags: Vec<K::Tag>,
    root: Option<Hash>,
}
pub(crate) type Cache = CacheOf<Short>;

// Within each coset keep the natural FFT order, so both leaf payloads and
// tags can be read sequentially. Bit reversal on these low digits maps
// between storage and the protocol's heap addresses in either direction.
#[inline]
fn reorder(pos: usize, bits: usize) -> usize {
    let low = pos & ((1 << bits) - 1);
    (pos - low) | reverse(low, bits)
}

// Use multiple workers even for a single large coset. Tiny upper levels
// are cheaper to compute directly.
fn fill<T: Send>(out: &mut [T], first: usize, make: impl Fn(usize) -> T + Sync) {
    let run = |(i, dest): (usize, &mut T)| *dest = make(first + i);
    if out.len() >= 2048 {
        out.par_iter_mut()
            .enumerate()
            .with_min_len(512)
            .for_each(run);
    } else {
        out.iter_mut().enumerate().for_each(run);
    }
}

impl<K: Kind> CacheOf<K> {
    #[cfg(not(feature = "avx512"))]
    pub(crate) fn new(id: usize, u: usize, l: usize, b: usize, width: usize) -> Self {
        let d = Domain::<K>::new(id, l.checked_mul(b).unwrap(), u, width)
            .expect("trusted dimensions");
        Self {
            shift_bits: lg(b),
            next: 0,
            payloads: vec![Vec::new(); b],
            tags: vec![K::Tag::default(); 2 * d.n - d.cut],
            root: None,
            d,
        }
    }
    #[cfg(feature = "avx512")]
    pub(crate) fn new(id: usize, u: usize, l: usize, b: usize, width: usize) -> Self {
        let d = Domain::<K>::new(id, l.checked_mul(b).unwrap(), u, width)
            .expect("trusted dimensions");
        Self {
            shift_bits: lg(b),
            next: 0,
            payloads: vec![Vec::new(); b],
            // Written once here, in parallel: hundreds of megabytes for a
            // raw tree, and vec! would fill them on this thread.
            tags: (0..2 * d.n - d.cut)
                .into_par_iter()
                .with_min_len(1 << 14)
                .map(|_| K::Tag::default())
                .collect(),
            root: None,
            d,
        }
    }

    pub(crate) fn advance<F>(&mut self, count: usize, emit: F)
    where
        F: Fn(usize) -> Vec<u8> + Sync,
    {
        let b = self.payloads.len();
        assert!(count <= b - self.next);
        if count == 0 {
            return;
        }
        let d = &self.d;
        let shift_bits = self.shift_bits;
        let l = d.n / b;
        let start = self.next;
        let stop = start + count;
        let generate = |(i, buf): (usize, &mut Vec<u8>)| {
            *buf = emit(reverse(start + i, shift_bits));
            assert_eq!(buf.len(), l * d.width);
        };
        let batch = &mut self.payloads[start..stop];
        if count > 1 && d.n >= 1024 {
            batch.par_iter_mut().enumerate().for_each(generate);
        } else {
            batch.iter_mut().enumerate().for_each(generate);
        }

        let payloads = &self.payloads;
        let mut first = d.n + start * l;
        let mut end = d.n + stop * l;
        let payload_bits = lg(l);
        fill(&mut self.tags[first - d.cut..end - d.cut], first, |pos| {
            let j = pos - d.n;
            let start = (j & (l - 1)) * d.width;
            let data = &payloads[j >> payload_bits][start..start + d.width];
            d.leaf(reorder(pos, payload_bits), data)
        });

        // At each level first and end count the completed prefix before
        // and after this batch. Halving both includes a carry from an
        // earlier batch exactly when its missing right child arrives.
        for level in ((d.depth + 1)..=d.height).rev() {
            first >>= 1;
            end >>= 1;
            if first == end {
                break;
            }
            let base = 1 << level;
            let k = d.bits(level);
            let low = (level - 1).saturating_sub(shift_bits);
            let stride = 1 << low;
            let (parents, children) = self.tags.split_at_mut(base - d.cut);
            let out = &mut parents[first - d.cut..end - d.cut];
            fill(out, first, |pos| {
                // Each coset has two consecutive halves of length stride.
                // Above the cosets, stride is one and ordinary heap order
                // applies. Both layouts group the complete cosets first.
                let left = 2 * pos - (pos & (stride - 1)) - base;
                d.parent(
                    reorder(pos, low),
                    &children[left],
                    &children[left + stride],
                    k,
                )
            });
        }
        self.next = stop;
        if stop == b {
            let top: Vec<_> = (d.cut..2 * d.cut)
                .map(|pos| *self.tag(pos, d.depth))
                .collect();
            self.root = Some(d.root(&top));
        }
    }

    fn tag(&self, pos: usize, level: usize) -> &K::Tag {
        let at = reorder(pos, level.saturating_sub(self.shift_bits));
        &self.tags[at - self.d.cut]
    }

    pub(crate) fn root(&self) -> Hash {
        self.root.expect("unfinished cached tree")
    }

    pub(crate) fn open(self, ids: &[usize]) -> (Hash, Vec<u8>, Vec<Vec<u8>>) {
        self.open_ref(ids)
    }

    /// As `open`, keeping the cache (and its tags) for a later opening.
    pub(crate) fn open_ref(&self, ids: &[usize]) -> (Hash, Vec<u8>, Vec<Vec<u8>>) {
        let root = self.root();
        if ids.is_empty() {
            return (root, vec![], vec![]);
        }
        let d = &self.d;
        // Return payloads in draw order. Siblings instead follow sorted
        // heap paths, one level at a time, exactly as in authenticate.
        let selected = ids
            .iter()
            .map(|&j| {
                let q = reverse(j % self.payloads.len(), self.shift_bits);
                let at = (j >> self.shift_bits) * d.width;
                self.payloads[q][at..at + d.width].to_vec()
            })
            .collect();
        (root, self.siblings(ids), selected)
    }

    fn siblings(&self, ids: &[usize]) -> Vec<u8> {
        let d = &self.d;
        let mut active = d.order(ids).expect("canonical draws");
        let bits = d.proof_bits();
        let mut siblings = vec![0; bits.div_ceil(8)];
        let mut bit = 0;
        for level in ((d.depth + 1)..=d.height).rev() {
            let k = d.bits(level);
            for (pos, _) in &mut active {
                pack(&mut siblings, &mut bit, self.tag(*pos ^ 1, level), k);
                *pos >>= 1;
            }
        }
        let mut used = 0;
        for pos in d.cut..2 * d.cut {
            if used < d.u && active[used].0 == pos {
                used += 1;
            } else {
                pack(
                    &mut siblings,
                    &mut bit,
                    self.tag(pos, d.depth),
                    d.bits(d.depth),
                );
            }
        }
        assert_eq!((used, bit), (d.u, bits));
        siblings
    }

    /// Digest-only retention: release every leaf payload and keep the tag
    /// array (2N - 2^D slots), which still determines all sibling paths.
    pub(crate) fn drop_payloads(&mut self) {
        assert!(self.root.is_some(), "unfinished cached tree");
        self.payloads = vec![Vec::new(); self.payloads.len()];
    }

    /// Open a tree kept by its tags alone. Each sampled leaf payload is
    /// supplied by the caller (recomputed from the trace) and checked
    /// against its stored leaf tag before anything is written.
    pub(crate) fn open_recomputed(
        &self,
        ids: &[usize],
        leaves: Vec<Vec<u8>>,
    ) -> (Hash, Vec<u8>, Vec<Vec<u8>>) {
        let d = &self.d;
        assert_eq!(ids.len(), leaves.len());
        for (&j, leaf) in ids.iter().zip(&leaves) {
            assert_eq!(leaf.len(), d.width, "recomputed leaf width");
            // Natural exponent j lies in coset j mod B at index j / B; its
            // heap address is (B + q) L + reverse(index, lg L).
            let b = self.payloads.len();
            let l = d.n / b;
            let q = reverse(j % b, self.shift_bits);
            let heap = (b + q) * l + reverse(j >> self.shift_bits, lg(l));
            assert!(
                d.leaf(heap, leaf) == *self.tag(heap, d.height),
                "recomputed leaf differs from its committed tag"
            );
        }
        (self.root(), self.siblings(ids), leaves)
    }

    /// Bytes of the retained tag array.
    pub(crate) fn tag_bytes(&self) -> usize {
        self.tags.capacity() * size_of::<K::Tag>()
    }

    pub(crate) fn retained(&self) -> usize {
        size_of::<Self>()
            + self.tags.capacity() * size_of::<K::Tag>()
            + self.payloads.capacity() * size_of::<Vec<u8>>()
            + self.payloads.iter().map(Vec::capacity).sum::<usize>()
    }
}

#[cfg(test)]
mod tests {
    use super::Cache;
    use crate::{auth, lg, words, Coins, Reader};
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn check(n: usize, b: usize, u: usize, width: usize) {
        let l = n / b;
        let id = if width <= 8 { 1 } else { 1002 };
        let ids = Coins::new(&words(&[n as u64, b as u64, u as u64])).positions(n, u);
        let emit = |shift: usize| {
            let mut data = Vec::with_capacity(l * width);
            for j in (shift..n).step_by(b) {
                for i in 0..width {
                    data.push(((j * 47 + i * 13) ^ (j >> 8)) as u8);
                }
            }
            data
        };
        let expected = auth::stream(id, u, l, b, width, &ids, emit);
        let calls: Vec<_> = (0..b).map(|_| AtomicUsize::new(0)).collect();
        let mut tree = Cache::new(id, u, l, b, width);
        let initial = tree.retained();
        tree.advance(0, emit);
        let mut next = 0;
        while next < b {
            let count = (1 + (next * 7) % 27).min(b - next);
            tree.advance(count, |shift| {
                assert_eq!(calls[shift].fetch_add(1, Ordering::Relaxed), 0);
                emit(shift)
            });
            next += count;
            assert_eq!(tree.retained(), initial + next * l * width);
        }
        assert!(calls.iter().all(|c| c.load(Ordering::Relaxed) == 1));
        assert_eq!(tree.root(), expected.0);
        tree.advance(0, emit);
        let (root, path, selected) = tree.open(&ids);
        let mut reader = Reader::new(&path);
        auth::authenticate(id, n, u, root, &ids, &selected, &mut reader).unwrap();
        assert_eq!(reader.left(), 0);
        assert_eq!((root, path, selected), expected);
    }

    #[test]
    fn cached_cosets_match_streamed_openings() {
        for n in [2, 16, 128, 512] {
            for shift in 0..=lg(n) {
                for u in [1, 2, 3, 9, 49, n] {
                    if u <= n {
                        check(n, 1 << shift, u, 3);
                    }
                }
            }
        }
        // A single large coset, a cut within each coset, a cut between
        // cosets, and a cut above several full levels of coset roots.
        for (b, u, width) in [(1, 1, 8), (8, 197, 256), (128, 79, 512), (256, 49, 32)] {
            check(16384, b, u, width);
        }
    }
}
