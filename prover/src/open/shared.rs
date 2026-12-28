//! One shared proximity test for the k certificates of a cover.
//!
//! Every certificate keeps its own front (statement, raw root, layer
//! messages). After the k fronts, one joint transcript starts with its own
//! initializer, binds the claim digest c_i = H(CLAIM || 32 || sigma_i) of
//! each front's last seed, draws one combination scalar eta and proves
//! sum_i eta^i <Lambda_i, E_i> = sum_i eta^i T_i on an interleaved slot
//! layout of the k block matrices. All raw trees share one code (L, B) and
//! one draw count u; they are authenticated at one set of positions, after
//! the first switch's root. The switch chain, terminal polynomial and last
//! test are the ordinary ones of the joint plan.
//!
//! The block rounds of the prover differ from `Pending::fold_sums` in the
//! last lg k' rounds: there two slots of different certificates meet, and
//! the round polynomial needs the cross terms <Lambda_i, E_j>. Within a
//! certificate's range the rank-four summaries suffice; across ranges the
//! prover uses the dense mixed rows and weights (length L each).
use super::*;

/// The interleaved slot layout. Certificate i occupies the range
/// [i R, (i + 1) R) with R = max H_i, its block j at slot i R + j (R / H_i);
/// the slot array has H' = k' R slots, k' the next power of two >= k. Empty
/// slots hold the zero word and have weight zero.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Layout {
    pub range: usize,
    pub slots: usize,
    pub blocks: Vec<usize>,
}
impl Layout {
    pub fn interleaved(blocks: &[usize]) -> Self {
        assert!(!blocks.is_empty() && blocks.iter().all(|h| h.is_power_of_two()));
        let range = *blocks.iter().max().unwrap();
        let slots = blocks
            .len()
            .next_power_of_two()
            .checked_mul(range)
            .expect("slot count");
        assert!(slots <= 1 << 24);
        Self {
            range,
            slots,
            blocks: blocks.to_vec(),
        }
    }
    pub fn offset(&self, i: usize) -> usize {
        i * self.range
    }
    pub fn stride(&self, i: usize) -> usize {
        self.range / self.blocks[i]
    }
    pub fn slot(&self, i: usize, j: usize) -> usize {
        assert!(j < self.blocks[i]);
        self.offset(i) + j * self.stride(i)
    }
    /// Per block round: (pairs whose two slots are both occupied, pairs
    /// with exactly one occupied slot), public functions of the cover.
    pub fn pair_counts(&self) -> Vec<(usize, usize)> {
        let mut occupied = vec![false; self.slots];
        for (i, &h) in self.blocks.iter().enumerate() {
            for j in 0..h {
                let s = self.slot(i, j);
                assert!(!occupied[s]);
                occupied[s] = true;
            }
        }
        let mut rounds = Vec::new();
        while occupied.len() > 1 {
            let pairs = occupied.chunks_exact(2);
            let full = pairs.clone().filter(|p| p[0] && p[1]).count();
            let half = pairs.clone().filter(|p| p[0] != p[1]).count();
            rounds.push((full, half));
            occupied = pairs.map(|p| p[0] || p[1]).collect();
        }
        rounds
    }
}

/// Public parameters of one shared test: the common raw code (L, B), the
/// common raw draw count u, the joint switch chain and the grinding,
/// alphabet and node rule of the profile.
#[derive(Clone, Debug)]
pub struct SharedPlan {
    pub l: usize,
    pub b: usize,
    pub u: usize,
    pub layers: Vec<Switch>,
    pub bits: u32,
    pub symbols: u64,
    pub rule: auth::Rule,
}
impl SharedPlan {
    // The plan driving the switch chain: H' slots of L coefficients.
    pub(crate) fn chain_plan(&self, layout: &Layout) -> Plan {
        Plan {
            n: layout.slots,
            g: self.l,
            l: self.l,
            b: self.b,
            u: self.u,
            layers: self.layers.clone(),
        }
    }
    /// Joint initializer input JH. Members are (s_i, n_i) in cover order;
    /// H_i = n_i g / L.
    pub fn header(&self, members: &[(u64, usize)], g: usize, layout: &Layout) -> Vec<u8> {
        let mut d = vec![
            0x4a4f494e00000001 | VERSION_FIELD,
            members.len() as u64,
            self.rule.word(),
            self.bits as u64,
            self.symbols,
            self.l as u64,
            self.b as u64,
            self.u as u64,
            1,
            layout.slots as u64,
            layout.range as u64,
            self.layers.len() as u64,
        ];
        for s in &self.layers {
            d.extend([s.expansion as u64, s.radix as u64, s.u as u64]);
        }
        for (i, &(s, n)) in members.iter().enumerate() {
            let h = n * g / self.l;
            assert_eq!(h, layout.blocks[i]);
            d.extend([
                s,
                n as u64,
                h as u64,
                layout.offset(i) as u64,
                layout.stride(i) as u64,
            ]);
        }
        words(&d)
    }
    /// Joint initializer, the k claim queries and bindings, then eta.
    pub(crate) fn begin(
        &self,
        members: &[(u64, usize)],
        g: usize,
        layout: &Layout,
        sigmas: &[Hash],
    ) -> (Coins, E) {
        assert_eq!(members.len(), sigmas.len());
        let mut coins = Coins::new(&self.header(members, g, layout));
        for sigma in sigmas {
            coins.bind(T_CLAIM, &claim(sigma));
        }
        let eta = coins.scalar(0);
        (coins, eta)
    }
    /// The regions of the joint opening in wire order:
    /// (name, offset, length). Their lengths sum to opening_bytes.
    pub fn regions(&self, layout: &Layout) -> Vec<(String, usize, usize)> {
        let mut out = Vec::new();
        let mut at = 0;
        let mut push = |name: String, len: usize| {
            out.push((name, at, len));
            at += len;
        };
        for r in 0..lg(layout.slots) {
            push(format!("block round {r} message"), 2 * EXT_BYTES);
            push(format!("block round {r} nonce"), 8);
        }
        let (mut len, mut expansion, mut draws) = (self.l, self.b, self.u);
        for (j, s) in self.layers.iter().enumerate() {
            push(format!("switch {j} root"), 32);
            push(format!("switch {j} y"), EXT_BYTES);
            push(format!("switch {j} position nonce"), 8);
            if j == 0 {
                for (i, &h) in layout.blocks.iter().enumerate() {
                    push(format!("raw tree {i} leaves"), draws * 8 * h);
                    push(
                        format!("raw tree {i} siblings"),
                        auth::siblings_rule(self.rule, len * expansion, draws),
                    );
                }
            } else {
                push(format!("switch tree {} leaves", j - 1), draws * EXT_BYTES * self.layers[j - 1].radix);
                push(
                    format!("switch tree {} siblings", j - 1),
                    auth::siblings_rule(self.rule, len * expansion, draws),
                );
            }
            push(format!("switch {j} fold coefficients"), EXT_BYTES * (2 * s.radix - 2));
            push(format!("switch {j} fold nonce"), 8);
            len /= s.radix;
            expansion = s.expansion;
            draws = s.u;
        }
        let r = self.layers.last().expect("joint chains switch").radix;
        push("terminal".into(), EXT_BYTES * len);
        push("terminal position nonce".into(), 8);
        push("last tree leaves".into(), draws * EXT_BYTES * (r - 1));
        push(
            "last tree siblings".into(),
            auth::siblings_rule(self.rule, len * expansion, draws),
        );
        out
    }
    /// Bytes of the joint opening.
    pub fn opening_bytes(&self, layout: &Layout) -> usize {
        let mut bytes = (2 * EXT_BYTES + 8) * lg(layout.slots);
        let (mut len, mut expansion, mut draws) = (self.l, self.b, self.u);
        for (j, s) in self.layers.iter().enumerate() {
            bytes += 32 + EXT_BYTES + 8 + EXT_BYTES * (2 * s.radix - 2) + 8;
            if j == 0 {
                for &h in &layout.blocks {
                    bytes += draws * 8 * h + auth::siblings_rule(self.rule, len * expansion, draws);
                }
            } else {
                bytes += draws * EXT_BYTES * self.layers[j - 1].radix
                    + auth::siblings_rule(self.rule, len * expansion, draws);
            }
            len /= s.radix;
            expansion = s.expansion;
            draws = s.u;
        }
        let r = self.layers.last().expect("joint chains switch").radix;
        bytes
            + EXT_BYTES * len
            + 8
            + draws * EXT_BYTES * (r - 1)
            + auth::siblings_rule(self.rule, len * expansion, draws)
    }
}

/// One raw tree of a shared test on the prover side. A tree kept by its
/// tags alone carries the committed rows, from which the sampled leaves
/// are recomputed and checked against the stored leaf tags.
pub(crate) struct SharedRaw {
    pub cache: AnyCache,
    pub starts: Option<Vec<u64>>,
    pub keep: bool,
}

/// One certificate entering the shared prover.
pub(crate) struct Member<'a> {
    pub o: Opening<'a>,
    pub out: &'a [E],
    pub live: usize,
    pub target: E,
    pub starts: Vec<u64>,
    pub cache: AnyCache,
    // The cache still has its leaf payloads (the arrival job's own tree).
    pub full: bool,
    // A later shared test opens this tree again: keep its tags.
    pub keep: bool,
}

fn summary(right: &[[E; 4]], block: &[u64]) -> [E; 4] {
    let mut y = [E::ZERO; 4];
    for (row, &x) in right.iter().zip(block) {
        for j in 0..4 {
            y[j] += row[j] * x;
        }
    }
    y
}

/// The shared opening: block rounds, then the joint chain with the k raw
/// trees authenticated at the first switch's positions. Returns the final
/// seed, the opening bytes and, in cover order, the kept tag arrays.
pub(crate) fn prove(
    plan: &SharedPlan,
    layout: &Layout,
    mut coins: Coins,
    eta: E,
    members: Vec<Member<'_>>,
) -> (Coins, Vec<u8>, Vec<Option<AnyCache>>) {
    let k = members.len();
    let l = plan.l;
    assert!(k >= 1 && layout.blocks.len() == k);
    let stretch = Stretch::grind(plan.bits);
    let mut target = E::ZERO;
    let mut scale = E::ONE;
    let mut lefts = Vec::with_capacity(k);
    let mut rights = Vec::with_capacity(k);
    for (i, m) in members.iter().enumerate() {
        let a = m.o.a;
        assert_eq!((a.l, a.b, a.u), (plan.l, plan.b, plan.u));
        assert_eq!(m.starts.len(), a.n * a.g);
        assert_eq!(a.n * a.g / l, layout.blocks[i]);
        let (mut left, right) = cut_weights(&m.o, m.out, m.live);
        for x in &mut left {
            for v in x.iter_mut() {
                *v *= scale;
            }
        }
        target += scale * m.target;
        scale *= eta;
        lefts.push(left);
        rights.push(right);
    }
    // Rank-four summaries of every block under its own certificate's
    // right factor, placed in the interleaved slot array.
    let mut y = vec![[E::ZERO; 4]; layout.slots];
    let mut w = vec![[E::ZERO; 4]; layout.slots];
    for (i, m) in members.iter().enumerate() {
        let right = &rights[i];
        let sums: Vec<_> = m
            .starts
            .par_chunks_exact(l)
            .map(|block| summary(right, block))
            .collect();
        for (j, s) in sums.into_iter().enumerate() {
            let at = layout.slot(i, j);
            y[at] = s;
            w[at] = lefts[i][j];
        }
    }
    drop(lefts);
    let mut dst = Vec::new();
    let mut z = Vec::new();
    // One block round: the two coefficients, the ground nonce of kind 0,
    // then the block scalar, exactly as in `Pending::fold_sums`.
    fn round(
        coins: &mut Coins,
        dst: &mut Vec<u8>,
        stretch: Stretch,
        target: &mut E,
        z: &mut Vec<E>,
        c0: E,
        c2: E,
    ) -> E {
        coins.send(dst, 105, &[c0, c2]);
        stretch.prove(coins, dst, 0);
        let u = coins.scalar(0);
        *target = ((u - E::ONE) * c2 + *target - c0 - c0) * u + c0;
        z.push(u);
        u
    }
    // Rounds within each certificate's range.
    for _ in 0..lg(layout.range) {
        let mut c0 = E::ZERO;
        let mut c2 = E::ZERO;
        for (v, x) in y.chunks_exact(2).zip(w.chunks_exact(2)) {
            for j in 0..4 {
                c0 += v[0][j] * x[0][j];
                c2 += (v[1][j] - v[0][j]) * (x[1][j] - x[0][j]);
            }
        }
        let u = round(&mut coins, &mut dst, stretch, &mut target, &mut z, c0, c2);
        for v in [&mut y, &mut w] {
            for j in 0..v.len() / 2 {
                for q in 0..4 {
                    let x = v[2 * j][q];
                    v[j][q] = x + u * (v[2 * j + 1][q] - x);
                }
            }
            v.truncate(v.len() / 2);
        }
    }
    // Dense mixed rows and folded weights of every range.
    let local = basis(&z);
    let mut rows: Vec<Vec<E>> = Vec::with_capacity(w.len());
    let mut weights: Vec<Vec<E>> = Vec::with_capacity(w.len());
    for (i, m) in members.iter().enumerate() {
        let mut f = vec![E::ZERO; l];
        for (j, block) in m.starts.chunks_exact(l).enumerate() {
            let alpha = local[j * layout.stride(i)];
            f.par_iter_mut()
                .zip(block.par_iter())
                .for_each(|(x, &v)| *x += alpha * v);
        }
        let wi = w[i];
        weights.push(rights[i].par_iter().map(|r| dot(r, &wi)).collect());
        rows.push(f);
    }
    drop(rights);
    while rows.len() < w.len() {
        rows.push(vec![E::ZERO; l]);
        weights.push(vec![E::ZERO; l]);
    }
    // Rounds across ranges, on the dense vectors.
    while rows.len() > 1 {
        let mut c0 = E::ZERO;
        let mut c2 = E::ZERO;
        for (f, x) in rows.chunks_exact(2).zip(weights.chunks_exact(2)) {
            c0 += dot(&f[0], &x[0]);
            c2 += f[0]
                .par_iter()
                .zip(&f[1])
                .zip(x[0].par_iter().zip(&x[1]))
                .map(|((&a0, &a1), (&b0, &b1))| (a1 - a0) * (b1 - b0))
                .sum::<E>();
        }
        let u = round(&mut coins, &mut dst, stretch, &mut target, &mut z, c0, c2);
        for v in [&mut rows, &mut weights] {
            let next: Vec<Vec<E>> = v
                .chunks_exact_mut(2)
                .map(|pair| {
                    let (lo, hi) = pair.split_at_mut(1);
                    let mut out = std::mem::take(&mut lo[0]);
                    out.par_iter_mut()
                        .zip(hi[0].par_iter())
                        .for_each(|(x, &y)| *x += u * (y - *x));
                    out
                })
                .collect();
            *v = next;
        }
    }
    let f = rows.pop().unwrap();
    let wv = weights.pop().unwrap();
    let a = plan.chain_plan(layout);
    let raws = members
        .into_iter()
        .map(|m| SharedRaw {
            cache: m.cache,
            starts: if m.full { None } else { Some(m.starts) },
            keep: m.keep,
        })
        .collect();
    let mut job = Pending::after_blocks(&a, f, wv, target, coins, dst, stretch, plan.rule, raws);
    let units = job.remaining();
    job.advance_inner(&a, None, units);
    job.finish_kept()
}

/// One certificate entering the replayed (low-memory) shared prover: its
/// opening record, the parameters of its raw tree and its rows, which are
/// regenerated from the span's start state instead of being held.
pub(crate) struct ReplayMember<'a, 'r, 's, F> {
    pub o: Opening<'a>,
    pub out: &'a [E],
    pub live: usize,
    pub target: E,
    pub trees: Trees,
    pub rows: &'r crate::cut::Rows<'s, F>,
}

/// `prove` without committed rows or cached trees, for the replayed
/// prover. The k members' block summaries come from one scan of each
/// member's rows with the rank-one weights (cut_rank), their dense mixed
/// rows from a second scan, the switch chain runs on streaming trees, and
/// each raw tree is regenerated (raw_replayed) at the shared positions
/// after the last switch. Every message is the same field element or hash
/// input as in `prove`, in the same order, so the bytes are the same.
pub(crate) async fn prove_replayed<F: Fn(&[u64]) -> (Vec<u64>, Vec<u64>)>(
    plan: &SharedPlan,
    layout: &Layout,
    mut coins: Coins,
    eta: E,
    members: &[ReplayMember<'_, '_, '_, F>],
    stripes: usize,
    clock: &mut Pace,
) -> Vec<u8> {
    let k = members.len();
    let l = plan.l;
    assert!(k >= 1 && layout.blocks.len() == k);
    let stretch = Stretch::grind(plan.bits);
    let mut target = E::ZERO;
    let mut scale = E::ONE;
    let mut lefts = Vec::with_capacity(k);
    let mut ranks = Vec::with_capacity(k);
    for (i, m) in members.iter().enumerate() {
        let a = m.o.a;
        assert_eq!((a.l, a.b, a.u), (plan.l, plan.b, plan.u));
        assert!(std::ptr::eq(a, m.rows.plan) && a.l % a.g == 0);
        assert_eq!(a.n * a.g / l, layout.blocks[i]);
        let (mut left, rank) = cut_rank(&m.o, m.out, m.live);
        for x in &mut left {
            for v in x.iter_mut() {
                *v *= scale;
            }
        }
        target += scale * m.target;
        scale *= eta;
        lefts.push(left);
        ranks.push(rank);
    }
    // Rank-four summaries of every block under its own certificate's
    // right factor (one scan of its rows), in the interleaved slot array.
    let mut y = vec![[E::ZERO; 4]; layout.slots];
    let mut w = vec![[E::ZERO; 4]; layout.slots];
    for (i, m) in members.iter().enumerate() {
        let a = m.o.a;
        let rank = &ranks[i];
        let per = l / a.g;
        let cols: Vec<[ext::X; 3]> = (0..a.g)
            .map(|j| [0, 1, 3].map(|q| ext::of(rank.cols[q][j])))
            .collect();
        let mut sums = vec![[E::ZERO; 4]; layout.blocks[i]];
        m.rows
            .scan_fold(
                clock,
                |_, row, _, _: &mut ()| {
                    let mut d = [gl::AccE::<{ ext::D }>::default(); 3];
                    for (&x, c) in row.iter().zip(&cols) {
                        if x != 0 {
                            for q in 0..3 {
                                d[q].mac(&c[q], x);
                            }
                        }
                    }
                    d.map(|acc| ext::to(acc.get()))
                },
                |t, d: [E; 3]| {
                    let sum = &mut sums[t / per];
                    for (q, r) in [0, 1, 3].into_iter().enumerate() {
                        sum[r] += rank.rows[r][t % per] * d[q];
                    }
                },
            )
            .await;
        for (j, s) in sums.into_iter().enumerate() {
            let at = layout.slot(i, j);
            y[at] = s;
            w[at] = lefts[i][j];
        }
    }
    drop(lefts);
    let mut dst = Vec::new();
    let mut z = Vec::new();
    // One block round, exactly as in `prove`.
    fn round(
        coins: &mut Coins,
        dst: &mut Vec<u8>,
        stretch: Stretch,
        target: &mut E,
        z: &mut Vec<E>,
        c0: E,
        c2: E,
    ) -> E {
        coins.send(dst, 105, &[c0, c2]);
        stretch.prove(coins, dst, 0);
        let u = coins.scalar(0);
        *target = ((u - E::ONE) * c2 + *target - c0 - c0) * u + c0;
        z.push(u);
        u
    }
    // Rounds within each certificate's range.
    for _ in 0..lg(layout.range) {
        let mut c0 = E::ZERO;
        let mut c2 = E::ZERO;
        for (v, x) in y.chunks_exact(2).zip(w.chunks_exact(2)) {
            for j in 0..4 {
                c0 += v[0][j] * x[0][j];
                c2 += (v[1][j] - v[0][j]) * (x[1][j] - x[0][j]);
            }
        }
        let u = round(&mut coins, &mut dst, stretch, &mut target, &mut z, c0, c2);
        for v in [&mut y, &mut w] {
            for j in 0..v.len() / 2 {
                for q in 0..4 {
                    let x = v[2 * j][q];
                    v[j][q] = x + u * (v[2 * j + 1][q] - x);
                }
            }
            v.truncate(v.len() / 2);
        }
    }
    // Dense mixed rows (a second scan of each member's rows) and folded
    // weights (from the rank-one factors) of every range.
    let local = basis(&z);
    let mut rows: Vec<Vec<E>> = Vec::with_capacity(w.len());
    let mut weights: Vec<Vec<E>> = Vec::with_capacity(w.len());
    for (i, m) in members.iter().enumerate() {
        let a = m.o.a;
        let stride = layout.stride(i);
        let mut f = vec![E::ZERO; l];
        m.rows
            .scan_fold(
                clock,
                |_, row, _, _: &mut ()| row.to_vec(),
                |t, row: Vec<u64>| {
                    let start = t * a.g;
                    let alpha = local[(start / l) * stride];
                    for (&x, v) in row.iter().zip(&mut f[start % l..]) {
                        *v += alpha * x;
                    }
                },
            )
            .await;
        let wi = w[i];
        let r = &ranks[i];
        let scaled = RankOne {
            rows: std::array::from_fn(|q| r.rows[q].iter().map(|&v| v * wi[q]).collect()),
            cols: r.cols.clone(),
        };
        weights.push(ext::back(&scaled.words()));
        rows.push(f);
    }
    drop(ranks);
    while rows.len() < w.len() {
        rows.push(vec![E::ZERO; l]);
        weights.push(vec![E::ZERO; l]);
    }
    // Rounds across ranges, on the dense vectors, exactly as in `prove`.
    while rows.len() > 1 {
        let mut c0 = E::ZERO;
        let mut c2 = E::ZERO;
        for (f, x) in rows.chunks_exact(2).zip(weights.chunks_exact(2)) {
            c0 += dot(&f[0], &x[0]);
            c2 += f[0]
                .par_iter()
                .zip(&f[1])
                .zip(x[0].par_iter().zip(&x[1]))
                .map(|((&a0, &a1), (&b0, &b1))| (a1 - a0) * (b1 - b0))
                .sum::<E>();
        }
        let u = round(&mut coins, &mut dst, stretch, &mut target, &mut z, c0, c2);
        for v in [&mut rows, &mut weights] {
            let next: Vec<Vec<E>> = v
                .chunks_exact_mut(2)
                .map(|pair| {
                    let (lo, hi) = pair.split_at_mut(1);
                    let mut out = std::mem::take(&mut lo[0]);
                    out.par_iter_mut()
                        .zip(hi[0].par_iter())
                        .for_each(|(x, &y)| *x += u * (y - *x));
                    out
                })
                .collect();
            *v = next;
        }
    }
    let f = rows.pop().unwrap();
    let wv = weights.pop().unwrap();
    let a = plan.chain_plan(layout);
    let mut job = Pending::after_blocks_streaming(&a, f, wv, target, coins, dst, stretch, plan.rule);
    // The switch chain: one tick per switched coset, as in finish_replayed.
    while matches!(job.phase, Phase::SwitchRoot | Phase::SwitchOpen) {
        let n = job.switch_batch(&a);
        for _ in 0..n {
            clock.charge(1).await;
        }
        job.advance_inner(&a, None, n);
    }
    // Every raw tree of the cover at the same positions, regenerated.
    let ids = job.raw_positions().to_vec();
    let mut trees = Vec::with_capacity(k);
    for m in members {
        trees.push(raw_replayed(m.rows, stripes, &ids, m.trees, clock).await);
    }
    job.finish_raws(&a, trees);
    job.finish().1
}

/// One raw tree of a shared test, as the verifier sees it.
pub(crate) struct SharedTree {
    pub id: usize,
    pub root: Hash,
    pub slots: Vec<usize>,
}

/// Read the u leaves of every raw tree at the shared positions, in cover
/// order, each followed by its siblings, and return the values of the
/// mixed polynomial at those positions.
pub(crate) fn read_raws(
    trees: &[SharedTree],
    rule: auth::Rule,
    mix: &[E],
    n: usize,
    ids: &[usize],
    src: &mut Reader<'_>,
) -> Res<Vec<E>> {
    let mut values = vec![E::ZERO; ids.len()];
    for t in trees {
        let mut leaves = Vec::with_capacity(ids.len());
        for v in &mut values {
            let mut leaf = Vec::with_capacity(t.slots.len());
            for &s in &t.slots {
                let x = src.scalar()?;
                *v += mix[s] * x;
                leaf.push(x);
            }
            leaves.push(words(&leaf));
        }
        auth::authenticate_rule(rule, t.id, n, ids.len(), t.root, ids, &leaves, src)?;
    }
    Ok(values)
}

/// Leaves of a raw tree kept by its tags alone, recomputed from the
/// committed rows: leaf x holds (f_h(w^x))_h with f_h the h-th block of L
/// rows read as a polynomial and w a primitive (L B)-th root of unity.
pub(crate) fn recompute_leaves(starts: &[u64], l: usize, b: usize, ids: &[usize]) -> Vec<Vec<u8>> {
    use crate::field::{word, Base};
    use ark_ff::{AdditiveGroup, Field};
    let w = Base::from(rootof(l * b));
    ids.par_iter()
        .map(|&x| {
            let point = w.pow([x as u64]);
            let mut leaf = Vec::with_capacity(8 * starts.len() / l);
            for block in starts.chunks_exact(l) {
                let mut acc = Base::ZERO;
                for &c in block.iter().rev() {
                    acc = acc * point + Base::from(c);
                }
                leaf.extend_from_slice(&word(acc).to_le_bytes());
            }
            leaf
        })
        .collect()
}

/// The verifier's side of a shared test: block rounds over H' slots, the
/// k raw trees at the first switch's positions, the joint chain.
pub(crate) fn verify(
    plan: &SharedPlan,
    layout: &Layout,
    trees: &[SharedTree],
    coins: &mut Coins,
    src: &mut Reader<'_>,
    marks: &mut Vec<usize>,
) -> Res<Checks> {
    let a = plan.chain_plan(layout);
    // Raw trees of one shared test need distinct identifiers. The
    // identifiers come from the public schedule, so only a misconfigured
    // profile table can repeat one; reject rather than panic.
    let mut ids: Vec<_> = trees.iter().map(|t| t.id).collect();
    ids.sort_unstable();
    if !ids.windows(2).all(|w| w[0] != w[1]) {
        return Err("shared identifiers");
    }
    check_chain(
        &a,
        RawStage::Shared(trees),
        lg(layout.slots),
        coins,
        src,
        Stretch::grind(plan.bits),
        marks,
        Trees {
            rule: plan.rule,
            raw_id: usize::MAX,
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gen(j: usize) -> E {
        let x = j as u64;
        crate::from_prefix([x * x + 1, 7 * x + 3, x + 5, 2 * x + 11])
    }

    #[test]
    fn interleaved_layouts() {
        // Expected values from a separate calculator (interleaved layout).
        let cases: [(&[usize], usize, &[(usize, usize)]); 5] = [
            (&[32, 16], 64, &[(16, 16), (16, 0), (8, 0), (4, 0), (2, 0), (1, 0)]),
            (&[64, 32], 128, &[(32, 32), (32, 0), (16, 0), (8, 0), (4, 0), (2, 0), (1, 0)]),
            (
                &[64, 64, 16, 8],
                256,
                &[(64, 24), (32, 24), (24, 8), (16, 0), (8, 0), (4, 0), (2, 0), (1, 0)],
            ),
            (&[16, 16, 16], 64, &[(24, 0), (12, 0), (6, 0), (3, 0), (1, 1), (1, 0)]),
            (&[8], 8, &[(4, 0), (2, 0), (1, 0)]),
        ];
        for (blocks, slots, rounds) in cases {
            let layout = Layout::interleaved(blocks);
            assert_eq!(layout.slots, slots);
            assert_eq!(layout.pair_counts(), rounds);
        }
        let layout = Layout::interleaved(&[64, 64, 16, 8]);
        assert_eq!((layout.slot(1, 1), layout.slot(2, 1), layout.slot(3, 2)), (65, 132, 208));
    }

    #[test]
    fn regions_cover_the_opening() {
        for rule in [auth::Rule::Short, auth::Rule::Full] {
            let plan = SharedPlan {
                l: 1 << 18,
                b: 16,
                u: 56,
                layers: [(256, 16, 28), (512, 8, 25), (512, 8, 25)]
                    .iter()
                    .map(|&(expansion, radix, u)| Switch {
                        expansion,
                        radix,
                        u,
                    })
                    .collect(),
                bits: 20,
                symbols: 16,
                rule,
            };
            let layout = Layout::interleaved(&[64, 32]);
            let regions = plan.regions(&layout);
            let mut at = 0;
            for (_, start, len) in &regions {
                assert_eq!(*start, at);
                at += len;
            }
            assert_eq!(at, plan.opening_bytes(&layout));
            if rule == auth::Rule::Full {
                // The native-joint-t128 joint opening of the final
                // presentation, 1,154 extension elements (175,408 B with
                // 32-byte elements; 166,176 B with 24-byte ones).
                let expect = if crate::field::DEG == 4 { 175_408 } else { 166_176 };
                assert_eq!(at, expect);
            }
        }
        // ... and native-paired-joint-g21's, with short tags.
        let plan = SharedPlan {
            l: 1 << 19,
            b: 16,
            u: 90,
            layers: [(64, 8, 59), (512, 16, 40), (512, 8, 39)]
                .iter()
                .map(|&(expansion, radix, u)| Switch {
                    expansion,
                    radix,
                    u,
                })
                .collect(),
            bits: 21,
            symbols: 16,
            rule: auth::Rule::Short,
        };
        // 1,970 extension elements: 174,425 B quartic, 158,665 B cubic.
        let expect = if crate::field::DEG == 4 { 174_425 } else { 158_665 };
        assert_eq!(plan.opening_bytes(&Layout::interleaved(&[32, 16])), expect);
        // The native-joint-t128-cubic joint opening of the final 16,384-hash
        // presentation: 174,616 B less the 32-byte state and the fronts of
        // 7,816 and 7,528 B.
        if crate::field::DEG == 3 {
            let plan = SharedPlan {
                l: 1 << 19,
                b: 16,
                u: 57,
                layers: [(128, 16, 33), (512, 16, 25), (512, 8, 25)]
                    .iter()
                    .map(|&(expansion, radix, u)| Switch {
                        expansion,
                        radix,
                        u,
                    })
                    .collect(),
                bits: 20,
                symbols: 16,
                rule: auth::Rule::Full,
            };
            let layout = Layout::interleaved(&[32, 16]);
            let regions = plan.regions(&layout);
            assert_eq!(regions.iter().map(|r| r.2).sum::<usize>(), plan.opening_bytes(&layout));
            assert_eq!(plan.opening_bytes(&layout), 174_616 - 32 - 7_816 - 7_528);
        }
    }

    #[test]
    fn claim_digests() {
        let sigma = [7u8; 32];
        let mut input = Vec::new();
        input.extend_from_slice(&CLAIM.to_le_bytes());
        input.extend_from_slice(&32u64.to_le_bytes());
        input.extend_from_slice(&sigma);
        assert_eq!(input.len(), 48);
        assert_eq!(&input[..8], b"SHORT17\x05");
        assert_eq!(claim(&sigma), hash(&input));
        assert_ne!(claim(&sigma), claim(&[8u8; 32]));
        // A claim query is no transcript binding of the same seed.
        let mut c = Coins { state: sigma };
        c.bind(T_CLAIM, &claim(&sigma));
        assert_ne!(c.state, claim(&sigma));
    }

    // Prove sum_i eta^i <Lambda_i, E_i> on random certificates and check
    // the verifier's relation c + t T - sum_i eta^i (kappa_i + <p_i, out_i>)
    // with each certificate's own contraction.
    fn opening(rule: auth::Rule, ns: &[usize], g: usize, l: usize, layers: &[(usize, usize, usize)], bits: u32) {
        let (b, u) = (4, 7);
        let live = g / 2;
        let k = ns.len();
        let plans: Vec<Plan> = ns
            .iter()
            .map(|&n| Plan {
                n,
                g,
                l,
                b,
                u,
                layers: layers
                    .iter()
                    .map(|&(expansion, radix, u)| Switch {
                        expansion,
                        radix,
                        u,
                    })
                    .collect(),
            })
            .collect();
        let empty = Boundary {
            time: vec![],
            theta: E::ZERO,
            value: E::ZERO,
        };
        let data: Vec<_> = (0..k)
            .map(|i| {
                let n = ns[i];
                let prev: Vec<_> = (0..lg(n)).map(|j| gen(100 * i + j + 1)).collect();
                let wire = geom(gen(50 + i), g);
                let out = geom(gen(70 + i), g);
                let starts: Vec<u64> = (0..n * g)
                    .map(|j| ((j * j + 31 * i + 7) as u64 * 0x9e3779b97f4a7c15) % MOD)
                    .collect();
                (prev, wire, out, gen(90 + i), gen(95 + i), starts)
            })
            .collect();
        let shared = SharedPlan {
            l,
            b,
            u,
            layers: plans[0].layers.clone(),
            bits,
            symbols: 16,
            rule,
        };
        let layout = Layout::interleaved(&ns.iter().map(|&n| n * g / l).collect::<Vec<_>>());
        let members_of = |data: &[(Vec<E>, Vec<E>, Vec<E>, E, E, Vec<u64>)]| -> (Vec<(u64, usize)>, Vec<E>, Vec<Hash>) {
            let mut targets = vec![];
            for (i, d) in data.iter().enumerate() {
                let o = Opening {
                    a: &plans[i],
                    prev: &d.0,
                    wire: &d.1,
                    rho: d.3,
                    zeta: d.4,
                    claim: &empty,
                };
                let (left, right) = cut_weights(&o, &d.2, live);
                let mut t = E::ZERO;
                for (j, block) in d.5.chunks_exact(l).enumerate() {
                    for (c, &x) in block.iter().enumerate() {
                        t += dot(&left[j], &right[c]) * x;
                    }
                }
                targets.push(t);
            }
            let spans = (0..k).map(|i| ((1000 * i) as u64, ns[i])).collect();
            let sigmas = (0..k).map(|i| hash(&[i as u8, 9])).collect();
            (spans, targets, sigmas)
        };
        let (spans, targets, sigmas) = members_of(&data);
        let (coins, eta) = shared.begin(&spans, g, &layout, &sigmas);
        let ids: Vec<usize> = (0..k).map(|i| Trees::span_id(ns[i], 1000 * i)).collect();
        let mut roots = vec![];
        let members: Vec<_> = (0..k)
            .map(|i| {
                let d = &data[i];
                let mut cache = CachedCommit::with_trees(
                    &plans[i],
                    Trees {
                        rule,
                        raw_id: ids[i],
                    },
                );
                cache.advance(&plans[i], &d.5, plans[i].b);
                roots.push(cache.root());
                let mut cache = cache.0;
                let full = i == k - 1;
                if !full {
                    cache.drop_payloads();
                }
                Member {
                    o: Opening {
                        a: &plans[i],
                        prev: &d.0,
                        wire: &d.1,
                        rho: d.3,
                        zeta: d.4,
                        claim: &empty,
                    },
                    out: &d.2,
                    live,
                    target: targets[i],
                    starts: d.5.clone(),
                    cache,
                    full,
                    keep: i == 0,
                }
            })
            .collect();
        let (end, proof, kept) = prove(&shared, &layout, coins, eta, members);
        assert_eq!(proof.len(), shared.opening_bytes(&layout));
        assert_eq!(kept.iter().map(Option::is_some).collect::<Vec<_>>(), (0..k).map(|i| i == 0).collect::<Vec<_>>());
        let trees: Vec<_> = (0..k)
            .map(|i| SharedTree {
                id: ids[i],
                root: roots[i],
                slots: (0..layout.blocks[i]).map(|j| layout.slot(i, j)).collect(),
            })
            .collect();
        let check = |proof: &[u8], trees: &[SharedTree]| -> Res<(Coins, E)> {
            let (mut coins, eta) = shared.begin(&spans, g, &layout, &sigmas);
            let mut src = Reader::new(proof);
            let Checks { c, t, mix, bits, end } =
                verify(&shared, &layout, trees, &mut coins, &mut src, &mut vec![])?;
            if src.left() != 0 {
                return Err("trailing");
            }
            let mut residual = c;
            let mut scale = E::ONE;
            for (i, d) in data.iter().enumerate() {
                let o = Opening {
                    a: &plans[i],
                    prev: &d.0,
                    wire: &d.1,
                    rho: d.3,
                    zeta: d.4,
                    claim: &empty,
                };
                let mix_i: Vec<_> = trees[i].slots.iter().map(|&s| mix[s]).collect();
                let (kappa, p) = contract_inner(&o, d.4 * d.4, &mix_i, &bits, &end, Some(live));
                residual += scale * (t * targets[i] - kappa - dot(&p, &d.2));
                scale *= eta;
            }
            if residual != E::ZERO {
                return Err("residual");
            }
            Ok((coins, eta))
        };
        let (coins, _) = check(&proof, &trees).unwrap();
        assert_eq!(coins.state, end.state);
        // Every byte matters; wrong roots and swapped trees are rejected.
        for i in (0..proof.len()).step_by(proof.len() / 97 + 1) {
            let mut bad = proof.clone();
            bad[i] ^= 1 << (i % 8);
            assert!(check(&bad, &trees).is_err(), "byte {i} of {}", proof.len());
        }
        let mut wrong: Vec<_> = trees.iter().map(|t| SharedTree { id: t.id, root: t.root, slots: t.slots.clone() }).collect();
        wrong[0].root[3] ^= 1;
        assert!(check(&proof, &wrong).is_err());
        if layout.blocks[0] == layout.blocks[1] {
            let mut swapped: Vec<_> = trees.iter().map(|t| SharedTree { id: t.id, root: t.root, slots: t.slots.clone() }).collect();
            swapped.swap(0, 1);
            for (i, t) in swapped.iter_mut().enumerate() {
                t.slots = (0..layout.blocks[i]).map(|j| layout.slot(i, j)).collect();
            }
            assert!(check(&proof, &swapped).is_err());
        }
        assert!(check(&proof[..proof.len() - 1], &trees).is_err());
    }

    #[test]
    fn shared_openings_match_dense_claims() {
        for rule in [auth::Rule::Short, auth::Rule::Full] {
            // Equal and unequal block counts, k = 2, 3, 4, one to three switches.
            opening(rule, &[16, 16], 4, 16, &[(4, 4, 5)], 2);
            opening(rule, &[32, 8], 4, 16, &[(4, 2, 5), (4, 4, 5)], 3);
            opening(rule, &[16, 8, 4], 4, 16, &[(8, 2, 5), (4, 2, 5), (4, 2, 5)], 1);
            opening(rule, &[16, 16, 8, 4], 4, 16, &[(4, 4, 5)], 2);
        }
    }

    type Data = (Vec<E>, Vec<E>, Vec<E>, E, E, Vec<u64>);

    // Members of a two-certificate shared test with fresh caches; the last
    // one is the arrival (full cache), the first is kept by its tags.
    fn fixture_members<'a>(
        plans: &'a [Plan],
        data: &'a [Data],
        empty: &'a Boundary,
        targets: &[E],
        ids: &[usize],
        rule: auth::Rule,
        live: usize,
    ) -> (Vec<Member<'a>>, Vec<Hash>) {
        let k = plans.len();
        let mut roots = vec![];
        let members = (0..k)
            .map(|i| {
                let d = &data[i];
                let mut cache = CachedCommit::with_trees(
                    &plans[i],
                    Trees {
                        rule,
                        raw_id: ids[i],
                    },
                );
                cache.advance(&plans[i], &d.5, plans[i].b);
                roots.push(cache.root());
                let mut cache = cache.0;
                let full = i == k - 1;
                if !full {
                    cache.drop_payloads();
                }
                Member {
                    o: Opening {
                        a: &plans[i],
                        prev: &d.0,
                        wire: &d.1,
                        rho: d.3,
                        zeta: d.4,
                        claim: empty,
                    },
                    out: &d.2,
                    live,
                    target: targets[i],
                    starts: d.5.clone(),
                    cache,
                    full,
                    keep: false,
                }
            })
            .collect();
        (members, roots)
    }

    // Prover transcript variants, blocks placed in other slots than the
    // interleaved layout names, two raw trees with one identifier, eta = 0
    // accepted for honest data, and expansions that refuse the initializer
    // and binding roles.
    #[test]
    fn transcript_variants_layouts_and_identifiers() {
        let (g, l, b, u, bits) = (4, 16, 4, 7, 2);
        let ns = [16usize, 8];
        let live = g / 2;
        for rule in [auth::Rule::Short, auth::Rule::Full] {
            let layers: Vec<Switch> = vec![Switch {
                expansion: 4,
                radix: 4,
                u: 5,
            }];
            let plans: Vec<Plan> = ns
                .iter()
                .map(|&n| Plan {
                    n,
                    g,
                    l,
                    b,
                    u,
                    layers: layers.clone(),
                })
                .collect();
            let empty = Boundary {
                time: vec![],
                theta: E::ZERO,
                value: E::ZERO,
            };
            let data: Vec<Data> = (0..2)
                .map(|i| {
                    let n = ns[i];
                    let prev: Vec<_> = (0..lg(n)).map(|j| gen(100 * i + j + 1)).collect();
                    let starts: Vec<u64> = (0..n * g)
                        .map(|j| ((j * j + 31 * i + 7) as u64 * 0x9e3779b97f4a7c15) % MOD)
                        .collect();
                    (prev, geom(gen(50 + i), g), geom(gen(70 + i), g), gen(90 + i), gen(95 + i), starts)
                })
                .collect();
            let opening_of = |i: usize| Opening {
                a: &plans[i],
                prev: &data[i].0,
                wire: &data[i].1,
                rho: data[i].3,
                zeta: data[i].4,
                claim: &empty,
            };
            let targets: Vec<E> = (0..2)
                .map(|i| {
                    let (left, right) = cut_weights(&opening_of(i), &data[i].2, live);
                    let mut t = E::ZERO;
                    for (j, block) in data[i].5.chunks_exact(l).enumerate() {
                        for (c, &x) in block.iter().enumerate() {
                            t += dot(&left[j], &right[c]) * x;
                        }
                    }
                    t
                })
                .collect();
            let shared = SharedPlan {
                l,
                b,
                u,
                layers: layers.clone(),
                bits,
                symbols: 16,
                rule,
            };
            let layout = Layout::interleaved(&[ns[0] * g / l, ns[1] * g / l]);
            assert_eq!((layout.slot(1, 0), layout.slot(1, 1)), (4, 6));
            let spans: Vec<(u64, usize)> = vec![(0, ns[0]), (16, ns[1])];
            let sigmas: Vec<Hash> = vec![hash(&[1, 9]), hash(&[2, 9])];
            let ids = [Trees::span_id(ns[0], 0), Trees::span_id(ns[1], 16)];
            let trees_with = |slots: [Vec<usize>; 2], ids: [usize; 2], roots: &[Hash]| -> Vec<SharedTree> {
                slots
                    .into_iter()
                    .enumerate()
                    .map(|(i, slots)| SharedTree {
                        id: ids[i],
                        root: roots[i],
                        slots,
                    })
                    .collect()
            };
            let interleaved = || [vec![0, 1, 2, 3], vec![4, 6]];
            let check = |proof: &[u8], trees: &[SharedTree], eta: Option<E>| -> Res<()> {
                let (mut coins, eta0) = shared.begin(&spans, g, &layout, &sigmas);
                let eta = eta.unwrap_or(eta0);
                let mut src = Reader::new(proof);
                let Checks { c, t, mix, bits, end } =
                    verify(&shared, &layout, trees, &mut coins, &mut src, &mut vec![])?;
                if src.left() != 0 {
                    return Err("trailing");
                }
                let mut residual = c;
                let mut scale = E::ONE;
                for i in 0..2 {
                    let mix_i: Vec<_> = trees[i].slots.iter().map(|&s| mix[s]).collect();
                    let d = &data[i];
                    let (kappa, p) = contract_inner(&opening_of(i), d.4 * d.4, &mix_i, &bits, &end, Some(live));
                    residual += scale * (t * targets[i] - kappa - dot(&p, &d.2));
                    scale *= eta;
                }
                if residual != E::ZERO {
                    return Err("residual");
                }
                Ok(())
            };
            // The honest transcript, rebuilt by hand, equals begin().
            let header = shared.header(&spans, g, &layout);
            let claims: Vec<Hash> = sigmas.iter().map(claim).collect();
            let by_hand = |variant: usize| -> (Coins, E) {
                let mut coins = Coins::new(&header);
                match variant {
                    0 => claims.iter().for_each(|c| coins.bind(T_CLAIM, c)),
                    // (a) omit the second claim binding
                    1 => coins.bind(T_CLAIM, &claims[0]),
                    // (b) bind sigma_i instead of c_i
                    2 => sigmas.iter().for_each(|s| coins.bind(T_CLAIM, s)),
                    // (c) the claim digests in the other order
                    3 => claims.iter().rev().for_each(|c| coins.bind(T_CLAIM, c)),
                    // (d) eta before the last claim binding
                    _ => {
                        coins.bind(T_CLAIM, &claims[0]);
                        let eta = coins.scalar(0);
                        coins.bind(T_CLAIM, &claims[1]);
                        return (coins, eta);
                    }
                }
                let eta = coins.scalar(0);
                (coins, eta)
            };
            let honest = shared.begin(&spans, g, &layout, &sigmas);
            assert_eq!((by_hand(0).0.state, by_hand(0).1), (honest.0.state, honest.1));
            let prove_with = |coins: Coins, eta: E| -> (Vec<u8>, Vec<Hash>) {
                let (members, roots) = fixture_members(&plans, &data, &empty, &targets, &ids, rule, live);
                let (_, proof, _) = prove(&shared, &layout, coins, eta, members);
                (proof, roots)
            };
            let (proof, roots) = prove_with(honest.0, honest.1);
            let trees = trees_with(interleaved(), ids, &roots);
            check(&proof, &trees, None).unwrap();
            // Every prover variant is rejected by the honest verifier.
            for variant in 1..=4 {
                let (coins, eta) = by_hand(variant);
                let (bad, _) = prove_with(coins, eta);
                assert_eq!(bad.len(), proof.len());
                assert!(check(&bad, &trees, None).is_err(), "variant {variant}");
            }
            // The verifier places certificate 1's blocks in the stacked
            // slots 4 and 5 (or certificate 0's in 0, 2, 4, 6).
            for slots in [[vec![0, 1, 2, 3], vec![4, 5]], [vec![0, 2, 4, 6], vec![1, 3]]] {
                assert!(check(&proof, &trees_with(slots, ids, &roots), None).is_err());
            }
            // Two raw trees of one test with one identifier.
            for same in [[ids[0], ids[0]], [ids[1], ids[1]]] {
                let r = check(&proof, &trees_with(interleaved(), same, &roots), None);
                assert_eq!(r.err(), Some("shared identifiers"), "equal identifiers must be rejected");
            }
            // Certificate 1's raw tree committed with certificate 0's
            // identifier, or with the old raw identifier 1 (the root its
            // front binds is that tree's root); the verifier authenticates
            // it under its own identifier and rejects.
            for bad_ids in [[ids[0], ids[0]], [ids[0], 1]] {
                let (members, bad_roots) =
                    fixture_members(&plans, &data, &empty, &targets, &bad_ids, rule, live);
                assert_eq!(bad_roots[0], roots[0]);
                assert_ne!(bad_roots[1], roots[1]);
                let (coins, eta) = by_hand(0);
                let (_, bad, _) = prove(&shared, &layout, coins, eta, members);
                assert_eq!(bad.len(), proof.len());
                assert!(check(&bad, &trees_with(interleaved(), ids, &bad_roots), None).is_err());
            }
            // With eta = 0 on both sides the honest data are accepted.
            let (proof0, roots0) = prove_with(by_hand(0).0, E::ZERO);
            assert_eq!(roots0, roots);
            check(&proof0, &trees, Some(E::ZERO)).unwrap();
        }
        // Expansions refuse the initializer and binding roles.
        let coins = Coins { state: [5; 32] };
        for role in [0, 1, 2] {
            let r = std::panic::catch_unwind(|| coins.expand(role, 0, 0));
            assert!(r.is_err(), "role {role}");
        }
        let _ = coins.expand(3, 0, 0);
    }

    #[test]
    fn recomputed_leaves_match_the_cache() {
        for rule in [auth::Rule::Short, auth::Rule::Full] {
            for (n, g, l, b, u) in [(16, 4, 16, 4, 7), (32, 8, 64, 8, 9), (8, 2, 4, 16, 3)] {
                let a = Plan {
                    n,
                    g,
                    l,
                    b,
                    u,
                    layers: vec![],
                };
                let starts: Vec<u64> = (0..n * g).map(|j| (j as u64 * 0x51ed27 + 3) % MOD).collect();
                let t = Trees {
                    rule,
                    raw_id: Trees::span_id(n, 64),
                };
                let mut cache = CachedCommit::with_trees(&a, t);
                cache.advance(&a, &starts, b);
                let ids = Coins::new(&[n as u8, b as u8]).positions(l * b, u);
                let full = cache.0.open_ref(&ids);
                let leaves = recompute_leaves(&starts, l, b, &ids);
                assert_eq!(leaves, full.2);
                let mut tags = cache.0;
                tags.drop_payloads();
                assert!(tags.retained() <= tags.tag_bytes() + 4096);
                assert_eq!(tags.open_recomputed(&ids, leaves.clone()), full);
                // A perturbed row is caught by the stored leaf tag.
                let mut bad = starts.clone();
                bad[1] = (bad[1] + 1) % MOD;
                let wrong = recompute_leaves(&bad, l, b, &ids);
                if wrong != leaves {
                    assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        tags.open_recomputed(&ids, wrong)
                    }))
                    .is_err());
                }
            }
        }
    }
}
