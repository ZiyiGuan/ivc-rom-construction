//! A lifted row contains the binary state followed by auxiliary cells.
//! In the row map the live prefix computes the next state and the suffix
//! computes the definitions of the auxiliary cells on the current row.
//! The circuit designer must ensure those definitions determine the state
//! transition, e.g. by arranging them in triangular dependency order.
//! A fixed-endpoint certificate may instead use a live state of nibbles.
use crate::*;
use local::weighted;

mod replay;
pub(crate) use replay::{RangeRows, Rows, MARK};
mod shared;
pub use shared::{
    shared_bytes, shared_prove, shared_prove_replayed, shared_verify, Front, FrontView, Kept, ReplayLift,
    ReplayedMember, SharedMember,
};

pub struct Cut<'a> {
    inst: Installed<'a>,
    sel: Plan,
    terminal: Option<Stretch>,
    cached: bool,
    // Rows per chunk of the parallel layer scans of prove_replayed, or 0
    // for the sequential scans (see with_replay_chunk).
    chunk: usize,
    // Grouped layer passes of prove_replayed (see with_replay_groups).
    groups: Option<crate::ReplayGroups>,
    // Largest live value: 1 for binary states and 15 for nibbles. Both
    // the statement check and the endpoint encoding depend on it.
    symbol: u64,
    // Header version 6: node rule of every packed tree. The raw tree of
    // the span (s, s + n] then has identifier 2^40 (1 + lg n) + s.
    v6: Option<auth::Rule>,
    // Bounded-step provers (with_bounded): ticks weighted by cost.
    bounded: bool,
}

// With A_t and C_t the live and auxiliary wire projections, the top
// reduction certifies sum rho^t (A_{t+1}+C_t-bias). Multiplying by rho,
// restoring A_0 and removing rho^n A_n leaves the single geometric
// projection sum rho^t (A_t + rho C_t) on the committed matrix.
fn part(x: &[u64], y: &[u64], o: &open::Opening<'_>, top: E) -> E {
    let live = &o.wire[..x.len()];
    o.zeta
        * o.zeta
        * (weighted(live, x) + o.rho * top - o.rho.pow(o.a.n) * weighted(live, y)
            + o.zeta * o.claim.value)
}

impl<'a> Cut<'a> {
    pub fn new(m: &'a Machine, a: &'a Plan, live: usize) -> Self {
        Self::create(m, a, live, None, 1)
    }
    /// Only the endpoint is authenticated publicly. Use a distinct header,
    /// no intermediate index, and MSB-first binary encoding for the digest.
    pub fn endpoint(m: &'a Machine, a: &'a Plan, live: usize, rounds: usize) -> Self {
        assert!(live >= 8);
        Self::create(m, a, live, Some(Stretch::chain(rounds)), 1)
    }
    /// As endpoint, but every live coordinate is a nibble in 0..=15. The
    /// endpoint is encoded two nibbles per byte, high nibble first, so a
    /// byte string has exactly one decoding. The verifier rejects any
    /// public coordinate above 15. The installed header has a separate
    /// version binding the alphabet, besides the circuit and live width.
    pub fn endpoint_nibbles(m: &'a Machine, a: &'a Plan, live: usize, rounds: usize) -> Self {
        assert!(live >= 8);
        Self::create(m, a, live, Some(Stretch::chain(rounds)), 15)
    }
    /// The endpoint proof with z = bits of proof-of-work grinding before
    /// every block, fold and position challenge instead of a seed chain.
    /// The header has its own version and binds z.
    pub fn grinding(m: &'a Machine, a: &'a Plan, live: usize, bits: u32) -> Self {
        assert!(live >= 8);
        Self::create(m, a, live, Some(Stretch::grind(bits)), 1)
    }
    /// Grinding as in `grinding`, with nibble endpoints as in
    /// `endpoint_nibbles`. The grinding header binds z and the alphabet.
    pub fn grinding_nibbles(m: &'a Machine, a: &'a Plan, live: usize, bits: u32) -> Self {
        assert!(live >= 8);
        Self::create(m, a, live, Some(Stretch::grind(bits)), 15)
    }
    /// Statement header version 6: grinding with z = bits as in
    /// `grinding_nibbles` (symbol 15) or `grinding` (symbol 1), the given
    /// node rule for every packed tree (short tags or full 32-byte
    /// digests), and raw tree identifiers 2^40 (1 + lg n) + s that depend
    /// on the span start s. Proofs and checks take s explicitly.
    pub fn version6(
        m: &'a Machine,
        a: &'a Plan,
        live: usize,
        bits: u32,
        rule: auth::Rule,
        symbol: u64,
    ) -> Self {
        assert!(live >= 8 && live.is_power_of_two() && (symbol == 1 || symbol == 15));
        let terminal = Stretch::grind(bits);
        let mut sel = a.clone();
        sel.g = live;
        Self {
            inst: Installed::setup_v6(m, a, live, terminal, symbol + 1, rule.word()),
            terminal: Some(terminal),
            cached: false,
            chunk: 0,
            groups: None,
            sel,
            symbol,
            v6: Some(rule),
            bounded: false,
        }
    }
    /// Node rule and raw identifier of the certificate for span start s.
    pub fn trees(&self, s: Option<u64>) -> open::Trees {
        match (self.v6, s) {
            (Some(rule), Some(s)) => open::Trees {
                rule,
                raw_id: open::Trees::span_id(self.inst.a.n, s as usize),
            },
            (None, None) => open::Trees::default(),
            _ => panic!("version 6 certificates, and only these, bind a span start"),
        }
    }
    /// The installed plan.
    pub fn plan(&self) -> &Plan {
        self.inst.a
    }
    /// Live width of the endpoint.
    pub fn live(&self) -> usize {
        self.sel.g
    }
    /// Retain code trees through their position draws, saving a second
    /// sweep. This private optimization has no effect on proof bytes.
    pub fn with_cache(mut self) -> Self {
        self.cached = true;
        self
    }
    /// Opt-in bounded-step provers (bounded.rs): every unit of work is
    /// charged ticks in proportion to its measured cost, and heavy kernels
    /// yield between bounded chunks, so that a fixed tick budget per poll
    /// is also a roughly fixed amount of work per poll. Same messages,
    /// challenges and bytes; the job's tick count is bounded_ticks or
    /// bounded_replay_ticks instead of ticks or replay_ticks.
    pub fn with_bounded(mut self) -> Self {
        self.bounded = true;
        self
    }
    /// Whether with_bounded was selected.
    pub fn is_bounded(&self) -> bool {
        self.bounded
    }
    fn create(
        m: &'a Machine,
        a: &'a Plan,
        live: usize,
        terminal: Option<Stretch>,
        symbol: u64,
    ) -> Self {
        assert!(live.is_power_of_two());
        assert!(symbol == 1 || (symbol == 15 && terminal.is_some()));
        let mut sel = a.clone();
        sel.g = live;
        Self {
            inst: Installed::setup_symbols(m, a, Some(live), terminal, symbol + 1),
            terminal,
            cached: false,
            chunk: 0,
            groups: None,
            sel,
            symbol,
            v6: None,
            bounded: false,
        }
    }
    // Bits per live coordinate in the endpoint encoding.
    fn symbol_bits(&self) -> usize {
        self.symbol.count_ones() as usize
    }

    pub fn certificate_bytes(&self) -> usize {
        if self.terminal.is_some() {
            self.inst.body_bytes() + self.sel.g * self.symbol_bits() / 8
        } else {
            self.inst.certificate_for(&self.sel)
        }
    }

    fn no_index() -> Boundary {
        Boundary {
            time: vec![],
            theta: E::ZERO,
            value: E::ZERO,
        }
    }
    fn encode(&self, y: &[u64]) -> Vec<u8> {
        if self.terminal.is_none() {
            return words(y);
        }
        let bits = self.symbol_bits();
        assert!(y.iter().all(|&v| v <= self.symbol));
        y.chunks_exact(8 / bits)
            .map(|b| b.iter().fold(0, |x, &v| (x << bits) | v as u8))
            .collect()
    }
    fn coins(&self, s: Option<u64>, x: &[u64], y: &[u64]) -> Coins {
        let pad = |v: &[u64]| {
            let mut p = vec![0; self.inst.a.g];
            p[..self.sel.g].copy_from_slice(v);
            p
        };
        match s {
            None => self.inst.coins(&pad(x), &pad(y)),
            Some(s) => self.inst.coins_at(s, &pad(x), &pad(y)),
        }
    }

    // The forward pass and openings have smaller weights on shallow
    // circuits. A reverse layer across the entire span costs n ticks.
    fn weights(&self) -> (usize, usize, usize) {
        let depth = self.inst.m.depth();
        (depth.div_ceil(4), depth.div_ceil(16), depth.div_ceil(12))
    }
    pub fn ticks(&self) -> usize {
        let (forward, commit, finish) = self.weights();
        self.inst.a.n * (forward + commit + self.inst.m.depth() + finish)
    }
    /// Ticks of the bounded-step cached proof (with_bounded, with_cache):
    /// every unit of work weighted by its cost (bounded.rs). The proof is
    /// prove_paced's, byte for byte.
    pub fn bounded_ticks(&self) -> usize {
        assert!(self.bounded && self.cached, "bounded_ticks needs with_bounded and with_cache");
        crate::bounded::CachedCosts::new(self.inst.m, self.inst.a).total(self.inst.m, self.inst.a)
    }
    /// Prove a completed span in exactly self.ticks() ticks.
    /// The lift returns a full row beginning with the input and the next
    /// live state. When the depth exceeds 32, every hidden width must be
    /// divisible by 16 and the hidden cells must fit the signed range
    /// -8 through 7. The committed row itself always uses full field cells.
    pub async fn prove_paced(
        &self,
        x: &[u64],
        expected: &[u64],
        clock: &mut Pace,
        lift: impl FnMut(&[u64]) -> (Vec<u64>, Vec<u64>),
    ) -> Vec<u8> {
        self.prove_inner(None, x, expected, clock, lift).await
    }
    /// As prove_paced, for a version 6 certificate of the span (s, s + n].
    pub async fn prove_paced_at(
        &self,
        s: u64,
        x: &[u64],
        expected: &[u64],
        clock: &mut Pace,
        lift: impl FnMut(&[u64]) -> (Vec<u64>, Vec<u64>),
    ) -> Vec<u8> {
        self.prove_inner(Some(s), x, expected, clock, lift).await
    }
    async fn prove_inner(
        &self,
        s: Option<u64>,
        x: &[u64],
        expected: &[u64],
        clock: &mut Pace,
        mut lift: impl FnMut(&[u64]) -> (Vec<u64>, Vec<u64>),
    ) -> Vec<u8> {
        if self.bounded && self.cached && self.terminal.is_some() {
            return self.prove_bounded(s, x, expected, clock, lift).await;
        }
        let (a, m, live) = (self.inst.a, self.inst.m, self.sel.g);
        let trees = self.trees(s);
        assert_eq!(x.len(), live);
        let (forward, commit, finish) = self.weights();
        let mut starts = Vec::new();
        let mut trace = vec![vec![]; m.depth()];
        trace[0].reserve_exact(a.g * a.n);
        let mut state = x.to_vec();
        for t in 0..a.n {
            clock.charge(forward).await;
            assert!(state.iter().all(|&u| u <= self.symbol));
            if self.terminal.is_none() {
                starts.extend_from_slice(&state);
            }
            let (row, next) = lift(&state);
            assert_eq!(row.len(), a.g);
            assert_eq!(&row[..live], &state);
            assert!(row[live..].iter().all(|&u| u < MOD));
            assert_eq!(next.len(), live);
            m.cut_starts(&mut trace, &row, t);
            state = next;
        }
        assert_eq!(state, expected);
        assert!(expected.iter().all(|&u| u <= self.symbol));
        let mut coins = self.coins(s, x, expected);
        let (claim, index) = if self.terminal.is_some() {
            (Self::no_index(), vec![])
        } else {
            auth::prepare(&self.sel, &starts, &mut coins)
        };
        drop(starts);
        let mut dst = self.encode(expected);
        let ticks = commit * a.n;
        let (root, saved) = if self.cached {
            let mut tree = open::CachedCommit::with_trees(a, trees);
            let groups = a.b.div_ceil(4);
            for i in 1..=groups {
                clock
                    .charge(ticks * i / groups - ticks * (i - 1) / groups)
                    .await;
                tree.advance(a, &trace[0], a.b / groups);
            }
            (tree.root(), Some(tree))
        } else {
            let mut tree = open::CommitWith::new(a, trees);
            for i in 1..=a.b {
                clock.charge(ticks * i / a.b - ticks * (i - 1) / a.b).await;
                tree.advance(a, &trace[0], 1);
            }
            (tree.finish(), None)
        };
        dst.extend(root);
        coins.bind(1, &root);
        let wire = geom(coins.scalar(0), a.g);
        let rho = coins.scalar(1);
        let red = local::reduce_paced(
            m, a.n, &mut trace, true, expected, &wire, rho, &mut coins, &mut dst, clock,
        )
        .await;
        let zeta = red.last;
        let o = open::Opening {
            a,
            prev: &red.prev,
            wire: &wire,
            rho,
            zeta,
            claim: &claim,
        };
        let target = red.h
            + part(x, expected, &o, red.top)
            + zeta * zeta * rho * rho.sum_pow(a.n) * red.bias;
        let mut job =
            open::Pending::with_live(&o, &red.out, target, coins, Some(live)).with_trees(trees);
        job.terminal(a, self.terminal.unwrap_or(Stretch::chain(1)), saved);
        // Split the final opening while avoiding repeated large summaries
        // for tiny batches of blocks.
        let units = job.remaining();
        let batches = finish.min(8);
        for i in 1..=batches {
            let ticks = finish * a.n;
            clock
                .charge(ticks * i / batches - ticks * (i - 1) / batches)
                .await;
            job.advance(
                a,
                &trace[0],
                units * i / batches - units * (i - 1) / batches,
            );
        }
        dst.extend(job.finish().1);
        if self.terminal.is_none() {
            dst.extend(auth::disclose(&self.sel, &index, a.n - 1));
        }
        assert_eq!(dst.len(), self.certificate_bytes());
        dst
    }
    // prove_inner with with_cache and a fixed endpoint, for the bounded-step
    // prover (with_bounded): the same messages in the same order, byte for
    // byte, with every unit of work charged its cost (bounded.rs) and the
    // commitment, the layer reductions and the opening run in bounded
    // chunks: one coset, one chunk of rows, one opening unit at a time.
    async fn prove_bounded(
        &self,
        s: Option<u64>,
        x: &[u64],
        expected: &[u64],
        clock: &mut Pace,
        mut lift: impl FnMut(&[u64]) -> (Vec<u64>, Vec<u64>),
    ) -> Vec<u8> {
        let (a, m, live) = (self.inst.a, self.inst.m, self.sel.g);
        let charged = clock.charged();
        let mut costs = crate::bounded::CachedCosts::new(m, a);
        // Chunks of about a quarter of an update (25 polls).
        costs.rows = clock.budget().saturating_mul(25).max(1);
        costs.wire.rows = costs.rows;
        let tr = crate::bounded::Trace::new();
        let trees = self.trees(s);
        assert_eq!(x.len(), live);
        let mut trace = vec![vec![]; m.depth()];
        trace[0].reserve_exact(a.g * a.n);
        let mut state = x.to_vec();
        let timer = tr.start();
        for t in 0..a.n {
            clock.charge(costs.forward).await;
            assert!(state.iter().all(|&u| u <= self.symbol));
            let (row, next) = lift(&state);
            assert_eq!(row.len(), a.g);
            assert_eq!(&row[..live], &state);
            assert!(row[live..].iter().all(|&u| u < MOD));
            assert_eq!(next.len(), live);
            m.cut_starts(&mut trace, &row, t);
            state = next;
        }
        tr.add("forward row", timer, costs.forward * a.n);
        assert_eq!(state, expected);
        assert!(expected.iter().all(|&u| u <= self.symbol));
        let mut coins = self.coins(s, x, expected);
        let mut dst = self.encode(expected);
        let timer = tr.start();
        let mut tree = open::CachedCommit::with_trees(a, trees);
        // A coset larger than a chunk: its transform in groups of lanes
        // (raw blocks), then its hashing; the same payload either way.
        let h = a.n * a.g / a.l;
        let group = (costs.rows / costs.lane.max(1)).clamp(1, h);
        for slot in 0..a.b {
            if costs.coset <= costs.rows || group == h {
                clock.charge(costs.coset).await;
                tree.advance(a, &trace[0], 1);
                continue;
            }
            let mut words = vec![0u64; a.l * h];
            for j0 in (0..h).step_by(group) {
                let j1 = (j0 + group).min(h);
                clock.charge(costs.lane * (j1 - j0)).await;
                open::CachedCommit::coset_lanes(a, &trace[0], slot, j0, j1, &mut words);
            }
            clock.charge(costs.coset - costs.lane * h).await;
            tree.push_words(&words);
        }
        tr.add("raw coset", timer, costs.coset * a.b);
        let root = tree.root();
        dst.extend(root);
        coins.bind(1, &root);
        let wire = geom(coins.scalar(0), a.g);
        let rho = coins.scalar(1);
        let red = local::reduce_bounded(
            m, a.n, &mut trace, expected, &wire, rho, &mut coins, &mut dst, clock, &costs, &tr,
        )
        .await;
        let zeta = red.last;
        let claim = Self::no_index();
        let o = open::Opening {
            a,
            prev: &red.prev,
            wire: &wire,
            rho,
            zeta,
            claim: &claim,
        };
        let target = red.h
            + part(x, expected, &o, red.top)
            + zeta * zeta * rho * rho.sum_pow(a.n) * red.bias;
        let mut job =
            open::Pending::with_live(&o, &red.out, target, coins, Some(live)).with_trees(trees);
        job.terminal(a, self.terminal.unwrap(), Some(tree));
        let mut first = true;
        while job.remaining() > 0 {
            // Runs of units of one phase, of about costs.rows ticks.
            let (unit, level, left) = job.next_unit(a);
            let one = costs.units(unit, level, 1, false, false);
            let k = (costs.rows / one.max(1)).clamp(1, left);
            let ticks = costs.units(unit, level, k, first, k == left);
            first = false;
            let timer = tr.start();
            clock.charge(ticks).await;
            job.advance(a, &trace[0], k);
            tr.add(&format!("open {unit:?} {level}"), timer, ticks);
        }
        dst.extend(job.finish().1);
        assert_eq!(dst.len(), self.certificate_bytes());
        // Every tick of the cost model was charged, and no more.
        assert_eq!(clock.charged() - charged, costs.total(m, a), "bounded cost model");
        dst
    }
    pub fn verify(&self, x: &[u64], y: &[u64], proof: &[u8]) -> Res<()> {
        self.check(None, x, y, proof, &mut vec![])
    }
    /// As verify, for a version 6 certificate of the span (s, s + n].
    pub fn verify_at(&self, s: u64, x: &[u64], y: &[u64], proof: &[u8]) -> Res<()> {
        self.check(Some(s), x, y, proof, &mut vec![])
    }
    /// Verify and return the byte offset of every proof-of-work nonce
    /// in the proof, in verification order (empty without grinding).
    pub fn nonce_offsets(&self, x: &[u64], y: &[u64], proof: &[u8]) -> Res<Vec<usize>> {
        let mut marks = vec![];
        self.check(None, x, y, proof, &mut marks)?;
        Ok(marks)
    }
    /// As nonce_offsets, for a version 6 certificate.
    pub fn nonce_offsets_at(&self, s: u64, x: &[u64], y: &[u64], proof: &[u8]) -> Res<Vec<usize>> {
        let mut marks = vec![];
        self.check(Some(s), x, y, proof, &mut marks)?;
        Ok(marks)
    }
    fn check(
        &self,
        s: Option<u64>,
        x: &[u64],
        y: &[u64],
        proof: &[u8],
        marks: &mut Vec<usize>,
    ) -> Res<()> {
        if self.v6.is_some() != s.is_some() || s.is_some_and(|s| s >= 1 << 40) {
            return Err("cut statement");
        }
        let trees = self.trees(s);
        let (a, m, live) = (self.inst.a, self.inst.m, self.sel.g);
        if x.len() != live
            || y.len() != live
            || x.iter().chain(y).any(|&v| v > self.symbol)
            || proof.len() != self.certificate_bytes()
        {
            return Err("cut statement");
        }
        let path_len = if self.terminal.is_some() {
            0
        } else {
            auth::visible(&self.sel)
        };
        let (common, path) = proof.split_at(proof.len() - path_len);
        let mut src = Reader::new(common);
        let encoded = self.encode(y);
        if src.take(encoded.len())? != encoded {
            return Err("cut endpoint");
        }
        let mut coins = self.coins(s, x, y);
        let claim = if self.terminal.is_some() {
            Self::no_index()
        } else {
            let (claim, anchor) = auth::recover(&self.sel, path, a.n - 1, &mut coins)?;
            if anchor.iter().any(|&v| v > 1) {
                return Err("cut index");
            }
            claim
        };
        let root = src.hash()?;
        coins.bind(1, &root);
        let alpha = coins.scalar(0);
        let rho = coins.scalar(1);
        let wire = geom(alpha, a.g);
        let (top, rows, prev, zeta) = local::read_rows(m, a.n, rho, &mut coins, &mut src)?;
        let o = open::Opening {
            a,
            prev: &prev,
            wire: &wire,
            rho,
            zeta,
            claim: &claim,
        };
        let (v, t, p) = open::verify_cut(
            &o,
            root,
            &mut coins,
            &mut src,
            live,
            self.terminal.unwrap_or(Stretch::chain(1)),
            marks,
            trees,
        )?;
        if src.left() != 0 {
            return Err("cut trailing bytes");
        }
        Record {
            alpha,
            top,
            rows,
            r0: v + t * part(x, y, &o, top),
            r1: t,
            r2: t * zeta * zeta * rho * rho.sum_pow(a.n),
            p,
        }
        .check(m)
    }
}

#[cfg(test)]
mod nibbles;
#[cfg(test)]
mod shared_tests;
#[cfg(test)]
mod tests;
