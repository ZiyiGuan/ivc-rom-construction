//! Fronts, solo openings and the shared proximity test of version 6
//! certificates. A front is everything a certificate contains up to its
//! last batching scalar: end state, raw root and layer messages. Its bytes
//! never depend on the opening that follows, so the same front is presented
//! alone (with its own opening) or with others (with one joint opening).
use super::*;
use super::replay::Rows;
use crate::open::shared::{Layout, SharedPlan, SharedTree};

/// A finished front on the prover side, with what its opening needs.
pub struct Front {
    pub bytes: Vec<u8>,
    s: u64,
    coins: Coins,
    #[allow(dead_code)]
    root: Hash,
    prev: Vec<E>,
    wire: Vec<E>,
    rho: E,
    zeta: E,
    out: Vec<E>,
    target: E,
    starts: Vec<u64>,
    cache: open::CachedCommit,
}

/// A front kept for a later shared test: its record and the tag array of
/// its raw tree (leaf payloads dropped). The committed rows are not kept;
/// the shared prover receives them again, regenerated from the start state.
/// The replayed (low-memory) prover keeps the record alone (cache None) and
/// regenerates the whole raw tree in the shared test.
pub struct Kept {
    s: u64,
    sigma: Hash,
    prev: Vec<E>,
    wire: Vec<E>,
    rho: E,
    zeta: E,
    out: Vec<E>,
    target: E,
    cache: Option<open::AnyCache>,
}
impl Kept {
    /// Bytes of the kept tag array (0 for a record of the replayed prover).
    pub fn tag_bytes(&self) -> usize {
        self.cache.as_ref().map_or(0, |c| c.tag_bytes())
    }
    /// Bytes retained in all.
    pub fn retained(&self) -> usize {
        self.cache.as_ref().map_or(0, |c| c.retained())
            + EXT_BYTES * (self.prev.len() + self.wire.len() + self.out.len())
    }
}

/// What the verifier has read from one front.
pub struct FrontView {
    pub s: u64,
    x: Vec<u64>,
    y: Vec<u64>,
    root: Hash,
    alpha: E,
    rho: E,
    wire: Vec<E>,
    top: E,
    rows: Vec<Row>,
    prev: Vec<E>,
    zeta: E,
    coins: Coins,
}

/// One certificate of a shared test on the prover side.
pub enum SharedMember<'c, 'a> {
    /// The arrival job's own certificate, with its full cached raw tree.
    Arrival {
        cut: &'c Cut<'a>,
        front: Front,
        keep: bool,
    },
    /// An older certificate kept by its tags, with its committed rows.
    Older {
        cut: &'c Cut<'a>,
        kept: Kept,
        starts: Vec<u64>,
        keep: bool,
    },
}

impl Cut<'_> {
    /// Bytes of a front: encoded end state, raw root, layer messages.
    pub fn front_bytes(&self) -> usize {
        let (a, m) = (self.inst.a, self.inst.m);
        let layers: usize = m
            .layers
            .iter()
            .map(|l| 2 * lg(l.input) + 2 * lg(a.n) + 1)
            .sum();
        self.sel.g * self.symbol_bits() / 8 + 32 + EXT_BYTES * (1 + layers)
    }
    /// Bytes of the solo opening that follows the front.
    pub fn solo_bytes(&self) -> usize {
        self.certificate_bytes() - self.front_bytes()
    }
    /// Ticks of the final opening phase of prove_paced.
    pub fn finish_ticks(&self) -> usize {
        self.inst.a.n * self.weights().2
    }
    /// Charge the final opening phase at once: a job without a solo
    /// opening does its remaining work in the poll that completes it.
    pub async fn charge_finish(&self, clock: &mut Pace) {
        clock.charge(self.finish_ticks()).await
    }

    /// The front of a version 6 certificate of the span (s, s + n], paced
    /// exactly as prove_paced up to its opening. Needs the cached prover.
    pub async fn front_paced(
        &self,
        s: u64,
        x: &[u64],
        expected: &[u64],
        clock: &mut Pace,
        mut lift: impl FnMut(&[u64]) -> (Vec<u64>, Vec<u64>),
    ) -> Front {
        let (a, m, live) = (self.inst.a, self.inst.m, self.sel.g);
        assert!(self.v6.is_some() && self.cached && self.terminal.is_some());
        let trees = self.trees(Some(s));
        assert_eq!(x.len(), live);
        let (forward, commit, _) = self.weights();
        let mut trace = vec![vec![]; m.depth()];
        trace[0].reserve_exact(a.g * a.n);
        let mut state = x.to_vec();
        for t in 0..a.n {
            clock.charge(forward).await;
            assert!(state.iter().all(|&u| u <= self.symbol));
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
        let mut coins = self.coins(Some(s), x, expected);
        let mut dst = self.encode(expected);
        let ticks = commit * a.n;
        let mut tree = open::CachedCommit::with_trees(a, trees);
        let groups = a.b.div_ceil(4);
        for i in 1..=groups {
            clock
                .charge(ticks * i / groups - ticks * (i - 1) / groups)
                .await;
            tree.advance(a, &trace[0], a.b / groups);
        }
        let root = tree.root();
        dst.extend(root);
        coins.bind(1, &root);
        let wire = geom(coins.scalar(0), a.g);
        let rho = coins.scalar(1);
        let red = local::reduce_paced(
            m, a.n, &mut trace, true, expected, &wire, rho, &mut coins, &mut dst, clock,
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
        assert_eq!(dst.len(), self.front_bytes());
        let starts = std::mem::take(&mut trace[0]);
        Front {
            bytes: dst,
            s,
            coins,
            root,
            prev: red.prev,
            wire,
            rho,
            zeta,
            out: red.out,
            target,
            starts,
            cache: tree,
        }
    }

    /// The solo opening after a front, paced as the end of prove_paced.
    /// With keep, also return the front's record and the raw tree's tags.
    pub async fn solo_paced(
        &self,
        front: Front,
        clock: &mut Pace,
        keep: bool,
    ) -> (Vec<u8>, Option<Kept>) {
        let (a, live) = (self.inst.a, self.sel.g);
        let (_, _, finish) = self.weights();
        let trees = self.trees(Some(front.s));
        let claim = Self::no_index();
        let o = open::Opening {
            a,
            prev: &front.prev,
            wire: &front.wire,
            rho: front.rho,
            zeta: front.zeta,
            claim: &claim,
        };
        let sigma = front.coins.state;
        let mut job = open::Pending::with_live(&o, &front.out, front.target, front.coins, Some(live))
            .with_trees(trees);
        job.terminal(a, self.terminal.unwrap(), Some(front.cache));
        if keep {
            job.keep_raw();
        }
        let units = job.remaining();
        let batches = finish.min(8);
        for i in 1..=batches {
            let ticks = finish * a.n;
            clock
                .charge(ticks * i / batches - ticks * (i - 1) / batches)
                .await;
            job.advance(
                a,
                &front.starts,
                units * i / batches - units * (i - 1) / batches,
            );
        }
        let (_, opening, mut kept) = job.finish_kept();
        assert_eq!(opening.len(), self.solo_bytes());
        let kept = kept.pop().flatten().map(|cache| Kept {
            s: front.s,
            sigma,
            prev: front.prev,
            wire: front.wire,
            rho: front.rho,
            zeta: front.zeta,
            out: front.out,
            target: front.target,
            cache: Some(cache),
        });
        assert_eq!(kept.is_some(), keep);
        (opening, kept)
    }

    /// Keep a front without any opening (its tags, its record).
    pub fn keep(&self, front: Front) -> Kept {
        let mut cache = front.cache.0;
        cache.drop_payloads();
        Kept {
            s: front.s,
            sigma: front.coins.state,
            prev: front.prev,
            wire: front.wire,
            rho: front.rho,
            zeta: front.zeta,
            out: front.out,
            target: front.target,
            cache: Some(cache),
        }
    }

    /// Read and check one front of the span (s, s + n] from x to y.
    pub fn read_front(&self, s: u64, x: &[u64], y: &[u64], front: &[u8]) -> Res<FrontView> {
        let (a, m, live) = (self.inst.a, self.inst.m, self.sel.g);
        if self.v6.is_none()
            || s >= 1 << 40
            || x.len() != live
            || y.len() != live
            || x.iter().chain(y).any(|&v| v > self.symbol)
            || front.len() != self.front_bytes()
        {
            return Err("cut statement");
        }
        let mut src = Reader::new(front);
        let encoded = self.encode(y);
        if src.take(encoded.len())? != encoded {
            return Err("cut endpoint");
        }
        let mut coins = self.coins(Some(s), x, y);
        let root = src.hash()?;
        coins.bind(1, &root);
        let alpha = coins.scalar(0);
        let rho = coins.scalar(1);
        let wire = geom(alpha, a.g);
        let (top, rows, prev, zeta) = local::read_rows(m, a.n, rho, &mut coins, &mut src)?;
        if src.left() != 0 {
            return Err("front trailing bytes");
        }
        Ok(FrontView {
            s,
            x: x.to_vec(),
            y: y.to_vec(),
            root,
            alpha,
            rho,
            wire,
            top,
            rows,
            prev,
            zeta,
            coins,
        })
    }

    /// Check the solo opening that follows a front (the rest of `verify`).
    pub fn check_solo(&self, v: FrontView, opening: &[u8], marks: &mut Vec<usize>) -> Res<()> {
        let (a, m, live) = (self.inst.a, self.inst.m, self.sel.g);
        if opening.len() != self.solo_bytes() {
            return Err("solo opening length");
        }
        let trees = self.trees(Some(v.s));
        let claim = Self::no_index();
        let o = open::Opening {
            a,
            prev: &v.prev,
            wire: &v.wire,
            rho: v.rho,
            zeta: v.zeta,
            claim: &claim,
        };
        let mut coins = v.coins;
        let mut src = Reader::new(opening);
        let (r, t, p) = open::verify_cut(
            &o,
            v.root,
            &mut coins,
            &mut src,
            live,
            self.terminal.unwrap(),
            marks,
            trees,
        )?;
        if src.left() != 0 {
            return Err("cut trailing bytes");
        }
        Record {
            alpha: v.alpha,
            top: v.top,
            rows: v.rows,
            r0: r + t * part(&v.x, &v.y, &o, v.top),
            r1: t,
            r2: t * v.zeta * v.zeta * v.rho * v.rho.sum_pow(a.n),
            p,
        }
        .check(m)
    }
}

fn layout_of(plan: &SharedPlan, cuts: &[&Cut<'_>]) -> Layout {
    let blocks: Vec<_> = cuts
        .iter()
        .map(|c| {
            let a = c.inst.a;
            assert_eq!((a.l, a.b, a.u), (plan.l, plan.b, plan.u), "common raw code");
            a.n * a.g / plan.l
        })
        .collect();
    Layout::interleaved(&blocks)
}

/// The joint opening of a cover, produced in one go.
/// Members come in cover order; every older member brings its committed
/// rows, from which its sampled raw leaves are recomputed. Returns the
/// opening bytes and, in cover order, the members kept for later tests.
pub fn shared_prove(plan: &SharedPlan, members: Vec<SharedMember<'_, '_>>) -> (Vec<u8>, Vec<Option<Kept>>) {
    assert!(members.len() >= 2);
    struct Part {
        s: u64,
        sigma: Hash,
        prev: Vec<E>,
        wire: Vec<E>,
        rho: E,
        zeta: E,
        out: Vec<E>,
        target: E,
        starts: Vec<u64>,
        cache: open::AnyCache,
        full: bool,
        keep: bool,
    }
    let mut cuts = Vec::new();
    let mut parts = Vec::new();
    for m in members {
        match m {
            SharedMember::Arrival { cut, front, keep } => {
                cuts.push(cut);
                parts.push(Part {
                    s: front.s,
                    sigma: front.coins.state,
                    prev: front.prev,
                    wire: front.wire,
                    rho: front.rho,
                    zeta: front.zeta,
                    out: front.out,
                    target: front.target,
                    starts: front.starts,
                    cache: front.cache.0,
                    full: true,
                    keep,
                });
            }
            SharedMember::Older {
                cut,
                kept,
                starts,
                keep,
            } => {
                cuts.push(cut);
                parts.push(Part {
                    s: kept.s,
                    sigma: kept.sigma,
                    prev: kept.prev,
                    wire: kept.wire,
                    rho: kept.rho,
                    zeta: kept.zeta,
                    out: kept.out,
                    target: kept.target,
                    starts,
                    cache: kept.cache.expect("a front kept by its tags (cached prover)"),
                    full: false,
                    keep,
                });
            }
        }
    }
    let layout = layout_of(plan, &cuts);
    let g = cuts[0].inst.a.g;
    let spans: Vec<_> = parts
        .iter()
        .zip(&cuts)
        .map(|(p, c)| (p.s, c.inst.a.n))
        .collect();
    let sigmas: Vec<_> = parts.iter().map(|p| p.sigma).collect();
    let (coins, eta) = plan.begin(&spans, g, &layout, &sigmas);
    let claim = Cut::no_index();
    // Split each part into what the openings borrow and what moves on.
    let mut records = Vec::new();
    let mut owned = Vec::new();
    for p in parts {
        records.push((p.s, p.sigma, p.prev, p.wire, p.rho, p.zeta, p.out, p.target));
        owned.push((p.starts, p.cache, p.full, p.keep));
    }
    let members: Vec<_> = records
        .iter()
        .zip(owned)
        .zip(&cuts)
        .map(|((r, (starts, cache, full, keep)), cut)| {
            assert_eq!(cut.trees(Some(r.0)).rule, plan.rule);
            open::shared::Member {
                o: open::Opening {
                    a: cut.inst.a,
                    prev: &r.2,
                    wire: &r.3,
                    rho: r.4,
                    zeta: r.5,
                    claim: &claim,
                },
                out: &r.6,
                live: cut.sel.g,
                target: r.7,
                starts,
                cache,
                full,
                keep,
            }
        })
        .collect();
    let (_, bytes, kept) = open::shared::prove(plan, &layout, coins, eta, members);
    assert_eq!(bytes.len(), plan.opening_bytes(&layout));
    let kept = kept
        .into_iter()
        .zip(records)
        .map(|(cache, r)| {
            cache.map(|cache| Kept {
                s: r.0,
                sigma: r.1,
                prev: r.2,
                wire: r.3,
                rho: r.4,
                zeta: r.5,
                out: r.6,
                target: r.7,
                cache: Some(cache),
            })
        })
        .collect();
    (bytes, kept)
}

/// A lift that may run on several workers at once (the replayed prover).
pub type ReplayLift<'l> = &'l (dyn Fn(&[u64]) -> (Vec<u64>, Vec<u64>) + Sync);

impl Cut<'_> {
    /// Low-memory front of a version 6 certificate of the span (s, s + n]
    /// from the replayed prover (cut/replay.rs, with_replay_groups), and
    /// with `solo` its solo opening: the same bytes as front_paced and
    /// solo_paced. Neither the rows nor any tree is kept: the record that a
    /// later shared test needs is returned as a Kept without tags.
    #[allow(clippy::too_many_arguments)]
    pub async fn front_replayed(
        &self,
        s: u64,
        x: &[u64],
        expected: &[u64],
        stripes: usize,
        solo: bool,
        clock: &mut Pace,
        lift: ReplayLift<'_>,
    ) -> (Vec<u8>, Option<Vec<u8>>, Kept) {
        let (a, m, live) = (self.inst.a, self.inst.m, self.sel.g);
        assert!(self.v6.is_some() && self.terminal.is_some());
        assert!(x.len() == live && expected.len() == live && x.iter().all(|&v| v <= self.symbol));
        let _ticks = self.replay_ticks(stripes);
        let rows = Rows::new(a, x, expected, self.symbol, self.chunk, self.groups, lift, Some(lift));
        let trees = self.trees(Some(s));
        let mut coins = self.coins(Some(s), x, expected);
        let mut dst = self.encode(expected);
        let root = open::raw_replayed(&rows, stripes, &[], trees, clock).await.0;
        dst.extend(root);
        coins.bind(1, &root);
        let wire = geom(coins.scalar(0), a.g);
        let rho = coins.scalar(1);
        let red = local::reduce_replayed(m, &rows, &wire, rho, &mut coins, &mut dst, clock).await;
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
        assert_eq!(dst.len(), self.front_bytes());
        let sigma = coins.state;
        let opening = if solo {
            let mut job =
                open::Pending::with_live(&o, &red.out, target, coins, Some(live)).with_trees(trees);
            job.terminal(a, self.terminal.unwrap(), None);
            let bytes = job.finish_replayed(&rows, stripes, clock).await;
            assert_eq!(bytes.len(), self.solo_bytes());
            Some(bytes)
        } else {
            None
        };
        let kept = Kept {
            s,
            sigma,
            prev: red.prev,
            wire,
            rho,
            zeta,
            out: red.out,
            target,
            cache: None,
        };
        (dst, opening, kept)
    }
}

/// One certificate of a replayed shared test: its front's record and the
/// live states at both ends of its span, from which its rows and raw tree
/// are regenerated.
pub struct ReplayedMember<'c, 'a> {
    pub cut: &'c Cut<'a>,
    pub kept: Kept,
    pub start: Vec<u64>,
    pub end: Vec<u64>,
}

/// The joint opening of a cover by the replayed (low-memory) prover: the
/// same bytes as shared_prove, produced in one go. Every member's rows are
/// regenerated by `lift` (two scans for the block rounds and the mixed
/// row, then the raw sweeps of its tree at the shared positions); the
/// switch chain uses streaming trees. Returns the opening and every
/// member's record, in cover order.
pub fn shared_prove_replayed(
    plan: &SharedPlan,
    members: Vec<ReplayedMember<'_, '_>>,
    stripes: usize,
    lift: ReplayLift<'_>,
) -> (Vec<u8>, Vec<Kept>) {
    assert!(members.len() >= 2);
    let cuts: Vec<&Cut<'_>> = members.iter().map(|m| m.cut).collect();
    let layout = layout_of(plan, &cuts);
    let g = cuts[0].inst.a.g;
    let spans: Vec<_> = members.iter().map(|m| (m.kept.s, m.cut.inst.a.n)).collect();
    let sigmas: Vec<_> = members.iter().map(|m| m.kept.sigma).collect();
    let (coins, eta) = plan.begin(&spans, g, &layout, &sigmas);
    let claim = Cut::no_index();
    let rows: Vec<_> = members
        .iter()
        .map(|m| {
            let c = m.cut;
            assert!(c.v6.is_some() && c.terminal.is_some());
            assert_eq!(c.trees(Some(m.kept.s)).rule, plan.rule);
            Rows::new(c.inst.a, &m.start, &m.end, c.symbol, c.chunk, c.groups, lift, Some(lift))
        })
        .collect();
    let replay: Vec<_> = members
        .iter()
        .zip(&rows)
        .map(|(m, r)| open::shared::ReplayMember {
            o: open::Opening {
                a: m.cut.inst.a,
                prev: &m.kept.prev,
                wire: &m.kept.wire,
                rho: m.kept.rho,
                zeta: m.kept.zeta,
                claim: &claim,
            },
            out: &m.kept.out,
            live: m.cut.sel.g,
            target: m.kept.target,
            trees: m.cut.trees(Some(m.kept.s)),
            rows: r,
        })
        .collect();
    let bytes = crate::pace::now(open::shared::prove_replayed(
        plan,
        &layout,
        coins,
        eta,
        &replay,
        stripes,
        &mut Pace::unlimited(),
    ));
    assert_eq!(bytes.len(), plan.opening_bytes(&layout));
    drop(replay);
    drop(rows);
    (bytes, members.into_iter().map(|m| m.kept).collect())
}

/// Bytes of the joint opening of these certificates.
pub fn shared_bytes(plan: &SharedPlan, cuts: &[&Cut<'_>]) -> usize {
    plan.opening_bytes(&layout_of(plan, cuts))
}

/// Check one joint opening after its k fronts: the joint transcript, the
/// shared chain, then each certificate's own contraction and record, the k
/// main wiring residuals summed with powers of eta and every zero-branch
/// residual separately.
pub fn shared_verify(
    plan: &SharedPlan,
    members: Vec<(&Cut<'_>, FrontView)>,
    opening: &[u8],
    marks: &mut Vec<usize>,
) -> Res<()> {
    if members.len() < 2 {
        return Err("shared cover");
    }
    let cuts: Vec<_> = members.iter().map(|(c, _)| *c).collect();
    for c in &cuts {
        let a = c.inst.a;
        if c.v6.map(|r| r.word()) != Some(plan.rule.word())
            || (a.l, a.b, a.u) != (plan.l, plan.b, plan.u)
            || a.g != cuts[0].inst.a.g
            || c.terminal != Some(Stretch::grind(plan.bits))
        {
            return Err("shared plan");
        }
    }
    let layout = layout_of(plan, &cuts);
    if opening.len() != plan.opening_bytes(&layout) {
        return Err("shared opening length");
    }
    let g = cuts[0].inst.a.g;
    let spans: Vec<_> = members.iter().map(|(c, v)| (v.s, c.inst.a.n)).collect();
    let sigmas: Vec<_> = members.iter().map(|(_, v)| v.coins.state).collect();
    let (mut coins, eta) = plan.begin(&spans, g, &layout, &sigmas);
    let trees: Vec<_> = members
        .iter()
        .enumerate()
        .map(|(i, (c, v))| SharedTree {
            id: c.trees(Some(v.s)).raw_id,
            root: v.root,
            slots: (0..layout.blocks[i]).map(|j| layout.slot(i, j)).collect(),
        })
        .collect();
    let mut src = Reader::new(opening);
    let open::Checks {
        c,
        t,
        mix,
        bits,
        end,
    } = open::shared::verify(plan, &layout, &trees, &mut coins, &mut src, marks)?;
    if src.left() != 0 {
        return Err("shared trailing bytes");
    }
    let claim = Cut::no_index();
    let mut records = Vec::with_capacity(members.len());
    let mut scale = E::ONE;
    for (i, (cut, v)) in members.into_iter().enumerate() {
        let (a, m) = (cut.inst.a, cut.inst.m);
        let o = open::Opening {
            a,
            prev: &v.prev,
            wire: &v.wire,
            rho: v.rho,
            zeta: v.zeta,
            claim: &claim,
        };
        let mix_i: Vec<_> = trees[i].slots.iter().map(|&s| mix[s]).collect();
        let (kappa, p) =
            open::contract_inner(&o, v.zeta * v.zeta, &mix_i, &bits, &end, Some(cut.sel.g));
        records.push((
            m,
            Record {
                alpha: v.alpha,
                top: v.top,
                rows: v.rows,
                r0: scale * (t * part(&v.x, &v.y, &o, v.top) - kappa)
                    + if i == 0 { c } else { E::ZERO },
                r1: scale * t,
                r2: scale * t * v.zeta * v.zeta * v.rho * v.rho.sum_pow(a.n),
                p: p.into_iter().map(|x| -(scale * x)).collect(),
            },
        ));
        scale *= eta;
    }
    combine(records)
}

/// The last step of a shared test: the records come already scaled by
/// eta^i. Every zero-branch residual of every certificate must vanish on
/// its own; only the k main wiring residuals are summed.
pub(crate) fn combine(records: Vec<(&Machine, Record)>) -> Res<()> {
    let mut main = E::ZERO;
    for (m, record) in records {
        let residuals = m.residuals(&record.raw(m));
        if residuals[1..].iter().any(|&r| r != E::ZERO) {
            return Err("shared zero-branch residual");
        }
        main += residuals[0];
    }
    if main != E::ZERO {
        return Err("shared wiring residual");
    }
    Ok(())
}
