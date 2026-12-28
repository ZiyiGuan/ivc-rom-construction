//! Bounded-step provers (Cut::with_bounded): tick weights proportional to
//! the measured cost of each unit of work, so that a job's fixed tick
//! budget per poll is also a roughly fixed amount of work per poll. A tick
//! is about one nanosecond of the development machine's time with four
//! workers (Apple M5): the weights below are its measured per-unit costs.
//! They change no message, challenge or byte: only how much work a poll
//! does. The ordinary provers keep their own tick counts (ticks,
//! replay_ticks) and are unchanged.
use crate::*;
use std::sync::Mutex;
use std::time::Instant;

/// Cost model of the replayed prover (prove_replayed_sync with groups):
/// ticks per unit of each pass.
#[derive(Clone, Debug)]
pub(crate) struct ReplayCosts {
    /// Per row of one raw coset-stripe sweep (root and opening sweeps).
    pub raw: usize,
    /// Per row of the top scalar scan.
    pub top: usize,
    /// Per row of pass p of layer k (grouped wire rounds).
    pub layer: Vec<Vec<usize>>,
    /// Per row of the block summary and of the mixed-row pass.
    pub summary: usize,
    pub mix: usize,
    /// Per switched coset at switch level i (root and opening sweeps).
    pub switch: Vec<usize>,
    /// Once per level: the evaluations and fold after a switched root.
    pub fold: Vec<usize>,
}

// Per-unit costs in instructions retired on the development machine (Apple
// M5, four workers), measured per section with IVC17_BOUNDED_TRACE on a
// job of 8,192 rows. A tick of the bounded replayed prover is one such
// instruction. Layer passes: per row, by layer (input widths 2,048 to
// 16,384) and by grouped pass (first, middle, last).
const RAW_ROW: usize = 277_000;
const TOP_ROW: usize = 276_000;
const LAYER_ROW: [[usize; 3]; 6] = [
    [1_087_000, 374_000, 262_000],
    [3_212_000, 1_762_000, 1_041_000],
    [5_566_000, 3_734_000, 2_032_000],
    [9_390_000, 5_732_000, 3_372_000],
    [12_681_000, 8_320_000, 5_883_000],
    [13_522_000, 9_405_000, 6_969_000],
];
const SUMMARY_ROW: usize = 363_000;
const MIX_ROW: usize = 284_000;
// Per extension coefficient of a switched coset (transform and hashing).
const SWITCH_POINT: usize = 1_300;

impl ReplayCosts {
    pub(crate) fn new(m: &Machine, a: &Plan, groups: ReplayGroups) -> Self {
        let layer = m
            .layers
            .iter()
            .enumerate()
            .map(|(k, l)| {
                let w = LAYER_ROW.get(k).copied().unwrap_or(LAYER_ROW[LAYER_ROW.len() - 1]);
                let passes = groups.passes(l.input);
                (0..passes)
                    .map(|p| w[if p == 0 { 0 } else if p + 1 == passes { 2 } else { 1 }])
                    .collect()
            })
            .collect();
        let (mut len, mut u) = (a.l, a.u);
        let (mut switch, mut fold) = (vec![], vec![]);
        for s in &a.layers {
            switch.push(SWITCH_POINT * len);
            // u evaluations of a length-len polynomial, the fold and its
            // nonce (C_EVAL and C_GRIND of the cached model).
            fold.push(C_EVAL * u * len + SWITCH_POINT * len + C_GRIND);
            len /= s.radix;
            u = s.u;
        }
        Self {
            raw: RAW_ROW,
            top: TOP_ROW,
            layer,
            summary: SUMMARY_ROW,
            mix: MIX_ROW,
            switch,
            fold,
        }
    }

    /// Every tick of a replayed proof with this many stripes.
    pub(crate) fn total(&self, a: &Plan, stripes: usize) -> usize {
        let n = a.n;
        let sweeps = 2 * a.b * stripes * n * self.raw;
        let layers: usize = self.layer.iter().flatten().map(|w| n * w).sum();
        let switches: usize = a
            .layers
            .iter()
            .zip(&self.switch)
            .map(|(s, w)| 2 * s.expansion * w)
            .sum();
        sweeps + n * (self.top + self.summary + self.mix) + layers + switches + self.fold.iter().sum::<usize>()
    }
}

/// Cost model of the cached prover (prove_paced with with_cache): ticks per
/// unit of every chunk it runs (bounded.rs).
#[derive(Clone, Debug)]
pub(crate) struct CachedCosts {
    /// Ticks per chunk: every pass over the rows and every run of opening
    /// units is split into chunks of about this many ticks (at least 16
    /// rows or one unit). The prover sets it to a quarter of an update
    /// (25 polls of its clock); it changes no tick total and no byte.
    pub rows: usize,
    /// Per row of the forward pass.
    pub forward: usize,
    /// Per raw coset of the commitment, and of it per lane of the
    /// transform (a coset larger than a chunk is computed in lane groups).
    pub coset: usize,
    pub lane: usize,
    /// Per row of the restore of layer k's input (index 0 unused).
    pub restore: Vec<usize>,
    /// Per row of the top claim.
    pub top: usize,
    pub wire: crate::local::WireCosts,
    /// Per row of each layer's time rounds and transition.
    pub time: usize,
    /// Per block of the block summary and of the mixed row; the weights
    /// (first summary unit), the block rounds (last one), start_level
    /// (last mix unit).
    pub summary: usize,
    pub mix: usize,
    pub weights: usize,
    pub blocks: usize,
    pub start: usize,
    /// Per coset of switched tree i; after its root (with the raw opening
    /// and the first fold at level 0); the cached opening before level i
    /// (with the fold of level i, if any); the final raw phase.
    pub switch: Vec<usize>,
    pub after: Vec<usize>,
    pub open: Vec<usize>,
    pub raw_open: usize,
}

// Calibration: per-unit costs in instructions retired on the development
// machine (Apple M5, four workers), measured per section with
// IVC17_BOUNDED_TRACE on jobs of 4,096 and 8,192 rows.
// A tick of the cached bounded prover is one such instruction.
const C_ROWS: usize = 1 << 30;
const C_FORWARD_ROW: usize = 47_000;
const C_COSET_POINT: usize = 280;
// Of which the transform of one lane (raw block) per point, the rest being
// the byte conversion and hashing of the coset's leaves.
const C_LANE_POINT: usize = 170;
// Per row, by layer: the evaluation of layers 0..k (k = 1, 2, 3), the
// unpack of the kept copy (k = 4) and the keeping restore (k = 5).
const C_RESTORE_ROW: [usize; 6] = [0, 803_000, 2_090_000, 3_708_000, 78_000, 10_868_000];
const C_TOP_ROW: usize = 65_000;
const C_WIRE: crate::local::WireCosts = crate::local::WireCosts {
    rows: C_ROWS,
    quad: 106,
    first: 125,
    block: 175,
    table: 90,
    round: 134,
    fold: 300,
};
const C_TIME_ROW: usize = 8_200;
const C_SUMMARY_POINT: usize = 455;
const C_MIX_POINT: usize = 257;
const C_WEIGHTS_POINT: usize = 0;
const C_SWITCH_POINT: usize = 1_500;
// Per evaluation point and coefficient of a fold's u evaluations.
const C_EVAL: usize = 640;
// One z = 20 proof-of-work search (2^20 attempts on average).
const C_GRIND: usize = 200_000_000;

impl CachedCosts {
    pub(crate) fn new(m: &Machine, a: &Plan) -> Self {
        let h = a.n * a.g / a.l;
        let restore = (0..m.layers.len())
            .map(|k| C_RESTORE_ROW.get(k).copied().unwrap_or(C_RESTORE_ROW[C_RESTORE_ROW.len() - 1]))
            .collect();
        let (mut len, mut u) = (a.l, a.u);
        let (mut switch, mut after, mut open) = (vec![], vec![], vec![0]);
        for (i, s) in a.layers.iter().enumerate() {
            switch.push(C_SWITCH_POINT * len);
            // The point value, the position nonce; at level 0 the raw tree's
            // opening and the first fold: u evaluations of length len, the
            // fold polynomial and the fold nonce.
            let fold = C_EVAL * u * len + C_SWITCH_POINT * len + C_GRIND;
            after.push(C_EVAL * len + C_GRIND + if i == 0 { fold + C_COSET_POINT * u * h } else { 0 });
            if i > 0 {
                open.push(fold);
            }
            len /= s.radix;
            u = s.u;
        }
        // The cached opening of the last switched tree (no fold).
        open.push(C_GRIND);
        let lg_h = h.trailing_zeros() as usize;
        Self {
            rows: C_ROWS,
            forward: C_FORWARD_ROW,
            coset: C_COSET_POINT * h * a.l,
            lane: C_LANE_POINT * a.l,
            restore,
            top: C_TOP_ROW,
            wire: C_WIRE,
            time: C_TIME_ROW,
            summary: C_SUMMARY_POINT * a.l,
            mix: C_MIX_POINT * a.l,
            weights: C_WEIGHTS_POINT * a.l,
            blocks: C_WEIGHTS_POINT * a.l + C_GRIND * lg_h,
            start: C_MIX_POINT * a.l,
            switch,
            after,
            open,
            raw_open: C_GRIND,
        }
    }

    /// Every tick of a bounded cached proof.
    pub(crate) fn total(&self, m: &Machine, a: &Plan) -> usize {
        let n = a.n;
        let h = n * a.g / a.l;
        let mut t = n * self.forward + a.b * self.coset;
        for (k, l) in m.layers.iter().enumerate() {
            if k > 0 {
                t += n * self.restore[k];
            }
            if k + 1 == m.layers.len() {
                t += n * self.top;
            }
            t += crate::local::wire_passes(n, l.input, &self.wire).iter().map(|p| p.1).sum::<usize>();
            t += n * self.time;
        }
        t += h * (self.summary + self.mix) + self.weights + self.blocks + self.start;
        for (i, s) in a.layers.iter().enumerate() {
            t += s.expansion * self.switch[i] + self.after[i];
        }
        t + self.open[1..].iter().sum::<usize>() + self.raw_open
    }

    /// Ticks of the next k units of a cached opening: k units of its
    /// phase, the opening's first unit if first, its phase's last if last.
    pub(crate) fn units(&self, unit: crate::open::Unit, level: usize, k: usize, first: bool, last: bool) -> usize {
        use crate::open::Unit::*;
        match unit {
            Summary => k * self.summary + if first { self.weights } else { 0 } + if last { self.blocks } else { 0 },
            Mix => k * self.mix + if last { self.start } else { 0 },
            SwitchRoot => k * self.switch[level] + if last { self.after[level] } else { 0 },
            Open => k * self.open[level],
            RawOpen => k * self.raw_open,
        }
    }

    /// Rows per chunk of a pass costing per_row ticks per row.
    pub(crate) fn chunk(&self, per_row: usize, n: usize) -> usize {
        (self.rows / per_row.max(1)).clamp(16, n.max(16))
    }
}

/// A process-wide instructions-retired counter, installed by a driver that
/// has one (reading one takes unsafe code, which this crate leaves to the
/// driver: its only unsafe code is the optional avx512 intrinsics of
/// simd/avx512.rs). Calibration only.
static COUNTER: std::sync::OnceLock<fn() -> Option<u64>> = std::sync::OnceLock::new();
pub fn set_work_counter(f: fn() -> Option<u64>) {
    let _ = COUNTER.set(f);
}
fn work() -> Option<u64> {
    COUNTER.get().and_then(|f| f())
}

/// Opt-in per-section timing of the bounded provers (IVC17_BOUNDED_TRACE):
/// elapsed time, instructions (if a counter is installed) and ticks of every
/// weighted section, summed by label and printed to stderr when the job
/// ends. Calibration only.
pub(crate) struct Trace {
    on: bool,
    sums: Mutex<Vec<(String, f64, u64, usize, usize)>>,
}
impl Trace {
    pub(crate) fn new() -> Self {
        Self {
            on: std::env::var_os("IVC17_BOUNDED_TRACE").is_some(),
            sums: Mutex::new(vec![]),
        }
    }
    pub(crate) fn start(&self) -> Option<(Instant, u64)> {
        self.on.then(|| (Instant::now(), work().unwrap_or(0)))
    }
    pub(crate) fn add(&self, label: &str, start: Option<(Instant, u64)>, ticks: usize) {
        let Some((t, w)) = start else { return };
        let secs = t.elapsed().as_secs_f64();
        let ins = work().unwrap_or(0).saturating_sub(w);
        let mut s = self.sums.lock().unwrap();
        match s.iter_mut().find(|e| e.0 == label) {
            Some(e) => {
                e.1 += secs;
                e.2 += ins;
                e.3 += ticks;
                e.4 += 1;
            }
            None => s.push((label.to_string(), secs, ins, ticks, 1)),
        }
    }
}
impl Drop for Trace {
    fn drop(&mut self) {
        if !self.on {
            return;
        }
        let s = self.sums.lock().unwrap();
        let total: f64 = s.iter().map(|e| e.1).sum();
        for (label, secs, ins, ticks, count) in s.iter() {
            eprintln!(
                "[bounded] {label:<24} {secs:>9.3} s {:>5.1}%  {:>10.2} G instr  {ticks:>16} ticks  {:>9.3} ns/tick  {:>9.3} instr/tick  x{count}",
                100.0 * secs / total.max(1e-12),
                *ins as f64 / 1e9,
                1e9 * secs / (*ticks).max(1) as f64,
                *ins as f64 / (*ticks).max(1) as f64
            );
        }
    }
}
