//! Native quadratic selective prover and scalar-only local verifier.
//! The wire sumcheck folds the two tables X and B + D X. The input
//! layer rows are kept only until that layer's reduction.
use crate::*;
use rayon::prelude::*;
type Pair = (E, E);
pub(crate) fn weighted(weights: &[E], x: &[u64]) -> E {
    assert_eq!(weights.len(), x.len());
    weights.iter().zip(x).map(|(&w, &x)| w * x).sum()
}
pub(crate) fn target_part(
    x: &[u64],
    y: &[u64],
    wire: &[E],
    rho: E,
    n: usize,
    top: E,
    zeta: E,
    claim: &Boundary,
) -> E {
    let shift = zeta * zeta;
    let start = shift * zeta;
    let factor = start * zeta.pow(x.len());
    shift * (top - rho.pow(n - 1) * weighted(wire, y))
        + start * weighted(&geom(zeta, x.len()), x)
        + factor * claim.value
}
#[inline]
fn fold(a: Pair, b: Pair, x: E) -> Pair {
    (a.0 + x * (b.0 - a.0), a.1 + x * (b.1 - a.1))
}
#[inline]
fn product(a: Pair) -> E {
    a.0 * a.1
}
#[inline]
fn leading(a: Pair, b: Pair) -> E {
    (b.0 - a.0) * (b.1 - a.1)
}
fn wire_eval(t: E, z: E, c: E, l: E) -> E {
    c + z * (t - c - c + (z - E::ONE) * l)
}
fn time_eval(t: E, z: E, w: E, top: bool, c: E, l: E) -> E {
    let v = t - w * c;
    v + z * (if top { c - v } else { c }) + z * (z - E::ONE) * l
}
fn message(coins: &mut Coins, dst: &mut Vec<u8>, tag: u64, c: E, l: E) -> E {
    coins.send(dst, tag, &[c, l]);
    coins.scalar(0)
}
fn combine(x: Pair, y: Pair) -> Pair {
    (x.0 + y.0, x.1 + y.1)
}

mod fast;
mod grouped;
pub use grouped::{bench_kernels, ReplayGroups};
mod replay;
mod table;
mod wide;
pub(crate) use replay::reduce_replayed;
pub(crate) use fast::{wire_passes, WireCosts};

#[cfg(not(feature = "avx512"))]
// Inputs in 0..=3 with at least 1,024 rows keep the radix-4 tables, which
// cost a fraction of an extension operation per cell. Every other input
// takes the canonical-word kernels of fast.rs. Both give the bytes of the
// arkworks schedule below, which the tests keep as the reference.
fn wire_prove(
    raw: &[u64],
    b: &[E],
    d: &[E],
    w: &[E],
    t: E,
    coins: &mut Coins,
    dst: &mut Vec<u8>,
) -> (Vec<E>, Vec<Pair>, E) {
    let width = b.len();
    let n = w.len();
    assert_eq!(raw.len(), width * n);
    if width >= 2 && !table::applies(raw, width, n) {
        return fast::prove(raw, b, d, w, t, coins, dst);
    }
    if n * width >= 1 << 25 {
        return wide::prove(raw, b, d, w, t, coins, dst);
    }
    let start = table::first_two(raw, b, d, w, t, coins, dst)
        .unwrap_or_else(|| first_wire(raw, b, d, w, t, coins, dst));
    finish_wire(start, w, coins, dst)
}

#[cfg(feature = "avx512")]
// Inputs in 0..=3 with at least 1,024 rows keep the radix-4 tables, which
// cost a fraction of an extension operation per cell. Every other input
// takes the canonical-word kernels of fast.rs. Both give the bytes of the
// arkworks schedule below, which the tests keep as the reference.
// The memory of `table` holds the pair table and is handed back.
#[allow(clippy::too_many_arguments)]
fn wire_prove(
    raw: &[u64],
    b: &[E],
    d: &[E],
    w: &[E],
    t: E,
    coins: &mut Coins,
    dst: &mut Vec<u8>,
    table: &mut Vec<u64>,
) -> (Vec<E>, Vec<Pair>, E) {
    let width = b.len();
    let n = w.len();
    assert_eq!(raw.len(), width * n);
    if width >= 2 && !table::applies(raw, width, n) {
        return fast::prove(raw, b, d, w, t, coins, dst, table);
    }
    if n * width >= 1 << 25 {
        return wide::prove(raw, b, d, w, t, coins, dst);
    }
    let start = table::first_two(raw, b, d, w, t, coins, dst)
        .unwrap_or_else(|| first_wire(raw, b, d, w, t, coins, dst));
    finish_wire(start, w, coins, dst)
}

fn collect_rows(n: usize, fun: &(dyn Fn(usize) -> Pair + Sync), size: usize) -> Pair {
    if size >= 32768 {
        (0..n)
            .into_par_iter()
            .map(fun)
            .reduce(|| (E::ZERO, E::ZERO), combine)
    } else {
        (0..n).map(fun).fold((E::ZERO, E::ZERO), combine)
    }
}

// Fold the first wire bit directly from base-field inputs. The first
// message uses base products, so the peak pair array has half the width.
fn first_wire(
    raw: &[u64],
    b: &[E],
    d: &[E],
    w: &[E],
    mut t: E,
    coins: &mut Coins,
    dst: &mut Vec<u8>,
) -> (Vec<E>, Vec<Pair>, E) {
    let width = b.len();
    let n = w.len();
    assert_eq!(raw.len(), width * n);
    let mut bits = vec![];
    if width == 1 {
        return (
            bits,
            raw.iter().map(|&u| (E::from(u), b[0] + d[0] * u)).collect(),
            t,
        );
    }
    let row = |j: usize| {
        let mut c = E::ZERO;
        let mut l = E::ZERO;
        let x = &raw[j * width..][..width];
        for i in (0..width).step_by(2) {
            let a = b[i] + d[i] * x[i];
            let v = b[i + 1] + d[i + 1] * x[i + 1];
            c += a * x[i];
            l += (v - a) * sub(x[i + 1], x[i]);
        }
        (c * w[j], l * w[j])
    };
    let (c, l) = collect_rows(n, &row, raw.len());
    let z = message(coins, dst, 211, c, l);
    bits.push(z);
    t = wire_eval(t, z, c, l);
    let fill = |j: usize, out: &mut [Pair]| {
        let x = &raw[j * width..][..width];
        for (k, v) in out.iter_mut().enumerate() {
            let i = 2 * k;
            *v = fold(
                (E::from(x[i]), b[i] + d[i] * x[i]),
                (E::from(x[i + 1]), b[i + 1] + d[i + 1] * x[i + 1]),
                z,
            );
        }
    };
    let stride = width / 2;
    let mut a = vec![(E::ZERO, E::ZERO); stride * n];
    if a.len() >= 16384 {
        a.par_chunks_exact_mut(stride)
            .enumerate()
            .for_each(|(j, v)| fill(j, v))
    } else {
        for (j, v) in a.chunks_exact_mut(stride).enumerate() {
            fill(j, v)
        }
    }
    (bits, a, t)
}

fn finish_wire(
    (mut bits, mut a, mut t): (Vec<E>, Vec<Pair>, E),
    w: &[E],
    coins: &mut Coins,
    dst: &mut Vec<u8>,
) -> (Vec<E>, Vec<Pair>, E) {
    let n = w.len();
    let stride = a.len() / n;
    let mut m = stride;
    while m > 1 {
        let row = |j: usize| {
            let p = &a[j * stride..][..m];
            let mut c = E::ZERO;
            let mut l = E::ZERO;
            for pair in p.chunks_exact(2) {
                c += product(pair[0]);
                l += leading(pair[0], pair[1]);
            }
            (c * w[j], l * w[j])
        };
        let (c, l) = collect_rows(n, &row, n * m);
        let z = message(coins, dst, 211, c, l);
        bits.push(z);
        t = wire_eval(t, z, c, l);
        let contract = |p: &mut [Pair]| {
            for i in 0..m / 2 {
                p[i] = fold(p[2 * i], p[2 * i + 1], z)
            }
        };
        if n * m >= 16384 {
            a.par_chunks_exact_mut(stride).for_each(contract)
        } else {
            a.chunks_exact_mut(stride).for_each(contract)
        }
        m /= 2;
    }
    (bits, a.chunks_exact(stride).map(|row| row[0]).collect(), t)
}

pub struct Front {
    pub common: Vec<u8>,
    pub index: Vec<u8>,
    pub starts: Vec<u64>,
    pub end: Vec<u64>,
    prev: Vec<E>,
    wire: Vec<E>,
    rho: E,
    zeta: E,
    claim: Boundary,
    out: Vec<E>,
    target: E,
    coins: Coins,
}
pub struct Prepared {
    pub common: Vec<u8>,
    pub index: Vec<u8>,
    pub starts: Vec<u64>,
    pub end: Vec<u64>,
}
impl Prepared {
    pub fn proof(&self, a: &Plan, j: usize) -> Vec<u8> {
        assert!((1..=a.n).contains(&j));
        let mut out = self.common.clone();
        out.extend(auth::disclose(a, &self.index, j.min(a.n - 1)));
        out
    }
}
impl Front {
    pub fn finish(mut self, a: &Plan) -> Prepared {
        let o = open::Opening {
            a,
            prev: &self.prev,
            wire: &self.wire,
            rho: self.rho,
            zeta: self.zeta,
            claim: &self.claim,
        };
        open::prove(
            &o,
            &self.starts,
            &self.out,
            self.target,
            &mut self.coins,
            &mut self.common,
        );
        Prepared {
            common: self.common,
            index: self.index,
            starts: self.starts,
            end: self.end,
        }
    }
}
impl Installed<'_> {
    pub fn front(&self, x: &[u64]) -> Front {
        self.front_storage(x, false)
    }
    pub(crate) fn front_storage(&self, x: &[u64], packed: bool) -> Front {
        pace::now(self.front_paced(x, packed, &mut Pace::unlimited()))
    }
    async fn front_paced(&self, x: &[u64], packed: bool, clock: &mut Pace) -> Front {
        let (a, m) = (self.a, self.m);
        let (end, mut trace) = m.trajectory_paced(x, a.n, true, packed, clock).await;
        clock.charge(pace::COMMIT * a.n).await;
        let mut coins = self.coins(x, &end);
        let (claim, index) = auth::prepare(a, &trace[0], &mut coins);
        let mut dst = words(&end);
        let root = open::commit(a, &trace[0]);
        dst.extend(root);
        coins.bind(1, &root);
        let alpha = coins.scalar(0);
        let rho = coins.scalar(1);
        let wire = geom(alpha, a.g);
        let reduced = reduce_paced(
            m, a.n, &mut trace, packed, &end, &wire, rho, &mut coins, &mut dst, clock,
        )
        .await;
        let Reduction {
            h,
            prev,
            out,
            top: top_scalar,
            bias: top_bias,
            last: zeta,
        } = reduced;
        let target = h
            + zeta * zeta * rho.sum_pow(a.n) * top_bias
            + target_part(x, &end, &wire, rho, a.n, top_scalar, zeta, &claim);
        Front {
            common: dst,
            index,
            starts: std::mem::take(&mut trace[0]),
            end,
            prev,
            wire,
            rho,
            zeta,
            claim,
            out,
            target,
            coins,
        }
    }
    pub fn prove(&self, x: &[u64]) -> Prepared {
        self.front(x).finish(self.a)
    }

    /// Complete one span using the same checked small-cell representation as
    /// Chain::with_packed_trace. Only the private intermediate storage changes.
    pub fn prove_packed(&self, x: &[u64]) -> Prepared {
        self.front_storage(x, true).finish(self.a)
    }

    /// Manually poll once per update. Each poll spends up to the supplied
    /// budget. No external wakeups are registered or required. The total
    /// charge of this call is Machine::packed_ticks(a.n).
    pub async fn prove_paced(&self, x: &[u64], clock: &mut Pace) -> Prepared {
        let front = self.front_paced(x, true, clock).await;
        clock.charge(pace::FINISH * self.a.n).await;
        front.finish(self.a)
    }

    /// Check the full public path, local linear argument and raw opening.
    /// Leave only the sparse wiring equations in a verifier-owned record.
    pub fn record(&self, x: &[u64], j: usize, y: &[u64], proof: &[u8]) -> Res<Record> {
        let (m, a) = (self.m, self.a);
        let visible = auth::visible(a);
        if !(1..=a.n).contains(&j)
            || x.len() != a.g
            || y.len() != a.g
            || x.iter().chain(y).any(|&q| q >= MOD)
            || proof.len() < visible
        {
            return Err("local statement");
        }
        let (common, path) = proof.split_at(proof.len() - visible);
        let mut src = Reader::new(common);
        let end = src.state(a.g)?;
        let mut coins = self.coins(x, &end);
        let (claim, anchor) = auth::recover(a, path, j.min(a.n - 1), &mut coins)?;
        if (if j == a.n { &end } else { &anchor }) != y {
            return Err("wrong delivery");
        }
        let root = src.hash()?;
        coins.bind(1, &root);
        let alpha = coins.scalar(0);
        let rho = coins.scalar(1);
        let wire = geom(alpha, a.g);
        let (top, rows, prev, zeta) = read_rows(m, a.n, rho, &mut coins, &mut src)?;
        let o = open::Opening {
            a,
            prev: &prev,
            wire: &wire,
            rho,
            zeta,
            claim: &claim,
        };
        let (v, t, p) = open::verify(&o, root, &mut coins, &mut src)?;
        if src.left() != 0 {
            return Err("local trailing bytes");
        }
        let r0 = v + t * target_part(x, &end, &wire, rho, a.n, top, zeta, &claim);
        Ok(Record {
            alpha,
            top,
            rows,
            r0,
            r1: t,
            r2: t * zeta * zeta * rho.sum_pow(a.n),
            p,
        })
    }
}

impl Front {
    pub fn pending(self, a: &Plan) -> (Prepared, open::Pending) {
        let o = open::Opening {
            a,
            prev: &self.prev,
            wire: &self.wire,
            rho: self.rho,
            zeta: self.zeta,
            claim: &self.claim,
        };
        let pending = open::Pending::new(&o, &self.out, self.target, self.coins);
        (
            Prepared {
                common: self.common,
                index: self.index,
                starts: self.starts,
                end: self.end,
            },
            pending,
        )
    }
}

pub(crate) struct Reduction {
    pub h: E,
    pub prev: Vec<E>,
    pub out: Vec<E>,
    pub top: E,
    pub bias: E,
    pub last: E,
}
// Shared last row of the wire/time sumcheck in both prover schedules.
fn finish_layer(
    pair: Pair,
    t: E,
    mut out: Vec<E>,
    b: &[E],
    d: &[E],
    coins: &mut Coins,
    dst: &mut Vec<u8>,
) -> (E, Vec<E>, E) {
    assert_eq!(t, product(pair));
    let u = pair.0;
    coins.send(dst, 213, &[u]);
    let zeta = coins.scalar(0);
    let beta = if u == E::ZERO { E::ZERO } else { zeta };
    let h = u + beta * (pair.1 - dot(&out, b));
    for (y, &v) in out.iter_mut().zip(d) {
        *y *= E::ONE + beta * v
    }
    (h, out, zeta)
}
pub(crate) fn reduce_rows(
    m: &Machine,
    n: usize,
    trace: &mut [Vec<u64>],
    packed: bool,
    end: &[u64],
    wire: &[E],
    rho: E,
    coins: &mut Coins,
    dst: &mut Vec<u8>,
) -> Reduction {
    pace::now(reduce_paced(
        m,
        n,
        trace,
        packed,
        end,
        wire,
        rho,
        coins,
        dst,
        &mut Pace::unlimited(),
    ))
}
/// Tests only: restore every layer input as before, without the kept copy.
#[cfg(test)]
pub(crate) static NO_KEEP: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
#[cfg(not(feature = "avx512"))]
pub(crate) async fn reduce_paced(
    m: &Machine,
    n: usize,
    trace: &mut [Vec<u64>],
    packed: bool,
    end: &[u64],
    wire: &[E],
    rho: E,
    coins: &mut Coins,
    dst: &mut Vec<u8>,
    clock: &mut Pace,
) -> Reduction {
    let mut out = wire.to_vec();
    let mut h = E::ZERO;
    let mut prev = vec![];
    let mut zeta = E::ZERO;
    let mut top_scalar = E::ZERO;
    let mut top_bias = E::ZERO;
    let progress = packed && std::env::var_os("IVC17_REPORT_LAYERS").is_some();
    // The top restore of a cut keeps the next layer input (lossless).
    let mut kept: Option<crate::machine::Kept> = None;
    for (k, l) in m.layers.iter().enumerate().rev() {
        clock.charge(n).await;
        if progress && (k % 10 == 0 || k + 1 == m.layers.len()) {
            eprintln!("{} of {} layers remaining", k + 1, m.layers.len());
        }
        if packed && k > 0 && end.len() < m.g {
            match kept.take() {
                Some(c) if c.k == k && trace[k].is_empty() => trace[k] = c.unpack(n),
                _ => {
                    #[cfg(test)]
                    let keep = !NO_KEEP.load(std::sync::atomic::Ordering::Relaxed);
                    #[cfg(not(test))]
                    let keep = true;
                    kept = if keep {
                        m.restore_cut_keeping(trace, n, k)
                    } else {
                        m.restore_cut(trace, n, k);
                        None
                    };
                }
            }
        } else if packed && k > 0 {
            if trace[k].is_empty() {
                m.restore_packed_block(trace, n, k);
            }
            trace[k] = crate::machine::unpack_row(&trace[k]);
        }
        let (c, b, d) = l.scatter(&out);
        let top = k + 1 == m.layers.len();
        let w = if top { geom(rho, n) } else { basis(&prev) };
        let input = if top {
            // The live prefix advances. Every cut is defined on this same row.
            let sum = fast::top_input(&trace[0], end, m.g, wire, &w, c);
            top_bias = c;
            top_scalar = sum;
            coins.send(dst, 210, &[sum]);
            sum
        } else {
            h - c
        };
        let (bits, mut pair, mut t) = wire_prove(&trace[k], &b, &d, &w, input, coins, dst);
        if k > 0 {
            trace[k] = Vec::new()
        }
        let mut time = vec![];
        let mut r = rho;
        for i in 0..lg(n) {
            let count = pair.len() / 2;
            let suffix = if top {
                geom(r * r, count)
            } else {
                basis(&prev[i + 1..])
            };
            let mut c = E::ZERO;
            let mut q = E::ZERO;
            for (p, &wt) in pair.chunks_exact(2).zip(&suffix) {
                c += wt
                    * (if top {
                        product(p[1])
                    } else {
                        product(p[1]) - product(p[0])
                    });
                q += wt * leading(p[0], p[1]);
            }
            let z = message(coins, dst, 212, c, q);
            time.push(z);
            t = time_eval(t, z, if top { r } else { prev[i] }, top, c, q);
            for j in 0..count {
                pair[j] = fold(pair[2 * j], pair[2 * j + 1], z)
            }
            pair.truncate(count);
            r *= r;
        }
        (h, out, zeta) = finish_layer(pair[0], t, basis(&bits), &b, &d, coins, dst);
        prev = time;
    }

    Reduction {
        h,
        prev,
        out,
        top: top_scalar,
        bias: top_bias,
        last: zeta,
    }
}
#[cfg(feature = "avx512")]
pub(crate) async fn reduce_paced(
    m: &Machine,
    n: usize,
    trace: &mut [Vec<u64>],
    packed: bool,
    end: &[u64],
    wire: &[E],
    rho: E,
    coins: &mut Coins,
    dst: &mut Vec<u8>,
    clock: &mut Pace,
) -> Reduction {
    let mut out = wire.to_vec();
    let mut h = E::ZERO;
    let mut prev = vec![];
    let mut zeta = E::ZERO;
    let mut top_scalar = E::ZERO;
    let mut top_bias = E::ZERO;
    let progress = packed && std::env::var_os("IVC17_REPORT_LAYERS").is_some();
    // The top restore of a cut keeps the next layer input (lossless).
    let mut kept: Option<crate::machine::Kept> = None;
    // The memory of the last layer input and pair table, reused by the next
    // layer: fresh buffers of this size (1 GiB and 512 MiB at 8,192 rows)
    // cost a page fault every 4 KiB.
    let (mut input_memory, mut table_memory) = (vec![], vec![]);
    for (k, l) in m.layers.iter().enumerate().rev() {
        clock.charge(n).await;
        if progress && (k % 10 == 0 || k + 1 == m.layers.len()) {
            eprintln!("{} of {} layers remaining", k + 1, m.layers.len());
        }
        if packed && k > 0 && end.len() < m.g {
            match kept.take() {
                Some(c) if c.k == k && trace[k].is_empty() => {
                    trace[k] = c.unpack(n, std::mem::take(&mut input_memory))
                }
                _ => {
                    let memory = std::mem::take(&mut input_memory);
                    #[cfg(test)]
                    let keep = !NO_KEEP.load(std::sync::atomic::Ordering::Relaxed);
                    #[cfg(not(test))]
                    let keep = true;
                    kept = if keep {
                        m.restore_cut_keeping(trace, n, k, memory)
                    } else {
                        m.restore_cut(trace, n, k, memory);
                        None
                    };
                }
            }
        } else if packed && k > 0 {
            if trace[k].is_empty() {
                m.restore_packed_block(trace, n, k);
            }
            trace[k] = crate::machine::unpack_row(&trace[k]);
        }
        let (c, b, d) = l.scatter(&out);
        let top = k + 1 == m.layers.len();
        let w = if top { geom(rho, n) } else { basis(&prev) };
        let input = if top {
            // The live prefix advances. Every cut is defined on this same row.
            let sum = fast::top_input(&trace[0], end, m.g, wire, &w, c);
            top_bias = c;
            top_scalar = sum;
            coins.send(dst, 210, &[sum]);
            sum
        } else {
            h - c
        };
        let (bits, mut pair, mut t) = wire_prove(&trace[k], &b, &d, &w, input, coins, dst, &mut table_memory);
        if k > 0 {
            input_memory = std::mem::take(&mut trace[k]);
        }
        let mut time = vec![];
        let mut r = rho;
        for i in 0..lg(n) {
            let count = pair.len() / 2;
            let suffix = if top {
                geom(r * r, count)
            } else {
                basis(&prev[i + 1..])
            };
            let mut c = E::ZERO;
            let mut q = E::ZERO;
            for (p, &wt) in pair.chunks_exact(2).zip(&suffix) {
                c += wt
                    * (if top {
                        product(p[1])
                    } else {
                        product(p[1]) - product(p[0])
                    });
                q += wt * leading(p[0], p[1]);
            }
            let z = message(coins, dst, 212, c, q);
            time.push(z);
            t = time_eval(t, z, if top { r } else { prev[i] }, top, c, q);
            for j in 0..count {
                pair[j] = fold(pair[2 * j], pair[2 * j + 1], z)
            }
            pair.truncate(count);
            r *= r;
        }
        (h, out, zeta) = finish_layer(pair[0], t, basis(&bits), &b, &d, coins, dst);
        prev = time;
    }

    Reduction {
        h,
        prev,
        out,
        top: top_scalar,
        bias: top_bias,
        last: zeta,
    }
}
#[cfg(not(feature = "avx512"))]
/// reduce_paced of a cut (packed, fixed endpoint) for the bounded-step
/// prover (bounded.rs): the same messages and claims, byte for byte. The
/// restores of the layer inputs, the top claim and every pass of the wire
/// sumcheck run in chunks of rows with a charge before each chunk; the time
/// rounds and the layer transition, O(n) each, are charged as one unit.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn reduce_bounded(
    m: &Machine,
    n: usize,
    trace: &mut [Vec<u64>],
    end: &[u64],
    wire: &[E],
    rho: E,
    coins: &mut Coins,
    dst: &mut Vec<u8>,
    clock: &mut Pace,
    costs: &crate::bounded::CachedCosts,
    tr: &crate::bounded::Trace,
) -> Reduction {
    assert!(end.len() < m.g);
    let g = m.g;
    let chunks = |per_row: usize| {
        let rows = costs.chunk(per_row, n);
        (0..n).step_by(rows).map(move |r0| (r0, (r0 + rows).min(n)))
    };
    let mut out = wire.to_vec();
    let mut h = E::ZERO;
    let mut prev = vec![];
    let mut zeta = E::ZERO;
    let mut top_scalar = E::ZERO;
    let mut top_bias = E::ZERO;
    let mut kept: Option<crate::machine::Kept> = None;
    for (k, l) in m.layers.iter().enumerate().rev() {
        if k > 0 {
            let width = l.input;
            let cost = costs.restore[k];
            let timer = tr.start();
            match kept.take() {
                Some(c) if c.k == k && trace[k].is_empty() => {
                    assert_eq!(c.width(), width);
                    let mut input = vec![0; n * width];
                    for (r0, r1) in chunks(cost) {
                        clock.charge(cost * (r1 - r0)).await;
                        c.unpack_rows(r0, &mut input[r0 * width..r1 * width]);
                    }
                    trace[k] = input;
                }
                _ if m.keeps(trace, k) => {
                    let wp = m.layers[k - 1].input;
                    let mut input = vec![0; n * width];
                    let mut nibbles = vec![0u64; n * wp / 16];
                    let mut parts = Vec::with_capacity(n);
                    for (r0, r1) in chunks(cost) {
                        clock.charge(cost * (r1 - r0)).await;
                        parts.extend(m.restore_keep_rows(
                            &trace[0][r0 * g..r1 * g],
                            k,
                            &mut input[r0 * width..r1 * width],
                            &mut nibbles[r0 * wp / 16..r1 * wp / 16],
                        ));
                    }
                    trace[k] = input;
                    kept = m.kept_from(n, k, nibbles, parts);
                }
                // A restore the cost model priced as an unpack (the kept
                // copy was dropped) runs in the same ticks: more work in
                // those polls, the same bytes.
                _ if m.restores_from_rows(trace, k) => {
                    let mut input = vec![0; n * width];
                    for (r0, r1) in chunks(cost) {
                        clock.charge(cost * (r1 - r0)).await;
                        m.restore_rows(&trace[0][r0 * g..r1 * g], k, &mut input[r0 * width..r1 * width]);
                    }
                    trace[k] = input;
                }
                _ => {
                    clock.charge(cost * n).await;
                    m.restore_cut(trace, n, k);
                }
            }
            tr.add(&format!("restore layer {k}"), timer, cost * n);
        }
        let (c, b, d) = l.scatter(&out);
        let top = k + 1 == m.layers.len();
        let w = if top { geom(rho, n) } else { basis(&prev) };
        let input = if top {
            let timer = tr.start();
            let mut sum = E::ZERO;
            for (r0, r1) in chunks(costs.top) {
                clock.charge(costs.top * (r1 - r0)).await;
                sum += fast::top_input_rows(&trace[0], end, g, wire, &w, c, r0..r1);
            }
            tr.add("top claim", timer, costs.top * n);
            top_bias = c;
            top_scalar = sum;
            coins.send(dst, 210, &[sum]);
            sum
        } else {
            h - c
        };
        // The canonical-word passes in chunks; any input another path of
        // wire_prove takes (two-bit tables) runs whole, charged the same
        // ticks, so the cost model's total holds either way.
        let (bits, mut pair, mut t) = if b.len() >= 2 && !table::applies(&trace[k], b.len(), n) {
            fast::prove_bounded(&trace[k], &b, &d, &w, input, coins, dst, clock, &costs.wire, tr).await
        } else {
            let ticks = wire_passes(n, b.len(), &costs.wire).iter().map(|p| p.1).sum::<usize>();
            clock.charge(ticks).await;
            wire_prove(&trace[k], &b, &d, &w, input, coins, dst)
        };
        if k > 0 {
            trace[k] = Vec::new()
        }
        let timer = tr.start();
        clock.charge(costs.time * n).await;
        let mut time = vec![];
        let mut r = rho;
        for i in 0..lg(n) {
            let count = pair.len() / 2;
            let suffix = if top {
                geom(r * r, count)
            } else {
                basis(&prev[i + 1..])
            };
            let mut c = E::ZERO;
            let mut q = E::ZERO;
            for (p, &wt) in pair.chunks_exact(2).zip(&suffix) {
                c += wt
                    * (if top {
                        product(p[1])
                    } else {
                        product(p[1]) - product(p[0])
                    });
                q += wt * leading(p[0], p[1]);
            }
            let z = message(coins, dst, 212, c, q);
            time.push(z);
            t = time_eval(t, z, if top { r } else { prev[i] }, top, c, q);
            for j in 0..count {
                pair[j] = fold(pair[2 * j], pair[2 * j + 1], z)
            }
            pair.truncate(count);
            r *= r;
        }
        (h, out, zeta) = finish_layer(pair[0], t, basis(&bits), &b, &d, coins, dst);
        prev = time;
        tr.add("time rounds", timer, costs.time * n);
    }
    Reduction {
        h,
        prev,
        out,
        top: top_scalar,
        bias: top_bias,
        last: zeta,
    }
}
#[cfg(feature = "avx512")]
/// reduce_paced of a cut (packed, fixed endpoint) for the bounded-step
/// prover (bounded.rs): the same messages and claims, byte for byte. The
/// restores of the layer inputs, the top claim and every pass of the wire
/// sumcheck run in chunks of rows with a charge before each chunk; the time
/// rounds and the layer transition, O(n) each, are charged as one unit.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn reduce_bounded(
    m: &Machine,
    n: usize,
    trace: &mut [Vec<u64>],
    end: &[u64],
    wire: &[E],
    rho: E,
    coins: &mut Coins,
    dst: &mut Vec<u8>,
    clock: &mut Pace,
    costs: &crate::bounded::CachedCosts,
    tr: &crate::bounded::Trace,
) -> Reduction {
    assert!(end.len() < m.g);
    let g = m.g;
    let chunks = |per_row: usize| {
        let rows = costs.chunk(per_row, n);
        (0..n).step_by(rows).map(move |r0| (r0, (r0 + rows).min(n)))
    };
    let mut out = wire.to_vec();
    let mut h = E::ZERO;
    let mut prev = vec![];
    let mut zeta = E::ZERO;
    let mut top_scalar = E::ZERO;
    let mut top_bias = E::ZERO;
    let mut kept: Option<crate::machine::Kept> = None;
    for (k, l) in m.layers.iter().enumerate().rev() {
        if k > 0 {
            let width = l.input;
            let cost = costs.restore[k];
            let timer = tr.start();
            match kept.take() {
                Some(c) if c.k == k && trace[k].is_empty() => {
                    assert_eq!(c.width(), width);
                    let mut input = vec![0; n * width];
                    for (r0, r1) in chunks(cost) {
                        clock.charge(cost * (r1 - r0)).await;
                        c.unpack_rows(r0, &mut input[r0 * width..r1 * width]);
                    }
                    trace[k] = input;
                }
                _ if m.keeps(trace, k) => {
                    let wp = m.layers[k - 1].input;
                    let mut input = vec![0; n * width];
                    let mut nibbles = vec![0u64; n * wp / 16];
                    let mut parts = Vec::with_capacity(n);
                    for (r0, r1) in chunks(cost) {
                        clock.charge(cost * (r1 - r0)).await;
                        parts.extend(m.restore_keep_rows(
                            &trace[0][r0 * g..r1 * g],
                            k,
                            &mut input[r0 * width..r1 * width],
                            &mut nibbles[r0 * wp / 16..r1 * wp / 16],
                        ));
                    }
                    trace[k] = input;
                    kept = m.kept_from(n, k, nibbles, parts);
                }
                // A restore the cost model priced as an unpack (the kept
                // copy was dropped) runs in the same ticks: more work in
                // those polls, the same bytes.
                _ if m.restores_from_rows(trace, k) => {
                    let mut input = vec![0; n * width];
                    for (r0, r1) in chunks(cost) {
                        clock.charge(cost * (r1 - r0)).await;
                        m.restore_rows(&trace[0][r0 * g..r1 * g], k, &mut input[r0 * width..r1 * width]);
                    }
                    trace[k] = input;
                }
                _ => {
                    clock.charge(cost * n).await;
                    m.restore_cut(trace, n, k, vec![]);
                }
            }
            tr.add(&format!("restore layer {k}"), timer, cost * n);
        }
        let (c, b, d) = l.scatter(&out);
        let top = k + 1 == m.layers.len();
        let w = if top { geom(rho, n) } else { basis(&prev) };
        let input = if top {
            let timer = tr.start();
            let mut sum = E::ZERO;
            for (r0, r1) in chunks(costs.top) {
                clock.charge(costs.top * (r1 - r0)).await;
                sum += fast::top_input_rows(&trace[0], end, g, wire, &w, c, r0..r1);
            }
            tr.add("top claim", timer, costs.top * n);
            top_bias = c;
            top_scalar = sum;
            coins.send(dst, 210, &[sum]);
            sum
        } else {
            h - c
        };
        // The canonical-word passes in chunks; any input another path of
        // wire_prove takes (two-bit tables) runs whole, charged the same
        // ticks, so the cost model's total holds either way.
        let (bits, mut pair, mut t) = if b.len() >= 2 && !table::applies(&trace[k], b.len(), n) {
            fast::prove_bounded(&trace[k], &b, &d, &w, input, coins, dst, clock, &costs.wire, tr).await
        } else {
            let ticks = wire_passes(n, b.len(), &costs.wire).iter().map(|p| p.1).sum::<usize>();
            clock.charge(ticks).await;
            wire_prove(&trace[k], &b, &d, &w, input, coins, dst, &mut vec![])
        };
        if k > 0 {
            trace[k] = Vec::new()
        }
        let timer = tr.start();
        clock.charge(costs.time * n).await;
        let mut time = vec![];
        let mut r = rho;
        for i in 0..lg(n) {
            let count = pair.len() / 2;
            let suffix = if top {
                geom(r * r, count)
            } else {
                basis(&prev[i + 1..])
            };
            let mut c = E::ZERO;
            let mut q = E::ZERO;
            for (p, &wt) in pair.chunks_exact(2).zip(&suffix) {
                c += wt
                    * (if top {
                        product(p[1])
                    } else {
                        product(p[1]) - product(p[0])
                    });
                q += wt * leading(p[0], p[1]);
            }
            let z = message(coins, dst, 212, c, q);
            time.push(z);
            t = time_eval(t, z, if top { r } else { prev[i] }, top, c, q);
            for j in 0..count {
                pair[j] = fold(pair[2 * j], pair[2 * j + 1], z)
            }
            pair.truncate(count);
            r *= r;
        }
        (h, out, zeta) = finish_layer(pair[0], t, basis(&bits), &b, &d, coins, dst);
        prev = time;
        tr.add("time rounds", timer, costs.time * n);
    }
    Reduction {
        h,
        prev,
        out,
        top: top_scalar,
        bias: top_bias,
        last: zeta,
    }
}

pub(crate) fn read_rows(
    m: &Machine,
    n: usize,
    rho: E,
    coins: &mut Coins,
    src: &mut Reader<'_>,
) -> Res<(E, Vec<Row>, Vec<E>, E)> {
    let top = coins.recv(src, 210, 1)?[0];
    let mut rows = vec![];
    let mut prev = vec![];
    let mut zeta = E::ZERO;
    for layer in m.layers.iter().rev() {
        let mut i = E::ZERO;
        let mut slope = E::ONE;
        let mut bits = vec![];
        for _ in 0..lg(layer.input) {
            let v = coins.recv(src, 211, 2)?;
            let z = coins.scalar(0);
            bits.push(z);
            i = wire_eval(i, z, v[0], v[1]);
            slope *= z;
        }
        let first = rows.is_empty();
        let mut r = rho;
        let mut time = vec![];
        for k in 0..lg(n) {
            let v = coins.recv(src, 212, 2)?;
            let z = coins.scalar(0);
            time.push(z);
            i = time_eval(i, z, if first { r } else { prev[k] }, first, v[0], v[1]);
            if first {
                slope *= E::ONE - z;
                r *= r;
            }
        }
        let u = coins.recv(src, 213, 1)?[0];
        zeta = coins.scalar(0);
        rows.push(Row::new(i, slope, u, zeta, bits));
        prev = time;
    }

    Ok((top, rows, prev, zeta))
}
