//! Algebraic batching of deferred verifier claims.
//! The inputs are *derived* by parsing and authenticating the local proofs.
//! No public input to this module may replace that derivation.
use crate::*;
use rayon::prelude::*;
use std::collections::{BTreeMap, VecDeque};

const DOMAIN: u64 = u64::from_le_bytes(*b"S17BCH01");
const ROW: u64 = 0x170901;
const ROUND: u64 = 0x170902;

#[derive(Clone, Copy)]
enum Role {
    Flat,
    Interval(usize),
    Join(usize),
}

fn init(m: &Machine, count: usize, role: Role) -> Coins {
    let (kind, offset, context) = match role {
        Role::Flat => (0, 0, 0),
        Role::Interval(start) => (1, start, 0),
        Role::Join(total) => (2, 0, total),
    };
    let mut buf = words(&[
        DOMAIN,
        kind,
        offset as u64,
        context as u64,
        count as u64,
        m.arity() as u64,
        m.degree() as u64,
    ]);
    buf.extend_from_slice(&m.id);
    Coins::new(&buf)
}

fn bind_row(coins: &mut Coins, row: &Claim) {
    let mut buf = fields(&row.y);
    buf.extend_from_slice(&row.value.bytes());
    coins.bind(ROW, &buf);
}

fn blend(left: &mut Claim, right: &Claim, z: E) {
    for (l, r) in left.y.iter_mut().zip(&right.y) {
        *l += z * (*r - *l);
    }
    left.value += z * (right.value - left.value);
}

// Compute c0,...,cd from p(0),...,p(d). The backward differences at the
// diagonal give the coefficients on falling factorials after division by
// j!. One base field inversion suffices for every j in a round.
fn interpolate(grid: &[E]) -> Vec<E> {
    let d = grid.len() - 1;
    let mut delta = grid.to_vec();
    let mut fact = 1;
    for i in 1..=d {
        fact = mul(fact, i as u64);
        for j in (i..=d).rev() {
            delta[j] = delta[j] - delta[j - 1];
        }
    }
    let mut scale = power(fact, (MOD - 2) as usize);
    let mut c = vec![E::ZERO; d + 1];
    for i in (0..=d).rev() {
        for j in (1..=d - i).rev() {
            c[j] = c[j - 1] - c[j] * (i as u64);
        }
        c[0] = delta[i] * scale - c[0] * (i as u64);
        scale = mul(scale, i as u64);
    }
    c
}

// Transmit p(1),c2,...,cd. Infer p(0) by the *weighted* endpoint rule,
// then c1 by the ordinary unweighted sum of coefficients. Neither step
// requires division by an oracle challenge.
fn challenge(coins: &mut Coins, eta: E, target: E, msg: &[E]) -> (E, E) {
    coins.bind(ROUND, &fields(msg));
    let z = coins.scalar(0);
    let c0 = target - eta * msg[0];
    let mut c1 = msg[0] - c0;
    let mut rest = E::ZERO;
    for &e in msg[1..].iter().rev() {
        c1 -= e;
        rest = z * rest + e;
    }
    (z, c0 + z * (c1 + z * rest))
}

fn rounds(n: usize) -> usize {
    lg(n.next_power_of_two())
}

// [start,start+size) is available iff size=1 or start+2*size<=n.
// Pick the largest aligned dyadic interval starting at each boundary.
fn partition(n: usize) -> Vec<(usize, usize)> {
    let mut start = 0usize;
    let mut out = Vec::new();
    while start < n {
        let lim = ((n - start) / 2).max(1);
        let k = 1usize << lim.ilog2();
        let size = if start == 0 {
            k
        } else {
            k.min(1usize << start.trailing_zeros())
        };
        out.push((start, size));
        start += size;
    }
    out
}

fn total(n: usize, online: bool, f: impl Fn(usize) -> usize) -> usize {
    if !online {
        return f(n);
    }
    let blocks = partition(n);
    f(blocks.len()) + blocks.iter().map(|&(_, size)| f(size)).sum::<usize>()
}

/// Length in bytes of the appendix, without the original local proofs.
pub fn proof_bytes(m: &Machine, count: usize, online: bool) -> usize {
    EXT_BYTES * m.degree() * total(count, online, rounds)
}

/// Number of evaluations of the common wiring computation by a one-shot
/// call to prove. Online::evaluations also accounts for unfinished work.
pub fn evaluations(m: &Machine, count: usize, online: bool) -> usize {
    m.degree() * total(count, online, |n| n.next_power_of_two() - 1)
}

/// Logical hash calls in the appendix verifier alone. Each nontrivial
/// reduction uses a header, one binding per real row, two expansions for
/// eta, and one binding plus two expansions per sumcheck round.
pub fn calls(count: usize, online: bool) -> usize {
    total(
        count,
        online,
        |n| if n < 2 { 0 } else { 3 + n + 3 * rounds(n) },
    )
}

#[derive(Clone)]
struct Reduced {
    claim: Claim,
    proof: Vec<u8>,
}

fn claim_bytes(c: &Claim) -> usize {
    EXT_BYTES * (1 + c.y.len())
}

// A job of length K uses K row bindings followed by K-1 grid updates
// and K-1 folds. Online jobs always have dyadic K. A final reduction
// may require padding, which repeats the first real claim at the end.
#[derive(Clone)]
struct Job {
    coins: Coins,
    rows: VecDeque<Claim>,
    grid: Vec<E>,
    proof: Vec<u8>,
    step: Step,
    eta: E,
    target: E,
    calls: usize,
}
#[derive(Clone, Copy)]
enum Step {
    Read(usize),
    Grid(usize),
    Fold(usize, E),
    Done,
}

impl Job {
    fn new(m: &Machine, n: usize, role: Role) -> Self {
        assert!(n >= 2 && m.degree() >= 1);
        Self {
            coins: init(m, n, role),
            rows: VecDeque::with_capacity(n.next_power_of_two()),
            grid: vec![E::ZERO; m.degree() + 1],
            proof: Vec::with_capacity(m.degree() * EXT_BYTES * rounds(n)),
            step: Step::Read(0),
            target: E::ZERO,
            eta: E::ZERO,
            calls: 0,
        }
    }

    // Sum over the remaining suffix by Horner, processing pairs from
    // largest to smallest index. Each lane evaluates F on a line at one
    // of the base-field points 1,...,d. The zero endpoint is determined.
    fn pair(&mut self, m: &Machine, i: usize) {
        let left = &self.rows[2 * i];
        let right = &self.rows[2 * i + 1];
        let eta2 = self.eta * self.eta;
        let dx: Vec<_> = left.y.iter().zip(&right.y).map(|(a, b)| *b - *a).collect();
        let dv = right.value - left.value;
        let lane = |(q, acc): (usize, &mut E)| {
            let t = (q + 1) as u64;
            let x: Vec<_> = left.y.iter().zip(&dx).map(|(y, d)| *y + *d * t).collect();
            *acc = eta2 * (*acc) + m.evaluate(&x) - (left.value + dv * t);
        };
        if m.layers.iter().any(|r| r.input >= 64)
            && self.grid.len() > 3
            && rayon::current_num_threads() > 1
        {
            self.grid[1..].par_iter_mut().enumerate().for_each(lane);
        } else {
            self.grid[1..].iter_mut().enumerate().for_each(lane);
        }
        self.calls += self.grid.len() - 1;
    }

    fn tick(&mut self, m: &Machine, records: &[Claim]) {
        match self.step {
            Step::Read(i) => {
                let row = &records[i];
                assert_eq!(row.y.len(), m.arity());
                bind_row(&mut self.coins, row);
                self.rows.push_back(row.clone());
                if i + 1 == records.len() {
                    self.eta = self.coins.scalar(0);
                    while self.rows.len() < records.len().next_power_of_two() {
                        self.rows.push_back(records[0].clone());
                    }
                    self.step = Step::Grid(self.rows.len() / 2);
                } else {
                    self.step = Step::Read(i + 1);
                }
            }
            Step::Grid(remaining) => {
                self.pair(m, remaining - 1);
                if remaining == 1 {
                    self.grid[0] = self.target - self.eta * self.grid[1];
                    let mut msg = interpolate(&self.grid);
                    msg[1] = self.grid[1];
                    let msg = &msg[1..];
                    self.proof.extend_from_slice(&fields(msg));
                    let (z, y) = challenge(&mut self.coins, self.eta, self.target, msg);
                    self.eta *= self.eta;
                    self.target = y;
                    self.grid.fill(E::ZERO);
                    self.step = Step::Fold(self.rows.len() / 2, z);
                } else {
                    self.step = Step::Grid(remaining - 1);
                }
            }
            Step::Fold(remaining, z) => {
                let mut left = self.rows.pop_front().unwrap();
                let right = self.rows.pop_front().unwrap();
                blend(&mut left, &right, z);
                self.rows.push_back(left);
                self.step = if remaining > 1 {
                    Step::Fold(remaining - 1, z)
                } else if self.rows.len() == 1 {
                    Step::Done
                } else {
                    Step::Grid(self.rows.len() / 2)
                };
            }
            Step::Done => {}
        }
    }

    fn finish(mut self) -> Reduced {
        assert!(matches!(self.step, Step::Done));
        let mut claim = self.rows.pop_front().unwrap();
        claim.value += self.target;
        Reduced {
            claim,
            proof: self.proof,
        }
    }
}

fn reduce(m: &Machine, records: &[Claim], role: Role) -> Reduced {
    if records.len() == 1 {
        return Reduced {
            claim: records[0].clone(),
            proof: vec![],
        };
    }
    let mut job = Job::new(m, records.len(), role);
    while !matches!(job.step, Step::Done) {
        job.tick(m, records);
    }
    job.finish()
}

fn read(m: &Machine, records: &[Claim], role: Role, r: &mut Reader<'_>) -> Res<Claim> {
    if records.len() == 1 {
        return Ok(records[0].clone());
    }
    let mut coins = init(m, records.len(), role);
    for c in records {
        bind_row(&mut coins, c)
    }
    let eta = coins.scalar(0);
    read_bound(m, records, coins, eta, r)
}

fn read_bound(
    m: &Machine,
    records: &[Claim],
    mut coins: Coins,
    mut eta: E,
    r: &mut Reader<'_>,
) -> Res<Claim> {
    let mut target = E::ZERO;
    let mut bits = Vec::new();
    for _ in 0..rounds(records.len()) {
        let msg = r.fields(m.degree())?;
        let (z, v) = challenge(&mut coins, eta, target, &msg);
        target = v;
        eta *= eta;
        bits.push(z);
    }
    // The verifier folds with a single multilinear basis, independently
    // of the incremental prover's pair-reduction order.
    let mut y = vec![E::ZERO; m.arity()];
    let mut value = target;
    for (i, w) in basis(&bits).into_iter().enumerate() {
        let row = records.get(i).unwrap_or(&records[0]);
        value += w * row.value;
        for (x, u) in y.iter_mut().zip(&row.y) {
            *x += w * *u;
        }
    }
    Ok(Claim { y, value })
}

// Joint opening. Only the *sum* of the constant residuals must be zero.
// Freeze the entire list before expanding any tau, then use weight one
// throughout. In particular, padding this version by repetition is invalid.
const JOINT_DOMAIN: u64 = u64::from_le_bytes(*b"S17JBT01");
const JOINT_ROW: u64 = 0x170904;
const JOINT_SEAL: u64 = 0x170905;

fn joint_start(m: &Machine, records: &[Record]) -> (Coins, Vec<Claim>) {
    let mut header = words(&[
        JOINT_DOMAIN,
        records.len() as u64,
        m.arity() as u64,
        m.degree() as u64,
    ]);
    header.extend_from_slice(&m.id);
    let mut coins = Coins::new(&header);
    let mut raw = Vec::with_capacity(records.len());
    for record in records {
        let x = record.raw(m);
        coins.bind(JOINT_ROW, &fields(&x));
        raw.push(x);
    }
    let rows = records
        .iter()
        .zip(raw)
        .enumerate()
        .map(|(i, (record, x))| record.at(m, x, coins.scalar(i)))
        .collect();
    coins.bind(JOINT_SEAL, &[]);
    (coins, rows)
}

/// Logical batch calls for a joint opening, including all tau expansions.
pub fn joint_calls(n: usize) -> usize {
    assert!(n.is_power_of_two());
    2 + 3 * n + 3 * lg(n)
}

/// Sum the linked local residuals of one shared opening. The ordinary
/// segmented proof's independent-claim reduction would not be complete.
pub fn joint_prove(m: &Machine, records: &[Record]) -> Vec<u8> {
    let n = records.len();
    assert!(n.is_power_of_two());
    let (coins, claims) = joint_start(m, records);
    if n == 1 {
        return Vec::new();
    }
    let mut job = Job {
        coins,
        rows: claims.into(),
        grid: vec![E::ZERO; m.degree() + 1],
        proof: Vec::with_capacity(proof_bytes(m, n, false)),
        step: Step::Grid(n / 2),
        eta: E::ONE,
        target: E::ZERO,
        calls: 0,
    };
    while !matches!(job.step, Step::Done) {
        job.tick(m, &[]);
    }
    job.finish().proof
}

/// Records must be recomputed by the joint opening verifier. This checks
/// sum_i R_{i,0}=0 and all R_{i,r}=0 for r>0, using the joint random mix.
pub fn joint_verify(m: &Machine, records: &[Record], proof: &[u8]) -> Res<()> {
    let n = records.len();
    if !n.is_power_of_two() || proof.len() != proof_bytes(m, n, false) {
        return Err("joint batch dimensions");
    }
    for rec in records {
        if rec.p.len() != m.g
            || rec.rows.len() != m.layers.len()
            || rec
                .rows
                .iter()
                .zip(m.layers.iter().rev())
                .any(|(row, layer)| row.bits.len() != lg(layer.input))
        {
            return Err("joint record shape");
        }
    }
    let (coins, claims) = joint_start(m, records);
    let mut r = Reader::new(proof);
    let claim = read_bound(m, &claims, coins, E::ONE, &mut r)?;
    if r.left() != 0 || m.evaluate(&claim.y) != claim.value {
        return Err("joint batch residual");
    }
    Ok(())
}

/// Batch a fresh set of already-checked records. The boolean selects the
/// proof layout. For incremental generation use Online::push.
pub fn prove(m: &Machine, records: &[Claim], online: bool) -> Vec<u8> {
    if records.len() < 2 {
        return Vec::new();
    }
    if !online {
        return reduce(m, records, Role::Flat).proof;
    }
    let mut proof = Vec::with_capacity(proof_bytes(m, records.len(), true));
    let mut claims = Vec::new();
    for (start, k) in partition(records.len()) {
        let c = reduce(m, &records[start..start + k], Role::Interval(start));
        proof.extend_from_slice(&c.proof);
        claims.push(c.claim);
    }
    let last = reduce(m, &claims, Role::Join(records.len()));
    proof.extend_from_slice(&last.proof);
    proof
}

/// Parse a fixed-length appendix. Exactly one evaluation of the wiring
/// polynomial is needed for every nonempty well-formed set of records.
pub fn verify(m: &Machine, records: &[Claim], online: bool, proof: &[u8]) -> Res<()> {
    if proof.len() != proof_bytes(m, records.len(), online) {
        return Err("wrong batch length");
    }
    if records.is_empty() {
        return Ok(());
    }
    if records.iter().any(|rec| rec.y.len() != m.arity()) {
        return Err("wrong claim length");
    }
    let mut r = Reader::new(proof);
    let claim = if online {
        let mut claims = Vec::new();
        for (start, k) in partition(records.len()) {
            claims.push(read(
                m,
                &records[start..start + k],
                Role::Interval(start),
                &mut r,
            )?);
        }
        read(m, &claims, Role::Join(records.len()), &mut r)?
    } else {
        read(m, records, Role::Flat, &mut r)?
    };
    if r.left() != 0 || m.evaluate(&claim.y) != claim.value {
        return Err("batch residual");
    }
    Ok(())
}

// These intervals are being reduced after n arrivals. Iterate from the
// shortest to longest scale. Jobs whose deadlines exceed the horizon are
// omitted. Each scale has at most one job.
fn in_flight(n: usize, horizon: usize) -> Vec<(usize, usize)> {
    let mut k = 2;
    let mut out = Vec::new();
    while k <= n {
        let end = n / k * k;
        if k <= horizon - end {
            out.push((end - k, k))
        }
        k *= 2;
    }
    out
}

/// Work and cached reductions for a single append-only sequence. A record
/// arrives when its common proof becomes available, even if the path to a
/// state from that proof changes on later publications.
#[derive(Clone)]
pub struct Online {
    id: Hash,
    horizon: usize,
    records: Vec<Claim>,
    pending: BTreeMap<usize, Job>,
    ready: BTreeMap<(usize, usize), Reduced>,
    calls: usize,
}

impl Online {
    pub fn new(m: &Machine, horizon: usize) -> Self {
        assert!(horizon <= 1usize << 40);
        Self {
            id: m.id,
            horizon,
            records: Vec::new(),
            pending: BTreeMap::new(),
            ready: BTreeMap::new(),
            calls: 0,
        }
    }
    pub fn evaluations(&self) -> usize {
        self.calls
    }

    /// Returns exactly the same appendix as an online-layout proof built
    /// from scratch at this prefix. Never trust a cached record at verification.
    pub fn push(&mut self, m: &Machine, record: Claim) -> Vec<u8> {
        let n = self.records.len() + 1;
        assert!(n <= self.horizon && m.id == self.id && record.y.len() == m.arity());
        self.records.push(record);

        // Three work units per active scale. The last unit of a size-k
        // job runs on its kth following arrival since 3k-2>3(k-1).
        for (start, k) in in_flight(n - 1, self.horizon) {
            let job = self.pending.get_mut(&k).unwrap();
            let before = job.calls;
            for _ in 0..3 {
                job.tick(m, &self.records[start..start + k]);
            }
            self.calls += job.calls - before;
            if n == start + 2 * k {
                let reduced = self.pending.remove(&k).unwrap().finish();
                self.ready.insert((start, k), reduced);
            }
        }
        for (start, k) in in_flight(n, self.horizon) {
            if n == start + k {
                self.pending
                    .insert(k, Job::new(m, k, Role::Interval(start)));
            }
        }

        let blocks = partition(n);
        self.ready
            .retain(|key, _| blocks.binary_search(key).is_ok());
        let mut rows = Vec::with_capacity(blocks.len());
        let mut proof = Vec::with_capacity(proof_bytes(m, n, true));
        for (start, k) in blocks {
            if k == 1 {
                rows.push(self.records[start].clone());
            } else {
                let c = &self.ready[&(start, k)];
                proof.extend_from_slice(&c.proof);
                rows.push(c.claim.clone());
            }
        }
        self.calls += evaluations(m, rows.len(), false);
        let top = reduce(m, &rows, Role::Join(n));
        proof.extend_from_slice(&top.proof);
        proof
    }

    /// Exact logical byte length of save(), excluding any caller-owned
    /// presentation, immutable public program, and vector capacities.
    pub fn retained_bytes(&self) -> usize {
        let row = self.records.first().map_or(0, claim_bytes);
        let base = 64 + row * self.records.len();
        let pending = self
            .pending
            .values()
            .map(|job| {
                let folding = matches!(job.step, Step::Fold(..)) as usize;
                // Seed, eta, target, the pending fold scalar and the grid.
                32 + EXT_BYTES * (2 + folding + job.grid.len())
                    + row * job.rows.len()
                    + job.proof.len()
            })
            .sum::<usize>();
        let ready = self
            .ready
            .values()
            .map(|c| row + c.proof.len())
            .sum::<usize>();
        base + pending + ready
    }

    /// Trusted prover checkpoint. Interval locations, lengths and cursors
    /// are all implicit in the public scheduler and current record count.
    pub fn save(&self) -> Vec<u8> {
        fn write_row(buf: &mut Vec<u8>, r: &Claim) {
            for v in &r.y {
                buf.extend_from_slice(&v.bytes())
            }
            buf.extend_from_slice(&r.value.bytes());
        }
        let mut buf = Vec::with_capacity(self.retained_bytes());
        buf.extend_from_slice(b"S17BAT01");
        buf.extend_from_slice(&self.id);
        buf.extend_from_slice(&words(&[
            self.horizon as u64,
            self.calls as u64,
            self.records.len() as u64,
        ]));
        for r in &self.records {
            write_row(&mut buf, r)
        }
        for job in self.pending.values() {
            buf.extend_from_slice(&job.coins.state);
            buf.extend_from_slice(&job.eta.bytes());
            buf.extend_from_slice(&job.target.bytes());
            if let Step::Fold(_, z) = job.step {
                buf.extend_from_slice(&z.bytes())
            }
            buf.extend_from_slice(&fields(&job.grid));
            for row in &job.rows {
                write_row(&mut buf, row)
            }
            buf.extend_from_slice(&job.proof);
        }
        for c in self.ready.values() {
            write_row(&mut buf, &c.claim);
            buf.extend_from_slice(&c.proof);
        }
        debug_assert_eq!(buf.len(), self.retained_bytes());
        buf
    }

    /// Restores an honest private checkpoint. Structural checks do not
    /// authenticate its contents. No checkpoint is used by verify().
    pub fn restore(m: &Machine, data: &[u8]) -> Res<Self> {
        let mut r = Reader::new(data);
        if r.take(8)? != b"S17BAT01" || r.hash()? != m.id {
            return Err("batch checkpoint header");
        }
        let horizon = r.scalar()? as usize;
        let calls = u64::from_le_bytes(r.take(8)?.try_into().unwrap()) as usize;
        let n = r.scalar()? as usize;
        let row = EXT_BYTES * (m.arity() + 1);
        if n > horizon || horizon > 1usize << 40 || n > r.left() / row {
            return Err("batch checkpoint dimensions");
        }
        let mut st = Self::new(m, horizon);
        st.calls = calls;
        let read_row = |s: &mut Reader<'_>| -> Res<Claim> {
            Ok(Claim {
                y: s.fields(m.arity())?,
                value: s.ext()?,
            })
        };
        for _ in 0..n {
            st.records.push(read_row(&mut r)?);
        }
        for (start, k) in in_flight(n, horizon) {
            let coins = Coins { state: r.hash()? };
            let eta = r.ext()?;
            let target = r.ext()?;
            let units = 3 * (n - start - k);
            let (step, count, round_count, evals) = if units < k {
                (Step::Read(units), units, 0, 0)
            } else {
                let mut left = units - k;
                let mut len = k;
                while left >= len {
                    left -= len;
                    len /= 2;
                }
                let completed = lg(k) - lg(len);
                let pairs = k - len;
                if left < len / 2 {
                    (Step::Grid(len / 2 - left), len, completed, pairs + left)
                } else {
                    (
                        Step::Fold(len - left, r.ext()?),
                        len - (left - len / 2),
                        completed + 1,
                        pairs + len / 2,
                    )
                }
            };
            let grid = r.fields(m.degree() + 1)?;
            let mut rows = VecDeque::with_capacity(k);
            for _ in 0..count {
                rows.push_back(read_row(&mut r)?)
            }
            let proof = r.take(EXT_BYTES * m.degree() * round_count)?.to_vec();
            st.pending.insert(
                k,
                Job {
                    coins,
                    eta,
                    target,
                    grid,
                    rows,
                    proof,
                    step,
                    calls: m.degree() * evals,
                },
            );
        }
        for (start, k) in partition(n) {
            if k > 1 {
                let claim = read_row(&mut r)?;
                let proof = r.take(proof_bytes(m, k, false))?.to_vec();
                st.ready.insert((start, k), Reduced { claim, proof });
            }
        }
        if r.left() != 0 {
            return Err("trailing batch checkpoint");
        }
        Ok(st)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::field::ark_polynomial as at;

    fn sample(k: usize) -> E {
        let x = k as u64 + 3;
        crate::from_prefix([x * x, 7 * x, MOD - x, x * x * x])
    }

    #[test]
    fn finite_differences_and_endpoints() {
        for d in [1, 2, 3, 8, 40, 95, 113] {
            let c: Vec<_> = (0..=d).map(sample).collect();
            let grid: Vec<_> = (0..=d).map(|i| at(&c, E::from(i as u64))).collect();
            assert_eq!(interpolate(&grid), c);
            let mut msg = c[1..].to_vec();
            msg[0] = grid[1];
            for eta in [E::ZERO, E::ONE, sample(123)] {
                let mut coins = Coins::new(b"test");
                let (z, y) = challenge(&mut coins, eta, grid[0] + eta * grid[1], &msg);
                assert_eq!(at(&c, z), y);
            }
        }
    }

    #[test]
    fn delayed_cover_and_wire_size() {
        for n in 0..=4096 {
            let mut end = 0;
            let mut histogram = [0; 14];
            for (start, size) in partition(n) {
                assert_eq!(start, end);
                assert!(size.is_power_of_two() && start % size == 0);
                assert!(size == 1 || start + 2 * size <= n);
                assert!(start / (2 * size) * (2 * size) + 4 * size > n);
                end += size;
                histogram[lg(size)] += 1;
            }
            assert_eq!(end, n);
            assert!(histogram.iter().all(|&j| j <= 3));
        }
        let m = Machine::fixture(4, 1024, 3, 4);
        assert_eq!(m.degree(), 40);
        assert_eq!(m.clone().grouped(5).degree(), 8);
        for (n, flat, online) in [(8, 3, 5), (16, 4, 9), (64, 6, 18)] {
            assert_eq!(proof_bytes(&m, n, false), EXT_BYTES * m.degree() * flat);
            assert_eq!(proof_bytes(&m, n, true), EXT_BYTES * m.degree() * online);
        }
    }

    fn local(m: &Machine, i: usize) -> Claim {
        let y: Vec<_> = (0..m.arity()).map(|j| sample(500 * i + j)).collect();
        let value = m.evaluate(&y);
        Claim { y, value }
    }

    #[test]
    fn line_degrees_on_arbitrary_inputs() {
        for (g, w, h) in [(1, 1, 1), (1, 2, 4), (4, 8, 2), (16, 32, 3), (4, 64, 5)] {
            for bits in [0, 1, 2, 3, 5, 10] {
                let m = Machine::fixture(g, w, h, 1).grouped(bits);
                let lo = local(&m, 1);
                let hi = local(&m, 2);
                let f = |z| {
                    let mut y = lo.clone();
                    blend(&mut y, &hi, z);
                    m.evaluate(&y.y) - y.value
                };
                let grid: Vec<_> = (0..=m.degree()).map(|i| f(E::from(i as u64))).collect();
                let c = interpolate(&grid);
                for z in [sample(97), sample(43), -E::ONE] {
                    assert_eq!(f(z), at(&c, z));
                }
            }
        }
    }

    #[test]
    fn batch_and_resume_every_prefix() {
        for group in [0, 1, 3] {
            let m = Machine::fixture(2, 4, 1, 2).grouped(group);
            let mut online = Online::new(&m, 37);
            let mut records = Vec::new();
            for n in 0..=37 {
                let prefix = if n == 0 {
                    Vec::new()
                } else {
                    let item = local(&m, n);
                    records.push(item.clone());
                    online.push(&m, item)
                };
                for layout in [false, true] {
                    let proof = prove(&m, &records, layout);
                    assert_eq!(proof.len(), proof_bytes(&m, n, layout));
                    if layout {
                        assert_eq!(proof, prefix);
                    }
                    verify(&m, &records, layout, &proof).unwrap();
                    if !records.is_empty() {
                        let mut bad = records.clone();
                        bad[n / 2].value += E::ONE;
                        assert!(verify(&m, &bad, layout, &proof).is_err());
                        if n == 7 {
                            // Even a fresh proof for the altered claims must fail.
                            let forged = prove(&m, &bad, layout);
                            assert!(verify(&m, &bad, layout, &forged).is_err());
                        }
                    }
                }
                let checkpoint = online.save();
                assert_eq!(checkpoint.len(), online.retained_bytes());
                let calls = online.evaluations();
                online = Online::restore(&m, &checkpoint).unwrap();
                assert_eq!(checkpoint, online.save());
                assert_eq!(calls, online.evaluations());
                assert!(Online::restore(&m, &checkpoint[1..]).is_err());
                assert!(Online::restore(&m, &checkpoint[..checkpoint.len() - 1]).is_err());
            }
            // Every launched block has finished by this deadline. Count all
            // of them independently, plus the top joins of every prefix.
            let joins = (1..=37)
                .map(|n| evaluations(&m, partition(n).len(), false))
                .sum::<usize>();
            let jobs = (1..=5)
                .map(|l| {
                    let k = 1usize << l;
                    (37 / k - 1) * evaluations(&m, k, false)
                })
                .sum::<usize>();
            assert_eq!(online.evaluations(), jobs + joins);
        }
    }

    #[test]
    fn joint_aggregate_and_independent_zero_checks() {
        for bits in [0, 2, 5] {
            let m = Machine::fixture(2, 8, 2, 2).grouped(bits);
            // Every positive-index equation is zero. Only R0 differs.
            let make = |i: usize| Record {
                alpha: sample(3 + i),
                top: sample(60 + i),
                rows: m
                    .layers
                    .iter()
                    .rev()
                    .enumerate()
                    .map(|(r, l)| {
                        Row::new(
                            sample(5 + i + r),
                            sample(7 + i + r),
                            E::ONE,
                            sample(11 + i + r),
                            vec![sample(i + r); lg(l.input)],
                        )
                    })
                    .collect(),
                r0: sample(1 + i),
                r1: E::ZERO,
                r2: E::ZERO,
                p: vec![E::ZERO; m.g],
            };
            assert!(joint_verify(&m, &[], &[]).is_err());
            assert!(joint_verify(&m, &[make(0), make(1), make(2)], &[]).is_err());
            for n in [1, 2, 4, 8, 16] {
                let mut rows: Vec<_> = (0..n).map(make).collect();
                let excess = rows.iter().map(|r| r.r0).sum::<E>();
                rows[0].r0 -= excess;
                if n > 1 {
                    assert!(rows[1].check(&m).is_err());
                }
                let proof = joint_prove(&m, &rows);
                assert_eq!(proof.len(), EXT_BYTES * m.degree() * lg(n));
                assert_eq!(joint_calls(n), 2 + 3 * n + 3 * lg(n));
                joint_verify(&m, &rows, &proof).unwrap();
                rows[0].r0 += E::ONE;
                let bad = joint_prove(&m, &rows);
                assert!(joint_verify(&m, &rows, &bad).is_err());
                rows[0].r0 -= E::ONE;
                if n > 1 {
                    let mut tamper = proof.clone();
                    tamper[0] ^= 1;
                    assert!(joint_verify(&m, &rows, &tamper).is_err());
                    assert!(joint_verify(&m, &rows, &proof[1..]).is_err());
                    // A single tau shared by all tiles would allow these two
                    // opposite errors at the same layer to cancel.
                    for (i, item) in rows.iter_mut().take(2).enumerate() {
                        let top = &mut item.rows[0];
                        top.u = E::ZERO;
                        top.f = E::ONE;
                        top.ell = E::ZERO;
                        top.beta = E::ZERO;
                        top.j = E::ZERO;
                        top.i = if i == 0 { E::ONE } else { -E::ONE };
                    }
                    let forged = joint_prove(&m, &rows);
                    assert!(joint_verify(&m, &rows, &forged).is_err());
                }
                rows[0].p.clear();
                assert!(joint_verify(&m, &rows, &proof).is_err());
            }
        }
    }

    #[test]
    fn reject_noncanonical_and_reordered() {
        let m = Machine::fixture(2, 8, 2, 3);
        for layout in [false, true] {
            let mut rows: Vec<_> = (1..=6).map(|i| local(&m, i)).collect();
            let proof = prove(&m, &rows, layout);
            verify(&m, &rows, layout, &proof).unwrap();
            assert!(verify(&m, &rows, !layout, &proof).is_err());
            let mut broken = proof.clone();
            broken[..8].copy_from_slice(&MOD.to_le_bytes());
            assert!(verify(&m, &rows, layout, &broken).is_err());
            broken = proof.clone();
            broken.push(0);
            assert!(verify(&m, &rows, layout, &broken).is_err());
            assert!(verify(&m, &rows, layout, &proof[..proof.len() - 1]).is_err());
            for i in (0..proof.len()).step_by(EXT_BYTES) {
                broken = proof.clone();
                broken[i] ^= 1;
                assert!(verify(&m, &rows, layout, &broken).is_err());
            }
            rows.swap(0, 1);
            assert!(verify(&m, &rows, layout, &proof).is_err());
            rows[4].y.pop();
            assert!(verify(&m, &rows, layout, &proof).is_err());
        }
    }
}
