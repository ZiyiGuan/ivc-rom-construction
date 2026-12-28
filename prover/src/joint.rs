//! K local time arguments, one global state commitment and opening.
//! Each layer including the bottom is quadratic. Its second measurement
//! uses an independent beta. A separate zeta batches the K final claims.
use crate::local::{read_rows, reduce_rows, weighted};
use crate::*;
const PLAN: u64 = 0x170910;
const ZETA: u64 = 0x170911;

pub struct JointSpan<'a> {
    inst: Installed<'a>,
    k: usize,
    b: usize,
}
fn linear(
    x: &[u64],
    end: &[u64],
    wire: &[E],
    n: usize,
    rho: E,
    z: E,
    k: usize,
    top: E,
    claim: &Boundary,
) -> E {
    let shift = z.pow(k);
    let start = shift * z;
    shift * (top - rho.pow(n - 1) * weighted(wire, end))
        + start * (weighted(&geom(z, x.len()), x) + z.pow(x.len()) * claim.value)
}
impl<'a> JointSpan<'a> {
    pub fn new(m: &'a Machine, a: &'a Plan, k: usize) -> Self {
        assert!(k.is_power_of_two() && k <= a.n);
        let span = Self {
            inst: Installed::new(m, a),
            k,
            b: a.n / k,
        };
        assert!(span.bytes(true) <= isize::MAX as usize - 8 * m.g);
        span
    }
    fn initial(&self, x: &[u64], end: &[u64]) -> Coins {
        let mut coins = self.inst.coins(x, end);
        // Fresh protocol binding before any roots are queried.
        coins.bind(PLAN, &words(&[self.k as u64]));
        coins
    }
    pub fn bytes(&self, batched: bool) -> usize {
        let m = self.inst.m;
        let size = |n| {
            EXT_BYTES
                * (1 + m
                    .layers
                    .iter()
                    .map(|l| 1 + 2 * (lg(l.input) + lg(n)))
                    .sum::<usize>())
        };
        let extra = if batched {
            batch::proof_bytes(m, self.k, false)
        } else {
            0
        };
        let common = self.inst.certificate_bytes() - size(self.inst.a.n);
        self.k
            .checked_mul(size(self.b))
            .and_then(|n| n.checked_add(common))
            .and_then(|n| n.checked_add(extra))
            .expect("joint proof exceeds addressable memory")
    }
    pub fn begin(&self, x: &[u64], warm: usize) -> Job {
        self.prepare(x, warm, false)
    }
    pub fn prepare(&self, x: &[u64], warm: usize, cache: bool) -> Job {
        let a = self.inst.a;
        let m = self.inst.m;
        assert!(warm >= self.k + 3 && warm <= a.n);
        let mut saved = std::collections::VecDeque::new();
        let (cur, starts) = if cache {
            let mut y = x.to_vec();
            let mut starts = Vec::with_capacity(a.n * a.g);
            for _ in 0..self.k {
                let (z, mut rows) = m.trajectory(&y, self.b, true);
                y = z;
                starts.extend(std::mem::take(&mut rows[0]));
                saved.push_back(rows);
            }
            (y, starts)
        } else {
            m.starts(x, a.n)
        };
        let mut coins = self.initial(x, &cur);
        let (claim, index) = auth::prepare(a, &starts, &mut coins);
        let prepared = Prepared {
            common: words(&cur),
            index,
            starts,
            end: cur,
        };
        let root = open::commit(a, &prepared.starts);
        coins.bind(1, &root);
        let alpha = coins.scalar(0);
        let rho = coins.scalar(1);
        let mut state = Job {
            saved,
            prepared,
            coins,
            wire: geom(alpha, a.g),
            rho,
            claim,
            reductions: vec![],
            warm,
            now: 1,
            pending: None,
            appendix: vec![],
        };
        state.prepared.common.extend(root);
        state
    }
    fn records(&self, x: &[u64], time: usize, y: &[u64], proof: &[u8]) -> Res<Vec<Record>> {
        let m = self.inst.m;
        let a = self.inst.a;
        if x.len() != a.g
            || y.len() != a.g
            || x.iter().chain(y).any(|&w| w >= MOD)
            || time == 0
            || time > a.n
            || proof.len() != self.bytes(false)
        {
            return Err("joint statement");
        }
        let (common, path) = proof.split_at(proof.len() - auth::visible(a));
        let mut r = Reader::new(common);
        let end = r.state(a.g)?;
        let mut coins = self.initial(x, &end);
        let (claim, anchor) = auth::recover(a, path, time.min(a.n - 1), &mut coins)?;
        if (if time == a.n { &end } else { &anchor }) != y {
            return Err("joint output");
        }
        let root = r.hash()?;
        coins.bind(1, &root);
        let alpha = coins.scalar(0);
        let rho = coins.scalar(1);
        let wire = geom(alpha, a.g);
        let mut records = vec![];
        let mut times = vec![];
        let mut msum = E::ZERO;
        let factors = geom(rho.pow(self.b), self.k);
        for scale in factors {
            let (top, rows, prev, _) = read_rows(m, self.b, rho, &mut coins, &mut r)?;
            times.push(prev);
            msum += scale * top;
            records.push(Record {
                alpha,
                top,
                rows,
                r0: E::ZERO,
                r1: E::ZERO,
                r2: E::ZERO,
                p: vec![],
            });
        }
        coins.bind(ZETA, &[]);
        let zeta = coins.scalar(0);
        let o = open::Joint {
            a,
            times: &times,
            wire: &wire,
            rho,
            zeta,
            claim: &claim,
        };
        let (c, t, p) = open::joint_verify(&o, root, &mut coins, &mut r)?;
        if r.left() != 0 {
            return Err("joint trailing bytes");
        }
        for ((rec, v), scale) in records.iter_mut().zip(p).zip(geom(zeta, self.k)) {
            rec.r1 = t * scale;
            rec.p = v;
        }
        // c already includes every term depending on the switches. Pay
        // each global constant, including the shared top bias, just once.
        records[0].r0 = c + t * linear(x, &end, &wire, a.n, rho, zeta, self.k, msum, &claim);
        records[0].r2 = t * zeta.pow(self.k) * rho.sum_pow(a.n);
        Ok(records)
    }
    pub fn verify(
        &self,
        x: &[u64],
        time: usize,
        y: &[u64],
        proof: &[u8],
        batched: bool,
    ) -> Res<()> {
        if proof.len() != self.bytes(batched) {
            return Err("joint length");
        }
        let (local, extra) = proof.split_at(self.bytes(false));
        let records = self.records(x, time, y, local)?;
        let m = self.inst.m;
        if batched {
            return batch::joint_verify(m, &records, extra);
        }
        let mut sum = E::ZERO;
        for rec in &records {
            let residual = m.residuals(&rec.raw(m));
            if residual[1..].iter().any(|&r| r != E::ZERO) {
                return Err("joint zero branch");
            }
            sum += residual[0];
        }
        if sum != E::ZERO {
            return Err("joint sum");
        }
        Ok(())
    }
    pub fn verify_prefix(
        &self,
        x: &[u64],
        time: usize,
        warm: usize,
        y: &[u64],
        proof: &[u8],
        batched: bool,
    ) -> Res<()> {
        let a = self.inst.a;
        if warm < self.k + 3
            || warm > a.n
            || time == 0
            || time > a.n
            || x.len() != a.g
            || y.len() != a.g
            || x.iter().chain(y).any(|&w| w >= MOD)
        {
            return Err("joint prefix dimensions");
        }
        let mut r = Reader::new(proof);
        if r.state(a.g)? != y {
            return Err("joint prefix header");
        }
        if time < warm {
            if r.left() == 0 && self.inst.m.run(x, time) == y {
                Ok(())
            } else {
                Err("joint replay")
            }
        } else {
            self.verify(x, time, y, r.take(r.left())?, batched)
        }
    }
}

pub struct Job {
    saved: std::collections::VecDeque<Vec<Vec<u64>>>,
    prepared: Prepared,
    coins: Coins,
    wire: Vec<E>,
    rho: E,
    claim: Boundary,
    reductions: Vec<local::Reduction>,
    warm: usize,
    now: usize,
    pending: Option<Box<open::Pending>>,
    appendix: Vec<u8>,
}
impl Job {
    pub fn retained(&self) -> usize {
        let p = &self.prepared;
        std::mem::size_of::<Self>()
            + self.saved.capacity() * std::mem::size_of::<Vec<Vec<u64>>>()
            + self
                .saved
                .iter()
                .map(|v| {
                    v.capacity() * std::mem::size_of::<Vec<u64>>()
                        + v.iter().map(|x| 8 * x.capacity()).sum::<usize>()
                })
                .sum::<usize>()
            + 8 * (p.starts.capacity() + p.end.capacity())
            + p.common.capacity()
            + p.index.capacity()
            + self.appendix.capacity()
            + EXT_BYTES * (self.wire.capacity() + self.claim.time.capacity())
            + self.pending.as_ref().map_or(0, |p| p.retained())
            + self.reductions.capacity() * std::mem::size_of::<local::Reduction>()
            + self
                .reductions
                .iter()
                .map(|r| EXT_BYTES * (r.prev.capacity() + r.out.capacity()))
                .sum::<usize>()
    }
    pub fn advance(&mut self, s: &JointSpan<'_>, batched: bool) {
        let m = s.inst.m;
        let a = s.inst.a;
        assert!(self.now < a.n);
        self.now += 1;
        if self.now > self.warm {
            return;
        }
        let p = &mut self.prepared;
        if self.now <= s.k + 1 {
            let i = self.now - 2;
            let start = i * s.b * a.g;
            let end = start + s.b * a.g;
            let mut rows = if let Some(mut r) = self.saved.pop_front() {
                r[0] = p.starts[start..end].to_vec();
                r
            } else {
                m.hidden_rows(&p.starts[start..end])
            };
            let y = if i + 1 == s.k {
                &p.end[..]
            } else {
                &p.starts[end..end + a.g]
            };
            self.reductions.push(reduce_rows(
                m,
                s.b,
                &mut rows,
                false,
                y,
                &self.wire,
                self.rho,
                &mut self.coins,
                &mut p.common,
            ));
            return;
        }
        if self.now == s.k + 2 {
            self.coins.bind(ZETA, &[]);
            let zeta = self.coins.scalar(0);
            let mut times = vec![];
            let mut outs = vec![];
            let mut target = E::ZERO;
            let mut top = E::ZERO;
            let bias = self.reductions[0].bias;
            for ((u, w), r) in geom(zeta, s.k)
                .into_iter()
                .zip(geom(self.rho.pow(s.b), s.k))
                .zip(std::mem::take(&mut self.reductions))
            {
                times.push(r.prev);
                outs.push(r.out);
                target += u * r.h;
                top += w * r.top;
            }
            target += linear(
                &p.starts[..a.g],
                &p.end,
                &self.wire,
                a.n,
                self.rho,
                zeta,
                s.k,
                top,
                &self.claim,
            ) + zeta.pow(s.k) * bias * self.rho.sum_pow(a.n);
            let o = open::Joint {
                a,
                times: &times,
                wire: &self.wire,
                rho: self.rho,
                zeta,
                claim: &self.claim,
            };
            self.pending = Some(Box::new(open::Pending::joint(
                &o,
                &p.starts,
                &outs,
                target,
                self.coins.clone(),
            )));
            return;
        }
        let open = self.pending.as_mut().unwrap();
        let n = open.remaining().div_ceil(self.warm + 1 - self.now);
        open.advance(a, &p.starts, n);
        if self.now == self.warm {
            let (_, extra) = self.pending.take().unwrap().finish();
            p.common.extend(extra);
            p.common.shrink_to_fit();
            assert_eq!(p.common.len() + auth::visible(a), s.bytes(false));
            if batched {
                let records = s
                    .records(&p.starts[..a.g], a.n, &p.end, &p.proof(a, a.n))
                    .unwrap();
                self.appendix = batch::joint_prove(m, &records);
            }
        }
    }
    pub fn publish(&self, s: &JointSpan<'_>) -> Vec<u8> {
        let a = s.inst.a;
        let t = self.now;
        let p = &self.prepared;
        let mut proof = if t == a.n {
            words(&p.end)
        } else {
            words(&p.starts[t * a.g..(t + 1) * a.g])
        };
        if t >= self.warm {
            proof.extend_from_slice(&p.common);
            proof.extend(auth::disclose(a, &p.index, t.min(a.n - 1)));
            proof.extend_from_slice(&self.appendix);
        }
        proof
    }
}
