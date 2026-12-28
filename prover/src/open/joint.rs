//! One committed table, one opening, and a separate time basis for
//! each disjoint tile. The wire vectors are recovered by the wiring
//! proof. They never appear as supplementary inputs to the verifier.
use super::*;

pub struct Joint<'a> {
    pub a: &'a Plan,
    pub times: &'a [Vec<E>],
    pub wire: &'a [E],
    pub rho: E,
    pub zeta: E,
    pub claim: &'a Boundary,
}
impl Joint<'_> {
    fn check(&self) -> Res<()> {
        let k = self.times.len();
        if !k.is_power_of_two()
            || k > self.a.n
            || self.wire.len() != self.a.g
            || self.claim.time.len() != lg(self.a.n)
            || self.times.iter().any(|v| v.len() != lg(self.a.n / k))
        {
            return Err("joint shape");
        }
        Ok(())
    }

    // Build each row exactly once. Weight at global time zero is the
    // public start term instead of the shifted geometric contribution.
    fn weights(&self, outs: &[Vec<E>]) -> Vec<E> {
        assert!(self.check().is_ok());
        let (n, g, k) = (self.a.n, self.a.g, self.times.len());
        assert_eq!(outs.len(), k);
        let shift = self.zeta.pow(k);
        let start = shift * self.zeta;
        let folded = start * self.zeta.pow(g);
        let anchor = geom(self.zeta, g);
        let path = basis(&self.claim.time);
        let theta = geom(self.claim.theta, g);
        let mut weights = Vec::with_capacity(n * g);
        let mut power = E::ONE;
        let mut geometric = shift;
        for (i, time) in self.times.iter().enumerate() {
            assert_eq!(outs[i].len(), g);
            for (t, weight) in basis(time).into_iter().enumerate() {
                let row = i * (n / k) + t;
                let selected = folded * path[row];
                let local = weight * power;
                for j in 0..g {
                    let global = if row == 0 {
                        start * anchor[j]
                    } else {
                        geometric * self.wire[j]
                    };
                    weights.push(global + selected * theta[j] + local * outs[i][j]);
                }
                if row != 0 {
                    geometric *= self.rho;
                }
            }
            power *= self.zeta;
        }
        weights
    }
}

// Evaluate the two transmitted coefficients in each quadratic block
// round. Only the very first round reads base-field data.
fn coefficients<T>(data: &[T], w: &[E], l: usize, minus: impl Fn(T, T) -> T) -> [E; 2]
where
    T: Copy,
    E: std::ops::Mul<T, Output = E>,
{
    let mut c0 = E::ZERO;
    let mut c2 = E::ZERO;
    for (x, y) in data.chunks_exact(2 * l).zip(w.chunks_exact(2 * l)) {
        for j in 0..l {
            c0 += y[j] * x[j];
            c2 += (y[j + l] - y[j]) * minus(x[j + l], x[j]);
        }
    }
    [c0, c2]
}

fn fold(v: &mut Vec<E>, l: usize, z: E) {
    for i in 0..v.len() / (2 * l) {
        for j in 0..l {
            let pos = i * 2 * l + j;
            v[i * l + j] = v[pos] + z * (v[pos + l] - v[pos]);
        }
    }
    v.truncate(v.len() / 2);
}

impl Pending {
    /// Perform the dense block reduction now. All subsequent cosets can
    /// pause and resume through the ordinary Pending interface.
    pub fn joint(o: &Joint<'_>, starts: &[u64], outs: &[Vec<E>], target: E, coins: Coins) -> Self {
        Self::dense(o.a, starts, o.weights(outs), target, coins)
    }

    pub(super) fn dense(a: &Plan, starts: &[u64], mut w: Vec<E>, target: E, coins: Coins) -> Self {
        assert_eq!(starts.len(), a.n * a.g);
        assert_eq!(starts.len(), w.len());
        let mut job = Self::empty(a, target, coins);
        let mut v = Vec::new();
        let mut z = Vec::new();
        while w.len() > a.l {
            let msg = if z.is_empty() {
                coefficients(starts, &w, a.l, sub)
            } else {
                coefficients(&v, &w, a.l, |x, y| x - y)
            };
            job.coins.send(&mut job.dst, 105, &msg);
            let u = block_coin(&job.coins, &z, a.layers.is_empty());
            job.target = ((u - E::ONE) * msg[1] + job.target - msg[0] - msg[0]) * u + msg[0];
            if z.is_empty() {
                v.reserve(starts.len() / 2);
                for x in starts.chunks_exact(2 * a.l) {
                    for j in 0..a.l {
                        v.push(E::from(x[j]) + u * sub(x[j + a.l], x[j]));
                    }
                }
            } else {
                fold(&mut v, a.l, u);
            }
            fold(&mut w, a.l, u);
            z.push(u);
        }
        if z.is_empty() {
            v.extend(starts.iter().copied().map(E::from));
        }
        v.shrink_to_fit();
        w.shrink_to_fit();
        job.f = v;
        job.w = w;
        job.start_level(a);
        job
    }
}

pub fn joint_prove(
    o: &Joint<'_>,
    starts: &[u64],
    outs: &[Vec<E>],
    target: E,
    coins: &mut Coins,
    dst: &mut Vec<u8>,
) {
    let mut job = Pending::joint(o, starts, outs, target, coins.clone());
    job.advance(o.a, starts, job.remaining());
    let (end, data) = job.finish();
    *coins = end;
    dst.extend_from_slice(&data);
}

/// Compute each tile's transpose separately. For b >= L/G, its high
/// bits select one disjoint slice of the block mix. For b < L/G they
/// select a single block, with the other tile bits in the low row
/// address. This avoids a factor of K on the cost of processing H blocks.
fn projections(o: &Joint<'_>, mix: &[E], bits: &[E], end: &[E]) -> Vec<Vec<E>> {
    let (g, l, k) = (o.a.g, o.a.l, o.times.len());
    let b = o.a.n / k;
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
    let rb = &bits[cg..];
    let mut power = E::ONE;
    let mut result = Vec::with_capacity(k);
    for (i, time) in o.times.iter().enumerate() {
        let mut low = time[..lg(m).min(time.len())].to_vec();
        let mut factor = if b >= m {
            let chunk = b / m;
            dot(&mix[i * chunk..(i + 1) * chunk], &basis(&time[lg(m)..]))
        } else {
            for j in 0..lg(m / b) {
                low.push(E::from(((i >> j) & 1) as u64));
            }
            mix[i * b / m]
        };
        for (&x, &z) in rb.iter().zip(&low) {
            factor *= x * (E::ONE - z) + z;
        }
        factor *= power;
        let mut coeff = vec![E::ZERO; width];
        for (row, y) in end.chunks_exact(width).zip(basis(&low[rb.len()..])) {
            for (v, &x) in coeff.iter_mut().zip(row) {
                *v += x * y;
            }
        }
        result.push(
            (0..g)
                .map(|j| -factor * cw[j % cw.len()] * coeff[j >> cg])
                .collect(),
        );
        power *= o.zeta;
    }
    result
}

/// Accept the linear opening iff all authentication checks pass and
/// c + t*target + sum_i dot(p[i],outs[i]) vanishes.
pub fn joint_verify(
    o: &Joint<'_>,
    root: Hash,
    coins: &mut Coins,
    src: &mut Reader<'_>,
) -> Res<(E, E, Vec<Vec<E>>)> {
    o.check()?;
    let Checks {
        c,
        t,
        mix,
        bits,
        end,
    } = verify_opening(o.a, root, coins, src)?;
    // The ordinary contraction handles every common term exactly once.
    // Its spare output vector depends on prev; its constant does not.
    let common = Opening {
        a: o.a,
        prev: &o.claim.time,
        wire: o.wire,
        rho: o.rho,
        zeta: o.zeta,
        claim: o.claim,
    };
    let (constant, _) = contract(&common, o.zeta.pow(o.times.len()), &mix, &bits, &end);
    Ok((c - constant, t, projections(o, &mix, &bits, &end)))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn e(i: usize) -> E {
        let j = i as u64;
        crate::from_prefix([j + 3, 4 * j + 2, j * j, 13 * j + 7])
    }

    fn check(a: &Plan, k: usize, rho: E, zeta: E) {
        let (n, g, l) = (a.n, a.g, a.l);
        let b = n / k;
        let raw: Vec<_> = (0..n * g).map(|i| ((i + 5) * (3 * i + 7)) as u64).collect();
        let times: Vec<Vec<_>> = (0..k)
            .map(|i| (0..lg(b)).map(|j| e(100 + 8 * i + j)).collect())
            .collect();
        let outs: Vec<Vec<_>> = (0..k).map(|i| geom(e(i + 50), g)).collect();
        let wire = geom(e(7), g);
        let claim = Boundary {
            theta: e(20),
            time: (0..lg(n)).map(|j| e(30 + j)).collect(),
            value: e(1),
        };
        let o = Joint {
            a,
            times: &times,
            wire: &wire,
            rho,
            zeta,
            claim: &claim,
        };
        let mut target = E::ZERO;
        let path = basis(&claim.time);
        let weights = o.weights(&outs);
        for i in 0..k {
            let local = basis(&times[i]);
            for (t, &time) in local.iter().enumerate() {
                let row = i * b + t;
                for j in 0..g {
                    let global = if row == 0 {
                        zeta.pow(k + 1 + j)
                    } else {
                        zeta.pow(k) * rho.pow(row - 1) * wire[j]
                    };
                    let y = global
                        + zeta.pow(i) * time * outs[i][j]
                        + zeta.pow(k + 1 + g) * claim.theta.pow(j) * path[row];
                    assert_eq!(y, weights[row * g + j]);
                    target += y * raw[row * g + j];
                }
            }
        }
        let root = commit(a, &raw);
        let mut prover = Coins::new(&root);
        let mut proof = Vec::new();
        joint_prove(&o, &raw, &outs, target, &mut prover, &mut proof);
        let mut verifier = Coins::new(&root);
        let mut r = Reader::new(&proof);
        let (c, t, p) = joint_verify(&o, root, &mut verifier, &mut r).unwrap();
        assert_eq!(prover.state, verifier.state);
        assert_eq!(r.left(), 0);
        assert_eq!(
            c + t * target + p.iter().zip(&outs).map(|(x, y)| dot(x, y)).sum::<E>(),
            E::ZERO
        );
        assert_eq!(p.len(), k);
        // Independent dense, global-coordinate reconstruction of the
        // transpose. No folding or local address tricks in this check.
        let Checks { mix, bits, end, .. } =
            verify_opening(a, root, &mut Coins::new(&root), &mut Reader::new(&proof)).unwrap();
        for i in 0..k {
            let mut direct = vec![E::ZERO; g];
            for (row, x) in basis(&times[i]).into_iter().enumerate() {
                for (j, y) in direct.iter_mut().enumerate() {
                    let addr = (b * i + row) * g + j;
                    let mut q = x * zeta.pow(i) * mix[addr / l] * end[(addr % l) >> bits.len()];
                    for (h, &beta) in bits.iter().enumerate() {
                        if (addr >> h) & 1 == 0 {
                            q *= beta;
                        }
                    }
                    *y -= q;
                }
            }
            assert_eq!(p[i], direct);
        }
        let mut paused = Pending::joint(&o, &raw, &outs, target, Coins::new(&root));
        while paused.remaining() > 0 {
            paused.advance(a, &raw, 1);
        }
        let (coins, output) = paused.finish();
        assert_eq!(coins.state, prover.state);
        assert_eq!(proof, output);
        let mut wrong = root;
        wrong[0] ^= 4;
        assert!(joint_verify(&o, wrong, &mut Coins::new(&root), &mut Reader::new(&proof)).is_err());
    }

    #[test]
    fn shared_opening() {
        for g in [1, 4, 16] {
            let mut a = Plan {
                g,
                n: 32,
                l: 32,
                b: 4,
                u: 9,
                layers: vec![],
            };
            for i in 0..3 {
                // Zero switches: the quartic-only raw format.
                for k in [1, 2, 4, 8, 16, 32]
                    .into_iter()
                    .filter(|_| DEG == 4 || i > 0)
                {
                    for (rho, zeta) in [(E::ZERO, E::ONE), (E::ONE, E::ZERO), (e(4), e(9))] {
                        check(&a, k, rho, zeta);
                    }
                }
                a.layers.push(Switch {
                    expansion: if i == 0 { 8 } else { 4 },
                    radix: 4,
                    u: 5,
                });
            }
        }
    }
}
