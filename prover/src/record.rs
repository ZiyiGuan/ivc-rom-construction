//! Scalar replay produces the same local equation as the quadratic verifier.
//! The batch polynomial is evaluated on arbitrary interpolated inputs.
//! All inversions, equality tests and power expansions precede interpolation.
use crate::*;

#[derive(Debug, Clone)]
pub struct Row {
    pub i: E,
    pub j: E,
    pub u: E,
    pub f: E,
    pub ell: E,
    pub beta: E,
    pub bits: Vec<E>,
}
impl Row {
    pub fn new(i: E, j: E, u: E, beta: E, bits: Vec<E>) -> Self {
        let (f, beta, ell) = if u == E::ZERO {
            (E::ONE, E::ZERO, E::ZERO)
        } else {
            (E::ZERO, beta, beta * u.inv())
        };
        Self {
            i,
            j,
            u,
            f,
            ell,
            beta,
            bits,
        }
    }
}
#[derive(Debug, Clone)]
pub struct Record {
    pub alpha: E,
    pub top: E,
    /// In proof order, from output down to input.
    pub rows: Vec<Row>,
    pub r0: E,
    pub r1: E,
    pub r2: E,
    pub p: Vec<E>,
}
fn take<'a>(v: &mut &'a [E], n: usize) -> &'a [E] {
    let (a, b) = v.split_at(n);
    *v = b;
    a
}
fn pop(v: &mut &[E]) -> E {
    take(v, 1)[0]
}
fn powers(mut x: E, w: usize) -> Vec<E> {
    (0..lg(w))
        .map(|_| {
            let r = x;
            x *= x;
            r
        })
        .collect()
}
fn reconstruct(p: &[E]) -> Vec<E> {
    let mut v = Vec::with_capacity(1 << p.len());
    v.push(E::ONE);
    for &x in p {
        for i in 0..v.len() {
            v.push(v[i] * x)
        }
    }
    v
}
impl Record {
    pub(crate) fn raw(&self, m: &Machine) -> Vec<E> {
        let mut x = powers(self.alpha, m.g);
        x.push(self.top);
        assert_eq!(self.rows.len(), m.layers.len());
        for (r, l) in self.rows.iter().zip(m.layers.iter().rev()) {
            assert_eq!(r.bits.len(), lg(l.input));
            x.extend([r.i, r.j, r.u, r.f, r.ell, r.beta]);
            x.extend_from_slice(&r.bits);
        }
        x.extend([self.r0, self.r1, self.r2]);
        x.extend_from_slice(&self.p);
        assert_eq!(self.p.len(), m.g);
        x
    }
    /// Exact local baseline. No random linear combination of zero tests.
    pub fn check(&self, m: &Machine) -> Res<()> {
        if m.residuals(&self.raw(m)).iter().any(|&v| v != E::ZERO) {
            return Err("wiring residual");
        }
        Ok(())
    }
    /// Derive the combiner from the complete uncompressed record.
    pub fn claim(&self, m: &Machine) -> Claim {
        let x = self.raw(m);
        let mut seed = Coins::new(&[b"S17RES01".as_slice(), &m.id].concat());
        seed.bind(0x170903, &fields(&x));
        self.at(m, x, seed.scalar(0))
    }
    pub(crate) fn at(&self, m: &Machine, mut x: Vec<E>, tau: E) -> Claim {
        let tau = geom(tau, self.rows.len() + 1);
        if m.group == 0 {
            x.extend(tau)
        } else {
            x = self.compressed(m, &tau)
        }
        debug_assert_eq!(x.len(), m.arity());
        Claim {
            y: x,
            value: E::ZERO,
        }
    }
    fn compressed(&self, m: &Machine, tau: &[E]) -> Vec<E> {
        let s = self.rows.len();
        let mut h = self.r1;
        let mut constant = self.r0;
        let mut scales = vec![(E::ZERO, E::ZERO); s];
        for r in 1..=s {
            let row = &self.rows[s - r];
            constant += h * row.u;
            let b = -h * row.beta;
            let v = h * row.ell + tau[r] * row.f;
            constant += v * row.i;
            h = v * row.j;
            let c = if r == s {
                constant += h * self.top;
                self.r2
            } else {
                -h
            };
            scales[s - r] = (c, b);
        }
        let mut y = Vec::with_capacity(m.arity());
        y.push(constant);
        for part in powers(self.alpha, m.g).chunks(m.group) {
            y.extend(reconstruct(part));
        }
        for (k, row) in self.rows.iter().enumerate() {
            let (c, b) = scales[k];
            y.push(c);
            if k + 1 == s {
                let a = basis(&row.bits);
                y[0] += dot(&a, &self.p);
                y.extend(a.iter().map(|&v| v * b));
                y.extend(a.iter().zip(&self.p).map(|(&v, &p)| p * v * row.beta));
            } else {
                // Blend Bcoef and beta into two copies of the shortest
                // basis block. Each outer product still has degree q.
                let len = first(row.bits.len(), m.group);
                let a = basis(&row.bits[..len]);
                y.extend(a.iter().map(|&z| b * z));
                y.extend(a.iter().map(|&z| row.beta * z));
                y.extend(a);
                for part in row.bits[len..].chunks(m.group) {
                    y.extend(basis(part))
                }
            }
        }
        y
    }
}
fn first(k: usize, group: usize) -> usize {
    if k == 0 {
        0
    } else {
        (k - 1) % group + 1
    }
}
fn tensor(lo: &[E], hi: &[E]) -> Vec<E> {
    if hi.len() == 1 && hi[0] == E::ONE {
        return lo.to_vec();
    }
    let mut r = Vec::with_capacity(lo.len() * hi.len());
    for &a in hi {
        r.extend(lo.iter().map(|&b| a * b))
    }
    r
}
fn product(v: &mut &[E], k: usize, group: usize) -> Vec<E> {
    if k == 0 {
        return vec![E::ONE];
    }
    let mut out = take(v, 1 << k.min(group)).to_vec();
    for start in (group..k).step_by(group) {
        out = tensor(&out, take(v, 1 << (k - start).min(group)));
    }
    out
}
fn elements(k: usize, group: usize) -> usize {
    (0..k).step_by(group).map(|j| 1 << group.min(k - j)).sum()
}

impl Machine {
    pub fn arity(&self) -> usize {
        if self.group == 0 {
            return lg(self.g)
                + 4
                + self.g
                + self.layers.len()
                + 1
                + self.layers.iter().map(|l| 6 + lg(l.input)).sum::<usize>();
        }
        let mut n = 1 + elements(lg(self.g), self.group) + self.layers.len() + 2 * self.g;
        for l in &self.layers[1..] {
            let k = lg(l.input);
            let low = first(k, self.group);
            n += 3 * (1 << low) + elements(k - low, self.group);
        }
        n
    }
    pub fn degree(&self) -> usize {
        if self.group != 0 {
            return 1
                + lg(self.g).div_ceil(self.group)
                + self.layers[1..]
                    .iter()
                    .map(|l| lg(l.input).div_ceil(self.group).max(1))
                    .sum::<usize>();
        }
        let mut o = lg(self.g);
        let mut h = 1;
        let mut d = 0;
        for (j, l) in self.layers.iter().rev().enumerate() {
            let a = if j == 0 { 2 } else { 1 + o.max(h) };
            d = d.max(a + 1);
            let k = lg(l.input);
            h = 1 + a.max(o + k);
            o += k + 1;
        }
        d.max(1 + h.max(o)) + 1
    }
    /// The vectors (out, the transpose sums b and d, the bases) stay in
    /// canonical words (gl.rs), and each dot product is reduced once. The
    /// result equals residuals_reference, kept for the tests.
    pub(crate) fn residuals(&self, mut x: &[E]) -> Vec<E> {
        use crate::gl::ext as q;
        let mut r = vec![E::ZERO; self.layers.len() + 1];
        let mut out = q::reconstruct(&q::vec(take(&mut x, lg(self.g))));
        let mut h = pop(&mut x);
        let mut bias = E::ZERO;
        for (k, l) in self.layers.iter().enumerate().rev() {
            let (c, b, d) = l.fast.scatter_words(&out);
            let c = q::to(c);
            if k + 1 == self.layers.len() {
                bias = c
            } else {
                h -= c
            }
            let z = take(&mut x, 6);
            let a = z[0] + z[1] * h;
            r[k + 1] = z[3] * a;
            out = q::basis(&q::vec(take(&mut x, lg(l.input))));
            h = z[2] + z[4] * a - z[5] * q::to(q::dot(&b, &out));
            let z5 = q::of(z[5]);
            for (u, v) in out.iter_mut().zip(&d) {
                *u = q::mul(u, &q::add(&q::ONE, &q::mul(&z5, v)));
            }
        }
        r[0] = x[0] + x[1] * h + x[2] * bias + q::to(q::dot(&q::vec(&x[3..]), &out));
        r
    }
    #[cfg(test)]
    pub(crate) fn residuals_reference(&self, mut x: &[E]) -> Vec<E> {
        let mut r = vec![E::ZERO; self.layers.len() + 1];
        let mut out = reconstruct(take(&mut x, lg(self.g)));
        let mut h = pop(&mut x);
        let mut bias = E::ZERO;
        for (k, l) in self.layers.iter().enumerate().rev() {
            let (c, b, d) = crate::fast::reference::Compiled::new(
                l.input(),
                &l.sparse_rows().iter().map(|r| r.0).collect::<Vec<_>>(),
                &{
                    let mut o = vec![0];
                    for r in l.sparse_rows() {
                        o.push(o.last().unwrap() + r.1.len());
                    }
                    o
                },
                &l.sparse_rows().into_iter().flat_map(|r| r.1).collect::<Vec<_>>(),
            )
            .scatter(&out);
            if k + 1 == self.layers.len() {
                bias = c
            } else {
                h -= c
            }
            let z = take(&mut x, 6);
            let a = z[0] + z[1] * h;
            r[k + 1] = z[3] * a;
            out = basis(take(&mut x, lg(l.input)));
            h = z[2] + z[4] * a - z[5] * dot(&b, &out);
            for (u, v) in out.iter_mut().zip(d) {
                *u *= E::ONE + z[5] * v
            }
        }
        r[0] = x[0] + x[1] * h + x[2] * bias + dot(&x[3..], &out);
        r
    }
    pub fn evaluate(&self, mut y: &[E]) -> E {
        debug_assert_eq!(y.len(), self.arity());
        if self.group == 0 {
            let (x, t) = y.split_at(y.len() - self.layers.len() - 1);
            return dot(t, &self.residuals(x));
        }
        let mut sum = pop(&mut y);
        let mut out = product(&mut y, lg(self.g), self.group);
        for (k, l) in self.layers.iter().enumerate().rev() {
            let (c, b, d) = l.scatter(&out);
            sum += pop(&mut y) * c;
            if k == 0 {
                sum += dot(take(&mut y, self.g), &b) + dot(take(&mut y, self.g), &d);
            } else {
                let n = lg(l.input);
                let low = first(n, self.group);
                let q = 1 << low;
                let wb = take(&mut y, q);
                let wd = take(&mut y, q);
                let u = take(&mut y, q);
                let hi = product(&mut y, n - low, self.group);
                out.clear();
                out.reserve(l.input);
                for (j, z) in hi.into_iter().enumerate() {
                    let mut v = E::ZERO;
                    for i in 0..q {
                        let a = j * q + i;
                        v += wb[i] * b[a];
                        out.push(z * (u[i] + wd[i] * d[a]));
                    }
                    sum += z * v;
                }
            }
        }
        debug_assert!(y.is_empty());
        sum
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn both_residuals_on_arbitrary_statements() {
        for g in [1, 2, 4, 8] {
            for n in 1..5 {
                let mut seed = Coins::new(&words(&[g, n]));
                let mut rnd = || {
                    let x = seed.scalar(0);
                    seed.bind(77, &x.bytes());
                    x
                };
                let raw = Machine::fixture(g as usize, 16, n as usize, 2);
                for mask in 0..1 << raw.layers.len() {
                    let rows = raw
                        .layers
                        .iter()
                        .rev()
                        .enumerate()
                        .map(|(k, l)| {
                            let u = if mask & (1 << k) == 0 { rnd() } else { E::ZERO };
                            Row::new(
                                rnd(),
                                rnd(),
                                u,
                                rnd(),
                                (0..lg(l.input)).map(|_| rnd()).collect(),
                            )
                        })
                        .collect();
                    let rec = Record {
                        alpha: rnd(),
                        top: rnd(),
                        rows,
                        r0: rnd(),
                        r1: rnd(),
                        r2: rnd(),
                        p: (0..g).map(|_| rnd()).collect(),
                    };
                    let tau = rnd();
                    let x = rec.raw(&raw);
                    assert_eq!(raw.residuals(&x), raw.residuals_reference(&x));
                    let expected = raw.evaluate(&rec.at(&raw, x.clone(), tau).y);
                    for j in [1, 2, 3, 5, 10] {
                        let z = raw.clone().grouped(j);
                        assert_eq!(z.evaluate(&rec.at(&z, x.clone(), tau).y), expected)
                    }
                }
            }
        }
    }
}
