//! End-to-end algebra and authentication test.
//! Direct rows and one full-rank level use the same affine product
//! verifier. Small dense fixtures only. No concrete security claim.
// Built on Deadlines (zero-switch block sampler) and four coefficient
// lanes per element: quartic field only.
#![cfg(not(feature = "cubic"))]
use ivc17::{add, fields, geom, lg, mul, open::deadlines::Deadlines, words, Coins, Reader, Res, E};

#[derive(Clone)]
struct Form {
    offset: E,
    w: Vec<E>,
}
impl Form {
    fn constant(n: usize, offset: E) -> Self {
        Self {
            offset,
            w: vec![E::ZERO; n],
        }
    }
    fn add(&mut self, a: E, other: &Self) {
        self.offset += a * other.offset;
        for (x, &y) in self.w.iter_mut().zip(&other.w) {
            *x += a * y;
        }
    }
    fn eval(&self, data: &[u64]) -> E {
        self.offset + self.w.iter().zip(data).map(|(&a, &v)| a * v).sum::<E>()
    }
}

struct Program {
    x: Vec<Form>,
    y: Vec<Form>,
    rhs: Form,
}

fn fold(v: &mut Vec<Form>, z: E) {
    *v = v
        .chunks_exact(2)
        .map(|pair| {
            let mut r = Form::constant(pair[0].w.len(), E::ZERO);
            r.add(E::ONE - z, &pair[0]);
            r.add(z, &pair[1]);
            r
        })
        .collect()
}

// Prover and verifier use the same public forms. Only the prover has data.
enum Channel<'a> {
    Prove(&'a [u64], &'a mut Vec<u8>),
    Verify(Reader<'a>),
}
impl Channel<'_> {
    fn message(
        &mut self,
        coins: &mut Coins,
        tag: u64,
        n: usize,
        honest: impl FnOnce(&[u64]) -> Vec<E>,
    ) -> Res<Vec<E>> {
        match self {
            Channel::Prove(data, dst) => {
                let msg = honest(data);
                assert_eq!(msg.len(), n);
                coins.send(dst, tag, &msg);
                Ok(msg)
            }
            Channel::Verify(src) => coins.recv(src, tag, n),
        }
    }
}

impl Program {
    fn reduce(mut self, coins: &mut Coins, mut io: Channel) -> Res<(Vec<E>, E)> {
        while self.x.len() > 1 {
            let q = io.message(coins, 11, 2, |data| {
                let mut q0 = E::ZERO;
                let mut e = E::ZERO;
                for (xs, ys) in self.x.chunks_exact(2).zip(self.y.chunks_exact(2)) {
                    let a = xs[0].eval(data);
                    let b = ys[0].eval(data);
                    q0 += a * b;
                    e += (xs[1].eval(data) - a) * (ys[1].eval(data) - b);
                }
                vec![q0, e]
            })?;
            let z = coins.scalar(0);
            let mut h = Form::constant(
                self.rhs.w.len(),
                (E::ONE - z - z) * q[0] + z * (z - E::ONE) * q[1],
            );
            h.add(z, &self.rhs);
            self.rhs = h;
            fold(&mut self.x, z);
            fold(&mut self.y, z);
        }
        let u = io.message(coins, 12, 1, |data| vec![self.x[0].eval(data)])?[0];
        if let Channel::Verify(src) = io {
            if src.left() != 0 {
                return Err("surplus product messages");
            }
        }
        let z = coins.scalar(0);
        let mut out = self.x.pop().unwrap();
        out.offset -= u;
        out.add(z * u, &self.y[0]);
        out.add(-z, &self.rhs);
        Ok((out.w, -out.offset))
    }
}

struct Instance {
    x: u64,
    y: u64,
    n: usize,
    width: usize,
}

impl Instance {
    fn context(&self) -> Vec<u8> {
        [
            b"unified-squares-v1".to_vec(),
            words(&[self.x, self.y, self.n as u64, self.width as u64]),
        ]
        .concat()
    }
    fn blocks(&self) -> Vec<usize> {
        assert!(self.n.is_power_of_two() && self.width.is_power_of_two() && self.width <= self.n);
        if self.width == 1 {
            vec![1]
        } else {
            // Four base-field words for one coefficient in the quartic extension.
            vec![
                1,
                (4 * (2 * self.width - 1) * (self.n / self.width)).div_ceil(self.n),
            ]
        }
    }
    fn opening(&self) -> Deadlines {
        Deadlines::with_blocks(&self.blocks(), self.n, 8, 8)
    }
    fn terminal_bytes(&self) -> usize {
        32 * (2 * lg(self.n / self.width) + 1)
    }

    fn message(&self, rows: &[u64], i: usize, prior: &[E]) -> Vec<u64> {
        assert_eq!(i, prior.len());
        if i == 0 {
            return rows.to_vec();
        }
        // Q(Z) = (sum s_i Z^i)(sum theta^j s_j Z^(width-1-j)).
        let u = self.width;
        let w = geom(prior[0], u);
        let mut out = vec![];
        for row in rows.chunks_exact(u) {
            let mut q = vec![E::ZERO; 2 * u - 1];
            for a in 0..u {
                for b in 0..u {
                    q[a + u - 1 - b] += w[b] * row[a] * row[b];
                }
            }
            for entry in q {
                out.extend(entry.coeffs())
            }
        }
        out.resize(self.n * self.blocks()[1], 0);
        out
    }

    fn reduce(&self, ch: &[E], io: Channel) -> Res<(Vec<E>, E)> {
        let n = self.n;
        let u = self.width;
        let m = n / u;
        let cells = n * self.blocks().iter().sum::<usize>();
        let mut coins = Coins::new(b"unified-example-product-v1");
        coins.bind(7, &self.context());
        coins.bind(8, &fields(ch));
        let z = coins.scalar(0);
        let delta = coins.scalar(1);
        let eta = coins.scalar(2);
        let state = |i: usize| {
            if i == n {
                return Form::constant(cells, E::from(self.y));
            }
            let mut s = Form::constant(cells, E::ZERO);
            s.w[i] = E::ONE;
            s
        };
        let output = |i| {
            let mut f = state(i);
            f.offset -= E::from(3);
            f
        };
        // sum eta^(i+1) (A_i B_i - C_i) + (s_0 - x) = 0.
        let mut h = Form::constant(cells, E::from(self.x));
        h.add(-E::ONE, &state(0));
        let mut x = vec![];
        let mut y = vec![];
        for r in 0..m {
            let weight = eta.pow(r + 1);
            let mut a = Form::constant(cells, E::ZERO);
            let mut b = a.clone();
            if u == 1 {
                a = state(r);
                b.add(weight, &a);
                h.add(weight, &output(r + 1));
            } else {
                // One full-rank child call per chunk. All input and output
                // copies use the same committed state coordinates.
                for j in 0..u {
                    let t = ch[0].pow(j);
                    a.add(z.pow(j), &state(r * u + j));
                    b.add(weight * t * z.pow(u - 1 - j), &state(r * u + j));
                    h.add(-weight * delta * t, &output(r * u + j + 1));
                }
                for j in 0..2 * u - 1 {
                    let c = z.pow(j) + if j == u - 1 { delta } else { E::ZERO };
                    for lane in 0..4 {
                        let mut basis = [0; 4];
                        basis[lane] = 1;
                        h.w[n + 4 * (r * (2 * u - 1) + j) + lane] +=
                            weight * c * E::from_coeffs(basis);
                    }
                }
            }
            x.push(a);
            y.push(b);
        }
        Program { x, y, rhs: h }.reduce(&mut coins, io)
    }

    fn prove(&self, rows: &[u64]) -> Vec<u8> {
        let mut terminal = vec![];
        let (t, proof) = self.opening().prove(
            &self.context(),
            |i, prior| self.message(rows, i, prior),
            |ch| {
                let data = (0..ch.len())
                    .flat_map(|i| self.message(rows, i, &ch[..i]))
                    .collect::<Vec<_>>();
                self.reduce(ch, Channel::Prove(&data, &mut terminal))
                    .unwrap()
                    .0
            },
        );
        assert_eq!(terminal.len(), self.terminal_bytes());
        [terminal, t.bytes().to_vec(), proof].concat()
    }
    fn verify(&self, proof: &[u8]) -> Res<()> {
        let d = self.opening();
        if proof.len() != self.terminal_bytes() + 32 + d.proof_bytes() {
            return Err("length");
        }
        let mut src = Reader::new(proof);
        let term = src.take(self.terminal_bytes())?;
        let t = src.ext()?;
        let mut expected = None;
        d.verify(
            &self.context(),
            t,
            src.take(d.proof_bytes())?,
            |ch| match self.reduce(ch, Channel::Verify(Reader::new(term))) {
                Ok((w, target)) => {
                    expected = Some(target);
                    w
                }
                Err(_) => vec![],
            },
        )?;
        if expected != Some(t) {
            return Err("false terminal claim");
        }
        Ok(())
    }
}

fn orbit(n: usize, bad: Option<usize>) -> (Vec<u64>, u64) {
    let mut state = 9;
    let mut rows = vec![];
    for i in 0..n {
        rows.push(state);
        state = add(mul(state, state), 3 + u64::from(Some(i) == bad));
    }
    (rows, state)
}

#[test]
fn direct_and_full_rank_reduction_share_one_verifier() {
    for (n, width) in [(8, 1), (8, 2), (8, 4), (8, 8), (32, 1), (32, 8)] {
        let (rows, y) = orbit(n, None);
        let input = Instance { x: 9, y, n, width };
        let proof = input.prove(&rows);
        input.verify(&proof).unwrap();
        println!(
            "N={n} U={width} roots={} proof={} bytes",
            input.blocks().len(),
            proof.len()
        );
        let wrong = Instance {
            y: add(y, 1),
            ..input
        };
        assert!(wrong.verify(&proof).is_err());
        assert_eq!(
            wrong.verify(&wrong.prove(&rows)),
            Err("false terminal claim")
        );
        assert!(input.verify(&proof[..proof.len() - 1]).is_err());
        for j in (0..input.terminal_bytes())
            .step_by(32)
            .chain([input.terminal_bytes(), proof.len() - 1])
        {
            let mut edited = proof.clone();
            edited[j] ^= 1;
            assert!(input.verify(&edited).is_err());
        }
        // Generate a complete proof for a self-consistent but invalid trajectory.
        for i in 0..n {
            let (broken, bad_y) = orbit(n, Some(i));
            let false_input = Instance { y: bad_y, ..input };
            assert_eq!(
                false_input.verify(&false_input.prove(&broken)),
                Err("false terminal claim")
            );
        }
    }
}
