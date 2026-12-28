//! A public chain of unmodified quadratic certificates, optionally followed
//! by an algebraic appendix. The verifier derives all records from bytes.
use crate::*;

#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub enum Mode {
    Plain,
    Flat,
    Online,
}
impl Installed<'_> {
    pub fn certificate_bytes(&self) -> usize {
        self.certificate_for(self.a)
    }
    pub(crate) fn certificate_for(&self, sel: &Plan) -> usize {
        8 * sel.g + auth::visible(sel) + self.body_bytes()
    }
    pub(crate) fn body_bytes(&self) -> usize {
        let a = self.a;
        let h = a.g * a.n / a.l;
        // The raw root, the top value and two scalars per block round.
        let mut bytes = 32 + EXT_BYTES * (1 + 2 * lg(h));
        for l in &self.m.layers {
            bytes += EXT_BYTES * (2 * lg(l.input) + 2 * lg(a.n) + 1)
        }
        let (mut width, mut len, mut expansion, mut draws) = (8 * h, a.l, a.b, a.u);
        for s in &a.layers {
            // A root, one point value and 2r - 2 fold coefficients.
            bytes += 32
                + EXT_BYTES * (2 * s.radix - 1)
                + width * draws
                + auth::siblings_rule(self.rule, len * expansion, draws);
            len /= s.radix;
            width = EXT_BYTES * s.radix;
            expansion = s.expansion;
            draws = s.u;
        }
        let omit = if a.layers.is_empty() {
            8 * h.min(4)
        } else {
            EXT_BYTES
        };
        bytes
            + auth::siblings_rule(self.rule, len * expansion, draws)
            + EXT_BYTES * len
            + (width - omit) * draws
            + self.nonce_bytes
    }
}

pub struct Chain<'a> {
    pub(crate) inst: Installed<'a>,
    warm: usize,
    blocks: usize,
    cert: usize,
    packed_trace: bool,
}
impl<'a> Chain<'a> {
    pub fn new(m: &'a Machine, a: &'a Plan, warm: usize, blocks: usize) -> Self {
        assert!(warm >= 2 && warm <= a.n / 2 && blocks > 0 && blocks <= (1usize << 40) / a.n);
        let inst = Installed::new(m, a);
        let cert = inst.certificate_bytes();
        let rounds = lg(blocks.next_power_of_two()) + 1;
        let allowance =
            EXT_BYTES as u128 * m.degree() as u128 * 4 * rounds as u128 * rounds as u128;
        assert!(cert as u128 * blocks as u128 + 8 * a.g as u128 + allowance <= isize::MAX as u128);
        Self {
            inst,
            warm,
            blocks,
            cert,
            packed_trace: false,
        }
    }
    /// Store 16 small hidden cells per u64 during single-span proving.
    /// Each hidden width must be a multiple of 16 and every hidden value
    /// must have a signed representative in -8..=7. Checked on every write.
    /// No change to the statement, public encoding or verifier.
    pub fn with_packed_trace(mut self) -> Self {
        self.packed_trace = true;
        self
    }
    pub fn block(&self) -> usize {
        self.inst.a.n
    }
    pub fn horizon(&self) -> usize {
        self.block() * self.blocks
    }
    pub fn certificate_bytes(&self) -> usize {
        self.cert
    }
    pub fn count(&self, t: usize) -> usize {
        assert!(t > 0 && t <= self.horizon());
        (t - 1) / self.block() + usize::from((t - 1) % self.block() + 1 >= self.warm)
    }
    pub fn public_bytes(&self, t: usize, mode: Mode) -> usize {
        let k = self.count(t);
        8 * self.inst.a.g
            + self.cert * k
            + if mode == Mode::Plain {
                0
            } else {
                batch::proof_bytes(self.inst.m, k, mode == Mode::Online)
            }
    }
    /// Check a fresh submission from the original input. Only the public
    /// program and plan have been installed. No earlier path is trusted.
    pub fn verify(&self, x: &[u64], t: usize, y: &[u64], mode: Mode, proof: &[u8]) -> Res<()> {
        let m = self.inst.m;
        let g = m.g;
        let b = self.block();
        if t == 0
            || t > self.horizon()
            || x.len() != g
            || y.len() != g
            || x.iter().chain(y).any(|&v| v >= MOD)
            || proof.len() != self.public_bytes(t, mode)
        {
            return Err("chain dimensions");
        }
        let mut r = Reader::new(proof);
        if r.state(g)? != y {
            return Err("output header");
        }
        let prior = (t - 1) / b;
        let j = 1 + (t - 1) % b;
        let mut z = x.to_vec();
        let mut claims = vec![];
        for i in 0..self.count(t) {
            let cert = r.take(self.cert)?;
            let (s, v) = if i < prior {
                (b, Reader::new(cert).state(g)?)
            } else {
                (j, y.to_vec())
            };
            let rec = self.inst.record(&z, s, &v, cert)?;
            if mode == Mode::Plain {
                rec.check(m)?
            } else {
                claims.push(rec.claim(m))
            }
            z = v;
        }
        if j < self.warm && m.run(&z, j) != y {
            return Err("replay suffix");
        }
        if mode != Mode::Plain {
            batch::verify(m, &claims, mode == Mode::Online, r.take(r.left())?)?
        }
        if r.left() != 0 {
            return Err("trailing bytes");
        }
        Ok(())
    }
    pub fn begin(&self, x: &[u64], mode: Mode) -> Prover {
        assert!(x.len() == self.inst.m.g && x.iter().all(|&v| v < MOD));
        Prover {
            time: 0,
            x: x.to_vec(),
            mode,
            past: vec![],
            local: None,
            pending: None,
            appendix: vec![],
            online: (mode == Mode::Online).then(|| batch::Online::new(self.inst.m, self.blocks)),
            claims: vec![],
            evaluations: 0,
        }
    }
}

/// All mutable data carried across steps, under exclusive ownership.
pub struct Prover {
    time: usize,
    x: Vec<u64>,
    mode: Mode,
    past: Vec<u8>,
    local: Option<Prepared>,
    pending: Option<Box<open::Pending>>,
    appendix: Vec<u8>,
    online: Option<batch::Online>,
    claims: Vec<Claim>,
    evaluations: usize,
}
impl Prover {
    pub fn time(&self) -> usize {
        self.time
    }
    pub fn evaluations(&self) -> usize {
        self.evaluations
    }
    /// Working-size estimate. Count vector capacities, the nested opening
    /// buffers and the logical encoded size of the online sumcheck state.
    /// Excludes immutable public inputs, allocator overhead and output copy.
    pub fn retained(&self) -> usize {
        std::mem::size_of::<Self>()
            + self.x.capacity() * 8
            + self.past.capacity()
            + self.appendix.capacity()
            + self.pending.as_ref().map_or(0, |p| p.retained())
            + self.local.as_ref().map_or(0, |p| {
                p.index.capacity()
                    + p.common.capacity()
                    + 8 * (p.starts.capacity() + p.end.capacity())
            })
            + self.online.as_ref().map_or(0, |o| o.retained_bytes())
            + self.claims.capacity() * std::mem::size_of::<Claim>()
            + self
                .claims
                .iter()
                .map(|r| EXT_BYTES * r.y.capacity())
                .sum::<usize>()
    }
    pub fn step(&mut self, chain: &Chain<'_>) -> Vec<u8> {
        let inst = &chain.inst;
        let a = inst.a;
        let m = inst.m;
        assert!(self.time < chain.horizon());
        let j = self.time % a.n + 1;
        self.time += 1;
        if j == 1 {
            let (p, pending) = inst.front_storage(&self.x, chain.packed_trace).pending(a);
            self.local = Some(p);
            self.pending = Some(Box::new(pending));
        } else if j <= chain.warm {
            let p = self.local.as_mut().unwrap();
            let todo = self.pending.as_mut().unwrap();
            let n = todo.remaining().div_ceil(chain.warm + 1 - j);
            todo.advance(a, &p.starts, n);
            if j == chain.warm {
                let (_, suffix) = self.pending.take().unwrap().finish();
                p.common.extend(suffix);
                p.common.shrink_to_fit();
                if self.mode != Mode::Plain {
                    let cert = p.proof(a, a.n);
                    let record = inst
                        .record(&self.x, a.n, &p.end, &cert)
                        .expect("honest record");
                    let claim = record.claim(m);
                    self.appendix = if let Some(o) = &mut self.online {
                        let proof = o.push(m, claim);
                        self.evaluations = o.evaluations();
                        proof
                    } else {
                        self.claims.push(claim);
                        self.evaluations += batch::evaluations(m, self.claims.len(), false);
                        batch::prove(m, &self.claims, false)
                    };
                }
            }
        }
        let p = self.local.as_ref().unwrap();
        let y = if j == a.n {
            &p.end[..]
        } else {
            &p.starts[j * a.g..(j + 1) * a.g]
        };
        let len = chain.public_bytes(self.time, self.mode);
        let mut result = Vec::with_capacity(len);
        result.extend(words(y));
        result.extend_from_slice(&self.past);
        if j >= chain.warm {
            result.extend_from_slice(&p.common);
            result.extend(auth::disclose(a, &p.index, j.min(a.n - 1)));
        }
        if j == a.n {
            let end = self.local.take().unwrap().end;
            self.x = end;
            self.past
                .extend_from_slice(&result[result.len() - chain.cert..]);
        }
        result.extend_from_slice(&self.appendix);
        assert_eq!(result.len(), len);
        result
    }
}
