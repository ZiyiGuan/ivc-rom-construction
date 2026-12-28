//! One SHA-256 hash of exactly 32 raw bytes in the existing sparse square machine.
//! The direct machine uses bit inputs and outputs, with small intermediate
//! wires. The register variants bind additional proposed words on each row.
//! The native variant keeps a live state of nibbles and checks each proposed
//! word by one integer identity instead of adders.
mod native;
mod registers;
use ivc17::{add, mul, sub, Layer, Machine, SparseRow, MOD};
pub use native::{from_nibbles, native_circuit, native_output, native_row, nibbles};
pub use registers::{register_row, registers, thin, thin_row};

const G: usize = 256;
const HALF: u64 = (MOD + 1) / 2;
const NEG: u64 = MOD - 1;

// SHA-256 initial values and round constants (FIPS 180-4).

const IV: [u32; 8] = [
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
];
const K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

pub fn bits(x: &[u8; 32]) -> Vec<u64> {
    x.iter()
        .flat_map(|v| (0..8).rev().map(move |i| u64::from((v >> i) & 1)))
        .collect()
}

// Bits are affine combinations of wire values and their squares.
#[derive(Clone)]
struct Bit(SparseRow);
type Word = [Bit; 32]; // least significant coordinate first
impl Bit {
    fn constant(v: u64) -> Self {
        Self((v, Vec::new()))
    }
    fn wire(i: usize, lin: u64, quad: u64) -> Self {
        Self((0, vec![(i, lin, quad)]))
    }
    fn plus(&self, other: &Self) -> Self {
        let mut out = self.clone();
        out.0 .0 = add(out.0 .0, other.0 .0);
        out.0 .1.extend_from_slice(&other.0 .1);
        out
    }
    fn times(&self, c: u64) -> Self {
        Self((
            mul(c, self.0 .0),
            self.0
                 .1
                .iter()
                .map(|&(i, l, q)| (i, mul(l, c), mul(q, c)))
                .collect(),
        ))
    }
    fn not(&self) -> Self {
        Self::constant(1).plus(&self.times(NEG))
    }
    fn value(&self) -> Option<u64> {
        self.0 .1.is_empty().then_some(self.0 .0)
    }
}
fn constant(x: u32) -> Word {
    std::array::from_fn(|j| Bit::constant(((x >> j) & 1) as u64))
}
fn padded() -> Vec<Word> {
    (0..16)
        .map(|w| match w {
            0..=7 => std::array::from_fn(|j| Bit::wire(w * 32 + 31 - j, 1, 0)),
            8 => constant(1 << 31),
            15 => constant(256),
            _ => constant(0),
        })
        .collect()
}
struct Graph {
    inputs: usize,
    rows: Vec<SparseRow>,
}
impl Graph {
    fn new(inputs: usize) -> Self {
        Self {
            inputs,
            rows: vec![(0, vec![]); inputs],
        }
    }
    fn store(&mut self, x: Bit) -> usize {
        let i = self.rows.len();
        self.rows.push(x.0);
        i
    }
    // For t=x+y, XOR=2t-t² and AND=(t²-t)/2. Both use one stored wire.
    fn pair(&mut self, x: &Bit, y: &Bit) -> (Bit, Bit) {
        if let Some(v) = x.value() {
            return if v == 0 {
                (y.clone(), Bit::constant(0))
            } else {
                assert_eq!(v, 1);
                (y.not(), y.clone())
            };
        }
        if y.value().is_some() {
            return self.pair(y, x);
        }
        let t = self.store(x.plus(y));
        (Bit::wire(t, 2, NEG), Bit::wire(t, sub(0, HALF), HALF))
    }
    fn xor3(&mut self, x: &Bit, y: &Bit, z: &Bit) -> Bit {
        let xy = self.pair(x, y).0;
        self.pair(&xy, z).0
    }
    fn sigma(&mut self, x: &Word, a: usize, b: usize, c: usize, shift: bool) -> Word {
        std::array::from_fn(|i| {
            let l = &x[(i + a) % 32];
            let r = &x[(i + b) % 32];
            if shift && i + c >= 32 {
                self.pair(l, r).0
            } else {
                self.xor3(l, r, &x[(i + c) % 32])
            }
        })
    }
    fn choice(&mut self, e: &Word, f: &Word, g: &Word) -> Word {
        std::array::from_fn(|i| {
            let left = self.pair(&e[i], &f[i]).1;
            left.plus(&self.pair(&e[i].not(), &g[i]).1)
        })
    }
    fn majority(&mut self, x: &Bit, y: &Bit, z: &Bit, s: &Bit) -> Bit {
        let total = self.store(x.plus(y).plus(z));
        Bit::wire(total, 1, 0).plus(&s.times(NEG)).times(HALF)
    }
    fn compress(&mut self, x: &Word, y: &Word, z: &Word) -> (Word, Word) {
        let sum: Word = std::array::from_fn(|i| self.xor3(&x[i], &y[i], &z[i]));
        let carry = std::array::from_fn(|i| {
            if i == 0 {
                Bit::constant(0)
            } else {
                let j = i - 1;
                self.majority(&x[j], &y[j], &z[j], &sum[j])
            }
        });
        (sum, carry)
    }

    // Sklansky parallel prefix. Generate and propagate are disjoint.
    fn finish(&mut self, x: &Word, y: &Word) -> Word {
        let mut pg: [(Bit, Bit); 32] = std::array::from_fn(|i| self.pair(&x[i], &y[i]));
        let initial = pg.clone();
        for half in [1usize, 2, 4, 8, 16] {
            for start in (0..32).step_by(2 * half) {
                let (pl, gl) = pg[start + half - 1].clone();
                for (ph, gh) in &mut pg[start + half..start + 2 * half] {
                    *gh = gh.plus(&self.pair(ph, &gl).1);
                    *ph = self.pair(ph, &pl).1;
                }
            }
        }
        std::array::from_fn(|i| {
            if i == 0 {
                initial[0].0.clone()
            } else {
                self.pair(&initial[i].0, &pg[i - 1].1).0
            }
        })
    }
    fn schedule(&mut self, w: &mut Vec<Word>, thin: bool, cut: &mut impl FnMut(Word) -> Word) {
        for t in 16..64 {
            let s0 = self.sigma(&w[t - 15], 7, 18, 3, true);
            let s1 = self.sigma(&w[t - 2], 17, 19, 10, true);
            // Compute the first XOR of the two direct inputs in parallel
            // with the sigmas when a word may be recomputed downstream.
            let (s, c) = if thin {
                self.compress(&w[t - 16], &w[t - 7], &s0)
            } else {
                self.compress(&s0, &w[t - 16], &w[t - 7])
            };
            let (s, c) = self.compress(&s, &c, &s1);
            let word = self.finish(&s, &c);
            w.push(if thin && registers::recompute(t) {
                word
            } else {
                cut(word)
            });
        }
    }
    // The direct graph uses each newly computed word. The cut graph
    // saves its definition, then uses the proposal for all later reads.
    fn hash(&mut self, thin: bool, mut cut: impl FnMut(Word) -> Word) -> Vec<Bit> {
        let mut w = padded();
        self.schedule(&mut w, thin, &mut cut);
        let mut state = IV.map(constant);
        for (i, w_i) in w.iter().enumerate() {
            let [a, b, c, d, e, f, g, h] = state;
            let s0 = self.sigma(&a, 2, 13, 22, false);
            let s1 = self.sigma(&e, 6, 11, 25, false);
            let ch = self.choice(&e, &f, &g);
            let maj: Word = std::array::from_fn(|j| {
                let parity = self.xor3(&a[j], &b[j], &c[j]);
                self.majority(&a[j], &b[j], &c[j], &parity)
            });
            if thin {
                // Compute the equation for the new a from the old state
                // alone. Reduce the early addends while e,f,g,h are
                // being computed from previously proposed a words.
                let (u, v) = self.compress(&s0, &maj, &constant(K[i]));
                let (u, v) = self.compress(&u, &v, w_i);
                let (r, t) = self.compress(&h, &ch, &s1);
                let (u, v) = self.compress(&u, &v, &r);
                let (u, v) = self.compress(&u, &v, &t);
                let na = cut(self.finish(&u, &v));

                // e' = a' + d - Sigma0(a) - Maj(a,b,c) modulo 2^32.
                // With ~x = -1-x and p+q = ~a' + ~d + Sigma0 + Maj,
                // the sum ~p + ~q gives e' without an extra carry-in.
                // Only later rounds and the final digest use this e'.
                let invert = |v: &Word| std::array::from_fn(|i| v[i].not());
                let (p, q) = self.compress(&invert(&na), &invert(&d), &s0);
                let (p, q) = self.compress(&p, &q, &maj);
                let ne = self.finish(&invert(&p), &invert(&q));
                state = [na, a, b, c, ne, e, f, g];
                continue;
            }
            // Reduce the addends available ahead of a,e first.
            let (u, v) = self.compress(&h, w_i, &constant(K[i]));
            let (u, v) = self.compress(&u, &v, &ch);
            let (p, q) = self.compress(&s0, &maj, &s1);
            let (p, q) = self.compress(&p, &q, &u);
            let (p, q) = self.compress(&p, &q, &v);
            let (s, t) = self.compress(&d, &v, &s1);
            let (s, t) = self.compress(&s, &t, &u);
            state = [
                cut(self.finish(&p, &q)),
                a,
                b,
                c,
                cut(self.finish(&s, &t)),
                e,
                f,
                g,
            ];
        }
        state
            .iter()
            .zip(IV)
            .flat_map(|(v, iv)| self.finish(v, &constant(iv)).into_iter().rev())
            .collect()
    }

    // Postpone gates until the first layer that needs them. Carry across the
    // intervening cuts only live wires and eliminate unused carries.
    fn compile(self, output: Vec<Bit>, mut layers: Vec<Layer>) -> Machine {
        let count = self.rows.len();
        let mut depth = vec![0usize; count];
        for (i, row) in self.rows.iter().enumerate().skip(self.inputs) {
            depth[i] = row.1.iter().map(|&(j, _, _)| depth[j]).max().unwrap_or(0) + 1;
        }
        let last = output
            .iter()
            .flat_map(|v| v.0 .1.iter().map(|&(j, _, _)| depth[j]))
            .max()
            .unwrap()
            + 1;
        let mut born = vec![usize::MAX; count];
        let mut until = vec![0; count];
        let mut demand = |row: &SparseRow, d: usize, born: &mut [usize]| {
            for &(j, _, _) in &row.1 {
                born[j] = born[j].min(d - 1);
                until[j] = until[j].max(d);
            }
        };
        for bit in &output {
            demand(&bit.0, last, &mut born);
        }
        for i in (self.inputs..count).rev() {
            if born[i] != usize::MAX {
                assert!(born[i] >= depth[i]);
                demand(&self.rows[i], born[i], &mut born);
            }
        }
        born[..self.inputs].fill(0);
        let mut cuts = vec![vec![]; last];
        for i in 0..count {
            if born[i] != usize::MAX {
                for cut in &mut cuts[born[i]..until[i]] {
                    cut.push(i);
                }
            }
        }
        assert_eq!(cuts[0], (0..self.inputs).collect::<Vec<_>>());
        let mut where_is = vec![usize::MAX; count];
        layers.reserve(last);
        for d in 1..=last {
            for (j, &i) in cuts[d - 1].iter().enumerate() {
                where_is[i] = j;
            }
            let rewrite = |r: &SparseRow| {
                (
                    r.0,
                    r.1.iter()
                        .map(|&(i, x, y)| {
                            assert_eq!(cuts[d - 1][where_is[i]], i);
                            (where_is[i], x, y)
                        })
                        .collect(),
                )
            };
            let mut rows: Vec<SparseRow> = if d == last {
                output.iter().map(|b| rewrite(&b.0)).collect()
            } else {
                cuts[d]
                    .iter()
                    .map(|&i| {
                        if born[i] == d {
                            rewrite(&self.rows[i])
                        } else {
                            (0, vec![(where_is[i], 1, 0)])
                        }
                    })
                    .collect()
            };
            rows.resize(rows.len().next_power_of_two(), (0, vec![]));
            layers.push(Layer::new(cuts[d - 1].len().next_power_of_two(), rows));
        }
        Machine::new(layers)
    }
}
pub fn machine() -> Machine {
    let mut g = Graph::new(G);
    let out = g.hash(false, std::convert::identity);
    g.compile(out, Vec::new())
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Digest, Sha256};

    #[test]
    fn vectors() {
        let m = machine();
        let mut classes = std::collections::BTreeMap::new();
        for w in m.widths() {
            *classes.entry(w).or_insert(0usize) += 1;
        }
        eprintln!(
            "SHA-256 layers {} cells {} words {}, classes {classes:?}",
            m.depth(),
            m.widths()[..m.depth()].iter().sum::<usize>(),
            m.descriptor_words()
        );
        for mut x in [[0u8; 32], [255; 32], std::array::from_fn(|i| i as u8)] {
            let mut encoded = bits(&x);
            for _ in 0..5 {
                let (next, trace) = m.trajectory(&encoded, 1, true);
                for row in &trace {
                    assert!(row.iter().all(|&v| v <= 3));
                }
                x = Sha256::digest(x).into();
                assert_eq!(next, bits(&x));
                encoded = next;
            }
        }
    }
}

#[test]
fn packed_sha256_parity() {
    use ivc17::{Installed, Plan, Switch, DEG};
    let m = machine().grouped(6);
    let a = Plan {
        n: 8,
        g: 256,
        l: 256,
        b: 16,
        u: 99,
        // The cubic build needs a switch (no zero-switch raw format).
        layers: if DEG == 4 {
            vec![]
        } else {
            vec![Switch {
                expansion: 4,
                radix: 2,
                u: 5,
            }]
        },
    };
    let inst = Installed::new(&m, &a);
    let start = bits(&[0; 32]);
    let dense = inst.prove(&start);
    let packed = inst.prove_packed(&start);
    assert!(dense.common == packed.common && dense.index == packed.index);
    assert_eq!(dense.starts, packed.starts);
    assert_eq!(dense.end, packed.end);
    for j in [1, 4, 8] {
        let cert = packed.proof(&a, j);
        let y = m.run(&start, j);
        inst.record(&start, j, &y, &cert)
            .unwrap()
            .check(&m)
            .unwrap();
    }
}
