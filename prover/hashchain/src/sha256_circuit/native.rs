//! A six-layer SHA-256 row map whose live state is the digest as 64 nibbles,
//! most significant first. After the live prefix the 2,048-cell row holds
//! 184 proposed words of ten cells each: W[16..64], then a_i for i = 1..64,
//! then e_i for i = 1..64, then the digest words H_0..H_7. A word's cells are
//! eight nibble limbs (most significant first), a carry and a dummy. The
//! last 144 cells are zero padding.
//!
//! Every output after the live prefix is compared with the cell of the same
//! row at the same position. Instead of recomputing a word with adders, its
//! ten outputs check
//! - limb v: sum_j 2^j b_j(v)^2, with b_j the degree-15 interpolant of bit j
//!   on 0..=15. This equals v exactly when v is in 0..=15.
//! - carry k: k + Z(k), where Z vanishes exactly on 0..2^c.
//! - dummy d: d + S - V - 2^32 k, with V the value of the limbs and S the
//!   exact integer sum of the word's addends. S is linear in decoded bits of
//!   the live state and of earlier words. Nothing else reads the dummy.
//!
//! The live outputs copy the limbs of H_0..H_7. Forcing the words in the
//! order W[16..64], (a_i, e_i), H determines the SHA-256 transition for
//! every live state of nibbles, with arbitrary field values in every other
//! cell. All sums are below 2^35. The argument is Claim B.3 of the
//! supplement, proved in its Appendix B.8.5.
use super::{registers::coefficients, Bit, HALF, IV, K, NEG};
use ivc17::{add, mul, sub, Layer, Machine, SparseRow, MOD};
use std::collections::HashMap;

pub(crate) const LIVE: usize = 64;
const WORDS: usize = 48 + 64 + 64 + 8;
const CELLS: usize = LIVE + 10 * WORDS;
const WIDTH: usize = 2048;

// Word slots in the row.
fn sched(t: usize) -> usize {
    assert!((16..64).contains(&t));
    t - 16
}
fn areg(i: usize) -> usize {
    assert!((1..=64).contains(&i));
    48 + i - 1
}
fn ereg(i: usize) -> usize {
    assert!((1..=64).contains(&i));
    112 + i - 1
}
fn hword(j: usize) -> usize {
    assert!(j < 8);
    176 + j
}
fn base(idx: usize) -> usize {
    assert!(idx < WORDS);
    LIVE + 10 * idx
}
/// Carry range [0, 2^bits) of each word: four addends for the message
/// schedule, at most seven for the new a and e registers, two for H.
fn carry_bits(idx: usize) -> usize {
    match idx {
        0..=47 => 2,
        48..=175 => 3,
        _ => 1,
    }
}

fn lin(i: usize) -> Bit {
    Bit::wire(i, 1, 0)
}
fn sq(i: usize) -> Bit {
    Bit::wire(i, 0, 1)
}
fn cnst(v: u64) -> Bit {
    Bit::constant(v)
}
fn minus(x: &Bit, y: &Bit) -> Bit {
    x.plus(&y.times(NEG))
}

#[derive(Clone, Copy)]
enum Src {
    Const(u32),
    Cells(usize),
}

struct Graph {
    inputs: usize,
    rows: Vec<SparseRow>,
    // Compute at the earliest possible layer rather than at the last use.
    early: Vec<bool>,
    decoded: HashMap<usize, [Bit; 4]>,
    stored: HashMap<(usize, usize), usize>,
    coeffs: [[u64; 8]; 4],
}

impl Graph {
    fn new(inputs: usize) -> Self {
        Self {
            inputs,
            rows: vec![(0, vec![]); inputs],
            early: vec![false; inputs],
            decoded: HashMap::new(),
            stored: HashMap::new(),
            coeffs: [0, 1, 2, 3].map(coefficients),
        }
    }
    fn store(&mut self, x: Bit) -> usize {
        let i = self.rows.len();
        self.rows.push(x.0);
        self.early.push(false);
        i
    }
    fn store_early(&mut self, x: Bit) -> usize {
        let i = self.store(x);
        self.early[i] = true;
        i
    }

    // x = 2v - 15 and x^2 as expressions in the cell v.
    fn x1(v: usize) -> Bit {
        Bit((MOD - 15, vec![(v, 2, 0)]))
    }
    fn x2(v: usize) -> Bit {
        Bit((225, vec![(v, MOD - 60, 4)]))
    }
    /// Bits (least significant first) of a nibble cell, as expressions over
    /// wires of depth three. On a cell v outside 0..=15 these are the values
    /// of the interpolation polynomials, not bits.
    fn decode(&mut self, v: usize) -> [Bit; 4] {
        if let Some(b) = self.decoded.get(&v) {
            return b.clone();
        }
        let x = Self::x1(v);
        let y = self.store(Self::x2(v)); // x^2
        let a = self.store(x.plus(&Self::x2(v))); // x + x^2
        let y2 = self.store(sq(y)); // x^4
        let x3 = minus(&minus(&sq(a), &lin(y)), &sq(y)).times(HALF);
        let c3 = self.store(x3.clone()); // x^3
        let d = self.store(x.plus(&sq(y))); // x + x^4
        let e = self.store(x3.plus(&sq(y))); // x^3 + x^4
        let x5 = minus(&minus(&sq(d), &Self::x2(v)), &sq(y2)).times(HALF);
        let x7 = minus(&minus(&sq(e), &sq(c3)), &sq(y2)).times(HALF);
        let o5 = self.store(x5.clone());
        let o7 = self.store(x7.clone());
        let x8 = self.store(sq(y2));
        let odd_lin = [x.clone(), lin(c3), lin(o5), lin(o7)];
        let odd_sq = [Self::x2(v), sq(c3), sq(o5), sq(o7)];
        let odd_expr = [x, lin(c3), x5, x7];
        let f = odd_expr.map(|o| self.store(o.plus(&sq(y2)))); // odd + x^8
        let bits: [Bit; 4] = std::array::from_fn(|k| {
            let c = self.coeffs[k];
            let mut b = cnst(HALF);
            for j in 0..4 {
                // (odd + x^8)^2 - odd^2 - x^16 = 2 odd x^8
                let cross = minus(&minus(&sq(f[j]), &odd_sq[j]), &sq(x8)).times(HALF);
                b = b.plus(&odd_lin[j].times(c[j])).plus(&cross.times(c[j + 4]));
            }
            b
        });
        self.decoded.insert(v, bits.clone());
        bits
    }
    fn bit_wire(&mut self, v: usize, j: usize) -> usize {
        if let Some(&w) = self.stored.get(&(v, j)) {
            return w;
        }
        let b = self.decode(v)[j].clone();
        let w = self.store(b);
        self.stored.insert((v, j), w);
        w
    }

    // Word bit i (least significant first) as an expression for first-stage
    // operands, or as a stored wire for second-stage operands.
    fn bexpr(&mut self, w: Src, i: usize) -> Bit {
        match w {
            Src::Const(c) => cnst(((c >> i) & 1) as u64),
            Src::Cells(b) => self.decode(b + 7 - i / 4)[i % 4].clone(),
        }
    }
    fn bwire(&mut self, w: Src, i: usize) -> Bit {
        match w {
            Src::Const(c) => cnst(((c >> i) & 1) as u64),
            Src::Cells(b) => lin(self.bit_wire(b + 7 - i / 4, i % 4)),
        }
    }
    /// Integer value of a word, linear in its eight limbs.
    fn value(w: Src) -> Bit {
        match w {
            Src::Const(c) => cnst(c as u64),
            Src::Cells(b) => (0..8).fold(cnst(0), |v, k| {
                v.plus(&lin(b + k).times(1 << (4 * (7 - k))))
            }),
        }
    }

    // For t = x + y, XOR = 2t - t^2 and AND = (t^2 - t)/2 on bits.
    fn pair(&mut self, x: &Bit, y: &Bit) -> (Bit, Bit) {
        if let Some(v) = x.value() {
            return if v == 0 {
                (y.clone(), cnst(0))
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
    // Two decoded expressions and one stored bit. The result reads depth 5.
    fn xor3(&mut self, x: Src, i: usize, y: Src, j: usize, z: Src, k: usize) -> Bit {
        let (xe, ye) = (self.bexpr(x, i), self.bexpr(y, j));
        let xy = self.pair(&xe, &ye).0;
        let zw = self.bwire(z, k);
        self.pair(&xy, &zw).0
    }
    fn xor2(&mut self, x: Src, i: usize, y: Src, j: usize) -> Bit {
        let (xw, yw) = (self.bwire(x, i), self.bwire(y, j));
        self.pair(&xw, &yw).0
    }
    /// Integer value of a rotate or shift sigma.
    fn sigma(&mut self, x: Src, a: usize, b: usize, c: usize, shift: bool) -> Bit {
        let mut v = cnst(0);
        for i in 0..32 {
            let bit = if shift && i + c >= 32 {
                self.xor2(x, (i + a) % 32, x, (i + b) % 32)
            } else {
                self.xor3(x, (i + a) % 32, x, (i + b) % 32, x, (i + c) % 32)
            };
            v = v.plus(&bit.times(1 << i));
        }
        v
    }
    /// Integer value of Ch(e,f,g) = AND(e,f) + AND(not e, g).
    fn choice(&mut self, e: Src, f: Src, g: Src) -> Bit {
        let mut v = cnst(0);
        for i in 0..32 {
            let (ew, fw, gw) = (self.bwire(e, i), self.bwire(f, i), self.bwire(g, i));
            let left = self.pair(&ew, &fw).1;
            let right = self.pair(&ew.not(), &gw).1;
            v = v.plus(&left.plus(&right).times(1 << i));
        }
        v
    }
    /// Integer value of the bitwise XOR of three words. Maj is half of the
    /// sum of the three words minus this value.
    fn parity(&mut self, a: Src, b: Src, c: Src) -> Bit {
        let mut v = cnst(0);
        for i in 0..32 {
            let p = self.xor3(a, i, b, i, c, i);
            v = v.plus(&p.times(1 << i));
        }
        v
    }

    /// Output k + Z(k) for a carry cell with range [0, 2^bits).
    fn carry_check(&mut self, kappa: usize, bits: usize) -> Bit {
        match bits {
            // k + (k^2 - k)
            1 => lin(self.store_early(sq(kappa))),
            2 => {
                // y = z^2 with z = 2k - 3; Z = (y - 1)(y - 9) = y^2 - 10y + 9.
                let y = self.store_early(Bit((9, vec![(kappa, MOD - 12, 4)])));
                let z = minus(&sq(y), &lin(y).times(10)).plus(&cnst(9));
                lin(self.store_early(lin(kappa).plus(&z)))
            }
            3 => {
                // y = z^2 with z = 2k - 7; Z = (y - 1)(y - 9)(y - 25)(y - 49).
                let y = self.store_early(Bit((49, vec![(kappa, MOD - 28, 4)])));
                let y2 = self.store_early(sq(y));
                let yy = self.store_early(lin(y).plus(&sq(y)));
                let mut poly = vec![1u64];
                for r in [1u64, 9, 25, 49] {
                    let mut next = vec![0u64; poly.len() + 1];
                    for (i, &c) in poly.iter().enumerate() {
                        next[i + 1] = add(next[i + 1], c);
                        next[i] = sub(next[i], mul(c, r));
                    }
                    poly = next;
                }
                // (y + y^2)^2 - y^2 - y^4 = 2 y^3
                let y3 = minus(&minus(&sq(yy), &sq(y)), &sq(y2)).times(HALF);
                let terms = [cnst(1), lin(y), lin(y2), y3, sq(y2)];
                let z = terms
                    .iter()
                    .zip(&poly)
                    .fold(cnst(0), |z, (t, &c)| z.plus(&t.times(c)));
                lin(self.store_early(lin(kappa).plus(&z)))
            }
            _ => unreachable!(),
        }
    }

    /// Output sum_j 2^j b_j(v)^2 for a limb cell v.
    fn limb_check(&mut self, v: usize) -> Bit {
        let mut s = cnst(0);
        for j in 0..4 {
            let w = self.bit_wire(v, j);
            s = s.plus(&sq(w).times(1 << j));
        }
        lin(self.store(s))
    }

    /// The ten outputs for a proposed word whose addends sum to
    /// `linear + nonlinear` with `linear` affine in the input cells.
    fn word(&mut self, idx: usize, linear: Bit, nonlinear: Bit) -> Vec<Bit> {
        let b = base(idx);
        let mut out = Vec::with_capacity(10);
        for k in 0..8 {
            out.push(self.limb_check(b + k));
        }
        out.push(self.carry_check(b + 8, carry_bits(idx)));
        // d + S - V - 2^32 kappa. The affine part is stored at depth one.
        let affine = minus(
            &minus(&lin(b + 9).plus(&linear), &Self::value(Src::Cells(b))),
            &lin(b + 8).times(1 << 32),
        );
        let lw = self.store_early(affine);
        out.push(lin(lw).plus(&nonlinear));
        out
    }

    // Layering as in sha256_circuit.rs, plus early placement. Inputs that no
    // equation reads (the zero padding) still occupy the first cut. Also
    // returns the unpadded input width of each layer.
    fn compile(self, output: Vec<Bit>) -> (Machine, Vec<usize>) {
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
                if self.early[i] {
                    born[i] = depth[i];
                }
                assert!(born[i] >= depth[i]);
                demand(&self.rows[i], born[i], &mut born);
            }
        }
        born[..self.inputs].fill(0);
        for u in &mut until[..self.inputs] {
            *u = (*u).max(1);
        }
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
        let mut layers = Vec::with_capacity(last);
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
        (Machine::new(layers), cuts.iter().map(Vec::len).collect())
    }
}

// The uncompiled graph and its WIDTH outputs in row order.
fn build() -> (Graph, Vec<Bit>) {
    let mut g = Graph::new(WIDTH);
    let live = |i: usize| Src::Cells(8 * i);
    let cells = |idx: usize| Src::Cells(base(idx));
    // Message schedule of the single padded block of a 32-byte message.
    let w = |t: usize| -> Src {
        match t {
            0..=7 => live(t),
            8 => Src::Const(1 << 31),
            9..=14 => Src::Const(0),
            15 => Src::Const(256),
            _ => cells(sched(t)),
        }
    };
    let mut eqs: Vec<(usize, Vec<Bit>)> = Vec::with_capacity(WORDS);
    for t in 16..64 {
        let s1 = g.sigma(w(t - 2), 17, 19, 10, true);
        let s0 = g.sigma(w(t - 15), 7, 18, 3, true);
        let linear = Graph::value(w(t - 7)).plus(&Graph::value(w(t - 16)));
        let out = g.word(sched(t), linear, s1.plus(&s0));
        eqs.push((sched(t), out));
    }
    // Registers before the first round: a_0 = IV0, a_{-1} = IV1, ...
    let a = |i: isize| -> Src {
        if i >= 1 {
            cells(areg(i as usize))
        } else {
            Src::Const(IV[(-i) as usize])
        }
    };
    let e = |i: isize| -> Src {
        if i >= 1 {
            cells(ereg(i as usize))
        } else {
            Src::Const(IV[4 + (-i) as usize])
        }
    };
    for r in 0..64usize {
        let i = r as isize;
        let (ra, rb, rc, rd) = (a(i), a(i - 1), a(i - 2), a(i - 3));
        let (re, rf, rg, rh) = (e(i), e(i - 1), e(i - 2), e(i - 3));
        let big1 = g.sigma(re, 6, 11, 25, false);
        let ch = g.choice(re, rf, rg);
        let big0 = g.sigma(ra, 2, 13, 22, false);
        let parity = g.parity(ra, rb, rc);
        let t1_lin = Graph::value(rh)
            .plus(&cnst(K[r] as u64))
            .plus(&Graph::value(w(r)));
        let maj_lin = Graph::value(ra)
            .plus(&Graph::value(rb))
            .plus(&Graph::value(rc))
            .times(HALF);
        let t1_non = big1.plus(&ch);
        let a_non = minus(&t1_non.plus(&big0), &parity.times(HALF));
        let out = g.word(areg(r + 1), t1_lin.plus(&maj_lin), a_non);
        eqs.push((areg(r + 1), out));
        let out = g.word(ereg(r + 1), t1_lin.plus(&Graph::value(rd)), t1_non);
        eqs.push((ereg(r + 1), out));
    }
    // H_j = state_j + IV_j with state = [a64, a63, a62, a61, e64, e63, e62, e61].
    for j in 0..8 {
        let s = if j < 4 {
            a(64 - j as isize)
        } else {
            e(64 - (j - 4) as isize)
        };
        let out = g.word(hword(j), Graph::value(s).plus(&cnst(IV[j] as u64)), cnst(0));
        eqs.push((hword(j), out));
    }
    let mut output = vec![cnst(0); WIDTH];
    for (j, slot) in output.iter_mut().enumerate().take(LIVE) {
        *slot = lin(base(hword(j / 8)) + j % 8);
    }
    for (idx, out) in eqs {
        for (k, b) in out.into_iter().enumerate() {
            output[base(idx) + k] = b;
        }
    }
    // The padding cells must be zero.
    assert!(output[CELLS..].iter().all(|b| b.value() == Some(0)));
    (g, output)
}

/// The native SHA-256 row map: depth 6, 2,048 cells, 64 live nibbles.
pub fn native_circuit() -> Machine {
    let (g, output) = build();
    g.compile(output).0
}

/// The digest as 64 nibbles, most significant first.
pub fn nibbles(x: &[u8; 32]) -> Vec<u64> {
    x.iter()
        .flat_map(|&b| [u64::from(b >> 4), u64::from(b & 15)])
        .collect()
}

/// Inverse of nibbles. Refuses any other length and any cell above 15.
pub fn from_nibbles(v: &[u64]) -> Option<[u8; 32]> {
    if v.len() != LIVE || v.iter().any(|&c| c > 15) {
        return None;
    }
    Some(std::array::from_fn(|i| {
        ((v[2 * i] << 4) | v[2 * i + 1]) as u8
    }))
}

/// The live outputs of the row map on a row: the limbs of H_0..H_7.
pub fn native_output(row: &[u64]) -> Vec<u64> {
    assert_eq!(row.len(), WIDTH);
    (0..LIVE).map(|j| row[base(hword(j / 8)) + j % 8]).collect()
}

fn ssig0(x: u32) -> u32 {
    x.rotate_right(7) ^ x.rotate_right(18) ^ (x >> 3)
}
fn ssig1(x: u32) -> u32 {
    x.rotate_right(17) ^ x.rotate_right(19) ^ (x >> 10)
}
fn bsig0(x: u32) -> u32 {
    x.rotate_right(2) ^ x.rotate_right(13) ^ x.rotate_right(22)
}
fn bsig1(x: u32) -> u32 {
    x.rotate_right(6) ^ x.rotate_right(11) ^ x.rotate_right(25)
}

/// The honest lift of a live state. The verifier never uses this routine.
/// Each word stores the low 32 bits of the exact addend sum, its carry and a
/// zero dummy. The zero padding follows the last word.
pub fn native_row(x: &[u64]) -> Vec<u64> {
    let digest = from_nibbles(x).expect("live state of 64 nibbles");
    let mut row = vec![0u64; WIDTH];
    row[..LIVE].copy_from_slice(x);
    let mut put = |idx: usize, s: u64| {
        let word = s as u32;
        let b = base(idx);
        for k in 0..8 {
            row[b + k] = u64::from((word >> (4 * (7 - k))) & 15);
        }
        row[b + 8] = s >> 32;
        assert!(row[b + 8] < 1 << carry_bits(idx));
        row[b + 9] = 0;
    };
    let mut w = [0u32; 64];
    for (i, chunk) in digest.chunks_exact(4).enumerate() {
        w[i] = u32::from_be_bytes(chunk.try_into().unwrap());
    }
    w[8] = 1 << 31;
    w[15] = 256;
    for t in 16..64 {
        let s = u64::from(ssig1(w[t - 2]))
            + u64::from(w[t - 7])
            + u64::from(ssig0(w[t - 15]))
            + u64::from(w[t - 16]);
        w[t] = s as u32;
        put(sched(t), s);
    }
    let mut st = IV;
    for r in 0..64 {
        let [a, b, c, d, e, f, g, h] = st;
        let ch = (e & f) ^ (!e & g);
        let maj = (a & b) ^ (a & c) ^ (b & c);
        let t1 =
            u64::from(h) + u64::from(bsig1(e)) + u64::from(ch) + u64::from(K[r]) + u64::from(w[r]);
        let sa = t1 + u64::from(bsig0(a)) + u64::from(maj);
        let se = t1 + u64::from(d);
        put(areg(r + 1), sa);
        put(ereg(r + 1), se);
        st = [sa as u32, a, b, c, se as u32, e, f, g];
    }
    for (j, &v) in st.iter().enumerate() {
        put(hword(j), u64::from(v) + u64::from(IV[j]));
    }
    row
}

#[cfg(test)]
mod tests;
