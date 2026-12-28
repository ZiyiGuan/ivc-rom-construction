//! (C3) and (C4) of Lemma B.17 of the supplement, checked exactly on the
//! compiled machine.
//!
//! Domain: every live cell and every limb cell holds a nibble in 0..=15, and
//! every carry, dummy and padding cell holds an arbitrary field element. By
//! (C1) and Lemma B.18 of the supplement, a row that satisfies its limb
//! equations has all its limbs in range.
//!
//! On this domain a function of one nibble cell is a unique multilinear
//! polynomial in the cell's four bits. Every wire of the compiled machine is
//! therefore represented exactly by a polynomial over GF(p) in the bits of
//! the live and limb cells, reduced with b^2 = b, and in one opaque variable
//! per carry, dummy or padding cell. An opaque variable may only occur to the
//! first power: a wire that squares a polynomial containing one is marked
//! unknown, and only the 184 carry outputs may end up unknown. Two such
//! polynomials agree as functions on the whole domain exactly when their
//! coefficients agree, so every comparison below is an identity on the
//! domain, not a test at sample points.
//!
//! The wires are propagated through `Machine::layer_rows`, the rows that the
//! descriptor in the installed header encodes. The reference is written here
//! from FIPS 180-4 and shares no code with `build()`: the round constants and
//! initial values are recomputed from the primes, and the reference is
//! checked against the sha2 crate. Mutated references and mutated machines
//! must fail the same comparison.
use super::{machine, stream};
use crate::sha256_circuit::{native_row, nibbles};
use ivc17::SparseRow;
use sha2::{Digest, Sha256};
use std::sync::{Arc, OnceLock};

const P: u64 = 0xffff_ffff_0000_0001;
const WIDTH: usize = 2048;
const LIVE: usize = 64;
const WORDS: usize = 184;
const CELLS: usize = LIVE + 10 * WORDS;

fn fadd(a: u64, b: u64) -> u64 {
    ((u128::from(a) + u128::from(b)) % u128::from(P)) as u64
}
fn fmul(a: u64, b: u64) -> u64 {
    ((u128::from(a) * u128::from(b)) % u128::from(P)) as u64
}
fn fneg(a: u64) -> u64 {
    (P - a % P) % P
}

// The row layout of supplement Appendix B.2: 64 live nibbles, then 184
// words of ten cells (eight limbs, most significant first, a carry and a
// dummy) in the order W16..W63, a1..a64, e1..e64, H0..H7, then zero padding.
fn slot_w(t: usize) -> usize {
    assert!((16..64).contains(&t));
    t - 16
}
fn slot_a(i: usize) -> usize {
    assert!((1..=64).contains(&i));
    47 + i
}
fn slot_e(i: usize) -> usize {
    assert!((1..=64).contains(&i));
    111 + i
}
fn slot_h(j: usize) -> usize {
    assert!(j < 8);
    176 + j
}
fn base(slot: usize) -> usize {
    assert!(slot < WORDS);
    LIVE + 10 * slot
}
fn is_nibble(c: usize) -> bool {
    c < LIVE || (c < CELLS && (c - LIVE) % 10 < 8)
}

// ------------------------------------------------------------ polynomials

type Var = u16;
// Bit j of cell c is variable 4c + j. Cell c's opaque variable is OPAQUE + c.
const OPAQUE: Var = 4 * WIDTH as Var;
const DEG: usize = 8;
const END: Var = Var::MAX;

fn bit_var(cell: usize, j: usize) -> Var {
    (4 * cell + j) as Var
}

/// A product of distinct variables, sorted and padded with END.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
struct Mono([Var; DEG]);

impl Mono {
    const ONE: Mono = Mono([END; DEG]);
    fn var(v: Var) -> Self {
        let mut m = [END; DEG];
        m[0] = v;
        Mono(m)
    }
    fn vars(&self) -> impl Iterator<Item = Var> + '_ {
        self.0.iter().copied().take_while(|&v| v != END)
    }
    fn opaque(&self) -> bool {
        self.vars().any(|v| v >= OPAQUE)
    }
    /// The product on the domain, with b^2 = b for bits. Squaring an opaque
    /// variable is never needed and is refused.
    fn times(&self, other: &Self) -> Self {
        let (a, b) = (&self.0, &other.0);
        let (mut i, mut j, mut n) = (0, 0, 0);
        let mut out = [END; DEG];
        loop {
            let x = if i < DEG { a[i] } else { END };
            let y = if j < DEG { b[j] } else { END };
            if x == END && y == END {
                return Mono(out);
            }
            let v = if x < y {
                i += 1;
                x
            } else if y < x {
                j += 1;
                y
            } else {
                assert!(x < OPAQUE, "square of an opaque variable");
                i += 1;
                j += 1;
                x
            };
            assert!(n < DEG, "monomial of degree above {DEG}");
            out[n] = v;
            n += 1;
        }
    }
}

/// Terms sorted by monomial, every coefficient nonzero: a canonical form.
#[derive(Clone, PartialEq, Eq, Debug, Default)]
struct Poly(Vec<(Mono, u64)>);

impl Poly {
    fn sum(mut terms: Vec<(Mono, u64)>) -> Self {
        terms.sort_unstable_by(|x, y| x.0.cmp(&y.0));
        let mut out: Vec<(Mono, u64)> = Vec::with_capacity(terms.len());
        for (m, c) in terms {
            match out.last_mut() {
                Some((n, d)) if *n == m => *d = fadd(*d, c),
                _ => out.push((m, c % P)),
            }
        }
        out.retain(|&(_, c)| c != 0);
        Poly(out)
    }
    fn constant(c: u64) -> Self {
        Self::sum(vec![(Mono::ONE, c)])
    }
    fn var(v: Var) -> Self {
        Poly(vec![(Mono::var(v), 1)])
    }
    fn nibble(cell: usize) -> Self {
        Self::sum(
            (0..4)
                .map(|j| (Mono::var(bit_var(cell, j)), 1 << j))
                .collect(),
        )
    }
    fn push_scaled(&self, c: u64, out: &mut Vec<(Mono, u64)>) {
        out.extend(self.0.iter().map(|&(m, d)| (m, fmul(c, d))));
    }
    fn times(&self, other: &Self) -> Self {
        let mut t = Vec::with_capacity(self.0.len() * other.0.len());
        for &(m, c) in &self.0 {
            for &(n, d) in &other.0 {
                t.push((m.times(&n), fmul(c, d)));
            }
        }
        Self::sum(t)
    }
    /// None if the polynomial contains an opaque variable.
    fn square(&self) -> Option<Self> {
        if self.0.iter().any(|(m, _)| m.opaque()) {
            return None;
        }
        let t = &self.0;
        let mut out = Vec::with_capacity(t.len() * (t.len() + 1) / 2);
        for (a, &(m, c)) in t.iter().enumerate() {
            out.push((m, fmul(c, c)));
            for &(n, d) in &t[a + 1..] {
                out.push((m.times(&n), fmul(2, fmul(c, d))));
            }
        }
        Some(Self::sum(out))
    }
    fn eval(&self, point: &[u64]) -> u64 {
        self.0.iter().fold(0, |s, (m, c)| {
            fadd(s, m.vars().fold(*c, |t, v| fmul(t, point[v as usize])))
        })
    }
}

// ------------------------------------------------------------ propagation

type Wire = Option<Arc<Poly>>;

/// Every compiled output as a polynomial on the domain, None where unknown.
fn propagate(layers: &[Vec<SparseRow>]) -> Vec<Wire> {
    let mut wires: Vec<Wire> = (0..WIDTH)
        .map(|c| {
            Some(Arc::new(if is_nibble(c) {
                Poly::nibble(c)
            } else {
                Poly::var(OPAQUE + c as Var)
            }))
        })
        .collect();
    for rows in layers {
        let mut squares: Vec<Option<Wire>> = vec![None; wires.len()];
        let mut next = Vec::with_capacity(rows.len());
        for (bias, edges) in rows {
            if *bias == 0 && edges.len() == 1 && edges[0].1 == 1 && edges[0].2 == 0 {
                next.push(wires[edges[0].0].clone());
                continue;
            }
            let mut acc = vec![(Mono::ONE, *bias)];
            let mut known = true;
            for &(i, x, y) in edges {
                let Some(w) = &wires[i] else {
                    known = false;
                    break;
                };
                if x != 0 {
                    w.push_scaled(x, &mut acc);
                }
                if y != 0 {
                    match squares[i].get_or_insert_with(|| w.square().map(Arc::new)) {
                        Some(s) => s.push_scaled(y, &mut acc),
                        None => {
                            known = false;
                            break;
                        }
                    }
                }
            }
            next.push(known.then(|| Arc::new(Poly::sum(acc))));
        }
        wires = next;
    }
    wires
}

fn compiled_layers() -> Vec<Vec<SparseRow>> {
    let m = machine();
    assert_eq!(m.state_width(), WIDTH);
    (0..m.depth()).map(|k| m.layer_rows(k)).collect()
}

fn compiled_outputs() -> &'static [Wire] {
    static OUT: OnceLock<Vec<Wire>> = OnceLock::new();
    OUT.get_or_init(|| propagate(&compiled_layers()))
}

// ------------------------------------------------------------ FIPS 180-4

#[derive(Clone, Copy, PartialEq, Debug)]
enum Word {
    Live(usize),
    Const(u32),
    Slot(usize),
}

/// XOR of right rotations and an optional right shift, FIPS 180-4 (4.4)-(4.7).
#[derive(Clone, Copy, PartialEq, Debug)]
struct Sigma {
    rot: &'static [usize],
    shift: Option<usize>,
}
const BIG0: Sigma = Sigma {
    rot: &[2, 13, 22],
    shift: None,
};
const BIG1: Sigma = Sigma {
    rot: &[6, 11, 25],
    shift: None,
};
const SMALL0: Sigma = Sigma {
    rot: &[7, 18],
    shift: Some(3),
};
const SMALL1: Sigma = Sigma {
    rot: &[17, 19],
    shift: Some(10),
};
fn apply(s: Sigma, x: u32) -> u32 {
    s.rot.iter().fold(s.shift.map_or(0, |k| x >> k), |v, &r| {
        v ^ x.rotate_right(r as u32)
    })
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Addend {
    Val(Word),
    Const(u32),
    Sig(Sigma, Word),
    Ch(Word, Word, Word),
    Maj(Word, Word, Word),
}

/// A proposed word: its row slot and the exact integer sum of its addends.
#[derive(Clone, Debug)]
struct Def {
    slot: usize,
    name: String,
    addends: Vec<Addend>,
}

fn primes(n: usize) -> Vec<u128> {
    let mut out: Vec<u128> = vec![];
    let mut c = 2;
    while out.len() < n {
        if out.iter().all(|&q| c % q != 0) {
            out.push(c);
        }
        c += 1;
    }
    out
}
fn iroot(x: u128, k: u32) -> u128 {
    let (mut lo, mut hi) = (0u128, 1u128 << 40);
    while lo < hi {
        let mid = (lo + hi + 1) / 2;
        if mid.checked_pow(k).is_some_and(|v| v <= x) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    lo
}
/// FIPS 180-4 4.2.2 and 5.3.3: the first 32 fraction bits of the cube roots
/// of the first 64 primes and of the square roots of the first 8.
fn constants() -> ([u32; 64], [u32; 8]) {
    let p = primes(64);
    let k = std::array::from_fn(|t| iroot(p[t] << 96, 3) as u32);
    let iv = std::array::from_fn(|j| iroot(p[j] << 64, 2) as u32);
    (k, iv)
}

/// The compression of the single padded block of a 32-byte message, as a
/// list of proposed words in evaluation order (FIPS 180-4 5.1.1, 6.2.2).
fn reference() -> Vec<Def> {
    use Addend::*;
    let (k, iv) = constants();
    let mut w: Vec<Word> = (0..8).map(Word::Live).collect();
    w.push(Word::Const(0x8000_0000));
    w.extend([Word::Const(0); 6]);
    w.push(Word::Const(256));
    let mut defs = vec![];
    for t in 16..64 {
        defs.push(Def {
            slot: slot_w(t),
            name: format!("W{t}"),
            addends: vec![
                Sig(SMALL1, w[t - 2]),
                Val(w[t - 7]),
                Sig(SMALL0, w[t - 15]),
                Val(w[t - 16]),
            ],
        });
        w.push(Word::Slot(slot_w(t)));
    }
    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = iv.map(Word::Const);
    for r in 0..64 {
        let t1 = [Val(h), Sig(BIG1, e), Ch(e, f, g), Const(k[r]), Val(w[r])];
        let t2 = [Sig(BIG0, a), Maj(a, b, c)];
        defs.push(Def {
            slot: slot_a(r + 1),
            name: format!("a{}", r + 1),
            addends: [&t1[..], &t2[..]].concat(),
        });
        defs.push(Def {
            slot: slot_e(r + 1),
            name: format!("e{}", r + 1),
            addends: [&[Val(d)][..], &t1[..]].concat(),
        });
        (h, g, f, e, d, c, b, a) = (
            g,
            f,
            e,
            Word::Slot(slot_e(r + 1)),
            c,
            b,
            a,
            Word::Slot(slot_a(r + 1)),
        );
    }
    for (j, reg) in [a, b, c, d, e, f, g, h].into_iter().enumerate() {
        defs.push(Def {
            slot: slot_h(j),
            name: format!("H{j}"),
            addends: vec![Val(reg), Const(iv[j])],
        });
    }
    defs
}

/// Exact integer sum of every word, and the digest the H words spell.
fn evaluate(defs: &[Def], x: &[u8; 32]) -> (Vec<u64>, [u8; 32]) {
    let live: Vec<u32> = x
        .chunks_exact(4)
        .map(|c| u32::from_be_bytes(c.try_into().unwrap()))
        .collect();
    let mut sums: Vec<Option<u64>> = vec![None; WORDS];
    for def in defs {
        let word = |w: Word| match w {
            Word::Live(t) => live[t],
            Word::Const(c) => c,
            Word::Slot(s) => sums[s].expect("addend defined earlier") as u32,
        };
        let s = def
            .addends
            .iter()
            .map(|&ad| {
                u64::from(match ad {
                    Addend::Val(w) => word(w),
                    Addend::Const(c) => c,
                    Addend::Sig(s, w) => apply(s, word(w)),
                    Addend::Ch(e, f, g) => (word(e) & word(f)) ^ (!word(e) & word(g)),
                    Addend::Maj(a, b, c) => {
                        (word(a) & word(b)) ^ (word(a) & word(c)) ^ (word(b) & word(c))
                    }
                })
            })
            .sum();
        assert!(sums[def.slot].is_none());
        sums[def.slot] = Some(s);
    }
    let sums: Vec<u64> = sums.into_iter().map(|s| s.expect("every slot")).collect();
    let mut digest = [0u8; 32];
    for j in 0..8 {
        digest[4 * j..4 * j + 4].copy_from_slice(&(sums[slot_h(j)] as u32).to_be_bytes());
    }
    (sums, digest)
}

/// The 32 bits of a word, least significant first, as polynomials.
fn word_bits(w: Word) -> Vec<Poly> {
    (0..32)
        .map(|i| match w {
            Word::Const(c) => Poly::constant(u64::from((c >> i) & 1)),
            Word::Live(t) => Poly::var(bit_var(8 * t + 7 - i / 4, i % 4)),
            Word::Slot(s) => Poly::var(bit_var(base(s) + 7 - i / 4, i % 4)),
        })
        .collect()
}
fn xor(p: &Poly, q: &Poly) -> Poly {
    let mut t = p.0.clone();
    t.extend_from_slice(&q.0);
    p.times(q).push_scaled(fneg(2), &mut t);
    Poly::sum(t)
}

/// The exact integer sum of the addends as a polynomial in the bits.
fn symbolic(addends: &[Addend]) -> Poly {
    let mut acc = vec![];
    for &ad in addends {
        match ad {
            Addend::Const(c) => acc.push((Mono::ONE, u64::from(c))),
            Addend::Val(w) => {
                for (i, b) in word_bits(w).iter().enumerate() {
                    b.push_scaled(1 << i, &mut acc);
                }
            }
            Addend::Sig(s, w) => {
                let x = word_bits(w);
                for i in 0..32 {
                    let mut bit = Poly::default();
                    for &r in s.rot {
                        bit = xor(&bit, &x[(i + r) % 32]);
                    }
                    if let Some(k) = s.shift.filter(|&k| i + k < 32) {
                        bit = xor(&bit, &x[i + k]);
                    }
                    bit.push_scaled(1 << i, &mut acc);
                }
            }
            Addend::Ch(e, f, g) => {
                let (e, f, g) = (word_bits(e), word_bits(f), word_bits(g));
                for i in 0..32 {
                    // e f + (1 - e) g
                    let mut t = e[i].times(&f[i]).0;
                    t.extend_from_slice(&g[i].0);
                    e[i].times(&g[i]).push_scaled(fneg(1), &mut t);
                    Poly::sum(t).push_scaled(1 << i, &mut acc);
                }
            }
            Addend::Maj(a, b, c) => {
                let (a, b, c) = (word_bits(a), word_bits(b), word_bits(c));
                for i in 0..32 {
                    // ab + ac + bc - 2abc
                    let ab = a[i].times(&b[i]);
                    let mut t = ab.0.clone();
                    t.extend(a[i].times(&c[i]).0);
                    t.extend(b[i].times(&c[i]).0);
                    ab.times(&c[i]).push_scaled(fneg(2), &mut t);
                    Poly::sum(t).push_scaled(1 << i, &mut acc);
                }
            }
        }
    }
    Poly::sum(acc)
}

/// What the sum output (dummy slot) must be: d - V - 2^32 k + sigma.
fn expected_sum(def: &Def) -> Poly {
    let b = base(def.slot);
    let mut t = symbolic(&def.addends).0;
    t.push((Mono::var(OPAQUE + (b + 9) as Var), 1));
    t.push((Mono::var(OPAQUE + (b + 8) as Var), fneg(1 << 32)));
    for k in 0..8 {
        Poly::nibble(b + k).push_scaled(fneg(1 << (4 * (7 - k))), &mut t);
    }
    Poly::sum(t)
}

// ------------------------------------------------------------ comparison

/// Every output that differs from the reference. Returns the failures and
/// the number of monomials in the 184 sum outputs.
fn compare(out: &[Wire], defs: &[Def]) -> (Vec<String>, usize) {
    assert_eq!(out.len(), WIDTH);
    let mut slots: Vec<usize> = defs.iter().map(|d| d.slot).collect();
    slots.sort_unstable();
    assert_eq!(slots, (0..WORDS).collect::<Vec<_>>(), "one def per slot");
    let mut bad = vec![];
    let same = |j: usize, p: &Poly| out[j].as_deref() == Some(p);
    for j in 0..LIVE {
        if !same(j, &Poly::nibble(base(slot_h(j / 8)) + j % 8)) {
            bad.push(format!("live output {j}"));
        }
    }
    for j in CELLS..WIDTH {
        if !same(j, &Poly::default()) {
            bad.push(format!("padding output {j}"));
        }
    }
    let mut monomials = 0;
    for def in defs {
        let b = base(def.slot);
        for k in 0..8 {
            if !same(b + k, &Poly::nibble(b + k)) {
                bad.push(format!("{} limb {k}", def.name));
            }
        }
        if out[b + 8].is_some() {
            bad.push(format!("{} carry output is a polynomial", def.name));
        }
        match &out[b + 9] {
            Some(p) if **p == expected_sum(def) => monomials += p.0.len(),
            _ => bad.push(def.name.clone()),
        }
    }
    (bad, monomials)
}

// ------------------------------------------------------------ tests

// The reference is SHA-256: constants from the primes match the published
// values, and the digests match the sha2 crate on 1,000 pseudorandom inputs,
// on edge inputs, and along the benchmark chain from 32 zero bytes. Its
// symbolic form evaluates to the exact integer sums, and the honest lift
// stores the same words, carries and zero dummies.
#[test]
fn fips_reference_matches_sha2() {
    let (k, iv) = constants();
    assert_eq!(
        (k[0], k[1], k[62], k[63]),
        (0x428a2f98, 0x71374491, 0xbef9a3f7, 0xc67178f2)
    );
    assert_eq!((iv[0], iv[1], iv[7]), (0x6a09e667, 0xbb67ae85, 0x5be0cd19));
    let defs = reference();
    let mut inputs: Vec<[u8; 32]> = (0..1000).map(|i| stream("fips reference", i)).collect();
    inputs.extend([
        [0u8; 32],
        [0xff; 32],
        std::array::from_fn(|i| i as u8),
        [0x80; 32],
    ]);
    let mut x = [0u8; 32];
    for _ in 0..100 {
        x = Sha256::digest(x).into();
        inputs.push(x);
    }
    for x in &inputs {
        let digest: [u8; 32] = Sha256::digest(x).into();
        assert_eq!(evaluate(&defs, x).1, digest);
    }
    let polys: Vec<Poly> = defs.iter().map(|d| symbolic(&d.addends)).collect();
    assert!(polys.iter().all(|p| p.0.iter().all(|(m, _)| !m.opaque())));
    for i in 0..4 {
        let x = stream("fips symbolic", i);
        let (sums, _) = evaluate(&defs, &x);
        let row = native_row(&nibbles(&x));
        let mut cells = vec![0u64; WIDTH];
        cells[..LIVE].copy_from_slice(&nibbles(&x));
        for def in &defs {
            let b = base(def.slot);
            let s = sums[def.slot];
            for k in 0..8 {
                cells[b + k] = (s >> (4 * (7 - k))) & 15;
            }
            assert_eq!(
                row[b..b + 10],
                [&cells[b..b + 8], &[s >> 32, 0][..]].concat()
            );
        }
        let point: Vec<u64> = (0..4 * WIDTH)
            .map(|v| (cells[v / 4] >> (v % 4)) & 1)
            .collect();
        for (def, p) in defs.iter().zip(&polys) {
            assert!(sums[def.slot] < 7 << 32);
            assert_eq!(p.eval(&point), sums[def.slot], "{}", def.name);
        }
    }
}

// (C3) and (C4) as identities: on the domain, every sum output of the
// compiled machine equals d - V - 2^32 k + sigma, with sigma the exact
// integer sum of the word's FIPS addends, read from the cells of the live
// state and of the earlier words. Limb outputs equal the limb, live outputs
// copy the H limbs, padding outputs are zero, and only the carry outputs
// square an opaque cell.
#[test]
fn compiled_machine_computes_fips_sums() {
    let start = std::time::Instant::now();
    let out = compiled_outputs();
    let (bad, monomials) = compare(out, &reference());
    assert!(bad.is_empty(), "outputs differ from FIPS 180-4: {bad:?}");
    eprintln!(
        "compiled machine: 184 sum outputs equal the FIPS sums ({monomials} monomials), \
         1,472 limb, 64 live and 144 padding outputs exact, 184 carry outputs unknown; {:.1?}",
        start.elapsed()
    );
}

// The comparison is sensitive. Wrong references fail at exactly the words
// they change, and so does a machine with one coefficient changed in any
// layer, on a wire that reaches a sum output.
#[test]
fn semantic_check_rejects_mutations() {
    let defs = reference();
    let out = compiled_outputs();
    let mutate = |name: &str, change: &dyn Fn(&mut Def)| -> Vec<Def> {
        let mut d = defs.clone();
        let i = d.iter().position(|x| x.name == name).unwrap();
        change(&mut d[i]);
        d
    };
    let swap = |from: Sigma, to: Sigma| {
        move |ad: &mut Addend| {
            if let Addend::Sig(s, w) = *ad {
                if s == from {
                    *ad = Addend::Sig(to, w);
                }
            }
        }
    };
    let cases: Vec<(&str, Vec<Def>, Vec<String>)> = vec![
        (
            "sigma1 in place of sigma0 in W20",
            mutate("W20", &|d: &mut Def| {
                d.addends.iter_mut().for_each(swap(SMALL0, SMALL1))
            }),
            vec!["W20".into()],
        ),
        (
            "K[29] xor 1 in a30",
            mutate("a30", &|d: &mut Def| {
                for ad in &mut d.addends {
                    if let Addend::Const(c) = ad {
                        *c ^= 1;
                    }
                }
            }),
            vec!["a30".into()],
        ),
        (
            "Ch(e,g,f) in e40",
            mutate("e40", &|d: &mut Def| {
                for ad in &mut d.addends {
                    if let Addend::Ch(e, f, g) = *ad {
                        *ad = Addend::Ch(e, g, f);
                    }
                }
            }),
            vec!["e40".into()],
        ),
        (
            "Sigma0 rotation 22 -> 21",
            defs.iter()
                .cloned()
                .map(|mut d| {
                    let to = Sigma {
                        rot: &[2, 13, 21],
                        shift: None,
                    };
                    d.addends.iter_mut().for_each(swap(BIG0, to));
                    d
                })
                .collect(),
            (1..=64).map(|i| format!("a{i}")).collect(),
        ),
    ];
    for (label, mutated, expect) in cases {
        let (bad, _) = compare(out, &mutated);
        assert_eq!(bad, expect, "reference mutation {label}");
        eprintln!(
            "reference mutation '{label}': rejected at {} word(s)",
            bad.len()
        );
    }

    // Wires of each layer that reach a sum output.
    let layers = compiled_layers();
    let mut reach: Vec<Vec<bool>> = layers.iter().map(|l| vec![false; l.len()]).collect();
    for slot in 0..WORDS {
        reach[layers.len() - 1][base(slot) + 9] = true;
    }
    for k in (1..layers.len()).rev() {
        for (o, (_, edges)) in layers[k].iter().enumerate() {
            if reach[k][o] {
                for &(i, _, _) in edges {
                    reach[k - 1][i] = true;
                }
            }
        }
    }
    // In every layer, the first and the last such wire that is not a plain
    // copy: add one to the linear coefficient of the first wire it reads,
    // or to the first square coefficient of the last.
    for k in 0..layers.len() {
        let computed: Vec<usize> = (0..layers[k].len())
            .filter(|&o| {
                let (bias, edges) = &layers[k][o];
                reach[k][o]
                    && !(*bias == 0 && edges.len() == 1 && edges[0].1 == 1 && edges[0].2 == 0)
            })
            .collect();
        for (o, square) in [(computed[0], false), (computed[computed.len() - 1], true)] {
            let mut mutated = layers.clone();
            let edges = &mut mutated[k][o].1;
            let e = if square {
                edges.iter().position(|e| e.2 != 0).unwrap_or(0)
            } else {
                0
            };
            if square && edges[e].2 != 0 {
                edges[e].2 = fadd(edges[e].2, 1);
            } else {
                edges[e].1 = fadd(edges[e].1, 1);
            }
            let (bad, _) = compare(&propagate(&mutated), &defs);
            assert!(!bad.is_empty(), "layer {k} row {o} change undetected");
            eprintln!(
                "machine mutation in layer {k}, row {o}, edge {e}: {} output(s) differ: {:?}",
                bad.len(),
                &bad[..bad.len().min(4)]
            );
        }
    }
}
