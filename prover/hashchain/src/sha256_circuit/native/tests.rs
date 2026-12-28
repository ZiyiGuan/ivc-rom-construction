use super::*;
use crate::sha256_circuit::{bits, register_row, registers};
use ivc17::{power, Cut, Pace, Plan, Switch};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::OnceLock;

// Prove with an unlimited clock.
fn now<T>(f: impl std::future::Future<Output = T>) -> T {
    let mut f = std::pin::pin!(f);
    let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
    loop {
        if let std::task::Poll::Ready(v) = f.as_mut().poll(&mut cx) {
            return v;
        }
    }
}

fn machine() -> &'static Machine {
    static M: OnceLock<Machine> = OnceLock::new();
    M.get_or_init(native_circuit)
}

// Deterministic pseudorandom bytes and field elements.
fn stream(label: &str, i: u64) -> [u8; 32] {
    Sha256::digest([label.as_bytes(), &i.to_le_bytes()].concat()).into()
}
fn field(label: &str, i: u64) -> u64 {
    u64::from_le_bytes(stream(label, i)[..8].try_into().unwrap()) % MOD
}
fn hex(x: &[u8]) -> String {
    x.iter().map(|b| format!("{b:02x}")).collect()
}

/// Forcing rank of a word: W[t] has t - 15, a_i and e_i have 48 + i and
/// every H_j has 113. Live cells have rank 0 and padding has none.
fn rank_of_word(idx: usize) -> usize {
    match idx {
        0..=47 => idx + 1,
        48..=111 => idx + 1,
        112..=175 => idx - 63,
        _ => 113,
    }
}
fn rank_of_cell(c: usize) -> Option<usize> {
    if c < LIVE {
        Some(0)
    } else if c < CELLS {
        Some(rank_of_word((c - LIVE) / 10))
    } else {
        None
    }
}

#[test]
fn ranks_follow_the_round_structure() {
    for t in 16..64 {
        assert_eq!(rank_of_word(sched(t)), t - 15);
    }
    for i in 1..=64 {
        assert_eq!(rank_of_word(areg(i)), 48 + i);
        assert_eq!(rank_of_word(ereg(i)), 48 + i);
    }
    for j in 0..8 {
        assert_eq!(rank_of_word(hword(j)), 113);
    }
    assert_eq!(CELLS, 1904);
}

#[test]
fn shape_and_layer_messages() {
    let m = machine();
    assert_eq!(m.depth(), 6);
    assert_eq!(m.state_width(), WIDTH);
    let widths = m.widths();
    assert_eq!(widths, [2048, 8192, 16384, 16384, 16384, 16384, 2048]);
    let lg_sum: usize = widths[..6].iter().map(|w| w.ilog2() as usize).sum();
    assert_eq!(lg_sum, 80);
    // 32 (1 + sum_l (2 lg w_l + 2 lg n + 1)) bytes of layer messages.
    for (n, bytes) in [(4096usize, 9952), (8192, 10336)] {
        assert_eq!(
            32 * (1 + 6 * (2 * n.ilog2() as usize + 1) + 2 * lg_sum),
            bytes
        );
    }
    let (g, output) = build();
    let (again, unpadded) = g.compile(output);
    assert_eq!(again.widths(), widths);
    assert_eq!(unpadded, [2048, 5128, 8392, 14120, 14823, 14719]);
    eprintln!(
        "native circuit: depth {}, widths {widths:?}, unpadded inputs {unpadded:?}, descriptor words {}",
        m.depth(),
        m.descriptor_words()
    );
}

#[test]
fn nibble_conversions_are_canonical() {
    for x in [
        [0u8; 32],
        [255; 32],
        std::array::from_fn(|i| i as u8),
        [0x5a; 32],
    ] {
        let v = nibbles(&x);
        assert_eq!(v.len(), 64);
        assert!(v.iter().all(|&c| c < 16));
        assert_eq!(from_nibbles(&v), Some(x));
    }
    assert_eq!(nibbles(&[0x5a; 32])[..2], [5, 10]);
    let v = nibbles(&[7; 32]);
    for bad in [16, 17, 255, 1 << 32, MOD - 1, MOD, MOD + 15, u64::MAX] {
        let mut w = v.clone();
        w[33] = bad;
        assert_eq!(from_nibbles(&w), None);
    }
    assert_eq!(from_nibbles(&v[1..]), None);
    assert_eq!(from_nibbles(&[v.clone(), vec![0]].concat()), None);
}

// The honest step: 1,000 pseudorandom inputs, then the benchmark chain from
// 32 zero bytes through its 100th digest, checked against the sha2 crate.
#[test]
fn honest_rows_agree_with_sha2() {
    let m = machine();
    let mut inputs: Vec<[u8; 32]> = (0..1000).map(|i| stream("native input", i)).collect();
    let mut x = [0u8; 32];
    for _ in 0..=100 {
        inputs.push(x);
        x = Sha256::digest(x).into();
    }
    assert_eq!(
        hex(&inputs[1100]),
        "2d7695a887c45cb61a80757127afd676bd16341a5e1cf0f8cb6962e5fca42517"
    );
    for (i, x) in inputs.iter().enumerate() {
        let state = nibbles(x);
        let row = native_row(&state);
        assert_eq!(row.len(), WIDTH);
        assert_eq!(row[..LIVE], state[..]);
        assert!(row[LIVE..].iter().all(|&v| v < 16));
        assert!(row[CELLS..].iter().all(|&v| v == 0));
        let next = nibbles(&Sha256::digest(x).into());
        let out = m.run(&row, 1);
        assert_eq!(out[..LIVE], next[..], "live output for input {i}");
        assert_eq!(
            out[LIVE..],
            row[LIVE..],
            "auxiliary equations for input {i}"
        );
        assert_eq!(native_output(&row), next);
        if i >= 1000 && i < 1100 {
            assert_eq!(next, nibbles(&inputs[i + 1]));
        }
    }
}

// Sum repeated terms per wire and drop cancelled terms.
fn merged(row: &SparseRow) -> BTreeMap<usize, (u64, u64)> {
    let mut terms = BTreeMap::new();
    for &(i, x, y) in &row.1 {
        let (u, v) = terms.entry(i).or_insert((0, 0));
        *u = add(*u, x);
        *v = add(*v, y);
    }
    terms.retain(|_, &mut (u, v)| u != 0 || v != 0);
    terms
}

// Sets of input cells, as bitsets of WIDTH bits.
type Cells = Vec<u64>;
fn singleton(i: usize) -> Cells {
    let mut d = vec![0u64; WIDTH / 64];
    d[i / 64] |= 1 << (i % 64);
    d
}
fn union(row: &SparseRow, deps: &[Cells]) -> Cells {
    let mut d = vec![0u64; WIDTH / 64];
    for &i in merged(row).keys() {
        for (a, b) in d.iter_mut().zip(&deps[i]) {
            *a |= b;
        }
    }
    d
}
fn reads(d: &[u64], c: usize) -> bool {
    d[c / 64] >> (c % 64) & 1 == 1
}
fn cell_set(d: &[u64]) -> BTreeSet<usize> {
    (0..WIDTH).filter(|&c| reads(d, c)).collect()
}
// Input cells of every graph wire, and of every output.
fn graph_dependencies(g: &Graph, output: &[Bit]) -> (Vec<Cells>, Vec<BTreeSet<usize>>) {
    let mut deps: Vec<Cells> = (0..g.inputs).map(singleton).collect();
    for row in &g.rows[g.inputs..] {
        let d = union(row, &deps);
        deps.push(d);
    }
    let out = output
        .iter()
        .map(|b| cell_set(&union(&b.0, &deps)))
        .collect();
    (deps, out)
}

// The structural half of the forcing argument, checked on the graph before
// layering. Each limb and carry output reads only its own cell. The dummy
// output reads its own word only through one wire d - V - 2^32 k, with
// exact coefficients, and otherwise only cells of strictly smaller rank.
// No other equation reads a dummy or the padding.
#[test]
fn forcing_order_and_unread_cells() {
    let (g, output) = build();
    assert_eq!(output.len(), WIDTH);
    assert_eq!(g.inputs, WIDTH);
    let (deps, out_deps) = graph_dependencies(&g, &output);
    let out_terms: Vec<BTreeMap<usize, (u64, u64)>> = output.iter().map(|b| merged(&b.0)).collect();
    // Direct readers of each graph wire: a stored row, or an output.
    #[derive(Debug, PartialEq)]
    enum Reader {
        Row(usize),
        Output(usize),
    }
    let mut readers: Vec<Vec<(Reader, (u64, u64))>> = (0..g.rows.len()).map(|_| vec![]).collect();
    for (i, row) in g.rows.iter().enumerate().skip(g.inputs) {
        for (j, c) in merged(row) {
            readers[j].push((Reader::Row(i), c));
        }
    }
    for (o, terms) in out_terms.iter().enumerate() {
        for (&j, &c) in terms {
            readers[j].push((Reader::Output(o), c));
        }
    }

    for (j, b) in output.iter().enumerate().take(LIVE) {
        let cell = base(hword(j / 8)) + j % 8;
        assert_eq!(b.0 .0, 0);
        assert_eq!(merged(&b.0), BTreeMap::from([(cell, (1, 0))]));
    }
    for b in &output[CELLS..] {
        assert_eq!(b.0 .0, 0);
        assert!(merged(&b.0).is_empty());
    }
    for d in &out_deps {
        assert!(d.iter().all(|&c| c < CELLS), "padding is never read");
    }
    for idx in 0..WORDS {
        let b = base(idx);
        let r = rank_of_word(idx);
        for k in 0..9 {
            assert_eq!(
                out_deps[b + k],
                BTreeSet::from([b + k]),
                "word {idx} cell {k}"
            );
        }
        let own: BTreeSet<usize> = (b..b + 10).collect();
        let s = &out_deps[b + 9];
        assert!(own.is_subset(s));
        for &c in s.difference(&own) {
            assert!(rank_of_cell(c).unwrap() < r, "word {idx} reads cell {c}");
        }
        // The dummy is read once, by one wire with coefficient one.
        let dummy = b + 9;
        assert_eq!(readers[dummy].len(), 1);
        let (Reader::Row(lw), coefficient) = readers[dummy][0] else {
            panic!("dummy read directly by an output");
        };
        assert_eq!(coefficient, (1, 0));
        // That wire reads exactly -16^(7-k) of each limb and -2^32 of the
        // carry from its own word, and is read once, by the dummy output.
        let terms = merged(&g.rows[lw]);
        for k in 0..8 {
            assert_eq!(terms[&(b + k)], (MOD - (1 << (4 * (7 - k))), 0));
        }
        assert_eq!(terms[&(b + 8)], (MOD - (1 << 32), 0));
        assert_eq!(readers[lw], vec![(Reader::Output(dummy), (1, 0))]);
        // Every other wire read by the dummy output avoids its own word.
        for &j in out_terms[dummy].keys() {
            if j != lw {
                assert!(
                    !own.iter().any(|&c| reads(&deps[j], c)),
                    "word {idx} wire {j}"
                );
            }
        }
        for &i in terms.keys() {
            if !own.contains(&i) {
                assert!(rank_of_cell(i).unwrap() < r);
            }
        }
        // No other output depends on the dummy.
        for (o, d) in out_deps.iter().enumerate() {
            if o != dummy {
                assert!(!d.contains(&dummy), "output {o} reads dummy of word {idx}");
            }
        }
    }
}

// The same structure in the compiled machine, whose descriptor the header
// binds. All 2,048 outputs have the graph's dependency sets. For every word
// a single chain of wires, one per layer, carries d - V - 2^32 k plus cells
// of lower rank into the dummy output with coefficient one. Nothing else
// reads the dummy, and no other path leads from the word's own cells into
// its dummy output.
#[test]
fn compiled_machine_keeps_the_structure() {
    let m = machine();
    let (g, output) = build();
    let (_, graph_deps) = graph_dependencies(&g, &output);
    let rows: Vec<Vec<SparseRow>> = (0..m.depth()).map(|k| m.layer_rows(k)).collect();
    let mut deps: Vec<Vec<Cells>> = vec![(0..WIDTH).map(singleton).collect()];
    for layer in &rows {
        let next = layer
            .iter()
            .map(|r| union(r, deps.last().unwrap()))
            .collect();
        deps.push(next);
    }
    let out_deps: Vec<BTreeSet<usize>> = deps[m.depth()].iter().map(|d| cell_set(d)).collect();
    assert_eq!(out_deps.len(), WIDTH);
    assert_eq!(out_deps, graph_deps);
    // Readers of each input of each layer, with their coefficients.
    let readers: Vec<Vec<Vec<(usize, (u64, u64))>>> = rows
        .iter()
        .enumerate()
        .map(|(k, layer)| {
            let mut r = vec![vec![]; deps[k].len()];
            for (o, row) in layer.iter().enumerate() {
                for (i, c) in merged(row) {
                    r[i].push((o, c));
                }
            }
            r
        })
        .collect();
    for idx in 0..WORDS {
        let b = base(idx);
        let own: Vec<usize> = (b..b + 10).collect();
        let mut carrier = b + 9;
        for k in 0..m.depth() {
            assert_eq!(readers[k][carrier].len(), 1, "word {idx} layer {k}");
            let (next, coefficient) = readers[k][carrier][0];
            assert_eq!(coefficient, (1, 0));
            let terms = merged(&rows[k][next]);
            if k == 0 {
                for j in 0..8 {
                    assert_eq!(terms[&(b + j)], (MOD - (1 << (4 * (7 - j))), 0));
                }
                assert_eq!(terms[&(b + 8)], (MOD - (1 << 32), 0));
            }
            for &i in terms.keys() {
                if i != carrier && !(k == 0 && own.contains(&i)) {
                    assert!(
                        !own.iter().any(|&c| reads(&deps[k][i], c)),
                        "word {idx} layer {k}"
                    );
                }
            }
            carrier = next;
        }
        assert_eq!(carrier, b + 9);
    }
}

// b_j(v) by Lagrange interpolation of bit j on 0..=15, independently of
// the circuit's power chain.
fn bit_polynomial(j: usize, v: u64) -> u64 {
    let mut total = 0;
    for s in 0..16u64 {
        if (s >> j) & 1 == 0 {
            continue;
        }
        let (mut num, mut den) = (1, 1);
        for t in 0..16u64 {
            if t != s {
                num = mul(num, sub(v, t));
                den = mul(den, sub(s, t));
            }
        }
        total = add(total, mul(num, power(den, (MOD - 2) as usize)));
    }
    total
}
// R(v) = sum_j 2^j (b_j(v)^2 - b_j(v)).
fn residue(v: u64) -> u64 {
    (0..4).fold(0, |r, j| {
        let b = bit_polynomial(j, v);
        add(r, mul(1 << j, sub(mul(b, b), b)))
    })
}
// c * prod_{s < 2^bits} (k - s), with c = 4^(2^(bits-1)) for bits > 1.
fn vanishing(k: u64, bits: usize) -> u64 {
    let lead = [1, 16, 256][bits - 1];
    (0..1u64 << bits).fold(lead, |z, s| mul(z, sub(k, s)))
}

// Each limb and carry output reads only its own cell, and every wire of the
// depth-6 square machine has degree at most 2^6 = 64 in the row. Agreement
// at 80 distinct points therefore proves the identities out = v + R(v) and
// out = k + Z(k) as polynomials. Only R and Z remain to be analysed.
#[test]
fn range_check_polynomials() {
    let m = machine();
    let honest = native_row(&nibbles(&stream("range rows", 0)));
    let limbs: Vec<usize> = (0..WORDS)
        .flat_map(|idx| (0..8).map(move |k| base(idx) + k))
        .collect();
    let carries: Vec<(usize, usize)> = (0..WORDS)
        .map(|idx| (base(idx) + 8, carry_bits(idx)))
        .collect();
    let mut seen: Vec<BTreeSet<u64>> = vec![BTreeSet::new(); WIDTH];
    let points = 80u64;
    for s in 0..points {
        let mut row = honest.clone();
        for (n, &c) in limbs.iter().enumerate() {
            row[c] = if s < 16 {
                s
            } else {
                field("limb point", s << 16 | n as u64)
            };
        }
        for (n, &(c, _)) in carries.iter().enumerate() {
            row[c] = if s < 16 {
                s
            } else {
                field("carry point", s << 16 | n as u64)
            };
        }
        let out = m.run(&row, 1);
        for (j, &v) in out[..LIVE].iter().enumerate() {
            assert_eq!(v, row[base(hword(j / 8)) + j % 8], "live output {j}");
        }
        for &c in &limbs {
            assert!(seen[c].insert(row[c]));
            assert_eq!(out[c], add(row[c], residue(row[c])), "limb cell {c}");
            assert_eq!(out[c] == row[c], row[c] < 16, "limb cell {c} at {}", row[c]);
        }
        for &(c, bits) in &carries {
            assert!(seen[c].insert(row[c]));
            assert_eq!(
                out[c],
                add(row[c], vanishing(row[c], bits)),
                "carry cell {c}"
            );
            assert_eq!(
                out[c] == row[c],
                row[c] < 1 << bits,
                "carry cell {c} at {}",
                row[c]
            );
        }
    }
    // The interpolants are exact on 0..=15 and sum to the identity.
    for v in (0..16).chain([16, 1 << 32, MOD - 1]) {
        let total = (0..4).fold(0, |t, j| add(t, mul(1 << j, bit_polynomial(j, v))));
        assert_eq!(total, v);
        if v < 16 {
            for j in 0..4 {
                assert_eq!(bit_polynomial(j, v), (v >> j) & 1);
            }
        }
    }
}

// Change one proposed cell of an honest row (or one live cell), to another
// in-range value or to an out-of-range field element. Some auxiliary
// equation must fail. Changing dummies, even all at once, changes nothing.
#[test]
fn every_single_cell_change_is_detected() {
    let m = machine();
    let dummies: BTreeSet<usize> = (0..WORDS).map(|idx| base(idx) + 9).collect();
    let mut checked = 0;
    for r in 0..2u64 {
        let x = stream("tamper rows", r);
        let row = native_row(&nibbles(&x));
        for c in 0..WIDTH {
            if dummies.contains(&c) {
                continue;
            }
            let key = r << 32 | c as u64;
            // Size of the cell's range: a nibble, a carry, or one nibble
            // as a small replacement for a padding zero.
            let size = if (LIVE..CELLS).contains(&c) && (c - LIVE) % 10 == 8 {
                1u64 << carry_bits((c - LIVE) / 10)
            } else {
                16
            };
            let shift = 1 + field("in range", key) % (size - 1);
            let inside = (row[c] + shift) % size;
            let outside = [
                size,
                size + field("small", key) % 1000,
                MOD - 1 - field("negative", key) % 16,
                size + field("anywhere", key) % (MOD - size),
            ];
            for v in std::iter::once(inside).chain(outside) {
                assert_ne!(v, row[c]);
                let mut t = row.clone();
                t[c] = v;
                let out = m.run(&t, 1);
                assert_ne!(out[LIVE..], t[LIVE..], "cell {c} value {v} undetected");
                checked += 1;
            }
        }
        let mut t = row.clone();
        for &d in &dummies {
            t[d] = field("dummy", r << 32 | d as u64);
        }
        let out = m.run(&t, 1);
        assert_eq!(out[LIVE..], t[LIVE..]);
        assert_eq!(out[..LIVE], nibbles(&Sha256::digest(x).into())[..]);
    }
    assert_eq!(checked, 2 * 5 * (WIDTH - WORDS));
}

fn certificate_plan(n: usize) -> Plan {
    Plan {
        n,
        g: WIDTH,
        l: 2 * WIDTH,
        b: 4,
        u: 7,
        layers: vec![Switch {
            expansion: 4,
            radix: 4,
            u: 5,
        }],
    }
}

// End to end on a few rows. The header binds the circuit, the live width
// and the alphabet, so neither certificate verifies under the other setup.
#[test]
fn native_and_register_certificates_do_not_cross_verify() {
    let native = machine();
    let register = registers(4);
    let a = certificate_plan(2);
    let x = [0u8; 32];
    let y: [u8; 32] = Sha256::digest(Sha256::digest(x)).into();
    let native_cut = Cut::endpoint_nibbles(native, &a, LIVE, 1);
    let lift = |s: &[u64]| {
        let row = native_row(s);
        let next = nibbles(&Sha256::digest(from_nibbles(s).unwrap()).into());
        assert_eq!(native_output(&row), next);
        (row, next)
    };
    let mut proof =
        now(native_cut.prove_paced(&nibbles(&x), &nibbles(&y), &mut Pace::new(usize::MAX), lift));
    assert_eq!(proof.len(), native_cut.certificate_bytes());
    assert_eq!(proof[..32], y);
    native_cut
        .verify(&nibbles(&x), &nibbles(&y), &proof)
        .unwrap();
    for i in [0, 31, 32, 64, proof.len() / 2, proof.len() - 1] {
        proof[i] ^= 1;
        assert!(native_cut
            .verify(&nibbles(&x), &nibbles(&y), &proof)
            .is_err());
        proof[i] ^= 1;
    }
    let register_cut = Cut::endpoint(&register, &a, 256, 1);
    let decode = |s: &[u64]| -> [u8; 32] {
        std::array::from_fn(|i| s[8 * i..8 * i + 8].iter().fold(0, |v, &b| v << 1 | b as u8))
    };
    let register_proof = now(register_cut.prove_paced(
        &bits(&x),
        &bits(&y),
        &mut Pace::new(usize::MAX),
        |s: &[u64]| {
            let next: [u8; 32] = Sha256::digest(decode(s)).into();
            (register_row(s, 4), bits(&next))
        },
    ));
    register_cut
        .verify(&bits(&x), &bits(&y), &register_proof)
        .unwrap();
    assert_eq!(register_proof[..32], y);
    assert!(register_cut.verify(&bits(&x), &bits(&y), &proof).is_err());
    assert!(native_cut
        .verify(&nibbles(&x), &nibbles(&y), &register_proof)
        .is_err());
    // Installed plans of the benchmark: only the layer messages change.
    let small = Plan {
        n: 4096,
        g: WIDTH,
        l: 262144,
        b: 32,
        u: 74,
        layers: [(128, 8, 53), (512, 16, 41), (512, 8, 41)]
            .map(|(expansion, radix, u)| Switch {
                expansion,
                radix,
                u,
            })
            .to_vec(),
    };
    let pair = Plan {
        n: 8192,
        g: WIDTH,
        l: 524288,
        b: 16,
        u: 93,
        layers: [(64, 16, 62), (512, 8, 41), (512, 8, 41)]
            .map(|(expansion, radix, u)| Switch {
                expansion,
                radix,
                u,
            })
            .to_vec(),
    };
    // Certificate bytes of paired-small and native-paired-small from a
    // Python cost model, with 32-byte (quartic) or 24-byte (cubic build)
    // extension elements.
    let [small_bytes, pair_bytes] = if ivc17::DEG == 4 {
        [(156555, 132619), (184737, 159905)]
    } else {
        [(134531, 116579), (158425, 139801)]
    };
    for (plan, (registers_bytes, native_bytes)) in [(&small, small_bytes), (&pair, pair_bytes)] {
        assert_eq!(
            Cut::endpoint(&register, plan, 256, 1024).certificate_bytes(),
            registers_bytes
        );
        assert_eq!(
            Cut::endpoint_nibbles(native, plan, LIVE, 1024).certificate_bytes(),
            native_bytes
        );
    }
}

// (C3) and (C4) of Lemma B.17 of the supplement, that the forced function
// is SHA-256, checked as a polynomial identity on the compiled machine.
mod semantics;
