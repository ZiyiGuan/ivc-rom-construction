//! SHA3-256 on exactly 32 bytes as sparse linear/square layers.
//!
//! Each public word is one bit in Keccak order. This is a polynomial
//! extension of SHA3-256 from bit strings to arbitrary field vectors. The
//! public starting state must consist of bits. Inductively each step then
//! returns bits. The proof system checks the entire deterministic map.
//!
//! FIPS 202, sections 3 and 6. One padded block, one Keccak-f[1600],
//! then the first 256 output bits. The rate is 1088 bits.

use ivc17::{Layer, Machine, SparseRow, MOD};

const G: usize = 256;
const STATE: usize = 1600;
const NEG: u64 = MOD - 1;
const HALF: u64 = (MOD + 1) / 2;
const THIRD: u64 = 2 * ((MOD - 1) / 3) + 1;

pub fn bits(input: &[u8; 32]) -> Vec<u64> {
    (0..G)
        .map(|i| u64::from(input[i / 8] >> (i % 8) & 1))
        .collect()
}

fn lane(x: usize, y: usize, z: usize) -> usize {
    (5 * y + x) * 64 + z
}
fn extra(i: usize, z: usize) -> usize {
    STATE + 64 * i + z
}
fn copy(i: usize) -> SparseRow {
    (0, vec![(i, 1, 0)])
}

// The round constants from the FIPS 202 LFSR and rho offsets from
// the permutation of the 24 non-origin lanes.
fn constants() -> [u64; 24] {
    let mut lfsr = 1u8;
    std::array::from_fn(|_| {
        let mut rc = 0;
        for j in 0..7 {
            rc |= u64::from(lfsr & 1) << ((1 << j) - 1);
            lfsr = (lfsr << 1) ^ if lfsr & 128 != 0 { 0x71 } else { 0 };
        }
        rc
    })
}

fn rho() -> [usize; 25] {
    let mut offsets = [0; 25];
    let (mut x, mut y) = (1, 0);
    for t in 0..24 {
        offsets[x + 5 * y] = ((t + 1) * (t + 2) / 2) % 64;
        (x, y) = (y, (2 * x + 3 * y) % 5);
    }
    offsets
}

fn row_loops(mut f: impl FnMut(usize, usize, usize)) {
    for y in 0..5 {
        for x in 0..5 {
            for z in 0..64 {
                f(x, y, z);
            }
        }
    }
}

// At the first theta, columns have at most one variable bit. The only
// set padding bits are byte 32 = 0x06 and byte 135 = 0x80.
fn padded_theta() -> Vec<SparseRow> {
    let mut a: Vec<_> = (0..G).map(copy).collect();
    a.resize(STATE, (0, vec![]));
    a[256 + 1].0 = 1;
    a[256 + 2].0 = 1;
    a[1087].0 = 1;
    // C[x,z] = bias + slope * input[x,z] whenever x<4.
    let c = |x, z| match (x, z) {
        (4, 1 | 2) => (1, 0),
        (4, _) => (0, 0),
        (1, 63) => (1, NEG),
        _ => (0, 1),
    };
    for x in 0..5 {
        for z in 0..64 {
            let l = (x + 4) % 5;
            let r = (x + 1) % 5;
            let t = (z + 63) % 64;
            let (ll, b) = c(l, z);
            let (rr, d) = c(r, t);
            let mut terms = vec![];
            if b != 0 {
                terms.push((lane(l, 0, z), b, 0));
            }
            if d != 0 {
                terms.push((lane(r, 0, t), ivc17::sub(0, d), 0));
            }
            a.push((ivc17::sub(ll, rr), terms));
        }
    }
    a
}

// Input is a signed representative q with chi bit q^2. Apply iota by
// complementing that bit on the prescribed coordinates.
fn iota(i: usize, rc: u64) -> SparseRow {
    if i < 64 && (rc >> i) & 1 == 1 {
        (1, vec![(i, 0, NEG)])
    } else {
        (0, vec![(i, 0, 1)])
    }
}

fn circuit(mut emit: impl FnMut(Vec<SparseRow>)) {
    let rho = rho();
    let rc = constants();
    emit(padded_theta());
    for round in 0..24 {
        if round > 0 {
            // Keep 1600 state bits and 320 column temporaries. If s
            // counts ones among four bits and u=(s-2)^2, their parity
            // is u(4-u)/3. XOR of two bits equals their squared difference.
            let mut a: Vec<_> = (0..STATE).map(|i| iota(i, rc[round - 1])).collect();
            for x in 0..5 {
                for z in 0..64 {
                    let mut v = (MOD - 2, Vec::with_capacity(4));
                    for y in 0..4 {
                        let source = &a[lane(x, y, z)];
                        v.0 = ivc17::add(v.0, source.0);
                        v.1.extend_from_slice(&source.1);
                    }
                    a.push(v);
                }
            }
            emit(a);
            // u
            let mut a: Vec<_> = (0..STATE).map(copy).collect();
            for i in STATE..STATE + 320 {
                a.push((0, vec![(i, 0, 1)]));
            }
            emit(a);
            // Four-bit parity minus the fifth bit. Squaring gives C.
            let mut a: Vec<_> = (0..STATE).map(copy).collect();
            for x in 0..5 {
                for z in 0..64 {
                    a.push((
                        0,
                        vec![
                            (extra(x, z), 1 + THIRD, MOD - THIRD),
                            (lane(x, 4, z), NEG, 0),
                        ],
                    ));
                }
            }
            emit(a);
            // C[x-1,z] - C[x+1,z-1]. Squaring gives D.
            let mut a: Vec<_> = (0..STATE).map(copy).collect();
            for x in 0..5 {
                for z in 0..64 {
                    a.push((
                        0,
                        vec![
                            (extra((x + 4) % 5, z), 0, 1),
                            (extra((x + 1) % 5, (z + 63) % 64), 0, NEG),
                        ],
                    ));
                }
            }
            emit(a);
        }

        // theta, rho and pi. Store A-D at its destination index so that
        // the next layer recovers B by one square per bit.
        let mut b = vec![(0, vec![]); STATE];
        row_loops(|x, y, z| {
            let index = lane(y, (2 * x + 3 * y) % 5, (z + rho[x + 5 * y]) % 64);
            b[index] = (0, vec![(lane(x, y, z), 1, 0), (extra(x, z), 0, NEG)]);
        });
        emit(b);

        // The five differences d_i=B_i-B_{i+1} and B_0 encode each
        // chi row using only six slots. Recover B_i by at most two hops.
        let mut d = Vec::with_capacity(1920);
        row_loops(|x, y, z| {
            d.push((
                0,
                vec![(lane(x, y, z), 0, 1), (lane((x + 1) % 5, y, z), 0, NEG)],
            ));
        });
        for y in 0..5 {
            for z in 0..64 {
                d.push((0, vec![(lane(0, y, z), 0, 1)]));
            }
        }
        emit(d);
        // (1-B_{i+1}) B_{i+2} = (d_{i+1}^2-d_{i+1})/2. Subtract
        // from B_i, leaving the square to the subsequent iota layer.
        let mut q = Vec::with_capacity(STATE);
        row_loops(|x, y, z| {
            let mut row = vec![(extra(y, z), 1, 0)];
            if x <= 2 {
                for i in 0..x {
                    row.push((lane(i, y, z), NEG, 0));
                }
            } else {
                for i in x..5 {
                    row.push((lane(i, y, z), 1, 0));
                }
            }
            row.push((lane((x + 1) % 5, y, z), HALF, MOD - HALF));
            q.push((0, row));
        });
        emit(q);
    }
    emit((0..G).map(|i| iota(i, rc[23])).collect());
}

pub fn machine() -> Machine {
    let mut width = G;
    let mut layers = vec![];
    circuit(|mut rows| {
        let next = rows.len().next_power_of_two();
        rows.resize(next, (0, vec![]));
        layers.push(Layer::new(width, rows));
        width = next;
    });
    Machine::new(layers)
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha3::{Digest, Sha3_256};

    #[test]
    fn hash_chain() {
        let m = machine();
        assert_eq!(m.depth(), 166);
        for seed in [[0; 32], [0xff; 32], std::array::from_fn(|i| i as u8)] {
            let mut input = seed;
            let mut state = bits(&input);
            for _ in 0..8 {
                state = m.run(&state, 1);
                input = Sha3_256::digest(input).into();
                assert_eq!(state, bits(&input));
            }
            assert_eq!(m.run(&bits(&seed), 8), state);
        }
    }

    #[test]
    fn shape_and_all_rounds() {
        let m = machine();
        let widths = m.widths();
        assert_eq!(widths[0], G);
        assert_eq!(&widths[1..166], &[2048; 165]);
        assert_eq!(widths[166], G);
        // Two fixed words, one length per layer, two words per output
        // and two words per nonzero linear or square term.
        assert_eq!(m.descriptor_words(), 2 + 166 + 2 * (338_176 + 536_704));

        // p1600(state, k) applies the LAST k Keccak rounds. Complete each
        // internal 1600-bit state with the native suffix and compare every
        // lane. Since the suffix is a permutation, this also checks each
        // individual boundary before truncation.
        let input = std::array::from_fn(|i| i as u8);
        let mut expected = [0u64; 25];
        for (lane, chunk) in expected.iter_mut().zip(input.chunks_exact(8)) {
            *lane = u64::from_le_bytes(chunk.try_into().unwrap());
        }
        expected[4] = 0x06;
        expected[16] = 1 << 63;
        keccak::f1600(&mut expected);
        let (_, trace) = m.trajectory(&bits(&input), 1, true);
        for i in 0..23 {
            let row = &trace[5 + 7 * i][..STATE];
            let mut actual = [0u64; 25];
            for (j, &value) in row.iter().enumerate() {
                assert!(value <= 1);
                actual[j / 64] |= value << (j % 64);
            }
            keccak::p1600(&mut actual, 23 - i);
            assert_eq!(actual, expected, "round {}", i + 1);
        }
    }
}

#[cfg(test)]
mod packed_tests {
    use super::*;
    use ivc17::{Chain, Mode, Plan, Switch};
    use sha3::{Digest, Sha3_256};

    #[test]
    fn all_packed_presentations_match_dense() {
        let m = machine().grouped(6);
        // Small test dimensions exercise the same switch flow as the long job.
        let a = Plan {
            n: 16,
            g: 256,
            l: 1024,
            b: 16,
            u: 22,
            layers: vec![
                Switch {
                    expansion: 16,
                    radix: 8,
                    u: 22,
                },
                Switch {
                    expansion: 16,
                    radix: 8,
                    u: 22,
                },
            ],
        };
        let dense = Chain::new(&m, &a, 8, 1);
        let compact = Chain::new(&m, &a, 8, 1).with_packed_trace();
        let mut input = std::array::from_fn(|i| i as u8);
        let start = bits(&input);
        let mut left = dense.begin(&start, Mode::Plain);
        let mut right = compact.begin(&start, Mode::Plain);
        for t in 1..=a.n {
            let original = left.step(&dense);
            let packed = right.step(&compact);
            assert!(original == packed, "different certificate at {t}");
            input = Sha3_256::digest(input).into();
            dense
                .verify(&start, t, &bits(&input), Mode::Plain, &packed)
                .unwrap();
        }
    }
}
