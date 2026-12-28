//! Fixed-endpoint certificates whose live coordinates are nibbles.
use super::Cut;
use crate::open::field_plan;
use crate::{pace, Layer, Machine, Pace, Plan, Switch, DEG, MOD};

const LIVE: usize = 8;
const WIDTH: usize = 16;

// Rotate eight live nibbles. The wrapped nibble is complemented to 15 - v
// unless `binary`, in which case binary states stay binary. Column 8 must
// hold the square of the first live nibble and columns 9..16 are zero.
fn machine(binary: bool) -> Machine {
    let copy = (0..WIDTH).map(|i| (0, vec![(i, 1, 0)])).collect();
    let mut out = vec![(0, vec![]); WIDTH];
    for (i, row) in out[..LIVE - 1].iter_mut().enumerate() {
        *row = (0, vec![(i + 1, 1, 0)]);
    }
    out[LIVE - 1] = if binary {
        (0, vec![(0, 1, 0)])
    } else {
        (15, vec![(0, MOD - 1, 0)])
    };
    out[LIVE] = (0, vec![(0, 0, 1)]);
    Machine::new(vec![Layer::new(WIDTH, copy), Layer::new(WIDTH, out)])
}

fn lift(binary: bool) -> impl Fn(&[u64]) -> (Vec<u64>, Vec<u64>) + Copy {
    move |x: &[u64]| {
        let mut row = vec![0; WIDTH];
        row[..LIVE].copy_from_slice(x);
        row[LIVE] = x[0] * x[0];
        let mut next = x.to_vec();
        next.rotate_left(1);
        if !binary {
            next[LIVE - 1] = 15 - x[0];
        }
        (row, next)
    }
}

fn plan(n: usize, l: usize) -> Plan {
    Plan {
        n,
        g: WIDTH,
        l,
        b: 4,
        u: 7,
        layers: vec![],
    }
}

fn run(x: &[u64], n: usize, binary: bool) -> Vec<u64> {
    (0..n).fold(x.to_vec(), |v, _| lift(binary)(&v).1)
}

#[test]
fn nibble_endpoints_prove_verify_and_encode() {
    let m = machine(false);
    let x = vec![3, 15, 0, 9, 12, 5, 7, 1];
    for mut a in [
        plan(2, WIDTH),
        plan(8, 8 * WIDTH),
        plan(16, 4 * WIDTH),
        plan(32, 8 * WIDTH),
    ] {
        if a.n >= 16 {
            a.layers.push(Switch {
                expansion: 4,
                radix: 4,
                u: 5,
            });
        }
        // Zero switches: the quartic-only raw format.
        if DEG != 4 && a.layers.is_empty() {
            continue;
        }
        let y = run(&x, a.n, false);
        for rounds in [1, 8] {
            let cut = Cut::endpoint_nibbles(&m, &a, LIVE, rounds);
            let mut proof = pace::now(cut.prove_paced(&x, &y, &mut Pace::unlimited(), lift(false)));
            assert_eq!(proof.len(), cut.certificate_bytes());
            assert_eq!(
                cut.certificate_bytes(),
                Cut::endpoint(&m, &a, LIVE, rounds).certificate_bytes() + LIVE / 2 - LIVE / 8
            );
            // Two nibbles per byte, high nibble first.
            let encoded: Vec<u8> = y.chunks(2).map(|p| (16 * p[0] + p[1]) as u8).collect();
            assert_eq!(proof[..LIVE / 2], encoded[..]);
            cut.verify(&x, &y, &proof).unwrap();
            let cached = Cut::endpoint_nibbles(&m, &a, LIVE, rounds).with_cache();
            assert_eq!(
                pace::now(cached.prove_paced(&x, &y, &mut Pace::unlimited(), lift(false))),
                proof
            );
            assert_eq!(
                pace::now(cut.prove_replayed(&x, &y, 4, &mut Pace::unlimited(), lift(false))),
                proof
            );

            // Out-of-range or noncanonical field values in either endpoint.
            for v in [16, 17, 255, 1 << 32, MOD - 1, MOD, MOD + 3, u64::MAX] {
                for i in [0, 5, LIVE - 1] {
                    let mut bad = x.clone();
                    bad[i] = v;
                    assert_eq!(cut.verify(&bad, &y, &proof), Err("cut statement"));
                    let mut bad = y.clone();
                    bad[i] = v;
                    assert_eq!(cut.verify(&x, &bad, &proof), Err("cut statement"));
                }
            }
            assert!(cut.verify(&x[1..], &y, &proof).is_err());
            assert!(cut.verify(&x, &y[1..], &proof).is_err());
            // Every in-range change of either endpoint is a different statement.
            for i in 0..LIVE {
                for flip in [1, 8] {
                    let mut other = y.clone();
                    other[i] ^= flip;
                    assert_eq!(cut.verify(&x, &other, &proof), Err("cut endpoint"));
                    let mut other = x.clone();
                    other[i] ^= flip;
                    assert!(cut.verify(&other, &y, &proof).is_err());
                }
            }
            for i in [
                0,
                1,
                LIVE / 2 - 1,
                LIVE / 2,
                proof.len() / 2,
                proof.len() - 1,
            ] {
                for flip in [1, 0x10] {
                    proof[i] ^= flip;
                    assert!(cut.verify(&x, &y, &proof).is_err());
                    proof[i] ^= flip;
                }
            }
            assert!(cut.verify(&x, &y, &proof[..proof.len() - 1]).is_err());
            proof.push(0);
            assert!(cut.verify(&x, &y, &proof).is_err());
        }
    }
}

#[test]
#[should_panic(expected = "u <= self.symbol")]
fn nibble_prover_rejects_a_wide_live_value() {
    let m = machine(false);
    let a = field_plan(plan(2, WIDTH));
    let cut = Cut::endpoint_nibbles(&m, &a, LIVE, 1);
    let x = vec![16, 0, 0, 0, 0, 0, 0, 0];
    let _ = pace::now(cut.prove_paced(&x, &x, &mut Pace::unlimited(), lift(false)));
}

// The same circuit, plan and binary statement under both alphabets. Even
// with a valid length and endpoint encoding, a body proved under one
// header must fail under the other, so the transcript binds the alphabet.
#[test]
fn installed_header_binds_the_alphabet() {
    let m = machine(true);
    let mut a = plan(8, 8 * WIDTH);
    a.layers.push(Switch {
        expansion: 4,
        radix: 4,
        u: 5,
    });
    let x = vec![1, 0, 0, 1, 1, 1, 0, 1];
    let y = run(&x, a.n, true);
    for rounds in [1, 1024] {
        let bits = Cut::endpoint(&m, &a, LIVE, rounds);
        let nibbles = Cut::endpoint_nibbles(&m, &a, LIVE, rounds);
        assert_ne!(bits.coins(None, &x, &y).state, nibbles.coins(None, &x, &y).state);
        let prove =
            |cut: &Cut<'_>| pace::now(cut.prove_paced(&x, &y, &mut Pace::unlimited(), lift(true)));
        let (by_bits, by_nibbles) = (prove(&bits), prove(&nibbles));
        bits.verify(&x, &y, &by_bits).unwrap();
        nibbles.verify(&x, &y, &by_nibbles).unwrap();
        assert!(bits.verify(&x, &y, &by_nibbles).is_err());
        assert!(nibbles.verify(&x, &y, &by_bits).is_err());
        let (short, long) = (LIVE / 8, LIVE / 2);
        assert_eq!(by_bits[..short], bits.encode(&y)[..]);
        assert_eq!(by_bits.len() - short, by_nibbles.len() - long);
        let mut reframed = nibbles.encode(&y);
        reframed.extend_from_slice(&by_bits[short..]);
        assert_eq!(reframed.len(), nibbles.certificate_bytes());
        assert!(nibbles.verify(&x, &y, &reframed).is_err());
        let mut reframed = bits.encode(&y);
        reframed.extend_from_slice(&by_nibbles[long..]);
        assert_eq!(reframed.len(), bits.certificate_bytes());
        assert!(bits.verify(&x, &y, &reframed).is_err());
    }
}

// Nibble endpoints with z-bit grinding instead of the chain. The proof is
// the chain proof plus one 8-byte nonce per ground point, every prover
// gives the same bytes, and the header binds both z and the alphabet:
// with one circuit, plan and binary statement, the binary and nibble
// ground headers differ, and bodies reframed under the other alphabet
// (right length, right endpoint bytes) are rejected.
#[test]
fn nibble_grinding_endpoints() {
    let mut a = plan(16, 4 * WIDTH);
    a.layers.push(Switch {
        expansion: 4,
        radix: 4,
        u: 5,
    });
    // 1 + 2 block rounds, one fold and one position seed per switch, and
    // the terminal position seed.
    let points = (a.n * a.g / a.l).ilog2() as usize + 2 * a.layers.len() + 1;
    let m = machine(false);
    let x = vec![3, 15, 0, 9, 12, 5, 7, 1];
    let y = run(&x, a.n, false);
    let chain = Cut::endpoint_nibbles(&m, &a, LIVE, 1);
    let plain = pace::now(chain.prove_paced(&x, &y, &mut Pace::unlimited(), lift(false)));
    for bits in [1, 4, 12] {
        let cut = Cut::grinding_nibbles(&m, &a, LIVE, bits);
        let prove =
            |cut: &Cut<'_>| pace::now(cut.prove_paced(&x, &y, &mut Pace::unlimited(), lift(false)));
        let proof = prove(&cut);
        assert_eq!(proof.len(), cut.certificate_bytes());
        assert_eq!(proof.len(), plain.len() + 8 * points);
        assert_eq!(proof[..LIVE / 2], plain[..LIVE / 2]);
        cut.verify(&x, &y, &proof).unwrap();
        assert_eq!(
            proof,
            prove(&Cut::grinding_nibbles(&m, &a, LIVE, bits).with_cache())
        );
        assert_eq!(
            proof,
            pace::now(cut.prove_replayed(&x, &y, 4, &mut Pace::unlimited(), lift(false)))
        );
        let chunked = Cut::grinding_nibbles(&m, &a, LIVE, bits).with_replay_chunk(5);
        assert_eq!(
            proof,
            pace::now(chunked.prove_replayed(&x, &y, 4, &mut Pace::unlimited(), lift(false)))
        );
        let grouped = Cut::grinding_nibbles(&m, &a, LIVE, bits)
            .with_replay_groups(crate::ReplayGroups::DEFAULT);
        assert_eq!(
            proof,
            pace::now(grouped.prove_replayed(&x, &y, 4, &mut Pace::unlimited(), lift(false)))
        );
        assert_eq!(
            proof,
            pace::now(grouped.prove_replayed_sync(&x, &y, 4, &mut Pace::unlimited(), lift(false)))
        );
        let marks = cut.nonce_offsets(&x, &y, &proof).unwrap();
        assert_eq!(marks.len(), points);
        // Other z, the chain header and the binary ground header reject.
        assert!(Cut::grinding_nibbles(&m, &a, LIVE, bits + 1)
            .verify(&x, &y, &proof)
            .is_err());
        assert!(chain.verify(&x, &y, &proof).is_err());
        assert!(Cut::grinding(&m, &a, LIVE, bits)
            .verify(&x, &y, &proof)
            .is_err());
        // Out-of-range public coordinates.
        for v in [16, MOD - 1, MOD, u64::MAX] {
            let mut bad = y.clone();
            bad[2] = v;
            assert_eq!(cut.verify(&x, &bad, &proof), Err("cut statement"));
        }
        // A changed nonce: by the work check or by later challenges.
        for &k in &marks {
            let mut bad = proof.clone();
            bad[k] ^= 1;
            assert!(cut.verify(&x, &y, &bad).is_err());
            bad[k] ^= 1;
            bad[k + 7] ^= 0x80;
            assert!(cut.verify(&x, &y, &bad).is_err());
        }
    }
    // Header binding of the alphabet under grinding.
    let m = machine(true);
    let x = vec![1, 0, 0, 1, 1, 1, 0, 1];
    let y = run(&x, a.n, true);
    for bits in [1, 8] {
        let binary = Cut::grinding(&m, &a, LIVE, bits);
        let nibbles = Cut::grinding_nibbles(&m, &a, LIVE, bits);
        assert_ne!(binary.coins(None, &x, &y).state, nibbles.coins(None, &x, &y).state);
        assert_ne!(
            nibbles.coins(None, &x, &y).state,
            Cut::endpoint_nibbles(&m, &a, LIVE, 1).coins(None, &x, &y).state
        );
        let prove =
            |cut: &Cut<'_>| pace::now(cut.prove_paced(&x, &y, &mut Pace::unlimited(), lift(true)));
        let (by_bits, by_nibbles) = (prove(&binary), prove(&nibbles));
        binary.verify(&x, &y, &by_bits).unwrap();
        nibbles.verify(&x, &y, &by_nibbles).unwrap();
        assert!(binary.verify(&x, &y, &by_nibbles).is_err());
        assert!(nibbles.verify(&x, &y, &by_bits).is_err());
        let (short, long) = (LIVE / 8, LIVE / 2);
        assert_eq!(by_bits.len() - short, by_nibbles.len() - long);
        let mut reframed = nibbles.encode(&y);
        reframed.extend_from_slice(&by_bits[short..]);
        assert_eq!(reframed.len(), nibbles.certificate_bytes());
        assert!(nibbles.verify(&x, &y, &reframed).is_err());
        let mut reframed = binary.encode(&y);
        reframed.extend_from_slice(&by_nibbles[long..]);
        assert_eq!(reframed.len(), binary.certificate_bytes());
        assert!(binary.verify(&x, &y, &reframed).is_err());
    }
}
