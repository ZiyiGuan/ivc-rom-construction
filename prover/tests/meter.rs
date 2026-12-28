//! Counter regression for the small 4,096-step, eight-tile benchmarks.
//! One test per binary is important because the meter is process-global.
// The plans have no switch (quartic field only); the cubic build is
// metered by background_sha256 --profile test-cubic.
#![cfg(all(feature = "meter", not(feature = "cubic")))]
use ivc17::*;

const N: usize = 4096;
const K: usize = 8;
const WARM: usize = 16;
const LAYERS: usize = 4;
const DEGREE: usize = 8;

// One flat reduction has a header, real records, two eta expansions,
// three calls per round and degree evaluations per internal node.
fn reductions(lengths: &[usize]) -> (usize, usize) {
    let (mut calls, mut evals) = (0, 0);
    for &n in lengths {
        if n > 1 {
            let padded = n.next_power_of_two();
            calls += 3 + n + 3 * lg(padded);
            evals += DEGREE * (padded - 1);
        }
    }
    (calls, evals)
}

// For the two fixed plans the anchor trees have leaf counts
// [64,8,2,1] and [512,64,8,2,1]. The prover constructs all of them
// and streams the raw tree twice (commitment and opening). The verifier
// hashes one path per anchor and a packed multiproof with u queries.
fn tree_calls(a: &Plan, anchors: &[usize]) -> (usize, usize) {
    let height = lg(a.l * a.b);
    let cut = a.u.next_power_of_two();
    // The cut subtrees share one high-arity root.
    let prover = 2 * (2 * a.l * a.b - cut + 1) + anchors.iter().map(|&n| 2 * n - 1).sum::<usize>();
    let verifier =
        a.u * (1 + height - lg(cut)) + 1 + anchors.iter().map(|&n| 1 + lg(n)).sum::<usize>();
    (prover, verifier)
}

#[test]
fn full_chain_and_fresh_verification() {
    let m = Machine::fixture(4, 1024, 3, 4).grouped(6);
    let x = [7, 8, 9, 10];
    assert_eq!(m.degree(), DEGREE);
    let expected = m.run(&x, N);
    let a = Plan {
        n: N / K,
        g: 4,
        l: 128,
        b: 256,
        u: 51,
        layers: vec![],
    };
    let chain = Chain::new(&m, &a, WARM, K);
    let (pt, vt) = tree_calls(&a, &[64, 8, 2, 1]);
    // Base verifier calls from a separate calculation, before record binding
    // or batching.
    let local = 837;
    for (mode, final_calls, jobs) in [
        (Mode::Plain, 6696, &[][..]),
        (Mode::Flat, 6748, &[1, 2, 3, 4, 5, 6, 7, 8][..]),
        // Eight joins, followed here by the four dyadic background jobs.
        (
            Mode::Online,
            6762,
            &[1, 2, 3, 3, 4, 4, 5, 4, 2, 2, 2, 4][..],
        ),
    ] {
        meter::reset();
        let mut state = chain.begin(&x, mode);
        let mut proof = Vec::new();
        for _ in 0..N {
            proof = state.step(&chain);
        }
        let prover = meter::reset();
        let y = Reader::new(&proof).state(a.g).unwrap();
        assert_eq!(y, expected);
        chain.verify(&x, N, &y, mode, &proof).unwrap();
        let verifier = meter::reset();
        eprintln!("{mode:?}: prover {prover:?}, verifier {verifier:?}");
        let (extra, evals) = reductions(jobs);
        assert_eq!(state.evaluations(), evals);
        // Batched modes reparse each certificate once and bind its claim.
        let claims = if mode == Mode::Plain {
            0
        } else {
            K * (local + 4)
        };
        let calls = K * (local - vt + pt) + claims + extra;
        assert_eq!(prover, [calls, LAYERS * N, LAYERS * (K + evals)]);
        let passes = if mode == Mode::Plain { K } else { 1 };
        assert_eq!(verifier, [final_calls, 0, LAYERS * passes]);
    }

    let a = Plan {
        n: N,
        g: 4,
        l: 512,
        b: 64,
        u: 67,
        layers: vec![],
    };
    let span = JointSpan::new(&m, &a, K);
    let (pt, vt) = tree_calls(&a, &[512, 64, 8, 2, 1]);
    let exact = 2489; // computed separately: one shared opening, all K checks
    for (name, batched, cache) in [
        ("exact", false, false),
        ("joint", true, false),
        ("jointcache", true, true),
    ] {
        meter::reset();
        let mut state = span.prepare(&x, WARM, cache);
        let mut proof = state.publish(&span);
        for _ in 1..N {
            state.advance(&span, batched);
            proof = state.publish(&span);
        }
        let prover = meter::reset();
        let y = Reader::new(&proof).state(a.g).unwrap();
        assert_eq!(y, expected);
        span.verify_prefix(&x, N, WARM, &y, &proof, batched)
            .unwrap();
        let verifier = meter::reset();
        eprintln!("{name}: prover {prover:?}, verifier {verifier:?}");
        let evals = if batched { DEGREE * (K - 1) } else { 0 };
        let extra = if batched { 2 + 3 * K + 3 * lg(K) } else { 0 };
        let calls = exact - vt + pt + if batched { exact + extra } else { 0 };
        let runs = if cache { LAYERS } else { 2 * LAYERS - 1 };
        assert_eq!(prover, [calls, runs * N, LAYERS * (K + evals)]);
        let passes = if batched { 1 } else { K };
        assert_eq!(verifier, [exact + extra, 0, LAYERS * passes]);
    }
}
