use super::Cut;
use crate::open::field_plan;
use crate::{mul, pace, power, Layer, Machine, Pace, Plan, Switch, DEG, MOD};
use std::future::Future;
use std::task::{Context, Poll, Waker};

const LIVE: usize = 4;
const WIDTH: usize = 16;

// Rotate four bits, complementing the bit that wraps. Columns 8 and 9
// hold c = 1 + x[0] and d = c². Thus (4 - d)/3 is the complemented bit.
// Four intervening zero columns let us vary the live width without
// changing any committed cell, even on the final row.
fn machine() -> Machine {
    let mut copy = vec![(0, vec![]); 32];
    for (i, row) in copy[..WIDTH].iter_mut().enumerate() {
        *row = (0, vec![(i, 1, 0)]);
    }
    // The hidden value 2d needs full-field storage only on rows starting
    // with 1. Exercise the fallback even when the first row was packable.
    copy[31] = (0, vec![(9, 2, 0)]);
    let mut out = vec![(0, vec![]); WIDTH];
    for (i, row) in out[..3].iter_mut().enumerate() {
        *row = (0, vec![(i + 1, 1, 0)]);
    }
    let third = power(3, (MOD - 2) as usize);
    let sixth = mul(third, (MOD + 1) / 2);
    out[3] = (mul(4, third), vec![(31, MOD - sixth, 0)]);
    out[8] = (1, vec![(0, 1, 0)]);
    out[9] = (0, vec![(8, 0, 1)]);
    Machine::new(vec![Layer::new(WIDTH, copy), Layer::new(32, out)])
}

fn lift(x: &[u64]) -> (Vec<u64>, Vec<u64>) {
    let mut row = vec![0; WIDTH];
    row[..x.len()].copy_from_slice(x);
    row[8] = 1 + x[0];
    row[9] = row[8] * row[8];
    let mut next = x.to_vec();
    next[..LIVE].rotate_left(1);
    next[3] ^= 1;
    (row, next)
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

#[test]
fn mixed_rows_and_openings() {
    let m = machine();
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
        if a.n == 32 {
            // Fold across the boundary between wire bits and time bits.
            a.layers.push(Switch {
                expansion: 8,
                radix: 8,
                u: 5,
            });
        }
        // Zero switches: the quartic-only raw format.
        if DEG != 4 && a.layers.is_empty() {
            continue;
        }
        for x in [[1, 0, 1, 0], [0, 1, 1, 1]] {
            let cut = Cut::new(&m, &a, LIVE);
            let mut y = x.to_vec();
            for _ in 0..a.n {
                let (row, next) = lift(&y);
                let out = m.run(&row, 1);
                assert_eq!(out[..LIVE], next);
                assert_eq!(out[LIVE..], row[LIVE..]);
                y = next;
            }
            let proof = pace::now(cut.prove_paced(&x, &y, &mut Pace::unlimited(), lift));
            assert_eq!(proof.len(), cut.certificate_bytes());
            cut.verify(&x, &y, &proof).unwrap();
            let budget = 7;
            assert!(cut.ticks() > budget);
            let mut clock = Pace::new(budget);
            let mut task = std::pin::pin!(cut.prove_paced(&x, &y, &mut clock, lift));
            let mut cx = Context::from_waker(Waker::noop());
            for _ in 1..cut.ticks().div_ceil(budget) {
                assert!(task.as_mut().poll(&mut cx).is_pending());
            }
            assert_eq!(task.as_mut().poll(&mut cx), Poll::Ready(proof));
        }
    }
}

#[test]
fn binding_and_framing() {
    let m = machine();
    let a = field_plan(plan(4, 2 * WIDTH));
    let cut = Cut::new(&m, &a, LIVE);
    let x = [1, 1, 0, 1];
    let y = x.map(|v| 1 - v);
    let mut proof = pace::now(cut.prove_paced(&x, &y, &mut Pace::unlimited(), lift));
    cut.verify(&x, &y, &proof).unwrap();
    for i in [0, 31, 32, proof.len() / 2, proof.len() - 1] {
        assert!(cut.verify(&x, &y, &proof[..i]).is_err());
        proof[i] ^= 1;
        assert!(cut.verify(&x, &y, &proof).is_err());
        proof[i] ^= 1;
    }
    proof.push(0);
    assert!(cut.verify(&x, &y, &proof).is_err());
    proof.pop();
    for v in [0, 1, 2, MOD, u64::MAX] {
        let mut bad = x;
        bad[0] = v;
        if bad != x {
            assert!(cut.verify(&bad, &y, &proof).is_err());
        }
        let mut bad = y;
        bad[0] = v;
        if bad != y {
            assert!(cut.verify(&x, &bad, &proof).is_err());
        }
    }
    assert!(cut.verify(&x[1..], &y, &proof).is_err());
    assert!(cut.verify(&x, &y[1..], &proof).is_err());

    // Equivalent circuit on every binary trajectory, distinct description.
    let mut layers = m.layers.clone();
    let mut out = layers[1].sparse_rows();
    out[0].1.push((0, MOD - 1, 1));
    layers[1] = Layer::new(32, out);
    let other = Machine::new(layers);
    assert!(Cut::new(&other, &a, LIVE).verify(&x, &y, &proof).is_err());

    let wider = Cut::new(&m, &a, 8);
    let pad = |v: &[u64]| [v, &[0; 4]].concat();
    let (px, py) = (pad(&x), pad(&y));
    let wide_proof = pace::now(wider.prove_paced(&px, &py, &mut Pace::unlimited(), lift));
    wider.verify(&px, &py, &wide_proof).unwrap();
    assert!(wider.verify(&px, &py, &proof).is_err());
    assert!(cut.verify(&x, &y, &wide_proof).is_err());
}

#[test]
fn one_bad_auxiliary_cell_with_correct_public_endpoints() {
    let a = field_plan(plan(4, 2 * WIDTH));
    let m = machine();
    let x = [0; LIVE];
    let y = [1; LIVE];
    let public = Cut::new(&m, &a, LIVE);
    // On 0000, 0001, 0011, 0111 the expression x[2]-x[1] is nonzero
    // exactly in the third row. Change either a padding cell or c there.
    // Taking c from 1 to -1 leaves d and the next state unchanged. Keep the
    // public descriptor and transcript initialization identical, but use
    // the altered row equation inside the prover so that the sumcheck is
    // internally consistent and the verifier must check the public wiring.
    for (slot, delta) in [(WIDTH - 1, 1), (8, MOD - 2)] {
        let mut altered = m.clone();
        let mut out = altered.layers[1].sparse_rows();
        out[slot].1.extend([(2, delta, 0), (1, MOD - delta, 0)]);
        altered.layers[1] = Layer::new(32, out);
        let wrong = Cut::new(&altered, &a, LIVE);
        let bad_lift = |x: &[u64]| {
            let (mut row, next) = lift(x);
            if x == [0, 0, 1, 1] {
                row[slot] = crate::add(row[slot], delta);
            }
            (row, next)
        };
        let proof = pace::now(wrong.prove_paced(&x, &y, &mut Pace::unlimited(), bad_lift));
        wrong.verify(&x, &y, &proof).unwrap();
        assert!(public.verify(&x, &y, &proof).is_err());
    }
}

#[test]
#[should_panic(expected = "assertion `left == right` failed")]
fn inconsistent_lift_breaks_the_prover_sumcheck() {
    let a = field_plan(plan(4, 2 * WIDTH));
    let m = machine();
    let cut = Cut::new(&m, &a, LIVE);
    let lift_with_one_error = |x: &[u64]| {
        let (mut row, next) = lift(x);
        if x == [0, 0, 1, 1] {
            // Only the defining equation for c fails. Its square, the
            // state transitions and both public endpoints are correct.
            row[8] = MOD - 1;
        }
        (row, next)
    };
    let _ = pace::now(cut.prove_paced(
        &[0; LIVE],
        &[1; LIVE],
        &mut Pace::unlimited(),
        lift_with_one_error,
    ));
}

#[test]
fn cached_endpoint_parity_and_framing() {
    let m = machine();
    // Zero switches: the quartic-only raw format.
    for layers in usize::from(DEG != 4)..=3 {
        let mut a = plan(32, 128);
        a.layers = (0..layers)
            .map(|i| Switch {
                radix: if i == 0 { 4 } else { 2 },
                expansion: if i == 1 { 16 } else { 4 },
                u: 5,
            })
            .collect();
        let x = [1, 0, 0, 1, 0, 0, 0, 0];
        let mut y = x.to_vec();
        for _ in 0..a.n {
            y = lift(&y).1;
        }
        let prove =
            |cut: &Cut<'_>| pace::now(cut.prove_paced(&x, &y, &mut Pace::unlimited(), lift));
        let ordinary = Cut::new(&m, &a, 8);
        let selective = prove(&ordinary);
        assert_eq!(prove(&Cut::new(&m, &a, 8).with_cache()), selective);
        let fast = Cut::endpoint(&m, &a, 8, 1);
        let baseline = prove(&fast);
        for rounds in [1, 8, 1024] {
            let p = Cut::endpoint(&m, &a, 8, rounds);
            let cached = Cut::endpoint(&m, &a, 8, rounds).with_cache();
            let mut proof = prove(&cached);
            assert_eq!(proof, prove(&p));
            assert_eq!(proof[0], 0x90);
            assert_eq!(proof.len(), p.certificate_bytes());
            p.verify(&x, &y, &proof).unwrap();
            assert!(ordinary.verify(&x, &y, &proof).is_err());
            assert!(p.verify(&x, &y, &selective).is_err());
            if rounds > 1 {
                assert!(p.verify(&x, &y, &baseline).is_err());
                assert!(fast.verify(&x, &y, &proof).is_err());
            }
            for i in [0, 1, 33, proof.len() / 2, proof.len() - 1] {
                proof[i] ^= 1;
                assert!(p.verify(&x, &y, &proof).is_err());
                proof[i] ^= 1;
            }
        }
    }
}

#[test]
fn replayed_endpoint_has_identical_proof_at_every_stripe_size() {
    use std::cell::Cell;
    let m = machine();
    for (n, l, layers, rounds) in [
        (2, 16, 0, 1),
        (4, 64, 0, 8),
        (16, 16, 0, 1),
        (8, 32, 1, 1),
        (16, 64, 2, 1024),
        (32, 128, 3, 8),
    ] {
        // Zero switches: the quartic-only raw format.
        if DEG != 4 && layers == 0 {
            continue;
        }
        let mut a = plan(n, l);
        a.layers = (0..layers)
            .map(|i| Switch {
                radix: if i == 0 { 4 } else { 2 },
                expansion: if i == 1 { 8 } else { 4 },
                u: 5,
            })
            .collect();
        let x = [1, 0, 0, 1, 0, 0, 0, 0];
        let y = (0..n).fold(x.to_vec(), |v, _| lift(&v).1);
        let cut = Cut::endpoint(&m, &a, 8, rounds);
        let cached = Cut::endpoint(&m, &a, 8, rounds).with_cache();
        let proof = pace::now(cut.prove_paced(&x, &y, &mut Pace::unlimited(), lift));
        assert_eq!(
            proof,
            pace::now(cached.prove_paced(&x, &y, &mut Pace::unlimited(), lift))
        );
        cut.verify(&x, &y, &proof).unwrap();
        for s in 0..=l.ilog2() {
            let stripes = 1 << s;
            let calls = Cell::new(0usize);
            let budget = if s % 2 == 0 { 1 } else { 13 };
            let mut clock = Pace::new(budget);
            let mut job =
                std::pin::pin!(cut.prove_replayed(&x, &y, stripes, &mut clock, |state| {
                    calls.set(calls.get() + 1);
                    lift(state)
                }));
            let mut cx = Context::from_waker(Waker::noop());
            for _ in 1..cut.replay_ticks(stripes).div_ceil(budget) {
                assert!(job.as_mut().poll(&mut cx).is_pending());
            }
            assert_eq!(job.as_mut().poll(&mut cx), Poll::Ready(proof.clone()));
            assert_eq!(
                calls.get(),
                n * (2 * a.b * stripes + 3 + 4 + 5 + 2 * n.ilog2() as usize)
            );
        }
    }
}

// The opt-in chunk-parallel layer scans (with_replay_chunk) on four workers:
// the same proof, polls and lift calls as the sequential replay, for chunks
// of one row, sizes that do not divide n and chunks longer than the span.
#[test]
fn chunked_replay_matches_sequential_replay() {
    use std::cell::Cell;
    let workers = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();
    let m = machine();
    for (n, l, layers, rounds) in [
        (2, 16, 0, 1),
        (4, 64, 0, 8),
        (16, 16, 0, 1),
        (8, 32, 1, 1),
        (16, 64, 2, 1024),
        (32, 128, 3, 8),
    ] {
        // Zero switches: the quartic-only raw format.
        let layers = layers.max(usize::from(DEG != 4));
        let mut a = plan(n, l);
        a.layers = (0..layers)
            .map(|i| Switch {
                radix: if i == 0 { 4 } else { 2 },
                expansion: if i == 1 { 8 } else { 4 },
                u: 5,
            })
            .collect();
        let x = [1, 0, 0, 1, 0, 0, 0, 0];
        let y = (0..n).fold(x.to_vec(), |v, _| lift(&v).1);
        let cut = Cut::endpoint(&m, &a, 8, rounds);
        let proof = pace::now(cut.prove_paced(&x, &y, &mut Pace::unlimited(), lift));
        for stripes in [1, l] {
            let sequential =
                pace::now(cut.prove_replayed(&x, &y, stripes, &mut Pace::unlimited(), lift));
            assert_eq!(sequential, proof);
            for (chunk, budget) in [(1, 1), (3, 13), (4, 1), (5, 1), (64, 13)] {
                let chunked = Cut::endpoint(&m, &a, 8, rounds).with_replay_chunk(chunk);
                let ticks = chunked.replay_ticks(stripes);
                assert_eq!(ticks, cut.replay_ticks(stripes));
                workers.install(|| {
                    let calls = Cell::new(0usize);
                    let mut clock = Pace::new(budget);
                    let mut job =
                        std::pin::pin!(chunked.prove_replayed(&x, &y, stripes, &mut clock, |s| {
                            calls.set(calls.get() + 1);
                            lift(s)
                        }));
                    let mut cx = Context::from_waker(Waker::noop());
                    for _ in 1..ticks.div_ceil(budget) {
                        assert!(job.as_mut().poll(&mut cx).is_pending());
                    }
                    assert_eq!(job.as_mut().poll(&mut cx), Poll::Ready(proof.clone()));
                    assert_eq!(
                        calls.get(),
                        n * (2 * a.b * stripes + 3 + 4 + 5 + 2 * n.ilog2() as usize)
                    );
                });
            }
        }
    }
}

// Grouped layer passes (with_replay_groups) on four workers: the same
// proof as the stored provers for several schedules, chunk sizes and
// pacing budgets; ceil(ticks / budget) polls; and one lift call per row
// for each raw scan, the top claim, the summary, the mix and each pass.
#[test]
fn grouped_replay_matches_stored_proof() {
    use crate::ReplayGroups;
    use std::cell::Cell;
    let workers = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();
    let m = machine();
    let groups = [
        ReplayGroups::DEFAULT,
        ReplayGroups { first: 1, mid: 1, last: 1 },
        ReplayGroups { first: 2, mid: 1, last: 2 },
        ReplayGroups { first: 1, mid: 3, last: 1 },
        ReplayGroups { first: 3, mid: 2, last: 1 },
        ReplayGroups { first: 5, mid: 6, last: 5 },
    ];
    for (n, l, layers, rounds) in [
        (2, 16, 0, 1),
        (4, 64, 0, 8),
        (16, 16, 0, 1),
        (8, 32, 1, 1),
        (16, 64, 2, 1024),
        (32, 128, 3, 8),
    ] {
        // Zero switches: the quartic-only raw format.
        let layers = layers.max(usize::from(DEG != 4));
        let mut a = plan(n, l);
        a.layers = (0..layers)
            .map(|i| Switch {
                radix: if i == 0 { 4 } else { 2 },
                expansion: if i == 1 { 8 } else { 4 },
                u: 5,
            })
            .collect();
        let x = [1, 0, 0, 1, 0, 0, 0, 0];
        let y = (0..n).fold(x.to_vec(), |v, _| lift(&v).1);
        let cut = Cut::endpoint(&m, &a, 8, rounds);
        let proof = pace::now(cut.prove_paced(&x, &y, &mut Pace::unlimited(), lift));
        for stripes in [1, l] {
            for (gi, &g) in groups.iter().enumerate() {
                let (chunk, budget) = [(0, 1), (3, 13), (1, 1), (5, 7), (64, 13), (4, 2)][gi];
                let grouped = Cut::endpoint(&m, &a, 8, rounds)
                    .with_replay_chunk(chunk)
                    .with_replay_groups(g);
                let scans = grouped.replay_layer_scans();
                assert_eq!(scans, vec![g.passes(16), g.passes(32)]);
                let ticks = grouped.replay_ticks(stripes);
                let switches = 2 * a.layers.iter().map(|s| s.expansion).sum::<usize>();
                let passes = 2 * a.b * stripes + 3 + scans.iter().sum::<usize>();
                assert_eq!(ticks, n * passes + switches);
                workers.install(|| {
                    let calls = Cell::new(0usize);
                    let mut clock = Pace::new(budget);
                    let mut job =
                        std::pin::pin!(grouped.prove_replayed(&x, &y, stripes, &mut clock, |s| {
                            calls.set(calls.get() + 1);
                            lift(s)
                        }));
                    let mut cx = Context::from_waker(Waker::noop());
                    for _ in 1..ticks.div_ceil(budget) {
                        assert!(job.as_mut().poll(&mut cx).is_pending());
                    }
                    assert_eq!(
                        job.as_mut().poll(&mut cx),
                        Poll::Ready(proof.clone()),
                        "n {n} l {l} stripes {stripes} groups {g:?}"
                    );
                    assert_eq!(calls.get(), n * passes);
                });
            }
        }
    }
}

// prove_replayed_sync: after the first scan, rows are lifted in parallel
// runs from checkpoints. Same proof, polls and lift calls as the stored
// provers and prove_replayed, with and without grouped passes, for plans
// whose span is shorter than, equal to or longer than a run (16 rows).
#[test]
fn sync_replay_matches_stored_proof() {
    use crate::ReplayGroups;
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
    let workers = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();
    let m = machine();
    for (n, l, layers, rounds) in [
        (2, 16, 0, 1),
        (4, 64, 0, 8),
        (16, 16, 0, 1),
        (8, 32, 1, 1),
        (16, 64, 2, 1024),
        (32, 128, 3, 8),
        (64, 256, 1, 1),
    ] {
        // Zero switches: the quartic-only raw format.
        let layers = layers.max(usize::from(DEG != 4));
        let mut a = plan(n, l);
        a.layers = (0..layers)
            .map(|i| Switch {
                radix: if i == 0 { 4 } else { 2 },
                expansion: if i == 1 { 8 } else { 4 },
                u: 5,
            })
            .collect();
        let x = [1, 0, 0, 1, 0, 0, 0, 0];
        let y = (0..n).fold(x.to_vec(), |v, _| lift(&v).1);
        let cut = Cut::endpoint(&m, &a, 8, rounds);
        let proof = pace::now(cut.prove_paced(&x, &y, &mut Pace::unlimited(), lift));
        for stripes in [1, 2, l] {
            for (groups, chunk, budget) in [
                (None, 0, 1),
                (None, 3, 13),
                (Some(ReplayGroups::DEFAULT), 0, 1),
                (Some(ReplayGroups { first: 1, mid: 2, last: 1 }), 5, 7),
                (Some(ReplayGroups { first: 2, mid: 1, last: 3 }), 40, 13),
            ] {
                let mut job = Cut::endpoint(&m, &a, 8, rounds).with_replay_chunk(chunk);
                if let Some(g) = groups {
                    job = job.with_replay_groups(g);
                }
                let ticks = job.replay_ticks(stripes);
                let passes = 2 * a.b * stripes + 3 + job.replay_layer_scans().iter().sum::<usize>();
                workers.install(|| {
                    let calls = AtomicUsize::new(0);
                    let mut clock = Pace::new(budget);
                    let mut run =
                        std::pin::pin!(job.prove_replayed_sync(&x, &y, stripes, &mut clock, |s| {
                            calls.fetch_add(1, Relaxed);
                            lift(s)
                        }));
                    let mut cx = Context::from_waker(Waker::noop());
                    for _ in 1..ticks.div_ceil(budget) {
                        assert!(run.as_mut().poll(&mut cx).is_pending());
                    }
                    assert_eq!(
                        run.as_mut().poll(&mut cx),
                        Poll::Ready(proof.clone()),
                        "n {n} l {l} stripes {stripes} groups {groups:?}"
                    );
                    assert_eq!(calls.load(Relaxed), n * passes);
                });
            }
        }
    }
}

#[test]
#[should_panic(expected = "assertion `left == right` failed")]
fn sync_replay_checks_the_endpoint() {
    let m = machine();
    let a = field_plan(plan(64, 128));
    let x = [1, 0, 0, 1, 0, 0, 0, 0];
    // The trajectory of x has period 8, so x itself would be the endpoint.
    let cut = Cut::endpoint(&m, &a, 8, 1).with_replay_groups(crate::ReplayGroups::DEFAULT);
    let _ = pace::now(cut.prove_replayed_sync(&x, &[0; 8], 4, &mut Pace::unlimited(), lift));
}

// A lift that changes between scans is caught at a checkpoint even when
// the endpoint still matches.
#[test]
#[should_panic(expected = "assertion `left == right` failed")]
fn sync_replay_checks_the_checkpoints() {
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
    let m = machine();
    let a = field_plan(plan(64, 128));
    let x = [1, 0, 0, 1, 0, 0, 0, 0];
    let y = (0..64).fold(x.to_vec(), |v, _| lift(&v).1);
    let calls = AtomicUsize::new(0);
    let cut = Cut::endpoint(&m, &a, 8, 1);
    let _ = pace::now(cut.prove_replayed_sync(&x, &y, 1, &mut Pace::unlimited(), |s| {
        // After the first scan, flip the live state on one row of the
        // second run; the run's end differs from its checkpoint.
        let k = calls.fetch_add(1, Relaxed);
        let (row, mut next) = lift(s);
        if k >= 64 && s == lift(&lift(&x).1).1.as_slice() {
            next[3] ^= 1;
        }
        (row, next)
    }));
}

#[test]
#[should_panic(expected = "assertion `left == right` failed")]
fn grouped_replay_checks_the_endpoint() {
    let m = machine();
    let a = field_plan(plan(4, 32));
    let cut = Cut::endpoint(&m, &a, 8, 1).with_replay_groups(crate::ReplayGroups::DEFAULT);
    let _ = pace::now(cut.prove_replayed(&[0; 8], &[0; 8], 4, &mut Pace::unlimited(), lift));
}

#[test]
fn replay_width_one_and_zero_input() {
    let mut out = vec![(0, vec![]); WIDTH];
    out[..8].fill((1, vec![(0, MOD - 1, 0)]));
    let m = Machine::new(vec![
        Layer::new(WIDTH, vec![(0, vec![(0, 0, 1)])]),
        Layer::new(1, out),
    ]);
    let lift = |x: &[u64]| {
        let mut row = vec![0; WIDTH];
        row[..8].copy_from_slice(x);
        (row, vec![1 - x[0]; 8])
    };
    let x = [0; 8];
    for u in [1, 256] {
        let a = field_plan(Plan {
            b: 8,
            u,
            ..plan(4, 32)
        });
        let cut = Cut::endpoint(&m, &a, 8, 1);
        let proof = pace::now(cut.prove_paced(&x, &x, &mut Pace::unlimited(), lift));
        let replay = pace::now(cut.prove_replayed(&x, &x, 8, &mut Pace::unlimited(), lift));
        assert_eq!(proof, replay);
        let chunked = Cut::endpoint(&m, &a, 8, 1).with_replay_chunk(3);
        let par = pace::now(chunked.prove_replayed(&x, &x, 8, &mut Pace::unlimited(), lift));
        assert_eq!(proof, par);
        for g in [crate::ReplayGroups::DEFAULT, crate::ReplayGroups { first: 1, mid: 2, last: 1 }] {
            let grouped = Cut::endpoint(&m, &a, 8, 1).with_replay_groups(g);
            assert_eq!(grouped.replay_layer_scans(), vec![g.passes(WIDTH), 1]);
            let par = pace::now(grouped.prove_replayed(&x, &x, 8, &mut Pace::unlimited(), lift));
            assert_eq!(proof, par);
        }
        cut.verify(&x, &x, &replay).unwrap();
    }
}

#[test]
#[should_panic(expected = "assertion `left == right` failed")]
fn replay_checks_the_endpoint() {
    let m = machine();
    let a = field_plan(plan(4, 32));
    let cut = Cut::endpoint(&m, &a, 8, 1);
    let _ = pace::now(cut.prove_replayed(&[0; 8], &[0; 8], 4, &mut Pace::unlimited(), lift));
}

#[test]
#[should_panic(expected = "assertion `left == right` failed")]
fn chunked_replay_checks_the_endpoint() {
    let m = machine();
    let a = field_plan(plan(4, 32));
    let cut = Cut::endpoint(&m, &a, 8, 1).with_replay_chunk(3);
    let _ = pace::now(cut.prove_replayed(&[0; 8], &[0; 8], 4, &mut Pace::unlimited(), lift));
}

#[test]
#[should_panic(expected = "replay requires a fixed endpoint")]
fn replay_rejects_selective_mode() {
    Cut::new(&machine(), &field_plan(plan(4, 32)), LIVE).replay_ticks(2);
}

#[test]
#[should_panic(expected = "stripes.is_power_of_two()")]
fn replay_rejects_bad_stripes() {
    Cut::endpoint(&machine(), &field_plan(plan(4, 32)), 8, 1).replay_ticks(3);
}

#[test]
fn endpoint_rejects_one_wrong_transition_with_consistent_anchor() {
    // The alternate transition flips the first live output only on row 2.
    // Prove the resulting (wrong) endpoint with a fully consistent trace,
    // with the original header still installed. This exercises the wiring
    // check even though every commitment and transcript challenge matches.
    let mut a = plan(4, 2 * WIDTH);
    a.layers.push(Switch {
        expansion: 8,
        radix: 4,
        u: 5,
    });
    let m = machine();
    let mut altered = m.clone();
    let mut out = altered.layers[1].sparse_rows();
    // Copy x[2] in place of x[1] into the first output. They differ on 0011 only.
    out[0].1 = vec![(2, 1, 0)];
    altered.layers[1] = Layer::new(32, out);
    let x = [0; 8];
    let y = [1, 1, 1, 0, 0, 0, 0, 0];
    let bad_lift = |x: &[u64]| {
        let (row, mut next) = lift(x);
        next[0] = x[2];
        (row, next)
    };
    let mut state = x.to_vec();
    for _ in 0..a.n {
        state = bad_lift(&state).1;
    }
    assert_eq!(state, y);
    for rounds in [1, 1024] {
        let honest = Cut::endpoint(&m, &a, 8, rounds);
        let wrong = Cut::endpoint(&altered, &a, 8, rounds).with_cache();
        let proof = pace::now(wrong.prove_paced(&x, &y, &mut Pace::unlimited(), bad_lift));
        assert_eq!(
            proof,
            pace::now(wrong.prove_replayed(&x, &y, 4, &mut Pace::unlimited(), bad_lift))
        );
        let chunked = Cut::endpoint(&altered, &a, 8, rounds).with_replay_chunk(3);
        assert_eq!(
            proof,
            pace::now(chunked.prove_replayed(&x, &y, 4, &mut Pace::unlimited(), bad_lift))
        );
        let grouped = Cut::endpoint(&altered, &a, 8, rounds)
            .with_replay_groups(crate::ReplayGroups { first: 2, mid: 1, last: 1 });
        assert_eq!(
            proof,
            pace::now(grouped.prove_replayed(&x, &y, 4, &mut Pace::unlimited(), bad_lift))
        );
        wrong.verify(&x, &y, &proof).unwrap();
        assert!(honest.verify(&x, &y, &proof).is_err());
    }
}

// Proof-of-work grinding in place of the chain.
#[test]
fn grinding_endpoint_proofs() {
    let m = machine();
    // Zero switches: the quartic-only raw format.
    for layers in usize::from(DEG != 4)..=2 {
        let mut a = plan(32, 128);
        a.layers = (0..layers)
            .map(|i| Switch {
                radix: if i == 0 { 4 } else { 2 },
                expansion: if i == 1 { 16 } else { 4 },
                u: 5,
            })
            .collect();
        let x = [1, 0, 0, 1, 0, 0, 0, 0];
        let y = (0..a.n).fold(x.to_vec(), |v, _| lift(&v).1);
        let prove =
            |cut: &Cut<'_>| pace::now(cut.prove_paced(&x, &y, &mut Pace::unlimited(), lift));
        let chain = Cut::endpoint(&m, &a, 8, 1);
        let plain = prove(&chain);
        let points = (32 * 16 / 128usize).ilog2() as usize + 2 * layers + 1;
        for bits in [1, 4, 14] {
            let cut = Cut::grinding(&m, &a, 8, bits);
            let proof = prove(&cut);
            // Deterministic, and identical for the cached and replayed provers.
            assert_eq!(proof, prove(&cut));
            assert_eq!(proof, prove(&Cut::grinding(&m, &a, 8, bits).with_cache()));
            let mut clock = Pace::unlimited();
            let replay = pace::now(cut.prove_replayed(&x, &y, 4, &mut clock, lift));
            assert_eq!(proof, replay);
            assert_eq!(proof.len(), cut.certificate_bytes());
            assert_eq!(proof.len(), plain.len() + 8 * points);
            let marks = cut.nonce_offsets(&x, &y, &proof).unwrap();
            assert_eq!(marks.len(), points);
            assert!(chain.nonce_offsets(&x, &y, &plain).unwrap().is_empty());
            // The header binds the version and z.
            for other in [bits - 1, bits + 1] {
                if other > 0 {
                    let wrong = Cut::grinding(&m, &a, 8, other);
                    assert!(wrong.verify(&x, &y, &proof).is_err());
                }
            }
            assert!(chain.verify(&x, &y, &proof).is_err());
            assert!(Cut::endpoint(&m, &a, 8, 2).verify(&x, &y, &proof).is_err());
            for &k in &marks {
                let nonce = u64::from_le_bytes(proof[k..k + 8].try_into().unwrap());
                // The smallest valid nonce is far below the attempt cap.
                assert!(nonce < 1 << (bits + crate::grind::SLACK));
                // Any other nonce is rejected: by the zero-bit check, or, when
                // it also has z zero bits, because later challenges change.
                let (mut work, mut later) = (0, 0);
                for other in (0..64).filter(|&v| v != nonce) {
                    let mut bad = proof.clone();
                    bad[k..k + 8].copy_from_slice(&(other as u64).to_le_bytes());
                    match cut.verify(&x, &y, &bad) {
                        Err("proof of work") => work += 1,
                        Err(_) => later += 1,
                        Ok(()) => panic!("accepted a substituted nonce"),
                    }
                }
                assert_eq!(work + later, 64 - usize::from(nonce < 64));
                if bits == 1 {
                    // About half of all nonces pass the work check here.
                    assert!(later > 0 && work > 0);
                }
                if bits == 14 {
                    assert_eq!(later, 0);
                }
                let mut bad = proof.clone();
                bad[k + 7] ^= 0x80;
                assert!(cut.verify(&x, &y, &bad).is_err());
            }
        }
    }
}

// The same transition with two copy layers inserted: the top restore of a
// cut then keeps the input of the layer below it (restore_cut_keeping),
// including the value 8 that needs an exception. Proofs are identical with
// and without the kept copy.
#[test]
fn kept_layer_input_gives_identical_proofs() {
    let base = machine();
    let id = |w: usize| Layer::new(w, (0..w).map(|i| (0, vec![(i, 1, 0)])).collect());
    let m = Machine::new(vec![
        base.layers[0].clone(),
        id(32),
        id(32),
        base.layers[1].clone(),
    ]);
    let mut a = plan(32, 8 * WIDTH);
    a.layers.push(Switch {
        expansion: 4,
        radix: 4,
        u: 5,
    });
    for x in [[1u64, 0, 1, 0, 0, 0, 0, 0], [0, 1, 1, 1, 0, 0, 0, 0]] {
        let y = (0..a.n).fold(x.to_vec(), |v, _| lift(&v).1);
        let cut = Cut::endpoint(&m, &a, 8, 8).with_cache();
        let prove = |no_keep: bool| {
            crate::local::NO_KEEP.store(no_keep, std::sync::atomic::Ordering::Relaxed);
            let p = pace::now(cut.prove_paced(&x, &y, &mut Pace::new(usize::MAX), lift));
            crate::local::NO_KEEP.store(false, std::sync::atomic::Ordering::Relaxed);
            p
        };
        let kept = prove(false);
        assert_eq!(kept, prove(true));
        cut.verify(&x, &y, &kept).unwrap();
        // The four-layer machine proves the same statement as the original.
        let plain = Cut::endpoint(&base, &a, 8, 8);
        plain.verify(&x, &y, &pace::now(plain.prove_paced(&x, &y, &mut Pace::new(usize::MAX), lift))).unwrap();
    }
}
