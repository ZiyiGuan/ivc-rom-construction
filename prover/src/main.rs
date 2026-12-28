//! End-to-end benchmark. The plain bytes are identically framed for all
//! modes. Final verification reruns the full parser on every repetition.
use ivc17::*;
use std::hint::black_box;
use std::time::Instant;
fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}
fn median(mut f: impl FnMut(), count: usize) -> f64 {
    let mut times = vec![];
    for _ in 0..count {
        let t = Instant::now();
        f();
        times.push(ms(t));
    }
    times.sort_by(f64::total_cmp);
    times[count / 2]
}
fn hexdigest(data: &[u8]) -> String {
    hash(data).iter().map(|x| format!("{x:02x}")).collect()
}
fn main() {
    // workers=4 through RAYON_NUM_THREADS, one process per configuration.
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    assert!(
        args.len() >= 12 && (args.len() - 12) % 3 == 0,
        "mode group full blocks G W hidden fanin n L B u [expansion radix u]..."
    );
    let mode = match &args[0][..] {
        "plain" | "joint" | "exact" | "jointcache" => Mode::Plain,
        "flat" => Mode::Flat,
        "online" => Mode::Online,
        _ => panic!("mode"),
    };
    let v = |i: usize| args[i].parse::<usize>().unwrap();
    let (group, full, blocks, g, w, h, f, n) = (v(1), v(2), v(3), v(4), v(5), v(6), v(7), v(8));
    let a = Plan {
        n,
        g,
        l: v(9),
        b: v(10),
        u: v(11),
        layers: (12..args.len())
            .step_by(3)
            .map(|i| Switch {
                expansion: v(i),
                radix: v(i + 1),
                u: v(i + 2),
            })
            .collect(),
    };
    let workers = rayon::current_num_threads();
    let init = Instant::now();
    let m = Machine::fixture(g, w, h, f).grouped(group);
    let x: Vec<u64> = (7..7 + g as u64).collect();
    if matches!(&args[0][..], "joint" | "exact" | "jointcache") {
        return joint(&m, &a, blocks, full, &args[0], &x, init, workers);
    }
    let c = Chain::new(&m, &a, 16, blocks);
    let mut state = c.begin(&x, mode);
    let setup = ms(init);
    let mut z = x.clone();
    let mut proof = vec![];
    let mut total = 0.;
    let mut first = 0.;
    let mut activation = 0.;
    let mut peak: f64 = 0.;
    let mut peak_stage: f64 = 0.;
    let mut retained = 0;
    let mut peak_bytes = 0;
    let mut peak_aux = 0;
    let mut verified = 0;
    let mut ids = vec![];
    let mut all = vec![];
    for t in 1..=c.horizon() {
        let j = 1 + (t - 1) % n;
        let now = Instant::now();
        proof = state.step(&c);
        let time = ms(now);
        total += time;
        peak = peak.max(time);
        if j == 1 {
            first += time
        } else if j == 16 {
            activation += time
        } else {
            peak_stage = peak_stage.max(time)
        }
        retained = retained.max(state.retained());
        peak_bytes = peak_bytes.max(proof.len());
        let plain = c.public_bytes(t, Mode::Plain);
        peak_aux = peak_aux.max(proof.len() - plain);
        ids.extend(hash(&proof[..plain]));
        all.extend(hash(&proof));
        z = m.run(&z, 1);
        assert_eq!(words(&z), proof[..8 * g]);
        if full != 0 || matches!(j, 1 | 15 | 16) || j == n || j == n - 1 || t % 257 == 0 {
            c.verify(&x, t, &z, mode, &proof).unwrap();
            verified += 1;
        }
    }
    let t = c.horizon();
    let aux = proof.len() - c.public_bytes(t, Mode::Plain);
    let plain = &proof[..proof.len() - aux];
    let run = |mode: Mode, proof: &[u8]| c.verify(&x, t, &z, mode, black_box(proof)).unwrap();
    run(Mode::Plain, plain);
    run(mode, &proof);
    let mut paired = vec![];
    for i in 0..11 {
        let measure = |k, s: &[u8]| {
            let now = Instant::now();
            run(k, s);
            ms(now)
        };
        let (base, test) = if i % 2 == 0 {
            (measure(Mode::Plain, plain), measure(mode, &proof))
        } else {
            let a = measure(mode, &proof);
            (measure(Mode::Plain, plain), a)
        };
        paired.push((base, test));
    }
    let med = |k: usize| {
        let mut a = paired
            .iter()
            .map(|&(x, y)| [x, y, x / y][k])
            .collect::<Vec<_>>();
        a.sort_by(f64::total_cmp);
        a[5]
    };
    let replay = median(|| assert_eq!(m.run(black_box(&x), t), z), 3);
    // Separate one-shot appendix timing on already computed records.
    let mut claims = vec![];
    let mut start = x.clone();
    let inst = Installed::new(&m, &a);
    for doc in plain[8 * g..].chunks_exact(c.certificate_bytes()) {
        let end = Reader::new(doc).state(g).unwrap();
        claims.push(inst.record(&start, n, &end, doc).unwrap().claim(&m));
        start = end;
    }
    let mut single = 0.;
    if mode != Mode::Plain {
        single = median(
            || {
                let result = batch::prove(&m, black_box(&claims), mode == Mode::Online);
                assert_eq!(result, proof[plain.len()..]);
            },
            3,
        );
    }
    let cost = |k| {
        if mode == Mode::Plain {
            0
        } else {
            4 * k + batch::calls(k, mode == Mode::Online)
        }
    };
    println!(concat!("{{\"workers\":{},\"degree\":{},\"arity\":{},\"setup\":{},\"verified\":{},",
        "\"prove\":{},\"peak\":{},\"first\":{},\"activation\":{},\"peak_other\":{},\"retained_est\":{},",
        "\"public\":{},\"peak_public\":{},\"aux\":{},\"peak_aux\":{},",
        "\"base_check\":{},\"check\":{},\"ratio\":{},\"replay\":{},\"once\":{},\"evals\":{},",
        "\"extra_calls\":{:?},\"base_digest\":\"{}\",\"digest\":\"{}\"}}"),
        workers,m.degree(),m.arity(),setup,verified,total,peak,first,activation,peak_stage,retained,
        proof.len(),peak_bytes,aux,peak_aux,med(0),med(1),med(2),replay,single,state.evaluations(),
        (0..=blocks).map(cost).collect::<Vec<_>>(),hexdigest(&ids),hexdigest(&all));
}

#[allow(clippy::too_many_arguments)]
fn joint(
    m: &Machine,
    a: &Plan,
    blocks: usize,
    full: usize,
    mode: &str,
    x: &[u64],
    init: Instant,
    workers: usize,
) {
    let use_batch = mode != "exact";
    let cache = mode == "jointcache";
    let c = JointSpan::new(m, a, blocks);
    let warm = (blocks + 3).next_power_of_two().max(16);
    let setup = ms(init);
    let t0 = Instant::now();
    let mut state = c.prepare(x, warm, cache);
    let mut proof = state.publish(&c);
    let first = ms(t0);
    let mut total = first;
    let mut peak = first;
    let mut peak_other: f64 = 0.0;
    let mut activation = 0.;
    let mut retained = state.retained();
    let mut z = x.to_vec();
    let mut ids = vec![];
    let mut all = vec![];
    let mut verified = 0;
    let aux = if use_batch {
        batch::proof_bytes(m, blocks, false)
    } else {
        0
    };
    for t in 1..=a.n {
        if t > 1 {
            let start = Instant::now();
            state.advance(&c, use_batch);
            proof = state.publish(&c);
            let time = ms(start);
            total += time;
            peak = peak.max(time);
            if t == warm {
                activation = time;
            } else {
                peak_other = peak_other.max(time);
            }
            retained = retained.max(state.retained());
        }
        z = m.run(&z, 1);
        assert_eq!(words(&z), proof[..8 * a.g]);
        ids.extend(hash(
            &proof[..proof.len() - if t >= warm { aux } else { 0 }],
        ));
        all.extend(hash(&proof));
        if full != 0
            || t == 1
            || t == warm
            || t + 1 == warm
            || t == a.n
            || t + 1 == a.n
            || t % 257 == 0
        {
            c.verify_prefix(x, t, warm, &z, &proof, use_batch).unwrap();
            verified += 1;
        }
    }
    let plain = &proof[..proof.len() - aux];
    let run = |batched: bool, bytes: &[u8]| {
        c.verify_prefix(x, a.n, warm, &z, black_box(bytes), batched)
            .unwrap()
    };
    run(false, plain);
    run(use_batch, &proof);
    let mut paired = vec![];
    for i in 0..11 {
        let measure = |k, s: &[u8]| {
            let now = Instant::now();
            run(k, s);
            ms(now)
        };
        let (base, test) = if i % 2 == 0 {
            (measure(false, plain), measure(use_batch, &proof))
        } else {
            let a = measure(use_batch, &proof);
            (measure(false, plain), a)
        };
        paired.push((base, test));
    }
    let med = |k: usize| {
        let mut a = paired
            .iter()
            .map(|&(x, y)| [x, y, x / y][k])
            .collect::<Vec<_>>();
        a.sort_by(f64::total_cmp);
        a[5]
    };
    let replay = median(|| assert_eq!(m.run(black_box(x), a.n), z), 3);
    println!(concat!("{{\"workers\":{},\"degree\":{},\"arity\":{},\"setup\":{},\"verified\":{},",
        "\"prove\":{},\"peak\":{},\"first\":{},\"activation\":{},\"peak_other\":{},\"retained_est\":{},",
        "\"public\":{},\"peak_public\":{},\"aux\":{},\"peak_aux\":{},\"warm\":{},",
        "\"base_check\":{},\"check\":{},\"ratio\":{},\"replay\":{},\"evals\":{},",
        "\"extra_calls\":{},\"base_digest\":\"{}\",\"digest\":\"{}\"}}"),
        workers,m.degree(),m.arity(),setup,verified,total,peak,first,activation,peak_other,retained,
        proof.len(),proof.len(),aux,aux,warm,med(0),med(1),med(2),replay,
        if use_batch{batch::evaluations(m,blocks,false)}else{0},
        if use_batch{batch::joint_calls(blocks)}else{0},hexdigest(&ids),hexdigest(&all));
}
