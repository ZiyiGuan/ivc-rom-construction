//! Standalone replay control for comparing verification with native replay.
//! It computes the chain of N hashes with
//! the very function the verifier of background_sha256 runs on the hashes no
//! certificate covers (ivc17_hashchain::chain::replay: the same crate, sha2
//! build, cargo features and CPU backend; build both binaries with the same
//! --features hw-sha). Every call starts from the given state; its digest is
//! consumed and compared with the expected one outside the timer.
//!
//!     replay_sha256 N --expect HEX [--start HEX] [--repeat R]
//!
//! The first call is reported separately (cold: first use of the code and
//! of sha2's CPU feature test), then the median, minimum, mean, p10, p90 and
//! maximum of R further calls (default 201), each timed on its own, and the
//! process's own time from main to its output, which a harness subtracts
//! from its wall time to obtain the process startup and exit. One thread.
#![forbid(unsafe_code)]
use ivc17_hashchain::chain::{backend, replay};
use serde_json::json;
use std::time::Instant;

const USAGE: &str = "replay_sha256 N --expect HEX [--start HEX] [--repeat R]";

fn parse(hex: &str) -> [u8; 32] {
    assert!(hex.len() == 64, "{USAGE}: a digest is 64 hex digits");
    let mut out = [0; 32];
    for (i, byte) in out.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).expect("hex digest");
    }
    out
}

fn hex(x: &[u8]) -> String {
    x.iter().map(|b| format!("{b:02x}")).collect()
}

// Value at quantile q of sorted samples, interpolating linearly.
fn quantile(sorted: &[f64], q: f64) -> f64 {
    let at = q * (sorted.len() - 1) as f64;
    let (lo, hi) = (at.floor() as usize, at.ceil() as usize);
    sorted[lo] + (sorted[hi] - sorted[lo]) * (at - lo as f64)
}

// Smallest positive step between consecutive readings of the clock.
fn resolution_ns() -> f64 {
    let mut best = f64::INFINITY;
    for _ in 0..1000 {
        let a = Instant::now();
        let mut b = Instant::now();
        while b == a {
            b = Instant::now();
        }
        best = best.min((b - a).as_secs_f64() * 1e9);
    }
    best
}

fn main() {
    let began = Instant::now();
    let mut args = std::env::args().skip(1);
    let n: usize = args.next().expect(USAGE).parse().expect(USAGE);
    let (mut start, mut expect, mut repeat) = ([0u8; 32], None, 201usize);
    while let Some(flag) = args.next() {
        let value = args.next().expect(USAGE);
        match flag.as_str() {
            "--start" => start = parse(&value),
            "--expect" => expect = Some(parse(&value)),
            "--repeat" => repeat = value.parse().expect(USAGE),
            _ => panic!("{USAGE}"),
        }
    }
    let expect = expect.expect(USAGE);
    // The cold call, then the repeats; each digest is checked untimed.
    let samples: Vec<f64> = (0..=repeat)
        .map(|i| {
            let input = std::hint::black_box(start);
            let timer = Instant::now();
            let digest = replay(input, std::hint::black_box(n));
            let elapsed = timer.elapsed().as_secs_f64() * 1e3;
            let digest = std::hint::black_box(digest);
            assert_eq!(
                digest,
                expect,
                "call {i}: {n} hashes from {} gave {}, expected {}",
                hex(&start),
                hex(&digest),
                hex(&expect)
            );
            elapsed
        })
        .collect();
    let mut warm = samples[1..].to_vec();
    warm.sort_by(f64::total_cmp);
    let stat = |q: f64| (!warm.is_empty()).then(|| quantile(&warm, q));
    let mean = (!warm.is_empty()).then(|| warm.iter().sum::<f64>() / warm.len() as f64);
    let median = stat(0.5);
    let resolution = resolution_ns();
    let output = json!({
        "mode": "replay", "n": n, "start": hex(&start), "digest": hex(&expect), "checked": true,
        "sha256_backend": backend(), "hw_sha_feature": cfg!(feature = "hw-sha"),
        "repeat": repeat, "cold_ms": samples[0], "median_ms": median, "min_ms": stat(0.0),
        "mean_ms": mean, "p10_ms": stat(0.1), "p90_ms": stat(0.9), "max_ms": stat(1.0),
        "per_hash_ns_median": median.filter(|_| n > 0).map(|m| m * 1e6 / n as f64),
        "timer_resolution_ns": resolution,
        "main_ms": began.elapsed().as_secs_f64() * 1e3,
    });
    println!("{output}");
}
