//! The compiler of Section 5.2 of the paper on fixed-size update batches
//! (supplement Appendix B.1). Only the public presentation crosses the
//! verifier interface. Pending futures stay in the prover.
#![forbid(unsafe_code)]
use ivc17::{
    auth::Rule, hash, open::shared::SharedPlan, shared_bytes, shared_prove, shared_prove_replayed,
    shared_verify, words, Cut, FrontView, Installed, Kept, Machine, Pace, Plan, Reader, ReplayGroups,
    ReplayedMember, Res, SharedMember, Switch,
};
use ivc17_hashchain::{
    background::{
        born, capped, capped_job, pair_delay, pair_job, paired, pending, presentation, radix_four,
        Span,
    },
    sha256_circuit::{
        bits, from_nibbles, machine, native_circuit, native_output, native_row, nibbles,
        register_row, registers, thin, thin_row,
    },
};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    future::Future,
    pin::Pin,
    task::{Context, Poll, Waker},
    time::Instant,
};

#[cfg(feature = "heap")]
#[global_allocator]
static HEAP: ivc17_hashchain::heap::Meter = ivc17_hashchain::heap::Meter;

const HEADER: usize = 256 * 8;
const BATCH: usize = 100;
type State = [u8; 32];
fn ms(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1000.0
}
fn hex(x: &[u8]) -> String {
    x.iter().map(|b| format!("{b:02x}")).collect()
}
// The crate's one native chain loop (src/chain.rs), shared with the
// standalone replay control replay_sha256.
fn replay(state: State, num: usize) -> State {
    ivc17_hashchain::chain::replay(state, num)
}
// IVC17_VERIFY_SPLIT: where one verification spends its time. The direct
// replay of the pieces no certificate covers, and the certificate checks
// (endpoint read and Cut check, which parses the certificate as it goes, so
// parsing is not separable from checking). The caller times the whole call;
// the rest is framing: lengths, encodings and endpoint comparisons.
#[derive(Default)]
struct Split {
    replay_ms: f64,
    // (hashes before the piece, hashes replayed) of each replayed piece.
    replayed: Vec<(usize, usize)>,
    check_ms: f64,
    certificates: usize,
}
fn decode(words: &[u64]) -> Res<State> {
    if words.len() != 256 || words.iter().any(|&v| v > 1) {
        return Err("nonbinary endpoint");
    }
    let mut state = [0; 32];
    for (j, &v) in words.iter().enumerate() {
        state[j / 8] |= (v as u8) << (7 - j % 8);
    }
    Ok(state)
}

fn shape(n: usize) -> Plan {
    if n == 16384 {
        return Plan {
            n,
            g: 256,
            b: 16,
            l: 32768,
            u: 110,
            layers: vec![
                Switch {
                    expansion: 16,
                    radix: 8,
                    u: 101,
                },
                Switch {
                    expansion: 16,
                    radix: 8,
                    u: 100,
                },
            ],
        };
    }
    let i = n.ilog2() as usize;
    let l = 1 << (6 + i.div_ceil(2));
    let u = [99, 100, 100, 100, 101, 102, 103, 103, 105, 107][i - 4];
    Plan {
        n,
        g: 256,
        b: 16,
        l,
        u,
        layers: vec![],
    }
}

// The native profiles replace the 20-layer register circuit by the 6-layer
// nibble circuit. Each keeps the schedule, opening plans, chain length or
// grinding, and coding bound of the register profile it is named after,
// its twin. The live state is the digest as 64 nibbles and every public
// digest still takes 32 bytes. For the ground twins, a plan search for the
// native profile returns the twin's plans exactly.
fn twin(name: &str) -> &str {
    match name {
        "native-endpoint" => "endpoint",
        "native-paired" => "paired",
        "native-paired-small" => "paired-small",
        "native-paired-g20" => "paired-g20",
        "native-paired-small-g20" => "paired-small-g20",
        "native-paired-bcgm-g20" => "paired-bcgm-g20",
        // The capped schedule (cap): native-paired-bcgm-g20 with no span
        // longer than n_max proved. Same circuit, plans, z and verifier
        // per certificate; only the schedule and the plan set differ.
        "native-paired-bcgm-g20-cap8192" | "native-paired-bcgm-g20-cap4096" => "paired-bcgm-g20",
        // Test only, never quoted, no security claim: native-paired-bcgm-g20
        // (circuit, schedule, plans, z = 20) over the cubic field of the
        // build with the cargo feature "cubic" (24-byte extension elements).
        "test-cubic" => "paired-bcgm-g20",
        other => other,
    }
}
fn is_native(name: &str) -> bool {
    twin(name) != name || version6(name).is_some()
}
// The capped schedule's n_max (background::capped): no longer span is
// proved, every aligned n_max-span is, and the paired schedule restarts
// after each. Proof size grows like N / n_max; prover memory is that of
// the n_max-row job, independent of N.
fn cap(name: &str) -> Option<usize> {
    match name {
        "native-paired-bcgm-g20-cap8192" => Some(8192),
        "native-paired-bcgm-g20-cap4096" => Some(4096),
        _ => None,
    }
}
// Profiles priced for the power-of-two sweep N = 2^10, 2^12, 2^14, 2^16
// and 2^18: the installed profile and its capped variants.
// Their cutoff is b0 = min(N / 4, 4,096); 2^14 keeps the installed 4,096.
fn sweep(name: &str) -> bool {
    matches!(
        name,
        "native-paired-bcgm-g20" | "native-paired-bcgm-g20-cap8192" | "native-paired-bcgm-g20-cap4096"
    )
}
fn is_paired(name: &str) -> bool {
    version6(name).is_some()
        || matches!(
            twin(name),
            "paired" | "paired-small" | "paired-g20" | "paired-small-g20" | "paired-bcgm-g20"
        )
}
fn endpoint_rounds(name: &str) -> Option<usize> {
    if version6(name).is_some() {
        return Some(1);
    }
    match twin(name) {
        "endpoint" | "linear" | "paired" => Some(1),
        "thin" | "small" | "paired-small" => Some(1024),
        "paired-g20" | "paired-small-g20" | "paired-bcgm-g20" => Some(1),
        _ => None,
    }
}
// Proof-of-work bits replacing the chain. The plans were searched with
// tree-array caps of 2, 4 and 4 GiB (4 GiB at 8,192 rows), and with the
// quadratic bound only for paired-bcgm-g20.
fn grind_bits(name: &str) -> u32 {
    if let Some((_, z)) = version6(name) {
        return z;
    }
    match twin(name) {
        "paired-g20" | "paired-small-g20" | "paired-bcgm-g20" => 20,
        _ => 0,
    }
}

// The version 6 profiles. All use the native nibble circuit, the paired
// schedule, grinding and statement header version 6, which binds the node
// rule of every packed tree and the span start s (raw tree identifier
// 2^40 (1 + lg n) + s).
//   native-t128               usual convention, full 32-byte node digests,
//                             z = 20, a separate opening per certificate;
//   native-joint-t128         the same with one shared proximity test per
//                             publication of two or more certificates;
//   native-paired-joint-g21   bounded budget, the installed short tags and
//                             solo plans, z = 21, the shared test;
//   native-joint-t128-cubic   native-joint-t128 over the cubic extension
//                             F_p[U]/(U^3 - 7) (cargo feature "cubic",
//                             24-byte elements) with cubic plans
//                             (t128_cubic_plan, joint_shape).
fn version6(name: &str) -> Option<(Rule, u32)> {
    match name {
        "native-t128" | "native-joint-t128" | "native-joint-t128-cubic" => Some((Rule::Full, 20)),
        "native-paired-joint-g21" => Some((Rule::Short, 21)),
        _ => None,
    }
}
fn is_shared(name: &str) -> bool {
    matches!(
        name,
        "native-joint-t128" | "native-paired-joint-g21" | "native-joint-t128-cubic"
    )
}
// Extension degree a profile is priced for. One binary serves one field
// (cargo feature "cubic"); each build refuses the other field's profiles.
fn profile_degree(name: &str) -> usize {
    match name {
        "test-cubic" | "native-joint-t128-cubic" => 3,
        _ => 4,
    }
}
// The horizon of a version 6 profile: the last hash count its pricing
// covers for each schedule cutoff.
// The verifier rejects any publication beyond it, so every cover a verifier
// can accept is one of the priced run's covers: b0 = 64 is priced up to
// 1,284 hashes (13 publications), b0 = 4,096 up to 16,384 (164).
fn horizon(name: &str, cutoff: usize) -> Option<usize> {
    version6(name)?;
    match cutoff {
        64 => Some(1284),
        4096 => Some(16384),
        _ => Some(0),
    }
}

// Solo plans of the usual convention: nu <= 2^-130 after the z = 20
// discount, BCGM index at most 152, full 32-byte node digests, the
// installed grid and a 4 GiB tree-array cap.
fn t128_plan(name: &str, n: usize) -> Shape {
    if name == "native-joint-t128-cubic" {
        return t128_cubic_plan(n);
    }
    match n {
        64 | 128 | 256 | 512 | 1024 => (16384, 4, 111, vec![(16, 8, 56), (16, 8, 56)]),
        4096 => (131072, 32, 45, vec![(256, 8, 28), (512, 8, 25), (512, 8, 25)]),
        8192 => (262144, 16, 56, vec![(128, 16, 32), (512, 8, 25), (512, 8, 25)]),
        16384 => (524288, 4, 111, vec![(16, 8, 56), (64, 8, 37), (256, 16, 28)]),
        _ => unreachable!(),
    }
}

// Solo plans of the usual convention over the cubic field: 24-byte
// elements, the cubic challenge atom ceil(2^512/p^3)/2^512, nu <= 2^-130
// after the z = 20 discount, BCGM index at most 152, the installed grid
// and a 4 GiB tree-array cap. Lengths 64 to 1,024 take u = 112, the
// largest draw count any test of the 1,284-hash run needs (one plan per
// length; (0, 64], (0, 128] and (128, 256] alone would need 111).
fn t128_cubic_plan(n: usize) -> Shape {
    match n {
        64 | 128 | 256 | 512 | 1024 => (16384, 4, 112, vec![(16, 8, 56), (16, 8, 56)]),
        4096 => (262144, 32, 46, vec![(128, 8, 32), (512, 16, 25), (512, 8, 25)]),
        8192 => (524288, 16, 57, vec![(64, 16, 38), (512, 16, 25), (512, 8, 25)]),
        16384 => (524288, 4, 113, vec![(16, 8, 56), (64, 8, 37), (256, 16, 28)]),
        _ => unreachable!(),
    }
}

// Joint plan table: per cover type (certificate lengths in cover order),
// the common raw code (L, B), the common raw draw count u and the joint
// chain. Any other cover type has no shared test and is rejected by the
// verifier.
fn joint_shape(name: &str, lengths: &[usize]) -> Option<Shape> {
    let usual = version6(name)?.0 == Rule::Full;
    if !is_shared(name) || lengths.len() < 2 {
        return None;
    }
    let cubic = name == "native-joint-t128-cubic";
    if lengths.iter().all(|&n| (64..=1024).contains(&n)) {
        if cubic {
            return Some((16384, 4, 112, vec![(16, 8, 56), (16, 8, 56)]));
        }
        return Some(if usual {
            (16384, 4, 111, vec![(16, 8, 56), (16, 8, 56)])
        } else {
            (16384, 4, 176, vec![(16, 8, 88), (16, 8, 88)])
        });
    }
    match lengths {
        // The cubic profile: its own joint chain, not the 8,192-row
        // certificate's, with the raw code of (0, 8,192] and u = 57.
        [8192, 4096] if cubic => Some((
            524288,
            16,
            57,
            vec![(128, 16, 33), (512, 16, 25), (512, 8, 25)],
        )),
        [8192, 4096] => Some(if usual {
            (262144, 16, 56, vec![(256, 16, 28), (512, 8, 25), (512, 8, 25)])
        } else {
            (524288, 16, 90, vec![(64, 8, 59), (512, 16, 40), (512, 8, 39)])
        }),
        _ => None,
    }
}
fn switches(list: &[(usize, usize, usize)]) -> Vec<Switch> {
    list.iter()
        .map(|&(expansion, radix, u)| Switch {
            expansion,
            radix,
            u,
        })
        .collect()
}

// What the public schedule asks of each job of a shared-test profile.
#[derive(Default)]
struct Roles {
    // Certificates presented alone at some publication: solo opening.
    solo: BTreeSet<Span>,
    // The job that became ready last before a publication whose cover has
    // two or more certificates and differs from the previous one produces
    // that cover's joint opening.
    arrival: BTreeMap<Span, Vec<Span>>,
    // For each certificate, the arrival jobs whose joint opening it joins.
    needed: BTreeMap<Span, Vec<Span>>,
    // Certificates adopting the common code of a larger partner, with the
    // first cover in which a larger certificate appears.
    adopted: BTreeMap<Span, Vec<Span>>,
}
fn roles(n: usize, cutoff: usize) -> Roles {
    let base = cutoff.ilog2() as usize;
    let deadline = |s: Span| s.end() + pair_delay(s, base);
    let mut out = Roles::default();
    let mut previous: Vec<Span> = vec![];
    let mut last = 0;
    for t in 1..=n.div_ceil(BATCH) {
        let tick = n.min(t * BATCH);
        let cover: Vec<Span> = paired(tick, base)
            .into_iter()
            .filter(|&s| pair_job(s, base))
            .collect();
        if cover.len() == 1 {
            out.solo.insert(cover[0]);
        }
        if cover.len() >= 2 {
            for &c in &cover {
                if !out.adopted.contains_key(&c) && cover.iter().any(|d| d.len() > c.len()) {
                    out.adopted.insert(c, cover.clone());
                }
            }
            if cover != previous {
                // Every job born by now, ready in (last, tick].
                let arrival = (1..=tick)
                    .flat_map(born)
                    .filter(|&s| pair_job(s, base) && last < deadline(s) && deadline(s) <= tick)
                    .max_by_key(|&s| (deadline(s), s))
                    .expect("a changed cover has an arrival job");
                assert!(cover.contains(&arrival));
                assert!(out.arrival.insert(arrival, cover.clone()).is_none());
                for &c in &cover {
                    out.needed.entry(c).or_default().push(arrival);
                }
            }
        }
        previous = cover;
        last = tick;
    }
    out
}

// Prover state of a shared-test profile shared between its jobs: solo and
// joint openings waiting for publication, and fronts kept by their tags
// (with their start state) for later shared tests.
#[derive(Default)]
struct Store {
    solo: BTreeMap<Span, Vec<u8>>,
    joint: BTreeMap<Vec<Span>, Vec<u8>>,
    kept: BTreeMap<Span, (Kept, State)>,
    peak_kept: usize,
    // Wall time of each joint opening (regenerated rows and the shared
    // prover), by cover, in milliseconds.
    joint_ms: Vec<(Vec<Span>, f64)>,
}

// Reproduced independently by a Python calculator. All endpoints and
// circuit widths are bound by the installation, never proof-supplied.
fn terminal_plan(name: &str, n: usize, g: usize) -> Plan {
    let name = match twin(name) {
        "paired" => "linear",
        "paired-small" => "small",
        other => other,
    };
    let (l, b, u, switches) = match (version6(name), grind_bits(name), n) {
        (Some((Rule::Full, _)), _, n) => t128_plan(name, n),
        // The installed solo plans of native-paired-bcgm-g20, searched at
        // z = 20 and evaluated at z = 21.
        (Some((Rule::Short, _)), _, n) => ground_plan("paired-bcgm-g20", n),
        (None, 20, _) => ground_plan(name, n),
        (None, _, n) => terminal_shape(name, n),
    };
    Plan {
        n,
        g,
        l,
        b,
        u,
        layers: switches
            .into_iter()
            .map(|(expansion, radix, u)| Switch {
                expansion,
                radix,
                u,
            })
            .collect(),
    }
}

type Shape = (usize, usize, usize, Vec<(usize, usize, usize)>);

// z = 20 grinding before every block, fold and position challenge.
fn ground_plan(name: &str, n: usize) -> Shape {
    // Lengths of the longer chains, paired-bcgm-g20 only: plans searched
    // with the 4 GiB tree-array cap per 8,192 rows, over trees in the
    // restricted range of supplement Appendix B.7 (BCGM Lemma 9.3 itself
    // needs only an integer m_i >= 3).
    let longer = |shape: Shape| {
        assert_eq!(name, "paired-bcgm-g20", "no plan of {n} rows for {name}");
        shape
    };
    match n {
        2048 => {
            return longer((
                262144,
                32,
                72,
                vec![(128, 8, 51), (512, 8, 40), (512, 8, 39)],
            ))
        }
        32768 => {
            return longer((
                1048576,
                8,
                120,
                vec![(64, 8, 60), (256, 16, 45), (512, 16, 39)],
            ))
        }
        65536 | 131072 | 262144 => {
            let u = match n {
                65536 => 182,
                131072 => 183,
                _ => 184,
            };
            return longer((2097152, 4, u, vec![(64, 16, 60), (256, 16, 45), (512, 16, 39)]));
        }
        _ => {}
    }
    match n {
        8192 => match name {
            "paired-g20" | "paired-small-g20" => (
                524288,
                16,
                88,
                vec![(64, 8, 59), (256, 16, 44), (256, 8, 44)],
            ),
            "paired-bcgm-g20" => (
                524288,
                16,
                90,
                vec![(64, 16, 59), (512, 8, 40), (512, 8, 39)],
            ),
            _ => unreachable!(),
        },
        4096 => match name {
            "paired-g20" => (
                262144,
                16,
                88,
                vec![(64, 8, 59), (128, 8, 50), (512, 8, 39)],
            ),
            "paired-small-g20" => (
                262144,
                32,
                70,
                vec![(128, 8, 50), (512, 16, 39), (512, 8, 39)],
            ),
            "paired-bcgm-g20" => (
                262144,
                32,
                72,
                vec![(128, 8, 51), (256, 8, 44), (512, 8, 39)],
            ),
            _ => unreachable!(),
        },
        16384 => {
            let [u, v, w, z] = match name {
                "paired-g20" | "paired-small-g20" => [175, 88, 59, 44],
                "paired-bcgm-g20" => [179, 89, 59, 44],
                _ => unreachable!(),
            };
            (524288, 4, u, vec![(16, 8, v), (64, 8, w), (256, 16, z)])
        }
        64 | 128 | 256 | 512 | 1024 => {
            let u = match name {
                "paired-g20" | "paired-small-g20" => 175,
                "paired-bcgm-g20" => 176,
                _ => unreachable!(),
            };
            (16384, 4, u, vec![(16, 8, 88), (16, 8, 88)])
        }
        _ => unreachable!(),
    }
}

fn terminal_shape(name: &str, n: usize) -> Shape {
    match n {
        8192 => match name {
            "linear" => (
                524288,
                16,
                99,
                vec![(64, 8, 66), (256, 16, 49), (256, 8, 49)],
            ),
            "small" => (
                524288,
                16,
                93,
                vec![(64, 16, 62), (512, 8, 41), (512, 8, 41)],
            ),
            _ => unreachable!(),
        },
        128 | 512 => match name {
            "linear" => (16384, 4, 196, vec![(16, 8, 98), (16, 8, 98)]),
            "small" => (16384, 4, 185, vec![(16, 8, 93), (16, 8, 93)]),
            _ => unreachable!(),
        },
        4096 => match name {
            "endpoint" => (262144, 8, 152, vec![(32, 8, 98), (64, 8, 69), (256, 8, 52)]),
            "linear" => (
                262144,
                16,
                99,
                vec![(64, 8, 66), (256, 16, 49), (256, 8, 49)],
            ),
            "thin" => (
                131072,
                32,
                78,
                vec![(128, 8, 55), (256, 8, 48), (256, 8, 47)],
            ),
            "small" => (
                262144,
                32,
                74,
                vec![(128, 8, 53), (512, 16, 41), (512, 8, 41)],
            ),
            _ => unreachable!(),
        },
        16384 => {
            let [u, v, w, z] = match name {
                "endpoint" => [250, 110, 70, 52],
                "linear" => [197, 98, 66, 49],
                "thin" => [198, 96, 63, 47],
                "small" => [185, 93, 62, 47],
                _ => unreachable!(),
            };
            (524288, 4, u, vec![(16, 8, v), (64, 8, w), (256, 16, z)])
        }
        64 | 256 | 1024 => {
            let (u, v, w) = match name {
                "endpoint" => ([206, 209, 213], 101, 99),
                "linear" => ([195, 196, 196], 98, 98),
                "thin" => ([188, 189, 190], 94, 93),
                "small" => ([185, 185, 185], 93, 93),
                _ => unreachable!(),
            };
            (
                16384,
                4,
                u[(n.ilog2() as usize - 6) / 2],
                vec![(16, 8, v), (16, 8, w)],
            )
        }
        _ => unreachable!(),
    }
}

fn tuned(name: &str, n: usize, g: usize) -> Plan {
    let (l, b, u, switches) = match n {
        64 | 256 | 1024 => {
            let query = match g {
                256 => [195, 205, 207],
                2048 => [206, 209, 213],
                4096 => [207, 211, 216],
                8192 => [209, 213, 216],
                _ => unreachable!(),
            };
            (
                16384,
                4,
                query[(n.ilog2() as usize - 6) / 2],
                vec![(16, 8, 101), (16, 8, 99)],
            )
        }
        4096 => match name {
            "retuned" => (32768, 8, 141, vec![(32, 8, 82), (256, 8, 52)]),
            "four" => (262144, 4, 234, vec![(8, 8, 141), (8, 8, 135), (64, 8, 67)]),
            "four-big" => (
                524288,
                4,
                250,
                vec![(16, 8, 110), (64, 16, 70), (64, 8, 67)],
            ),
            "eight" | "registers" => (
                524288,
                4,
                250,
                vec![(16, 8, 110), (64, 8, 70), (256, 16, 52)],
            ),
            "packed" => (
                262144,
                4,
                234,
                vec![(16, 8, 107), (32, 8, 82), (256, 8, 52)],
            ),
            _ => unreachable!(),
        },
        16384 => {
            let (l, u, [v, w, z]) = match g {
                256 => (524288, 234, [110, 70, 52]),
                2048 => (524288, 250, [110, 70, 52]),
                4096 => (262144, 250, [107, 69, 51]),
                8192 => (131072, 250, [105, 68, 51]),
                _ => unreachable!(),
            };
            (l, 4, u, vec![(16, 8, v), (64, 8, w), (256, 16, z)])
        }
        _ => unreachable!(),
    };
    Plan {
        g,
        n,
        l,
        b,
        u,
        layers: switches
            .into_iter()
            .map(|(expansion, radix, u)| Switch {
                expansion,
                radix,
                u,
            })
            .collect(),
    }
}

fn parts(span: Span, radix4: bool) -> Vec<usize> {
    if radix4 {
        vec![span.len()]
    } else {
        [64, 32, 4].map(|q| q * span.len()).to_vec()
    }
}

enum Local<'a> {
    Plain(Installed<'a>),
    Cut(Cut<'a>),
}
impl Local<'_> {
    fn certificate_bytes(&self) -> usize {
        match self {
            Self::Plain(p) => p.certificate_bytes(),
            Self::Cut(p) => p.certificate_bytes(),
        }
    }
}
struct Setup<'a> {
    // The generic bit-level machine, built only for the profiles that use
    // it (the plain schedules, retuned, four, four-big, eight).
    base: Option<&'a Machine>,
    name: &'a str,
    n: usize,
    cutoff: usize,
    radix4: bool,
    machine: &'a Machine,
    plans: &'a BTreeMap<usize, Plan>,
    installed: BTreeMap<usize, Local<'a>>,
    // Shared-test profiles: certificates with an adopted plan (by length;
    // one adopted plan per length), the roles of every job, prover state.
    adopted: BTreeMap<usize, Local<'a>>,
    roles: Roles,
    store: std::sync::Mutex<Store>,
    // Low-memory mode (--low-memory): the replayed prover with this many
    // stripes per raw coset; None for the cached prover.
    lowmem: Option<usize>,
    // The capped schedule's n_max (cap of the profile name), None for the
    // uncapped schedule; and the hashes per publication (BATCH). Fields so
    // that the small end-to-end tests can use other values.
    cap: Option<usize>,
    batch: usize,
}
impl Setup<'_> {
    fn cut_of(&self, s: Span) -> &Cut<'_> {
        let local = if self.roles.adopted.contains_key(&s) {
            &self.adopted[&s.len()]
        } else {
            &self.installed[&s.len()]
        };
        match local {
            Local::Cut(c) => c,
            Local::Plain(_) => unreachable!(),
        }
    }
    fn joint_plan(&self, cover: &[Span]) -> Option<SharedPlan> {
        let lengths: Vec<_> = cover.iter().map(|s| s.len()).collect();
        let (l, b, u, chain) = joint_shape(self.name, &lengths)?;
        let (rule, bits) = version6(self.name)?;
        Some(SharedPlan {
            l,
            b,
            u,
            layers: switches(&chain),
            bits,
            symbols: 16,
            rule,
        })
    }
    fn order(&self, s: Span) -> (usize, Span) {
        (self.deadline(s), s)
    }
    // Whether certificate m is opened by a shared test after the one (or
    // after the own job) of job `now`.
    fn keep_after(&self, m: Span, now: Span) -> bool {
        self.roles
            .needed
            .get(&m)
            .is_some_and(|v| v.iter().any(|&a| self.order(a) > self.order(now)))
    }
    fn lift(&self, x: &[u64]) -> (Vec<u64>, Vec<u64>) {
        if is_native(self.name) {
            // The circuit's live output must be the sha2 digest.
            let row = native_row(x);
            let next = nibbles(&replay(from_nibbles(x).unwrap(), 1));
            assert_eq!(native_output(&row), next);
            return (row, next);
        }
        let row = match self.name {
            "four" | "four-big" => self.base.unwrap().section_row(x, 4),
            "eight" => self.base.unwrap().section_row(x, 8),
            "registers" => register_row(x, 1),
            "packed" | "endpoint" | "linear" | "small" | "paired" | "paired-small"
            | "paired-g20" | "paired-small-g20" | "paired-bcgm-g20" => register_row(x, 4),
            "thin" => thin_row(x),
            _ => unreachable!(),
        };
        (row, bits(&replay(decode(x).unwrap(), 1)))
    }
    // Committed rows of n steps from a start digest, regenerated.
    fn rows(&self, start: State, n: usize) -> Vec<u64> {
        let mut state = self.live(&start);
        let mut out = Vec::new();
        for _ in 0..n {
            let (row, next) = self.lift(&state);
            out.extend_from_slice(&row);
            state = next;
        }
        out
    }
    fn header(&self) -> usize {
        if endpoint_rounds(self.name).is_some() {
            32
        } else {
            HEADER
        }
    }
    fn encode(&self, state: State) -> Vec<u8> {
        if self.header() == 32 {
            state.to_vec()
        } else {
            words(&bits(&state))
        }
    }
    fn read(&self, msg: &[u8]) -> Res<State> {
        if self.header() == 32 {
            Ok(Reader::new(msg).hash()?)
        } else {
            decode(&Reader::new(msg).state(256)?)
        }
    }
    // Live coordinates of a digest in the installed alphabet. Every byte
    // string has exactly one nibble decoding.
    fn live(&self, state: &State) -> Vec<u64> {
        if is_native(self.name) {
            nibbles(state)
        } else {
            bits(state)
        }
    }
    fn hashes(&self, t: usize) -> usize {
        self.n.min(t * self.batch)
    }
    fn updates(&self) -> usize {
        self.n.div_ceil(self.batch)
    }
    // The original clock counts publications, radix four counts hashes.
    // Both deliver an independently verifiable presentation every batch.
    fn tick(&self, t: usize) -> usize {
        if self.radix4 {
            self.hashes(t)
        } else {
            t
        }
    }
    fn count(&self, tick: usize) -> usize {
        if self.radix4 {
            tick
        } else {
            self.hashes(tick)
        }
    }
    fn delay(&self, span: Span) -> usize {
        if is_paired(self.name) {
            pair_delay(span, self.cutoff.ilog2() as usize)
        } else {
            span.delay()
        }
    }
    fn deadline(&self, span: Span) -> usize {
        span.end()
            .checked_add(self.delay(span))
            .expect("deadline overflow")
    }
    fn cover(&self, tick: usize) -> Vec<Span> {
        if let Some(k) = self.cap {
            capped(tick, self.cutoff.ilog2() as usize, k.ilog2() as usize)
        } else if is_paired(self.name) {
            paired(tick, self.cutoff.ilog2() as usize)
        } else if self.radix4 {
            radix_four(tick, self.cutoff.ilog2() as usize)
        } else {
            presentation(tick)
        }
    }
    fn proved(&self, span: Span) -> bool {
        if let Some(k) = self.cap {
            let base = self.cutoff.ilog2() as usize;
            return span.level >= base && capped_job(span, base, k.ilog2() as usize);
        }
        if is_paired(self.name) {
            return pair_job(span, self.cutoff.ilog2() as usize);
        }
        span.len() >= self.cutoff
            && (!self.radix4 || (span.level - self.cutoff.ilog2() as usize) % 2 == 0)
    }
    fn bytes(&self, span: Span) -> usize {
        if is_shared(self.name) {
            return self.cut_of(span).certificate_bytes();
        }
        parts(span, self.radix4)
            .into_iter()
            .map(|n| self.installed[&n].certificate_bytes())
            .sum()
    }
    // Bytes of the opening after the fronts of a shared-test presentation.
    fn opening_bytes(&self, certs: &[Span]) -> Res<usize> {
        Ok(match certs.len() {
            0 => 0,
            1 => self.cut_of(certs[0]).solo_bytes(),
            _ => {
                let plan = self.joint_plan(certs).ok_or("cover type without a shared test")?;
                let cuts: Vec<_> = certs.iter().map(|&s| self.cut_of(s)).collect();
                shared_bytes(&plan, &cuts)
            }
        })
    }

    // Regions of a shared-test presentation in wire order: (name, offset,
    // length). The joint opening is split as in SharedPlan::regions.
    fn regions(&self, t: usize) -> Vec<(String, usize, usize)> {
        let certs: Vec<Span> = self
            .cover(self.tick(t))
            .into_iter()
            .filter(|&s| self.proved(s))
            .collect();
        let mut out = vec![("state".to_string(), 0, self.header())];
        let mut at = self.header();
        if !is_shared(self.name) {
            // native-t128: whole certificates (front, then its own opening).
            for (i, &s) in certs.iter().enumerate() {
                let c = self.cut_of(s);
                let f = c.front_bytes();
                out.push((format!("front {i} end state"), at, 32));
                out.push((format!("front {i} raw root"), at + 32, 32));
                out.push((format!("front {i} layer messages"), at + 64, f - 64));
                out.push((format!("solo opening {i}"), at + f, c.solo_bytes()));
                at += f + c.solo_bytes();
            }
            return out;
        }
        for (i, &s) in certs.iter().enumerate() {
            let f = self.cut_of(s).front_bytes();
            out.push((format!("front {i} end state"), at, 32));
            out.push((format!("front {i} raw root"), at + 32, 32));
            out.push((format!("front {i} layer messages"), at + 64, f - 64));
            at += f;
        }
        match certs.len() {
            0 => {}
            1 => out.push(("solo opening".into(), at, self.cut_of(certs[0]).solo_bytes())),
            _ => {
                let plan = self.joint_plan(&certs).unwrap();
                let blocks: Vec<_> = certs
                    .iter()
                    .map(|&s| s.len() * self.machine.state_width() / plan.l)
                    .collect();
                let layout = ivc17::open::shared::Layout::interleaved(&blocks);
                for (name, start, len) in plan.regions(&layout) {
                    out.push((name, at + start, len));
                }
            }
        }
        out
    }

    // A shared-test presentation: the public state, the fronts of the
    // cover's certificates in order, then one opening.
    fn verify_shared(
        &self,
        seed: State,
        t: usize,
        y: State,
        msg: &[u8],
        marks: &mut Vec<usize>,
        mut split: Option<&mut Split>,
    ) -> Res<()> {
        if t == 0 || t > self.updates() || horizon(self.name, self.cutoff).is_some_and(|h| self.hashes(t) > h) {
            return Err("beyond the priced horizon");
        }
        let pieces = self.cover(self.tick(t));
        let certs: Vec<Span> = pieces.iter().copied().filter(|&s| self.proved(s)).collect();
        let fronts: usize = certs.iter().map(|&s| self.cut_of(s).front_bytes()).sum();
        let size = self.header() + fronts + self.opening_bytes(&certs)?;
        // Two causes, two errors, so a tamper tally can tell a length
        // rejection from a state rejection.
        if msg.len() != size {
            return Err("presentation length");
        }
        if self.read(msg)? != y {
            return Err("presentation state");
        }
        let mut state = seed;
        let mut at = self.header();
        let mut views: Vec<FrontView> = Vec::new();
        for s in pieces {
            let count = self.count(s.end()) - self.count(s.start);
            if !self.proved(s) {
                let timer = split.is_some().then(Instant::now);
                state = replay(state, count);
                if let (Some(split), Some(timer)) = (split.as_deref_mut(), timer) {
                    split.replay_ms += ms(timer);
                    split.replayed.push((self.count(s.start), count));
                }
                continue;
            }
            if count != s.len() {
                return Err("partial proof span");
            }
            let timer = split.is_some().then(Instant::now);
            let cut = self.cut_of(s);
            let front = &msg[at..at + cut.front_bytes()];
            let next = self.read(front)?;
            let (x, z) = (self.live(&state), self.live(&next));
            views.push(cut.read_front(s.start as u64, &x, &z, front)?);
            if let (Some(split), Some(timer)) = (split.as_deref_mut(), timer) {
                split.check_ms += ms(timer);
                split.certificates += 1;
            }
            state = next;
            at += front.len();
        }
        let timer = split.is_some().then(Instant::now);
        let opening = &msg[at..];
        match certs.len() {
            0 => {
                if !opening.is_empty() {
                    return Err("trailing bytes");
                }
            }
            1 => self
                .cut_of(certs[0])
                .check_solo(views.pop().unwrap(), opening, marks)?,
            _ => {
                let plan = self.joint_plan(&certs).unwrap();
                let members = certs.iter().map(|&s| self.cut_of(s)).zip(views).collect();
                shared_verify(&plan, members, opening, marks)?
            }
        }
        if let (Some(split), Some(timer)) = (split, timer) {
            split.check_ms += ms(timer);
        }
        if state != y {
            return Err("wrong endpoint");
        }
        Ok(())
    }

    // t, seed and expected output are external. Never consult the prover
    // or accept a proof-supplied schedule, cutoff, plan or span length.
    fn verify(&self, seed: State, t: usize, y: State, msg: &[u8]) -> Res<()> {
        self.verify_split(seed, t, y, msg, None)
    }

    // verify, optionally accumulating the time of its parts in a Split
    // (IVC17_VERIFY_SPLIT). Without one it takes no timestamps.
    fn verify_split(&self, seed: State, t: usize, y: State, msg: &[u8], mut split: Option<&mut Split>) -> Res<()> {
        if t == 0 || t > self.updates() {
            return Err("update index");
        }
        if let Some(last) = horizon(self.name, self.cutoff) {
            if self.hashes(t) > last || self.n > last {
                return Err("beyond the priced horizon");
            }
        }
        if is_shared(self.name) {
            return self.verify_shared(seed, t, y, msg, &mut vec![], split);
        }
        let pieces = self.cover(self.tick(t));
        let size = self.header()
            + pieces
                .iter()
                .filter(|&&s| self.proved(s))
                .map(|&s| self.bytes(s))
                .sum::<usize>();
        if msg.len() != size || self.read(msg)? != y {
            return Err("presentation encoding");
        }
        let mut state = seed;
        let mut rest = &msg[self.header()..];
        for s in pieces {
            let count = self.count(s.end()) - self.count(s.start);
            if !self.proved(s) {
                let timer = split.is_some().then(Instant::now);
                state = replay(state, count);
                if let (Some(split), Some(timer)) = (split.as_deref_mut(), timer) {
                    split.replay_ms += ms(timer);
                    split.replayed.push((self.count(s.start), count));
                }
                continue;
            }
            if count != parts(s, self.radix4).iter().sum::<usize>() {
                return Err("partial proof span");
            }
            for n in parts(s, self.radix4) {
                let installed = &self.installed[&n];
                let (cert, tail) = rest.split_at(installed.certificate_bytes());
                let timer = split.is_some().then(Instant::now);
                let next = self.read(cert)?;
                match installed {
                    Local::Plain(proof) => proof
                        .record(&bits(&state), n, &bits(&next), cert)?
                        .check(self.machine)?,
                    Local::Cut(proof) if version6(self.name).is_some() => {
                        // Radix-four clock: the single part starts at s.start.
                        assert!(self.radix4);
                        let (x, y) = (self.live(&state), self.live(&next));
                        proof.verify_at(s.start as u64, &x, &y, cert)?
                    }
                    Local::Cut(proof) => {
                        proof.verify(&self.live(&state), &self.live(&next), cert)?
                    }
                }
                if let (Some(split), Some(timer)) = (split.as_deref_mut(), timer) {
                    split.check_ms += ms(timer);
                    split.certificates += 1;
                }
                state = next;
                rest = tail;
            }
        }
        if !rest.is_empty() || state != y {
            return Err("wrong endpoint");
        }
        Ok(())
    }

    // The presentation of --one-proof: the endpoint, then the certificate
    // of the single span (0, n] from the seed, under the installed plan for
    // n hashes. The check verify makes of a cover with that one proved span.
    fn verify_one(&self, seed: State, y: State, msg: &[u8]) -> Res<()> {
        let installed = &self.installed[&self.n];
        if msg.len() != self.header() + installed.certificate_bytes() || self.read(msg)? != y {
            return Err("presentation encoding");
        }
        let cert = &msg[self.header()..];
        let next = self.read(cert)?;
        match installed {
            Local::Cut(proof) if version6(self.name).is_some() => {
                proof.verify_at(0, &self.live(&seed), &self.live(&next), cert)?
            }
            Local::Cut(proof) => proof.verify(&self.live(&seed), &self.live(&next), cert)?,
            Local::Plain(_) => return Err("a single proof needs a fixed-endpoint profile"),
        }
        if next != y {
            return Err("wrong endpoint");
        }
        Ok(())
    }

    // The spans the IVC run of this setup proves by its last tick, as
    // Checkpoint::advance schedules them: at every tick t, a job for each
    // proved span of born(t), first polled at t + 1, once per tick, and
    // ready at its deadline. Returns the spans ready by the last tick (fully
    // proved) and the jobs still pending there with the polls they had (a
    // job born at the last tick has had none).
    fn schedule(&self) -> (Vec<Span>, Vec<(Span, usize)>) {
        let last = self.tick(self.updates());
        let (mut done, mut pending) = (vec![], vec![]);
        for t in 1..=last {
            for s in born(t).into_iter().filter(|&s| self.proved(s)) {
                if self.deadline(s) <= last {
                    done.push(s);
                } else {
                    pending.push((s, last - s.end()));
                }
            }
        }
        (done, pending)
    }

    // The IVC run's proving work as JSON (--schedule, and --one-proof for
    // its sweep siblings): spans proved by count and length, their total
    // hashes, and the pending jobs with the share of their polls done.
    fn schedule_work(&self) -> serde_json::Value {
        assert!(self.radix4, "the radix-four clock counts hashes");
        let (done, pending) = self.schedule();
        let mut lengths: BTreeMap<usize, usize> = BTreeMap::new();
        for s in &done {
            *lengths.entry(s.len()).or_default() += 1;
        }
        let proved: usize = done.iter().map(|s| s.len()).sum();
        let partial: f64 = pending
            .iter()
            .map(|&(s, polls)| (s.len() * polls) as f64 / self.delay(s) as f64)
            .sum();
        let cover: Vec<_> = self
            .cover(self.tick(self.updates()))
            .into_iter()
            .filter(|&s| self.proved(s))
            .map(|s| [s.start, s.len()])
            .collect();
        let certified: usize = cover.iter().map(|c| c[1]).sum();
        json!({
            "profile": self.name, "n": self.n, "cutoff": self.cutoff, "cap": self.cap,
            "proved_spans": lengths.iter().map(|(&len, &count)| json!({"len": len, "count": count})).collect::<Vec<_>>(),
            "proved_jobs": done.len(), "proved_hashes": proved,
            "proved_over_n": proved as f64 / self.n as f64,
            "longest_proved": done.iter().map(|s| s.len()).max(),
            "pending": pending.iter().map(|&(s, polls)| json!({"start": s.start, "len": s.len(), "polls": polls, "delay": self.delay(s)})).collect::<Vec<_>>(),
            "pending_hash_equivalents": partial,
            "final_certificates": cover, "final_replay": self.n - certified,
        })
    }

    // The arguments are copied when this span is born. Work starts on
    // the first poll, strictly after the end of the entire span.
    // A shared-test job: its front; then its solo opening if the schedule
    // presents it alone, or the joint opening of the cover it completes; it
    // keeps its front by the raw tree's tags while a later shared test
    // still has to reopen it. Returns the front bytes.
    async fn shared_job(&self, s: Span, start: State, expected: State) -> Vec<u8> {
        if let Some(stripes) = self.lowmem {
            return self.shared_job_replayed(s, start, expected, stripes).await;
        }
        let cut = self.cut_of(s);
        let work = cut.ticks();
        assert_eq!(work % self.delay(s), 0);
        let mut clock = Pace::new(work / self.delay(s));
        let (x, y) = (self.live(&start), self.live(&expected));
        let front = cut
            .front_paced(s.start as u64, &x, &y, &mut clock, |v| self.lift(v))
            .await;
        let bytes = front.bytes.clone();
        let keep = self.keep_after(s, s);
        if self.roles.solo.contains(&s) {
            assert!(!self.roles.arrival.contains_key(&s));
            let (opening, kept) = cut.solo_paced(front, &mut clock, keep).await;
            let mut store = self.store.lock().unwrap();
            store.solo.insert(s, opening);
            if let Some(k) = kept {
                store.kept.insert(s, (k, start));
            }
        } else {
            // The joint opening needs every older front of the cover. Run
            // it in this job's last poll, at its deadline, when all of them
            // are finished (the arrival job is the last one ready).
            cut.charge_finish(&mut clock).await;
            if let Some(cover) = self.roles.arrival.get(&s) {
                let plan = self.joint_plan(cover).expect("joint plan of a published cover");
                let timer = Instant::now();
                let mut members = Vec::with_capacity(cover.len());
                let mut starts = Vec::with_capacity(cover.len());
                let mut front = Some(front);
                for &m in cover {
                    if m == s {
                        starts.push(start);
                        members.push(SharedMember::Arrival {
                            cut,
                            front: front.take().unwrap(),
                            keep,
                        });
                        continue;
                    }
                    let (kept, x0) = self
                        .store
                        .lock()
                        .unwrap()
                        .kept
                        .remove(&m)
                        .expect("an older member is kept");
                    starts.push(x0);
                    members.push(SharedMember::Older {
                        cut: self.cut_of(m),
                        kept,
                        starts: self.rows(x0, m.len()),
                        keep: self.keep_after(m, s),
                    });
                }
                let (opening, kept) = shared_prove(&plan, members);
                let joint_ms = ms(timer);
                let mut store = self.store.lock().unwrap();
                store.joint_ms.push((cover.clone(), joint_ms));
                store.joint.insert(cover.clone(), opening);
                for ((&m, k), x0) in cover.iter().zip(kept).zip(starts) {
                    if let Some(k) = k {
                        store.kept.insert(m, (k, x0));
                    }
                }
            } else if keep {
                self.store
                    .lock()
                    .unwrap()
                    .kept
                    .insert(s, (cut.keep(front), start));
            }
        }
        let mut store = self.store.lock().unwrap();
        let held: usize = store.kept.values().map(|(k, _)| k.retained()).sum();
        store.peak_kept = store.peak_kept.max(held);
        bytes
    }

    // shared_job in low-memory mode: the replayed prover (cut/replay.rs)
    // regenerates the span's rows for every pass instead of storing them,
    // keeps no tree, and a later shared test regenerates each kept
    // member's rows and raw tree from its start digest. Same bytes. The
    // replay's ticks are at most replay_ticks; the job pads to the bound
    // so that it finishes in its last poll, as the cached prover does.
    async fn shared_job_replayed(&self, s: Span, start: State, expected: State, stripes: usize) -> Vec<u8> {
        let cut = self.cut_of(s);
        let delay = self.delay(s);
        let budget = cut.replay_ticks(stripes).div_ceil(delay);
        let mut clock = Pace::new(budget);
        let (x, y) = (self.live(&start), self.live(&expected));
        let lift = |v: &[u64]| self.lift(v);
        let solo = self.roles.solo.contains(&s);
        let (bytes, opening, record) = cut
            .front_replayed(s.start as u64, &x, &y, stripes, solo, &mut clock, &lift)
            .await;
        let pad = budget * delay - clock.charged();
        clock.spend(pad).await;
        let keep = self.keep_after(s, s);
        if solo {
            assert!(!self.roles.arrival.contains_key(&s));
            let mut store = self.store.lock().unwrap();
            store.solo.insert(s, opening.unwrap());
            if keep {
                store.kept.insert(s, (record, start));
            }
        } else if let Some(cover) = self.roles.arrival.get(&s) {
            // The joint opening in this job's last poll, as in shared_job.
            let plan = self.joint_plan(cover).expect("joint plan of a published cover");
            let timer = Instant::now();
            let mut members = Vec::with_capacity(cover.len());
            let mut starts = Vec::with_capacity(cover.len());
            let mut record = Some(record);
            for &m in cover {
                if m == s {
                    starts.push(start);
                    members.push(ReplayedMember {
                        cut,
                        kept: record.take().unwrap(),
                        start: x.clone(),
                        end: y.clone(),
                    });
                    continue;
                }
                let (kept, x0) = self
                    .store
                    .lock()
                    .unwrap()
                    .kept
                    .remove(&m)
                    .expect("an older member is kept");
                starts.push(x0);
                members.push(ReplayedMember {
                    cut: self.cut_of(m),
                    kept,
                    start: self.live(&x0),
                    end: self.live(&replay(x0, m.len())),
                });
            }
            let (opening, records) = shared_prove_replayed(&plan, members, stripes, &lift);
            let joint_ms = ms(timer);
            let mut store = self.store.lock().unwrap();
            store.joint_ms.push((cover.clone(), joint_ms));
            store.joint.insert(cover.clone(), opening);
            for ((&m, k), x0) in cover.iter().zip(records).zip(starts) {
                if if m == s { keep } else { self.keep_after(m, s) } {
                    store.kept.insert(m, (k, x0));
                }
            }
        } else if keep {
            self.store.lock().unwrap().kept.insert(s, (record, start));
        }
        let mut store = self.store.lock().unwrap();
        let held: usize = store.kept.values().map(|(k, _)| k.retained()).sum();
        store.peak_kept = store.peak_kept.max(held);
        bytes
    }

    // job in low-memory mode for the profiles without shared tests: the
    // replayed prover (prove_replayed_sync, version 6 at the span start).
    async fn job_replayed(&self, s: Span, start: State, expected: State, stripes: usize) -> Vec<u8> {
        let work = parts(s, self.radix4)
            .into_iter()
            .map(|n| match &self.installed[&n] {
                Local::Cut(p) if p.is_bounded() => p.bounded_replay_ticks(stripes),
                Local::Cut(p) => p.replay_ticks(stripes),
                Local::Plain(_) => panic!("low-memory mode needs a cut profile"),
            })
            .sum::<usize>();
        let delay = self.delay(s);
        let budget = work.div_ceil(delay);
        let mut clock = Pace::new(budget);
        let lift = |x: &[u64]| self.lift(x);
        let mut state = start;
        let mut msg = Vec::with_capacity(self.bytes(s));
        for n in parts(s, self.radix4) {
            let Local::Cut(p) = &self.installed[&n] else {
                unreachable!()
            };
            assert!(self.radix4);
            let (x, y) = (self.live(&state), self.live(&expected));
            let proof = if version6(self.name).is_some() {
                p.prove_replayed_sync_at(s.start as u64, &x, &y, stripes, &mut clock, lift)
                    .await
            } else {
                p.prove_replayed_sync(&x, &y, stripes, &mut clock, lift).await
            };
            state = self.read(&proof).unwrap();
            msg.extend(proof);
        }
        let pad = budget * delay - clock.charged();
        clock.spend(pad).await;
        assert_eq!(state, expected);
        assert_eq!(msg.len(), self.bytes(s));
        msg
    }

    async fn job(&self, s: Span, start: State, expected: State) -> Vec<u8> {
        if is_shared(self.name) {
            return self.shared_job(s, start, expected).await;
        }
        if let Some(stripes) = self.lowmem {
            return self.job_replayed(s, start, expected, stripes).await;
        }
        let bounded = parts(s, self.radix4)
            .into_iter()
            .all(|n| matches!(&self.installed[&n], Local::Cut(p) if p.is_bounded()));
        let work = parts(s, self.radix4)
            .into_iter()
            .map(|n| match &self.installed[&n] {
                Local::Plain(_) => self.machine.packed_ticks(n),
                Local::Cut(p) if bounded => p.bounded_ticks(),
                Local::Cut(p) => p.ticks(),
            })
            .sum::<usize>();
        // The bounded-step prover's ticks are its cost model's (bounded.rs):
        // a budget of ceil(work / delay) per poll, padded to the deadline.
        let budget = if bounded {
            work.div_ceil(self.delay(s))
        } else {
            assert_eq!(work % self.delay(s), 0);
            work / self.delay(s)
        };
        let mut clock = Pace::new(budget);
        let mut state = start;
        let mut msg = Vec::with_capacity(self.bytes(s));
        for n in parts(s, self.radix4) {
            match &self.installed[&n] {
                Local::Plain(p) => {
                    let proof = p.prove_paced(&bits(&state), &mut clock).await;
                    state = decode(&proof.end).unwrap();
                    msg.extend(proof.proof(&self.plans[&n], n));
                }
                Local::Cut(p) => {
                    assert!(self.radix4);
                    let lift = |x: &[u64]| self.lift(x);
                    let (x, y) = (self.live(&state), self.live(&expected));
                    let proof = if version6(self.name).is_some() {
                        p.prove_paced_at(s.start as u64, &x, &y, &mut clock, lift)
                            .await
                    } else {
                        p.prove_paced(&x, &y, &mut clock, lift).await
                    };
                    state = self.read(&proof).unwrap();
                    msg.extend(proof);
                }
            }
        }
        if bounded {
            let pad = budget * self.delay(s) - clock.charged();
            clock.spend(pad).await;
        }
        assert_eq!(state, expected);
        assert_eq!(msg.len(), self.bytes(s));
        msg
    }
}

type Job<'a> = Pin<Box<dyn Future<Output = Vec<u8>> + 'a>>;
struct Checkpoint<'a> {
    t: usize,
    // Digest at 0 and at the end of each piece in presentation(t).
    boundaries: BTreeMap<usize, State>,
    ready: BTreeMap<Span, Vec<u8>>,
    jobs: BTreeMap<Span, Job<'a>>,
}
impl<'a> Checkpoint<'a> {
    fn new(seed: State) -> Self {
        Self {
            t: 0,
            boundaries: BTreeMap::from([(0, seed)]),
            ready: BTreeMap::new(),
            jobs: BTreeMap::new(),
        }
    }
    fn advance(&mut self, setup: &'a Setup<'_>) {
        let t = self.t + 1;
        assert!(t <= setup.tick(setup.updates()));
        let state = replay(
            self.boundaries[&self.t],
            setup.count(t) - setup.count(self.t),
        );
        self.boundaries.insert(t, state);
        self.jobs.retain(|&s, task| {
            assert!(s.end() < t && t <= setup.deadline(s));
            match task.as_mut().poll(&mut Context::from_waker(Waker::noop())) {
                Poll::Pending => {
                    assert!(t < setup.deadline(s));
                    true
                }
                Poll::Ready(proof) => {
                    assert_eq!(t, setup.deadline(s));
                    assert!(self.ready.insert(s, proof).is_none());
                    false
                }
            }
        });
        for s in born(t).into_iter().filter(|&s| setup.proved(s)) {
            assert_eq!(
                setup.count(t) - setup.count(s.start),
                parts(s, setup.radix4).iter().sum::<usize>()
            );
            let task = Box::pin(setup.job(s, self.boundaries[&s.start], state));
            assert!(self.jobs.insert(s, task).is_none());
        }
        let pieces = setup.cover(t);
        self.ready.retain(|s, _| pieces.contains(s));
        if is_shared(setup.name) {
            let certs: Vec<Span> = pieces.iter().copied().filter(|&s| setup.proved(s)).collect();
            let mut store = setup.store.lock().unwrap();
            store.solo.retain(|s, _| certs == [*s]);
            store.joint.retain(|c, _| *c == certs);
        }
        self.boundaries
            .retain(|&u, _| u == 0 || pieces.iter().any(|s| s.end() == u));
        self.t = t;
    }
    fn step(&mut self, setup: &'a Setup<'_>, update: usize) -> (State, Vec<u8>, usize) {
        assert_eq!(self.t, setup.tick(update - 1));
        let mut advanced = 0;
        while self.t < setup.tick(update) {
            advanced += self.jobs.len();
            self.advance(setup);
        }
        let state = self.boundaries[&self.t];
        let pieces = setup.cover(self.t);
        let mut public = setup.encode(state);
        let certs: Vec<Span> = pieces.into_iter().filter(|&s| setup.proved(s)).collect();
        for s in &certs {
            public.extend_from_slice(&self.ready[s]);
        }
        if is_shared(setup.name) {
            // Fronts in cover order, then the cover's one opening.
            let store = setup.store.lock().unwrap();
            match certs.len() {
                0 => {}
                1 => public.extend_from_slice(&store.solo[&certs[0]]),
                _ => public.extend_from_slice(&store.joint[&certs]),
            }
        }
        (state, public, advanced)
    }
}

// Tamper cases at the presentation level, on the saved presentations of a
// shared-test run. Each must be rejected by the verifier with an error,
// never accepted and never by a panic. Returns the number of cases.
fn tamper(setup: &Setup<'_>, seed: State, dir: &std::path::Path) -> usize {
    use std::panic::{catch_unwind, AssertUnwindSafe};
    let n = setup.n;
    let path = |t: usize| dir.join(format!("{}-{n}-{t}.bin", setup.name));
    let load = |t: usize| std::fs::read(path(t)).unwrap();
    use rayon::prelude::*;
    use std::sync::{atomic::AtomicUsize, atomic::Ordering::Relaxed, Mutex};
    // Shared counters, so that the many bit flips can run in parallel.
    let cases = AtomicUsize::new(0);
    let reasons: Mutex<BTreeMap<String, usize>> = Mutex::new(BTreeMap::new());
    let reject_from = |seed: State, t: usize, y: State, msg: &[u8], what: &str| {
        match catch_unwind(AssertUnwindSafe(|| setup.verify(seed, t, y, msg))) {
            Ok(Err(e)) => *reasons.lock().unwrap().entry(format!("{what}: {e}")).or_default() += 1,
            Ok(Ok(())) => panic!("tamper case accepted: {what} at publication {t}"),
            Err(_) => panic!("verifier panicked: {what} at publication {t}"),
        }
        cases.fetch_add(1, Relaxed);
    };
    macro_rules! reject {
        ($t:expr, $y:expr, $msg:expr, $what:expr) => {
            reject_from(seed, $t, $y, $msg, $what)
        };
    }
    // IVC17_TAMPER_EVERY=T: bit flips on every byte of publication T (one
    // bit per byte, in parallel), then nothing else.
    if let Some(t) = std::env::var("IVC17_TAMPER_EVERY").ok().map(|v| v.parse::<usize>().unwrap()) {
        let msg = load(t);
        let y = replay(seed, setup.hashes(t));
        setup.verify(seed, t, y, &msg).unwrap();
        let accepted_or_panicked: Vec<usize> = (0..msg.len())
            .into_par_iter()
            .filter(|&i| {
                let mut bad = msg.clone();
                bad[i] ^= 1 << (i % 8);
                !matches!(
                    catch_unwind(AssertUnwindSafe(|| setup.verify(seed, t, y, &bad))),
                    Ok(Err(_))
                )
            })
            .collect();
        assert!(
            accepted_or_panicked.is_empty(),
            "bytes {accepted_or_panicked:?} of publication {t} accepted or panicked"
        );
        eprintln!("every byte of publication {t}: {} one-bit changes rejected", msg.len());
        return msg.len();
    }
    // IVC17_TAMPER_PUBS="3,4" restricts the cases to these publications
    // (and to the pairs of the last case below that start at one of them).
    let only: Option<Vec<usize>> = std::env::var("IVC17_TAMPER_PUBS")
        .ok()
        .map(|v| v.split(',').map(|x| x.trim().parse().unwrap()).collect());
    let pubs: Vec<usize> = if n == 1284 {
        (1..=13).collect()
    } else {
        vec![62, 102, 103, 143, 144, 164]
    };
    let pubs: Vec<usize> = match &only {
        Some(o) => o.clone(),
        None => pubs,
    };
    for &t in &pubs {
        let msg = load(t);
        let y = replay(seed, setup.hashes(t));
        setup.verify(seed, t, y, &msg).unwrap();
        // One bit in each region; every byte of short regions, else 64
        // evenly spaced offsets including both ends.
        for (name, start, len) in setup.regions(t) {
            let picks: Vec<usize> = if len <= 64 {
                (0..len).collect()
            } else {
                (0..64).map(|i| i * (len - 1) / 63).collect()
            };
            picks.par_iter().for_each(|&i| {
                let mut bad = msg.clone();
                bad[start + i] ^= 1 << (i % 8);
                reject!(t, y, &bad, "bit flip");
            });
            // A field word >= MOD in a message or a leaf.
            let field = ["message", "leaves", "y", "fold coefficients", "terminal", "layer"]
                .iter()
                .any(|k| name.ends_with(k));
            if field && len >= 8 {
                let mut bad = msg.clone();
                let at = start + if name.contains("layer") { 0 } else { len / 2 / 8 * 8 };
                bad[at..at + 8].copy_from_slice(&ivc17::MOD.to_le_bytes());
                reject!(t, y, &bad, "noncanonical word");
            }
            // The next smaller nonce has fewer than z zero bits.
            if name.ends_with("nonce") {
                let nonce = u64::from_le_bytes(msg[start..start + 8].try_into().unwrap());
                if nonce > 0 {
                    let mut bad = msg.clone();
                    bad[start..start + 8].copy_from_slice(&(nonce - 1).to_le_bytes());
                    reject!(t, y, &bad, "nonce one short");
                }
            }
        }
        // Truncate or extend by one byte.
        reject!(t, y, &msg[..msg.len() - 1], "truncated");
        let mut longer = msg.clone();
        longer.push(0);
        reject!(t, y, &longer, "extended");
        // Wrong public seed, wrong final state, wrong publication.
        let mut bad_seed = seed;
        bad_seed[31] ^= 1;
        reject_from(bad_seed, t, y, &msg, "wrong seed");
        let mut wrong = y;
        wrong[5] ^= 0x10;
        let mut relabeled = msg.clone();
        relabeled[..32].copy_from_slice(&wrong);
        reject!(t, wrong, &relabeled, "wrong final state");
        if t > 1 {
            reject!(t - 1, y, &msg, "wrong publication");
        }
        // Swap two adjacent fronts of equal length, keep the opening.
        let regions = setup.regions(t);
        let fronts: Vec<(usize, usize)> = regions
            .iter()
            .filter(|(name, _, _)| name.ends_with("end state") && name.starts_with("front"))
            .map(|&(_, start, _)| start)
            .zip(
                regions
                    .iter()
                    .filter(|(name, _, _)| name.ends_with("layer messages"))
                    .map(|&(_, start, len)| start + len),
            )
            .collect();
        for w in fronts.windows(2) {
            let ((a0, a1), (b0, b1)) = (w[0], w[1]);
            if a1 - a0 == b1 - b0 {
                let mut bad = msg.clone();
                bad[a0..a1].copy_from_slice(&msg[b0..b1]);
                bad[b0..b1].copy_from_slice(&msg[a0..a1]);
                reject!(t, y, &bad, "swapped fronts");
            }
        }
        // The raw root of another interval in the first front.
        let root = |m: &[u8]| m[setup.header() + 32..setup.header() + 64].to_vec();
        if let Some(other) = (1..=setup.updates())
            .map(load)
            .find(|m| m.len() >= setup.header() + 64 && root(m) != root(&msg))
        {
            let mut bad = msg.clone();
            bad[setup.header() + 32..setup.header() + 64].copy_from_slice(&root(&other));
            reject!(t, y, &bad, "foreign raw root");
        }
    }
    // The opening of one publication with the fronts of another.
    let pairs: Vec<(usize, usize)> = if n == 1284 {
        (1..13).map(|t| (t, t + 1)).collect()
    } else {
        vec![(102, 103), (143, 144)]
    };
    let pairs: Vec<(usize, usize)> = pairs
        .into_iter()
        .filter(|(a, _)| only.as_ref().is_none_or(|o| o.contains(a)))
        .collect();
    for (a, b) in pairs {
        for (from, to) in [(a, b), (b, a)] {
            let (src, dst) = (load(from), load(to));
            let opening_at = |t: usize| {
                setup
                    .regions(t)
                    .iter()
                    .filter(|(name, _, _)| name.starts_with("front") || name == "state")
                    .map(|&(_, start, len)| start + len)
                    .max()
                    .unwrap()
            };
            let (os, od) = (opening_at(from), opening_at(to));
            let mut bad = dst[..od].to_vec();
            bad.extend_from_slice(&src[os..]);
            let y = replay(seed, setup.hashes(to));
            reject!(to, y, &bad, "opening of another publication");
        }
    }
    for (why, count) in &reasons.into_inner().unwrap() {
        eprintln!("{count:>6}  {why}");
    }
    cases.into_inner()
}

// Verifier oracle queries of every publication of the version 6 profiles,
// computed by an independent calculator.
#[allow(dead_code)]
fn expected_calls(name: &str, n: usize, t: usize) -> Option<usize> {
    let row = match (name, n) {
        ("native-t128", 1284) => [
            2699, 2721, 5442, 5442, 8163, 8185, 5486, 8207, 8207, 10928, 10950, 8251, 10950,
        ],
        ("native-joint-t128", 1284) => [
            2699, 2721, 4234, 4238, 5746, 5764, 4278, 5786, 5786, 7290, 7308, 5822, 7308,
        ],
        ("native-paired-joint-g21", 1284) => [
            3670, 3692, 5679, 5683, 7665, 7683, 5723, 7705, 7705, 9683, 9701, 7741, 9701,
        ],
        ("native-joint-t128-cubic", 1284) => [
            2710, 2732, 4255, 4259, 5777, 5795, 4299, 5817, 5817, 7331, 7349, 5853, 7349,
        ],
        (_, 16384) => {
            let [a, b, c] = match name {
                "native-t128" => [2664, 2924, 5588],
                "native-joint-t128" => [2664, 2924, 4325],
                "native-paired-joint-g21" => [4007, 4410, 6492],
                "native-joint-t128-cubic" => [2800, 3065, 4532],
                _ => return None,
            };
            return Some(match t {
                1..=61 => 0,
                62..=102 => a,
                103..=143 => b,
                _ => c,
            });
        }
        _ => return None,
    };
    Some(row[t - 1])
}

// Verifier oracle calls of the final presentation of the power-of-two sweep
// and of the capped profiles, from a Python calculator.
// None for the installed (profile, N) pairs, which keep their own table.
#[allow(dead_code)]
fn sweep_calls(name: &str, n: usize) -> Option<usize> {
    let calls = match (name, n) {
        ("native-paired-bcgm-g20", 1284 | 16384) => return None,
        (_, 1284) => 14834,
        (_, 1024) => 7450,
        (_, 4096) => 7719,
        ("native-paired-bcgm-g20-cap8192", 16384) => 8417,
        ("native-paired-bcgm-g20-cap4096", 16384) => 12021,
        ("native-paired-bcgm-g20", 65536) => 19689,
        ("native-paired-bcgm-g20-cap8192", 65536) => 34877,
        ("native-paired-bcgm-g20-cap4096", 65536) => 60105,
        ("native-paired-bcgm-g20", 262144) => 32056,
        ("native-paired-bcgm-g20-cap8192", 262144) => 140717,
        ("native-paired-bcgm-g20-cap4096", 262144) => 252441,
        // 2^20, the capped profiles only (cutoff_of), from the same
        // calculator. Without them the metered verifier panics at 2^20.
        ("native-paired-bcgm-g20-cap8192", 1048576) => 564077,
        ("native-paired-bcgm-g20-cap4096", 1048576) => 1021785,
        _ => return None,
    };
    sweep(name).then_some(calls)
}

// Run outside timers. Match the mutated output header to the mutated
// claim so rejection has to come from the chain check.
fn negative_checks(setup: &Setup<'_>, seed: State, t: usize, y: State, msg: &[u8]) -> usize {
    if is_shared(setup.name) {
        return shared_negative_checks(setup, seed, t, y, msg);
    }
    let mut bad = seed;
    bad[0] ^= 1;
    assert!(setup.verify(bad, t, y, msg).is_err());
    assert!(setup.verify(seed, t - 1, y, msg).is_err());
    assert!(setup.verify(seed, t, y, &msg[..msg.len() - 1]).is_err());
    let mut buf = msg.to_vec();
    buf.push(0);
    assert!(setup.verify(seed, t, y, &buf).is_err());
    buf.pop();
    let mut wrong = y;
    wrong[0] ^= 1;
    let header = setup.header();
    buf[..header].copy_from_slice(&setup.encode(wrong));
    assert!(setup.verify(seed, t, wrong, &buf).is_err());
    buf[..header].copy_from_slice(&msg[..header]);
    buf[2 * header] ^= 1;
    assert!(setup.verify(seed, t, y, &buf).is_err());
    buf[2 * header] ^= 1;
    let pieces = setup.cover(setup.tick(t));
    let first = pieces[0];
    let link = header + setup.installed[&parts(first, setup.radix4)[0]].certificate_bytes();
    buf[link] ^= 1;
    assert!(setup.verify(seed, t, y, &buf).is_err());
    let mut checks = 7;
    // The sweep's new lengths also run it (two leading certificates).
    let longer = setup.radix4
        && sweep(setup.name)
        && setup.n != 1284
        && pieces.len() >= 2
        && setup.proved(pieces[0])
        && setup.proved(pieces[1]);
    if (setup.radix4 && setup.n == 16384)
        || (!setup.radix4 && pieces.iter().filter(|&&s| setup.proved(s)).count() == 2)
        || longer
    {
        let len = setup.bytes(first).min(setup.bytes(pieces[1]));
        buf.copy_within(header..header + len, header + setup.bytes(first));
        assert!(setup.verify(seed, t, y, &buf).is_err());
        checks = 8;
    }
    if grind_bits(setup.name) > 0 {
        // Change the first proof-of-work nonce of the first certificate.
        let Local::Cut(cut) = &setup.installed[&parts(first, setup.radix4)[0]] else {
            unreachable!()
        };
        let cert = &msg[header..header + cut.certificate_bytes()];
        let end = setup.live(&setup.read(cert).unwrap());
        let marks = if version6(setup.name).is_some() {
            let s = first.start as u64;
            cut.nonce_offsets_at(s, &setup.live(&seed), &end, cert)
                .unwrap()
        } else {
            cut.nonce_offsets(&setup.live(&seed), &end, cert).unwrap()
        };
        let mut buf = msg.to_vec();
        buf[header + marks[0] + 7] ^= 0x80;
        assert!(setup.verify(seed, t, y, &buf).is_err());
        checks += 1;
    }
    checks
}
// The same seven to nine checks for a shared-test presentation: fronts
// first, then one opening.
fn shared_negative_checks(setup: &Setup<'_>, seed: State, t: usize, y: State, msg: &[u8]) -> usize {
    let header = setup.header();
    let mut bad = seed;
    bad[0] ^= 1;
    assert!(setup.verify(bad, t, y, msg).is_err());
    assert!(setup.verify(seed, t - 1, y, msg).is_err());
    assert!(setup.verify(seed, t, y, &msg[..msg.len() - 1]).is_err());
    let mut buf = msg.to_vec();
    buf.push(0);
    assert!(setup.verify(seed, t, y, &buf).is_err());
    buf.pop();
    let mut wrong = y;
    wrong[0] ^= 1;
    buf[..header].copy_from_slice(&setup.encode(wrong));
    assert!(setup.verify(seed, t, wrong, &buf).is_err());
    buf[..header].copy_from_slice(&msg[..header]);
    buf[2 * header] ^= 1;
    assert!(setup.verify(seed, t, y, &buf).is_err());
    buf[2 * header] ^= 1;
    let certs: Vec<Span> = setup
        .cover(setup.tick(t))
        .into_iter()
        .filter(|&s| setup.proved(s))
        .collect();
    let first = setup.cut_of(certs[0]).front_bytes();
    // The first byte after the first front: the next front or the opening.
    buf[header + first] ^= 1;
    assert!(setup.verify(seed, t, y, &buf).is_err());
    buf[header + first] ^= 1;
    let mut checks = 7;
    if setup.n == 16384 {
        // Swap the two fronts and keep the joint opening.
        assert_eq!(certs.len(), 2);
        let second = setup.cut_of(certs[1]).front_bytes();
        let mut swapped = msg[..header].to_vec();
        swapped.extend_from_slice(&msg[header + first..header + first + second]);
        swapped.extend_from_slice(&msg[header..header + first]);
        swapped.extend_from_slice(&msg[header + first + second..]);
        assert!(setup.verify(seed, t, y, &swapped).is_err());
        checks = 8;
    }
    // Change the first proof-of-work nonce of the opening.
    let fronts: usize = certs.iter().map(|&s| setup.cut_of(s).front_bytes()).sum();
    let mut marks = vec![];
    setup.verify_shared(seed, t, y, msg, &mut marks, None).unwrap();
    buf[header + fronts + marks[0] + 7] ^= 0x80;
    assert!(setup.verify(seed, t, y, &buf).is_err());
    checks + 1
}

// The schedule's cutoff b0 for a workload; panics for any other workload.
fn cutoff_of(name: &str, n: usize, radix4: bool) -> usize {
    match (n, radix4) {
        (1284, false) => 4,
        (16384, false) => 64,
        (1284, true) => 64,
        (16384, true) => 4096,
        // The power-of-two sweep of longer chains: b0 = min(N / 4, 4,096),
        // so 1,024 and 4,096 hashes still end with two certificates and from
        // 16,384 on the verifier recomputes fewer than 1.5 b0 = 6,144 hashes
        // at every length.
        (1024 | 4096 | 65536 | 262144, true) if sweep(name) => (n / 4).min(4096),
        // 2^20 for the capped profiles only. No span is longer than n_max,
        // so the plan set is the one of 2^16 and 2^18 (plan_set). The
        // uncapped profile would need 2^19-row plans, which were never
        // priced.
        (1048576, true) if cap(name).is_some() => 4096,
        _ => panic!("unsupported workload"),
    }
}

// One installed plan per certificate length the schedule can prove, or
// start at the last hash, up to N (and up to n_max for a capped profile).
fn plan_set(name: &str, n: usize, cutoff: usize, radix4: bool, width: usize) -> BTreeMap<usize, Plan> {
    // A capped profile never proves a span longer than n_max.
    let longest = cap(name).map_or(n, |k| k.min(n));
    let mut plans = BTreeMap::new();
    let mut len = cutoff;
    while len <= if radix4 { longest } else { n / BATCH } {
        for size in parts(
            Span {
                start: 0,
                level: len.ilog2() as usize,
            },
            radix4,
        ) {
            plans.entry(size).or_insert_with(|| {
                if name.is_empty() {
                    shape(size)
                } else {
                    if endpoint_rounds(name).is_some() {
                        terminal_plan(name, size, width)
                    } else {
                        tuned(name, size, width)
                    }
                }
            });
        }
        len *= if radix4 && !is_paired(name) { 4 } else { 2 };
    }
    plans
}

// The installed cut, with grouped replay passes in low-memory mode, and
// with --bounded the bounded-step prover (Cut::with_bounded).
fn replayable(cut: Cut<'_>, lowmem: Option<usize>) -> Cut<'_> {
    let cut = if BOUNDED.load(std::sync::atomic::Ordering::Relaxed) {
        cut.with_bounded()
    } else {
        cut
    };
    match lowmem {
        Some(_) => cut.with_replay_groups(ReplayGroups::DEFAULT),
        None => cut,
    }
}
// --bounded: the bounded-step provers (set once, before the cuts are built).
static BOUNDED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

// The installed statement and prover of one plan: what the driver builds
// for every span length of the profile, and --one-proof for its one span.
fn install<'a>(name: &str, m: &'a Machine, p: &'a Plan, lowmem: Option<usize>, lifted: bool) -> Local<'a> {
    if let Some((rule, bits)) = version6(name) {
        Local::Cut(replayable(Cut::version6(m, p, 64, bits, rule, 15).with_cache(), lowmem))
    } else if let Some(rounds) = endpoint_rounds(name) {
        let cut = match (grind_bits(name), is_native(name)) {
            (0, false) => Cut::endpoint(m, p, 256, rounds),
            (0, true) => Cut::endpoint_nibbles(m, p, 64, rounds),
            (bits, false) => Cut::grinding(m, p, 256, bits),
            (bits, true) => Cut::grinding_nibbles(m, p, 64, bits),
        };
        Local::Cut(replayable(cut.with_cache(), lowmem))
    } else if lifted {
        Local::Cut(Cut::new(m, p, 256))
    } else {
        Local::Plain(Installed::new(m, p))
    }
}

// Chain lengths the profile supports (cutoff_of), in increasing order.
fn runs(name: &str) -> Vec<usize> {
    if sweep(name) {
        vec![1024, 1284, 4096, 16384, 65536, 262144]
    } else {
        vec![1284, 16384]
    }
}

// Span lengths with an installed plan in some supported run of the
// profile, each with the cutoff of the shortest such run: the lengths
// --one-proof accepts. For native-paired-bcgm-g20 every power of two from
// 64 to 262,144; for a capped profile, up to its cap.
fn installed_lengths(name: &str) -> BTreeMap<usize, usize> {
    let mut out = BTreeMap::new();
    for n in runs(name) {
        let cutoff = cutoff_of(name, n, true);
        for len in plan_set(name, n, cutoff, true, 64).into_keys() {
            out.entry(len).or_insert(cutoff);
        }
    }
    out
}

// A setup for the schedule only (Setup::schedule_work): no installed plan.
fn schedule_setup<'a>(name: &'a str, n: usize, m: &'a Machine, none: &'a BTreeMap<usize, Plan>) -> Setup<'a> {
    Setup {
        base: None,
        name,
        n,
        cutoff: cutoff_of(name, n, true),
        radix4: true,
        machine: m,
        plans: none,
        installed: BTreeMap::new(),
        adopted: BTreeMap::new(),
        roles: Roles::default(),
        store: std::sync::Mutex::new(Store::default()),
        lowmem: None,
        cap: cap(name),
        batch: BATCH,
    }
}

// The IVC proving work up to N hashes of the uncapped sweep profile and of
// its capped variants, when N is one of their runs.
fn sweep_schedules(n: usize, m: &Machine) -> serde_json::Value {
    let none = BTreeMap::new();
    let names = [
        "native-paired-bcgm-g20",
        "native-paired-bcgm-g20-cap8192",
        "native-paired-bcgm-g20-cap4096",
    ];
    if !runs(names[0]).contains(&n) {
        return json!(null);
    }
    names
        .iter()
        .map(|&name| (name.to_string(), schedule_setup(name, n, m, &none).schedule_work()))
        .collect::<serde_json::Map<_, _>>()
        .into()
}

// IVC17_VERIFY_SPLIT=R (R >= 1): R timed verifications of a saved
// presentation, each split into its parts (Split), as a JSON line.
fn split_runs() -> Option<usize> {
    std::env::var("IVC17_VERIFY_SPLIT").ok().map(|v| {
        let runs = v.parse::<usize>().expect("IVC17_VERIFY_SPLIT=R");
        assert!(runs >= 1, "IVC17_VERIFY_SPLIT=R needs R >= 1");
        runs
    })
}

fn heap_peak() -> serde_json::Value {
    #[cfg(feature = "heap")]
    return json!(ivc17_hashchain::heap::peak());
    #[cfg(not(feature = "heap"))]
    json!(null)
}

// --one-proof: the one-proof baseline of the IVC runs. The whole chain
// (0, N] from the zero seed as a single certificate under the profile's
// installed plan for spans of N hashes: the plan, statement and prover the
// IVC run uses for a span of that length. Setup::job proves it, the job of
// that span in the IVC run, polled to completion with no other job and no
// publication: prove_paced (cached) or, with --low-memory, the replayed
// prover. IVC17_SAVE_CERTIFICATE saves the presentation, the endpoint and
// then the certificate. With FILE, verify such a presentation instead.
fn one_proof(name: &str, n: usize, lowmem: Option<usize>, file: Option<&str>) {
    assert!(
        is_native(name) && endpoint_rounds(name).is_some() && !is_shared(name),
        "--one-proof needs a native fixed-endpoint profile without shared tests, not {name:?}"
    );
    let lengths = installed_lengths(name);
    let Some(&cutoff) = lengths.get(&n) else {
        panic!(
            "--one-proof: {name} installs no plan for a span of {n} hashes; its span lengths are {:?}",
            lengths.keys().collect::<Vec<_>>()
        );
    };
    let seed = [0; 32];
    let init = Instant::now();
    let m = native_circuit();
    let plans = BTreeMap::from([(n, terminal_plan(name, n, m.state_width()))]);
    let setup = Setup {
        base: None,
        name,
        n,
        cutoff,
        radix4: true,
        machine: &m,
        plans: &plans,
        installed: plans
            .iter()
            .map(|(&k, p)| (k, install(name, &m, p, lowmem, true)))
            .collect(),
        adopted: BTreeMap::new(),
        roles: Roles::default(),
        store: std::sync::Mutex::new(Store::default()),
        lowmem,
        cap: cap(name),
        batch: BATCH,
    };
    let setup_ms = ms(init);
    let span = Span {
        start: 0,
        level: n.ilog2() as usize,
    };
    assert!(span.len() == n && setup.proved(span));
    if let Some(path) = file {
        return verify_one_saved(&setup, seed, std::path::Path::new(path), setup_ms);
    }
    let native = Instant::now();
    let end = std::hint::black_box(replay(seed, n));
    let native_ms = ms(native);
    #[cfg(feature = "heap")]
    let (setup_heap, _) = (json!(ivc17_hashchain::heap::live()), ivc17_hashchain::heap::window());
    #[cfg(not(feature = "heap"))]
    let setup_heap = json!(null);
    let before = ivc17_hashchain::counters::instructions();
    let timer = Instant::now();
    let mut job = std::pin::pin!(setup.job(span, seed, end));
    let mut polls = 0;
    let certificate = loop {
        polls += 1;
        if let Poll::Ready(c) = job.as_mut().poll(&mut Context::from_waker(Waker::noop())) {
            break c;
        }
    };
    let prove_ms = ms(timer);
    let instructions = before
        .zip(ivc17_hashchain::counters::instructions())
        .map(|(a, b)| b - a);
    #[cfg(feature = "heap")]
    let prove_heap = json!(ivc17_hashchain::heap::window());
    #[cfg(not(feature = "heap"))]
    let prove_heap = json!(null);
    // As in the IVC run, the job is ready in the poll at its deadline.
    assert_eq!(polls, setup.delay(span));
    let mut public = setup.encode(end);
    public.extend_from_slice(&certificate);
    let check = Instant::now();
    setup.verify_one(seed, end, &public).unwrap();
    let self_verify_ms = ms(check);
    if let Some(path) = std::env::var_os("IVC17_SAVE_CERTIFICATE") {
        use std::io::Write;
        std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(path)
            .unwrap()
            .write_all(&public)
            .unwrap();
    }
    let plan = &plans[&n];
    let output = json!({
        "mode": "one-proof",
        "prover": if lowmem.is_some() { "low-memory" } else { "cached" },
        "stripes": lowmem, "profile": name, "system": "terminal_sha256",
        "n": n, "span": [0, n], "batch": null, "updates": 1,
        "workers": rayon::current_num_threads(),
        "sha256_backend": ivc17_hashchain::chain::backend(),
        "seed": hex(&seed), "digest": hex(&end),
        "plan": {"n": plan.n, "l": plan.l, "b": plan.b, "u": plan.u,
                 "switches": plan.layers.iter().map(|l| [l.expansion, l.radix, l.u]).collect::<Vec<_>>(),
                 "bytes": setup.installed[&n].certificate_bytes()},
        "cutoff": cutoff, "delay": setup.delay(span), "polls": polls,
        "setup_ms": setup_ms, "native_ms": native_ms, "prove_ms": prove_ms,
        "self_verify_ms": self_verify_ms, "prover_instructions": instructions,
        "certificate_bytes": certificate.len(), "public_bytes": public.len(),
        "presentation_sha256": hex(&hash(&public)), "certificate_sha256": hex(&hash(&certificate)),
        "setup_heap_bytes": setup_heap, "prove_heap_bytes": prove_heap, "peak_heap_bytes": heap_peak(),
        "peak_rss_bytes": ivc17_hashchain::counters::peak_rss_bytes(),
        "ivc_schedule": sweep_schedules(n, &m),
    });
    println!("{output}");
}

// --one-proof N --profile NAME FILE: verify a saved single-span
// presentation in this fresh process (setup above), as the wrapper does for
// final proofs; the expected endpoint is computed before the timer. With
// IVC17_VERIFY_SPLIT=R, R timed verifications. Then the negative checks.
fn verify_one_saved(setup: &Setup<'_>, seed: State, path: &std::path::Path, setup_ms: f64) {
    let n = setup.n;
    let read = Instant::now();
    let msg = std::fs::read(path).unwrap();
    let read_ms = ms(read);
    let endpoint = Instant::now();
    let y = replay(seed, n);
    let endpoint_ms = ms(endpoint);
    let times: Vec<f64> = (0..split_runs().unwrap_or(1))
        .map(|_| {
            let timer = Instant::now();
            setup.verify_one(seed, y, &msg).unwrap();
            ms(timer)
        })
        .collect();
    let negative = one_negative_checks(setup, seed, y, &msg);
    eprintln!(
        "Verified a single proof of {n} hashes in {:.2} ms. Passed {negative} negative checks.",
        times[0]
    );
    println!(
        "{}",
        json!({
            "mode": "one-proof-verify", "profile": setup.name, "n": n,
            "workers": rayon::current_num_threads(),
            "sha256_backend": ivc17_hashchain::chain::backend(),
            "public_bytes": msg.len(), "presentation_sha256": hex(&hash(&msg)),
            "setup_ms": setup_ms, "read_ms": read_ms, "endpoint_ms": endpoint_ms,
            "verify_ms": times[0], "verify_samples_ms": times, "negative_checks": negative,
            "peak_heap_bytes": heap_peak(), "peak_rss_bytes": ivc17_hashchain::counters::peak_rss_bytes(),
        })
    );
}

// Rejections of a single-span presentation: wrong seed, truncated and
// extended, claims of one hash fewer and one more with a matching header, a
// header that disagrees with the claim, one bit in the certificate's
// endpoint, root, middle and last byte, and its first proof-of-work nonce.
fn one_negative_checks(setup: &Setup<'_>, seed: State, y: State, msg: &[u8]) -> usize {
    let header = setup.header();
    let mut checks = 0;
    let mut reject = |seed: State, y: State, bad: &[u8]| {
        assert!(setup.verify_one(seed, y, bad).is_err());
        checks += 1;
    };
    let mut bad_seed = seed;
    bad_seed[0] ^= 1;
    reject(bad_seed, y, msg);
    reject(seed, y, &msg[..msg.len() - 1]);
    let mut longer = msg.to_vec();
    longer.push(0);
    reject(seed, y, &longer);
    for other in [replay(seed, setup.n - 1), replay(y, 1)] {
        let mut relabeled = msg.to_vec();
        relabeled[..header].copy_from_slice(&setup.encode(other));
        reject(seed, other, &relabeled);
    }
    let mut buf = msg.to_vec();
    buf[0] ^= 1;
    reject(seed, y, &buf);
    for at in [header, header + 32, (header + msg.len()) / 2, msg.len() - 1] {
        let mut buf = msg.to_vec();
        buf[at] ^= 1 << (at % 8);
        reject(seed, y, &buf);
    }
    if grind_bits(setup.name) > 0 {
        let Local::Cut(cut) = &setup.installed[&setup.n] else {
            unreachable!()
        };
        let (x, z) = (setup.live(&seed), setup.live(&y));
        let cert = &msg[header..];
        let marks = if version6(setup.name).is_some() {
            cut.nonce_offsets_at(0, &x, &z, cert)
        } else {
            cut.nonce_offsets(&x, &z, cert)
        }
        .unwrap();
        let mut buf = msg.to_vec();
        buf[header + marks[0] + 7] ^= 0x80;
        reject(seed, y, &buf);
    }
    checks
}

fn main() {
    let mut args: Vec<_> = std::env::args().skip(1).collect();
    // --low-memory [anywhere]: prove with the replayed prover (stripes from
    // IVC17_STRIPES, default 4; layer passes grouped as ReplayGroups::DEFAULT).
    // Proof bytes are those of the cached prover; verification is unchanged.
    let lowmem = match args.iter().position(|a| a == "--low-memory") {
        Some(i) => {
            args.remove(i);
            Some(
                std::env::var("IVC17_STRIPES")
                    .ok()
                    .map_or(4, |v| v.parse::<usize>().expect("IVC17_STRIPES")),
            )
        }
        None => None,
    };
    // --bounded [anywhere]: the bounded-step provers (cached or low-memory):
    // ticks weighted by measured cost and heavy kernels split into bounded
    // chunks, so that every update does about the same work. Same bytes.
    if let Some(i) = args.iter().position(|a| a == "--bounded") {
        args.remove(i);
        BOUNDED.store(true, std::sync::atomic::Ordering::Relaxed);
    }
    // --batch B [anywhere]: B hashes per publication instead of BATCH, the
    // last publication possibly partial.
    // For the radix-four profiles without shared tests or version 6
    // statements, whose jobs are polled once per hash whatever B is: B
    // changes only which presentations are built, published and checked,
    // and a presentation of the first h hashes is the same bytes for every
    // B that publishes one, the final presentation included.
    let batch = match args.iter().position(|a| a == "--batch") {
        Some(i) => {
            assert!(i + 1 < args.len(), "--batch B");
            args.remove(i);
            let batch = args.remove(i).parse::<usize>().expect("--batch B");
            assert!(batch >= 1, "--batch B needs B >= 1");
            batch
        }
        None => BATCH,
    };
    // --one-proof [anywhere]: one certificate of the whole chain (0, N]
    // with the profile's plan for spans of N hashes (one_proof); with FILE,
    // verify a saved one. Neither changes the IVC modes.
    let one = args.iter().position(|a| a == "--one-proof").map(|i| args.remove(i)).is_some();
    // --schedule [anywhere]: the IVC run's proving work up to N hashes in
    // the profile's schedule, as JSON (Setup::schedule_work). No proof.
    let schedule = args.iter().position(|a| a == "--schedule").map(|i| args.remove(i)).is_some();
    let name = if args.get(1).is_some_and(|a| a == "--profile") {
        args.remove(1);
        args.remove(1)
    } else {
        String::new()
    };
    let radix4 = !name.is_empty() || args.get(1).is_some_and(|arg| arg == "--radix4");
    if radix4 && name.is_empty() {
        args.remove(1);
    }
    // Version 6 profiles also accept --tamper DIR (saved presentations of
    // every publication, see IVC17_SAVE_ALL) and FILE T (verify a saved
    // presentation as publication T).
    let tamper_dir = if args.get(1).is_some_and(|a| a == "--tamper") {
        args.remove(1);
        Some(std::path::PathBuf::from(args.remove(1)))
    } else {
        None
    };
    // --check-all DIR: verify every saved publication DIR/P-N-T.bin in this
    // fresh process (with --features meter, also compare each one's oracle
    // queries with expected_calls).
    let check_dir = if args.get(1).is_some_and(|a| a == "--check-all") {
        args.remove(1);
        Some(std::path::PathBuf::from(args.remove(1)))
    } else {
        None
    };
    let publication = if args.len() == 3 {
        Some(args.pop().unwrap().parse::<usize>().unwrap())
    } else {
        None
    };
    assert!(
        args.len() == 1 || args.len() == 2,
        "background_sha256 N [--radix4 | --profile NAME [--batch B]] [verify_saved_file [T]], or \
         N --profile NAME --one-proof [--low-memory] [saved_file], or N --profile NAME --schedule"
    );
    let n = args[0].parse::<usize>().unwrap();
    // Every profile names one field. The cubic build (DEG = 3) runs only
    // test-cubic and native-joint-t128-cubic, the quartic build only the
    // others (profile_degree).
    assert!(
        profile_degree(&name) == ivc17::DEG,
        "profile {name:?} is not available in a build with extension degree {}",
        ivc17::DEG
    );
    if one || schedule {
        assert!(
            !name.is_empty() && tamper_dir.is_none() && check_dir.is_none() && publication.is_none(),
            "background_sha256 N --profile NAME (--one-proof [--low-memory] [saved_file] | --schedule)"
        );
    }
    if batch != BATCH {
        assert!(
            !name.is_empty()
                && !is_shared(&name)
                && version6(&name).is_none()
                && !one
                && !schedule
                && tamper_dir.is_none()
                && check_dir.is_none(),
            "--batch is for the IVC runs and final verification of the radix-four profiles \
             without shared tests or version 6 statements"
        );
    }
    if schedule {
        assert!(!one && args.len() == 1, "--schedule takes N --profile NAME");
        let m = native_circuit();
        let none = BTreeMap::new();
        println!("{}", schedule_setup(&name, n, &m, &none).schedule_work());
        return;
    }
    if one {
        assert!(
            !BOUNDED.load(std::sync::atomic::Ordering::Relaxed),
            "--one-proof runs one job without other work; --bounded only paces updates"
        );
        return one_proof(&name, n, lowmem, args.get(1).map(String::as_str));
    }
    let cutoff = cutoff_of(&name, n, radix4);
    let seed = [0; 32];
    let init = Instant::now();
    // The generic machine is needed only by these profiles; the others do
    // not build it (it is most of the setup heap of a native profile).
    let base = matches!(name.as_str(), "" | "retuned" | "four" | "four-big" | "eight")
        .then(|| machine().grouped(6));
    let lifted = match name.as_str() {
        "" | "retuned" => None,
        "four" | "four-big" => Some(base.as_ref().unwrap().sections(4)),
        "eight" => Some(base.as_ref().unwrap().sections(8)),
        "registers" => Some(registers(1)),
        "packed" | "endpoint" | "linear" | "small" | "paired" | "paired-small" | "paired-g20"
        | "paired-small-g20" | "paired-bcgm-g20" => Some(registers(4)),
        "thin" => Some(thin()),
        "native-endpoint"
        | "native-paired"
        | "native-paired-small"
        | "native-paired-g20"
        | "native-paired-small-g20"
        | "native-paired-bcgm-g20"
        | "native-paired-bcgm-g20-cap8192"
        | "native-paired-bcgm-g20-cap4096"
        | "native-t128"
        | "native-joint-t128"
        | "native-paired-joint-g21"
        | "test-cubic"
        | "native-joint-t128-cubic" => Some(native_circuit()),
        _ => panic!("unknown profile"),
    };
    let m = lifted.as_ref().unwrap_or_else(|| base.as_ref().unwrap());
    let plans = plan_set(&name, n, cutoff, radix4, m.state_width());
    // Shared-test profiles: roles of every job from the public schedule, and
    // the plan a certificate adopts from a larger partner.
    let shared_roles = if is_shared(&name) {
        roles(n, cutoff)
    } else {
        Roles::default()
    };
    let mut adopted_plans: BTreeMap<usize, Plan> = BTreeMap::new();
    for (s, cover) in &shared_roles.adopted {
        let lengths: Vec<_> = cover.iter().map(|c| c.len()).collect();
        let (l, b, u, chain) = joint_shape(&name, &lengths).expect("joint plan of an adopting cover");
        let plan = Plan {
            n: s.len(),
            g: m.state_width(),
            l,
            b,
            u,
            layers: switches(&chain),
        };
        if let Some(old) = adopted_plans.insert(s.len(), plan.clone()) {
            assert_eq!(format!("{old:?}"), format!("{plan:?}"), "one adopted plan per length");
        }
    }
    let setup = Setup {
        n,
        cutoff,
        radix4,
        machine: m,
        base: base.as_ref(),
        name: &name,
        plans: &plans,
        adopted: adopted_plans
            .iter()
            .map(|(&k, p)| {
                let (rule, bits) = version6(&name).unwrap();
                (
                    k,
                    Local::Cut(replayable(Cut::version6(m, p, 64, bits, rule, 15).with_cache(), lowmem)),
                )
            })
            .collect(),
        roles: shared_roles,
        store: std::sync::Mutex::new(Store::default()),
        lowmem,
        cap: cap(&name),
        batch,
        installed: plans
            .iter()
            .map(|(&k, p)| (k, install(&name, m, p, lowmem, lifted.is_some())))
            .collect(),
    };
    if let Some(last) = horizon(&name, cutoff) {
        // The run must lie inside the profile's priced horizon.
        assert!(n <= last, "{n} hashes are beyond the priced horizon {last} of {name}");
    }
    if is_shared(&name) {
        // Every published cover of two or more certificates has a joint
        // plan, and all its members use the common code and draw count.
        for t in 1..=setup.updates() {
            let certs: Vec<Span> = setup
                .cover(setup.tick(t))
                .into_iter()
                .filter(|&s| setup.proved(s))
                .collect();
            if certs.len() >= 2 {
                let plan = setup.joint_plan(&certs).expect("joint plan");
                for &c in &certs {
                    let a = setup.cut_of(c).plan();
                    assert_eq!((a.l, a.b, a.u), (plan.l, plan.b, plan.u));
                }
            }
        }
    }
    let setup_ms = ms(init);
    if let Some(dir) = tamper_dir {
        assert!(version6(&name).is_some(), "tamper cases are for the version 6 profiles");
        let timer = Instant::now();
        let cases = tamper(&setup, seed, &dir);
        println!("Rejected {cases} tamper cases at {n} in {:.1} s.", ms(timer) / 1000.0);
        return;
    }
    if let Some(dir) = check_dir {
        assert!(version6(&name).is_some());
        let mut times = vec![];
        let mut total = 0usize;
        for t in 1..=setup.updates() {
            let proof = std::fs::read(dir.join(format!("{name}-{n}-{t}.bin"))).unwrap();
            let y = replay(seed, setup.hashes(t));
            #[cfg(feature = "meter")]
            ivc17::meter::reset();
            let timer = Instant::now();
            setup.verify(seed, t, y, &proof).unwrap();
            times.push(ms(timer));
            total += proof.len();
            #[cfg(feature = "meter")]
            {
                let calls = ivc17::meter::reset()[0];
                println!("publication {t}: {} B, {calls} protocol queries", proof.len());
                assert_eq!(Some(calls), expected_calls(&name, n, t), "publication {t}");
            }
        }
        let worst = times.iter().cloned().fold(0.0, f64::max);
        println!(
            "Verified all {} saved publications at {n} ({total} B in all) in this process; slowest {worst:.2} ms.",
            setup.updates()
        );
        return;
    }
    if let Some(t) = publication {
        assert!(version6(&name).is_some() && args.len() == 2);
        let proof = std::fs::read(&args[1]).unwrap();
        let y = replay(seed, setup.hashes(t));
        #[cfg(feature = "meter")]
        ivc17::meter::reset();
        let timer = Instant::now();
        setup.verify(seed, t, y, &proof).unwrap();
        let elapsed = ms(timer);
        #[cfg(feature = "meter")]
        {
            let calls = ivc17::meter::reset()[0];
            println!("{calls} protocol queries for publication {t}.");
            assert_eq!(Some(calls), expected_calls(&name, n, t));
        }
        println!("Verified saved presentation {t} at {n} in {elapsed:.2} ms.");
        return;
    }
    if args.len() == 2 {
        // IVC17_VERIFY_SPLIT=R: R timed verifications (the first is the one
        // printed below), each split into direct replay, certificate checks
        // and framing (Split), then one more line of JSON. Unset, the
        // verifier takes no extra timestamps and the output is unchanged.
        let split_runs = split_runs();
        let read = Instant::now();
        let proof = std::fs::read(&args[1]).unwrap();
        let read_ms = ms(read);
        let endpoint = Instant::now();
        let y = replay(seed, n);
        let endpoint_ms = ms(endpoint);
        #[cfg(feature = "meter")]
        ivc17::meter::reset();
        let mut first = Split::default();
        let split = if split_runs.is_some() { Some(&mut first) } else { None };
        let timer = Instant::now();
        setup.verify_split(seed, setup.updates(), y, &proof, split).unwrap();
        let elapsed = ms(timer);
        #[cfg(feature = "meter")]
        {
            // Compare the real framed hash count, including the statement
            // initialization, against counts from independent Python
            // calculators (sweep_calls and the table below).
            let calls = ivc17::meter::reset()[0];
            // The sweep's other lengths and the capped profiles: final
            // presentation calls from sweep_calls.
            if let Some(expected) = sweep_calls(&name, n) {
                println!("{calls} protocol queries for a complete verification.");
                assert_eq!(calls, expected);
            }
            let both = match (name.as_str(), radix4) {
                _ if sweep_calls(&name, n).is_some() => [calls, calls],
                ("", false) => [161_615, 376_416],
                ("", true) => [372_904, 202_989],
                ("retuned", true) => [392_900, 209_619],
                ("four", true) => [129_545, 75_399],
                ("four-big", true) => [129_545, 75_771],
                ("eight", true) => [81_064, 49_872],
                ("registers", true) => [34_864, 25_482],
                ("packed", true) => [36_327, 24_534],
                ("endpoint", true) => [36044, 20991],
                ("linear", true) => [34935, 17208],
                ("thin", true) => [96524, 54771],
                ("small", true) => [99072, 52275],
                ("paired", true) => [20123, 11795],
                ("paired-small", true) => [59250, 35434],
                // With grinding: one call per ground point.
                ("paired-g20", true) => [18652, 11149],
                ("paired-small-g20", true) => [18652, 10645],
                ("paired-bcgm-g20", true) => [18692, 10745],
                ("native-endpoint", true) => [29471, 17562],
                ("native-paired", true) => [16265, 9467],
                ("native-paired-small", true) => [55392, 33106],
                // Native ground profiles: the twin's opening and nonces.
                ("native-paired-g20", true) => [14794, 8821],
                ("native-paired-small-g20", true) => [14794, 8317],
                ("native-paired-bcgm-g20", true) => [14834, 8417],
                // Version 6 profiles: the last publications of expected_calls.
                ("native-t128", true) => [10950, 5588],
                ("native-joint-t128", true) => [7308, 4325],
                ("native-paired-joint-g21", true) => [9701, 6492],
                ("native-joint-t128-cubic", true) => [7349, 4532],
                // The extension degree changes bytes, not oracle calls.
                ("test-cubic", true) => [14834, 8417],
                _ => unreachable!(),
            };
            if sweep_calls(&name, n).is_none() {
                println!("{calls} protocol queries for a complete verification.");
                assert_eq!(calls, both[usize::from(n == 16384)]);
            }
        }
        // The other R - 1 split verifications, before the negative checks.
        let samples = split_runs.map(|runs| {
            let mut samples = vec![(elapsed, first)];
            for _ in 1..runs {
                let mut split = Split::default();
                let timer = Instant::now();
                setup.verify_split(seed, setup.updates(), y, &proof, Some(&mut split)).unwrap();
                samples.push((ms(timer), split));
            }
            samples
        });
        let tests = negative_checks(&setup, seed, setup.updates(), y, &proof);
        println!("Verified saved presentation at {n} in {elapsed:.2} ms. Passed {tests} negative checks.");
        if let Some(samples) = samples {
            let t = setup.updates();
            let cover: Vec<_> = setup
                .cover(setup.tick(t))
                .into_iter()
                .map(|s| json!([setup.count(s.start), setup.count(s.end()) - setup.count(s.start), setup.proved(s)]))
                .collect();
            let (_, ref split) = samples[0];
            println!(
                "{}",
                json!({
                    "mode": "verify-split", "profile": name, "n": n, "t": t,
                    "workers": rayon::current_num_threads(),
                    "sha256_backend": ivc17_hashchain::chain::backend(),
                    "public_bytes": proof.len(), "presentation_sha256": hex(&hash(&proof)),
                    "setup_ms": setup_ms, "read_ms": read_ms, "endpoint_ms": endpoint_ms,
                    "cover": cover, "certificates": split.certificates,
                    "replay_hashes": split.replayed.iter().map(|&(_, k)| k).sum::<usize>(),
                    "replayed": split.replayed,
                    "samples": samples.iter().map(|(total, s)| json!({
                        "total_ms": total, "replay_ms": s.replay_ms, "check_ms": s.check_ms,
                        "framing_ms": total - s.replay_ms - s.check_ms,
                    })).collect::<Vec<_>>(),
                    "negative_checks": tests, "peak_heap_bytes": heap_peak(),
                    "peak_rss_bytes": ivc17_hashchain::counters::peak_rss_bytes(),
                    // From the start of setup to this output, for a harness
                    // that subtracts it from the process's wall time.
                    "in_process_ms": ms(init),
                })
            );
        }
        return;
    }
    let mut cp = Checkpoint::new(seed);
    let mut steps = Vec::new();
    let mut raw = seed;
    let mut trajectory = Sha256::new();
    // SHA-256 of all publications in order, as scripts/run.py recomputes it
    // from the files of IVC17_SAVE_ALL (publications_sha256 of
    // checks/expected.json).
    let mut every = Sha256::new();
    let mut prove_ms = 0.;
    let mut prover_instructions = Some(0u64);
    let mut verify_ms = 0.;
    let mut public = vec![];
    #[cfg(feature = "meter")]
    let mut prover_calls = 0;
    // Live heap once the profile is set up (machine, plans, installed
    // statements), before the first update.
    #[cfg(feature = "heap")]
    let setup_heap = json!(ivc17_hashchain::heap::live());
    #[cfg(not(feature = "heap"))]
    let setup_heap = json!(null);
    for t in 1..=setup.updates() {
        #[cfg(feature = "heap")]
        let _ = ivc17_hashchain::heap::window();
        let start = Instant::now();
        #[cfg(feature = "meter")]
        ivc17::meter::reset();
        // Instructions retired by the whole process during this update's
        // proving (macOS only; null elsewhere): work independent of load.
        let before = ivc17_hashchain::counters::instructions();
        let (state, msg, advanced) = cp.step(&setup, t);
        let work = before.zip(ivc17_hashchain::counters::instructions()).map(|(a, b)| b - a);
        prover_instructions = prover_instructions.zip(work).map(|(a, b)| a + b);
        // Peak live heap of this update's proving (the window restarts just
        // before cp.step).
        #[cfg(feature = "heap")]
        let step_heap = json!(ivc17_hashchain::heap::window());
        #[cfg(not(feature = "heap"))]
        let step_heap = json!(null);
        #[cfg(feature = "meter")]
        {
            prover_calls += ivc17::meter::reset()[0];
        }
        public = std::hint::black_box(msg);
        every.update(&public);
        let step_ms = ms(start);
        prove_ms += step_ms;
        let hashes = setup.hashes(t);
        for _ in setup.hashes(t - 1)..hashes {
            raw = Sha256::digest(raw).into();
            trajectory.update(raw);
        }
        assert_eq!(state, raw);
        #[cfg(feature = "meter")]
        ivc17::meter::reset();
        let start = Instant::now();
        setup.verify(seed, t, raw, &public).unwrap();
        verify_ms = ms(start);
        // Metered verifier queries of this publication, compared with the
        // independent calculator's counts (expected_calls) for the version 6
        // profiles.
        #[cfg(feature = "meter")]
        let verify_calls = {
            let calls = ivc17::meter::reset()[0];
            if let Some(expected) = expected_calls(&name, n, t) {
                assert_eq!(calls, expected, "verifier queries at publication {t}");
            }
            calls
        };
        #[cfg(not(feature = "meter"))]
        let verify_calls = ();
        let jobs: Vec<_> = pending(cp.t)
            .into_iter()
            .filter(|&s| setup.proved(s) && cp.t < setup.deadline(s))
            .collect();
        assert_eq!(jobs.len(), cp.jobs.len());
        assert!(jobs.iter().all(|s| cp.jobs.contains_key(s)));
        let pending: Vec<_> = jobs
            .iter()
            .map(|&s| [s.start, s.len(), cp.t - s.end(), setup.delay(s)])
            .collect();
        let certs: Vec<_> = setup
            .cover(cp.t)
            .into_iter()
            .filter(|&s| setup.proved(s))
            .flat_map(|s| parts(s, radix4))
            .collect();
        let replay = hashes - certs.iter().sum::<usize>();
        let buffers = cp.ready.values().map(Vec::capacity).sum::<usize>();
        if t == 1 || t % 4 == 0 || t == setup.updates() {
            eprintln!("{hashes} of {n}, step {step_ms:.2} ms, proved {:.2} s, checked {verify_ms:.2} ms, {} certs, {replay} replay, {pending:?}",prove_ms/1000.,certs.len());
        }
        if let Some(dir) = std::env::var_os("IVC17_SAVE_ALL") {
            let path = std::path::Path::new(&dir).join(format!("{name}-{n}-{t}.bin"));
            std::fs::write(path, &public).unwrap();
        }
        let mut step = json!({
            "t": t, "hashes": hashes, "digest": hex(&raw),
            "prove_ms": step_ms, "verify_ms": verify_ms,
            "public_bytes": public.len(), "certs": certs, "replay": replay,
            "pending": pending, "advanced": advanced, "ready_buffers": buffers,
            "heap": step_heap, "instructions": work
        });
        if version6(&name).is_some() {
            // Interval starts of the presented certificates, and with the
            // meter the verifier's oracle queries.
            let starts: Vec<_> = setup
                .cover(cp.t)
                .into_iter()
                .filter(|&s| setup.proved(s))
                .map(|s| s.start)
                .collect();
            step["starts"] = json!(starts);
            #[cfg(feature = "meter")]
            {
                step["verify_calls"] = json!(verify_calls);
            }
        }
        let _ = verify_calls;
        steps.push(step);
    }
    // Nonce attempts depend on the seed, so ground profiles only print.
    #[cfg(feature = "meter")]
    if n == 16384 && radix4 && grind_bits(&name) > 0 {
        eprintln!("{prover_calls} protocol queries across the three completed proofs, with nonce attempts.");
    }
    // Three jobs finish by this horizon. In the paired schedule, the
    // second proves twice as many hashes. The two new jobs have not run.
    #[cfg(feature = "meter")]
    if n == 16384 && radix4 && grind_bits(&name) == 0 {
        let child = match name.as_str() {
            "" => 337_825,
            "retuned" => 2_172_378,
            "four" => 5_531_416,
            "four-big" => 13_789_381,
            "eight" => 15_222_577,
            "registers" => 15_214_447,
            "packed" => 7_350_426,
            "endpoint" => 7079357,
            "linear" | "paired" => 13764113,
            "thin" => 13777180,
            "small" | "paired-small" => 27538959,
            "native-endpoint" => 7078214,
            "native-paired" => 13762970,
            "native-paired-small" => 27537816,
            _ => unreachable!(),
        };
        eprintln!("{prover_calls} protocol queries across the three completed proofs.");
        let second = match name.as_str() {
            "paired" => 27526733,
            "paired-small" => 25704039,
            "native-paired" => 27525548,
            "native-paired-small" => 25702854,
            _ => child,
        };
        assert_eq!(prover_calls, 2 * child + second);
    }
    let native = Instant::now();
    let native_digest = std::hint::black_box(replay(seed, n));
    let native_ms = ms(native);
    assert_eq!(native_digest, raw);
    // Use three final checks from resident bytes, as for compressed Nova.
    let mut checks = vec![verify_ms];
    for _ in 0..2 {
        let timer = Instant::now();
        setup.verify(seed, setup.updates(), raw, &public).unwrap();
        checks.push(ms(timer));
    }
    let negative = negative_checks(&setup, seed, setup.updates(), raw, &public);
    if let Some(path) = std::env::var_os("IVC17_SAVE_CERTIFICATE") {
        use std::io::Write;
        std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(path)
            .unwrap()
            .write_all(&public)
            .unwrap();
    }
    let shapes: Vec<_> = plans
        .values()
        .map(|a| json!({"n":a.n,"l":a.l,"b":a.b,"u":a.u,"switches":a.layers.iter().map(|l|[l.expansion,l.radix,l.u]).collect::<Vec<_>>(),"bytes":setup.installed[&a.n].certificate_bytes()}))
        .collect();
    let shared_info = if is_shared(&name) {
        let adopted: Vec<_> = setup
            .roles
            .adopted
            .keys()
            .map(|s| {
                let c = setup.cut_of(*s);
                let a = c.plan();
                json!({"start": s.start, "n": a.n, "l": a.l, "b": a.b, "u": a.u,
                       "switches": a.layers.iter().map(|l| [l.expansion, l.radix, l.u]).collect::<Vec<_>>(),
                       "front_bytes": c.front_bytes()})
            })
            .collect();
        let arrivals: Vec<_> = setup
            .roles
            .arrival
            .iter()
            .map(|(s, cover)| json!({"start": s.start, "n": s.len(), "ready": setup.deadline(*s),
                                     "cover": cover.iter().map(|c| [c.start, c.len()]).collect::<Vec<_>>()}))
            .collect();
        let fronts: Vec<_> = plans
            .values()
            .map(|a| json!([a.n, setup.cut_of(Span { start: 0, level: a.n.ilog2() as usize }).front_bytes()]))
            .collect();
        let joint_ms: Vec<_> = setup
            .store
            .lock()
            .unwrap()
            .joint_ms
            .iter()
            .map(|(cover, t)| json!({"cover": cover.iter().map(|c| [c.start, c.len()]).collect::<Vec<_>>(), "ms": t}))
            .collect();
        json!({"adopted": adopted, "arrivals": arrivals, "front_bytes": fronts,
               "peak_kept_bytes": setup.store.lock().unwrap().peak_kept, "joint_ms": joint_ms})
    } else {
        json!(null)
    };
    #[cfg(feature = "heap")]
    let heap = json!(ivc17_hashchain::heap::peak());
    #[cfg(not(feature = "heap"))]
    let heap = json!(null);
    let mut output = json!({
            "prover": if lowmem.is_some() { "low-memory" } else { "cached" },
            "bounded": BOUNDED.load(std::sync::atomic::Ordering::Relaxed),
            "stripes": lowmem, "peak_heap_bytes": heap, "setup_heap_bytes": setup_heap,
            "profile":name,"system": if endpoint_rounds(&name).is_some(){"terminal_sha256"}else if !name.is_empty(){"cut_sha256"}else if radix4 {"radix4_sha256"} else {"background_sha256"}, "n": n, "batch": setup.batch,
            "workers": rayon::current_num_threads(), "seed": hex(&seed), "digest": hex(&raw),
            "chain_hash": hex(&trajectory.finalize()), "widths": m.widths(),
            "descriptor_words": m.descriptor_words(), "plans": shapes, "cutoff": cutoff,
            "cap": cap(&name), "publications_sha256": hex(&every.finalize()),
            "prover_instructions": prover_instructions,
            "updates": setup.updates(), "setup_ms": setup_ms, "native_ms": native_ms,
            "prove_ms": prove_ms, "verify_ms": verify_ms, "public_bytes": public.len(),
            "presentation_sha256": hex(&hash(&public)), "final_checks_ms": checks,
            "negative_checks": negative, "steps": steps
        });
    if is_shared(&name) {
        output["shared"] = shared_info;
    }
    println!("{output}");
}

#[cfg(test)]
mod tests {
    // Run with cargo test --release --offline --locked --bin background_sha256.
    use super::*;
    use std::panic::{catch_unwind, AssertUnwindSafe};

    // Byte sizes from a Python calculator: every plan of the sweep, and per
    // configuration (profile, N) the final presentation, the sum of all
    // publications and the largest number of replayed hashes.
    const PLAN_BYTES: [(usize, usize); 13] = [
        (64, 113871),
        (128, 125591),
        (256, 148575),
        (512, 194087),
        (1024, 284655),
        (2048, 118205),
        (4096, 129027),
        (8192, 155116),
        (16384, 255292),
        (32768, 212241),
        (65536, 273161),
        (131072, 368031),
        (262144, 558133),
    ];
    const SWEEP: [(&str, usize, usize, usize, usize); 15] = [
        ("native-paired-bcgm-g20", 1284, 627668, 5080149, 88),
        ("native-paired-bcgm-g20", 1024, 342694, 1862237, 344),
        ("native-paired-bcgm-g20", 4096, 402892, 6447072, 1500),
        ("native-paired-bcgm-g20", 16384, 284175, 17622114, 6108),
        ("native-paired-bcgm-g20-cap8192", 16384, 284175, 17622114, 6108),
        ("native-paired-bcgm-g20-cap4096", 16384, 387113, 24004270, 6108),
        ("native-paired-bcgm-g20", 65536, 751708, 260100375, 6140),
        ("native-paired-bcgm-g20-cap8192", 65536, 1214871, 374501636, 6140),
        ("native-paired-bcgm-g20-cap4096", 65536, 1935437, 596641840, 6140),
        ("native-paired-bcgm-g20", 262144, 1392900, 2171492015, 6140),
        ("native-paired-bcgm-g20-cap8192", 262144, 4937655, 6375951241, 6140),
        ("native-paired-bcgm-g20-cap4096", 262144, 8128733, 10496559381, 6140),
        // 2^20, the capped profiles only (cutoff_of), from the same
        // calculator. The cap8192 row is also what both AWS runs at 2^20
        // published, cached and low-memory (in results/followup/runs:
        // ivc-followup-20261222d/l20-ours-cached-2p20 and
        // ivc-followup-20261222e/l20-ours-lowmem-2p20).
        ("native-paired-bcgm-g20-cap8192", 1048576, 19828791, 103569046129, 6140),
        ("native-paired-bcgm-g20-cap4096", 1048576, 32901917, 171852041987, 6140),
        // Below 2^14 the cap changes nothing.
        ("native-paired-bcgm-g20-cap8192", 4096, 402892, 6447072, 1500),
    ];

    fn setup_for<'a>(
        m: &'a Machine,
        plans: &'a BTreeMap<usize, Plan>,
        name: &'a str,
        n: usize,
        cutoff: usize,
        cap: Option<usize>,
        lowmem: Option<usize>,
        bits: u32,
        batch: usize,
    ) -> Setup<'a> {
        setup_with(m, plans, name, n, cutoff, cap, lowmem, bits, batch, false)
    }

    #[allow(clippy::too_many_arguments)]
    fn setup_with<'a>(
        m: &'a Machine,
        plans: &'a BTreeMap<usize, Plan>,
        name: &'a str,
        n: usize,
        cutoff: usize,
        cap: Option<usize>,
        lowmem: Option<usize>,
        bits: u32,
        batch: usize,
        bounded: bool,
    ) -> Setup<'a> {
        Setup {
            base: None,
            name,
            n,
            cutoff,
            radix4: true,
            machine: m,
            plans,
            installed: plans
                .iter()
                .map(|(&k, p)| {
                    let cut = Cut::grinding_nibbles(m, p, 64, bits).with_cache();
                    let cut = if bounded { cut.with_bounded() } else { cut };
                    (k, Local::Cut(replayable(cut, lowmem)))
                })
                .collect(),
            adopted: BTreeMap::new(),
            roles: Roles::default(),
            store: std::sync::Mutex::new(Store::default()),
            lowmem,
            cap,
            batch,
        }
    }

    // The installed plans, bytes, covers and replays of every configuration
    // of the sweep agree with the independent Python calculator (PLAN_BYTES
    // and SWEEP).
    #[test]
    fn sweep_plans_and_presentations_match_the_calculator() {
        let m = native_circuit();
        let bytes: BTreeMap<usize, usize> = PLAN_BYTES.into_iter().collect();
        for (name, n, last, total, most) in SWEEP {
            let cutoff = cutoff_of(name, n, true);
            assert_eq!(cutoff, if n == 1284 { 64 } else { (n / 4).min(4096) });
            let plans = plan_set(name, n, cutoff, true, 2048);
            let longest = cap(name).map_or(n, |k| k.min(n));
            let lengths: Vec<usize> = std::iter::successors(Some(cutoff), |&l| Some(2 * l))
                .take_while(|&l| l <= longest)
                .collect();
            assert_eq!(plans.keys().copied().collect::<Vec<_>>(), lengths, "{name} {n}");
            let setup = setup_for(&m, &plans, name, n, cutoff, cap(name), None, 20, BATCH);
            for (&k, local) in &setup.installed {
                assert_eq!(local.certificate_bytes(), bytes[&k], "plan {k}");
            }
            let mut sum = 0;
            let mut replayed = 0;
            for t in 1..=setup.updates() {
                let pieces = setup.cover(setup.tick(t));
                let size = 32
                    + pieces
                        .iter()
                        .filter(|&&s| setup.proved(s))
                        .map(|&s| setup.bytes(s))
                        .sum::<usize>();
                let replay: usize = pieces.iter().filter(|&&s| !setup.proved(s)).map(|s| s.len()).sum();
                assert!(pieces.iter().all(|s| s.len() <= longest));
                assert!(replay < 3 * cutoff / 2);
                replayed = replayed.max(replay);
                sum += size;
                if t == setup.updates() {
                    assert_eq!(size, last, "{name} {n}");
                }
            }
            assert_eq!((sum, replayed), (total, most), "{name} {n}");
        }
    }

    // The metered verifier of a saved presentation (main, cargo feature
    // "meter") checks its count against sweep_calls for every sweep profile
    // but the installed native-paired-bcgm-g20 at 1,284 and 16,384 hashes,
    // and has no other count for a capped profile (unreachable!). So every
    // run these profiles accept, 2^20 for the capped ones included, has an
    // entry. From 2^14 on, a capped final presentation holds certificates
    // of 4,096 and 8,192 rows only, and its calls are theirs added up: 4,007
    // and 4,410 (12,021 = 3 x 4,007 is the entry of cap 4,096 at 2^14,
    // 8,417 = 4,410 + 4,007 that of cap 8,192).
    #[test]
    fn sweep_calls_price_every_supported_run() {
        let m = native_circuit();
        let none = BTreeMap::new();
        let per: BTreeMap<usize, usize> = BTreeMap::from([(4096, 4007), (8192, 4410)]);
        for name in [
            "native-paired-bcgm-g20",
            "native-paired-bcgm-g20-cap8192",
            "native-paired-bcgm-g20-cap4096",
        ] {
            let capped = cap(name).is_some();
            for n in runs(name).into_iter().chain(capped.then_some(1048576)) {
                let calls = sweep_calls(name, n);
                if !capped && matches!(n, 1284 | 16384) {
                    assert_eq!(calls, None, "{name} {n} keeps the installed count");
                    continue;
                }
                assert!(
                    calls.is_some(),
                    "{name} {n}: no count for the metered verifier"
                );
                if capped && n >= 16384 {
                    let setup = schedule_setup(name, n, &m, &none);
                    let last = setup.cover(setup.tick(setup.updates()));
                    let sum: usize = last
                        .into_iter()
                        .filter(|&s| setup.proved(s))
                        .map(|s| per[&s.len()])
                        .sum();
                    assert_eq!(calls, Some(sum), "{name} {n}");
                }
            }
        }
    }

    // Plans of a few rows on the installed native circuit. They give valid
    // statements, transcripts and proofs, with no security claim (u = 7).
    fn tiny(n: usize) -> Plan {
        Plan {
            n,
            g: 2048,
            l: 4096,
            b: 4,
            u: 7,
            layers: vec![Switch {
                expansion: 4,
                radix: 4,
                u: 5,
            }],
        }
    }

    fn publish(setup: &Setup<'_>) -> Vec<Vec<u8>> {
        let seed = [0; 32];
        let mut cp = Checkpoint::new(seed);
        (1..=setup.updates())
            .map(|t| {
                let (state, msg, _) = cp.step(setup, t);
                assert_eq!(state, replay(seed, setup.hashes(t)));
                setup.verify(seed, t, state, &msg).unwrap();
                msg
            })
            .collect()
    }

    // Every change must give an error, never an acceptance or a panic.
    fn tampered(setup: &Setup<'_>, t: usize, msg: &[u8], earlier: &[Vec<u8>]) -> usize {
        let seed = [0u8; 32];
        let y = replay(seed, setup.hashes(t));
        let mut cases = 0;
        let mut reject = |seed: State, t: usize, y: State, bad: &[u8], what: &str| {
            let r = catch_unwind(AssertUnwindSafe(|| setup.verify(seed, t, y, bad)));
            assert!(matches!(r, Ok(Err(_))), "{what} accepted or panicked at publication {t}");
            cases += 1;
        };
        let certs: Vec<Span> =
            setup.cover(setup.tick(t)).into_iter().filter(|&s| setup.proved(s)).collect();
        let mut regions = vec![(0, 32)];
        for &s in &certs {
            let (at, len) = *regions.last().unwrap();
            regions.push((at + len, setup.bytes(s)));
        }
        let (at, len) = *regions.last().unwrap();
        assert_eq!(at + len, msg.len());
        // A flipped bit at the start, middle and end of the state, of the
        // first and of the last certificate, and inside every certificate.
        let last = regions.len() - 1;
        for (k, &(at, len)) in regions.iter().enumerate() {
            let picks = if k <= 1 || k == last {
                vec![at, at + len / 2, at + len - 1]
            } else {
                vec![at + (k * 7919) % len]
            };
            for i in picks {
                let mut bad = msg.to_vec();
                bad[i] ^= 1 << (i % 8);
                reject(seed, t, y, &bad, "bit flip");
            }
        }
        reject(seed, t, y, &msg[..msg.len() - 1], "truncated");
        let mut longer = msg.to_vec();
        longer.push(0);
        reject(seed, t, y, &longer, "extended");
        let mut bad_seed = seed;
        bad_seed[7] ^= 4;
        reject(bad_seed, t, y, msg, "wrong seed");
        let mut wrong = y;
        wrong[3] ^= 0x20;
        let mut relabeled = msg.to_vec();
        relabeled[..32].copy_from_slice(&wrong);
        reject(seed, t, wrong, &relabeled, "wrong state");
        for other in [t - 1, t + 1] {
            if (1..=setup.updates()).contains(&other) && setup.hashes(other) != setup.hashes(t) {
                reject(seed, other, y, msg, "wrong publication");
            }
        }
        // Two adjacent certificates of the same length exchanged (the first
        // and the last such pair), and the first and last certificates each
        // replaced by a same-length one from an earlier publication.
        let pairs: Vec<usize> = (0..certs.len().saturating_sub(1))
            .filter(|&i| certs[i].len() == certs[i + 1].len())
            .collect();
        for i in [pairs.first(), pairs.last()].into_iter().flatten().copied().collect::<BTreeSet<_>>() {
            let ((a, l), (b, _)) = (regions[i + 1], regions[i + 2]);
            let mut bad = msg.to_vec();
            bad[a..a + l].copy_from_slice(&msg[b..b + l]);
            bad[b..b + l].copy_from_slice(&msg[a..a + l]);
            reject(seed, t, y, &bad, "swapped certificates");
        }
        for i in [0, certs.len().saturating_sub(1)].into_iter().collect::<BTreeSet<_>>() {
            if certs.is_empty() {
                break;
            }
            let (a, l) = regions[i + 1];
            if let Some(old) = earlier.iter().rev().find(|old| {
                old.len() >= 32 + l && old[32..32 + l] != msg[a..a + l] && old.len() > 32
            }) {
                let mut bad = msg.to_vec();
                bad[a..a + l].copy_from_slice(&old[32..32 + l]);
                if bad != msg {
                    reject(seed, t, y, &bad, "foreign certificate");
                }
            }
        }
        cases
    }

    // The schedules end to end at small sizes, with real certificates of a
    // few rows: one publication per hash for 200 hashes and cutoff 8, the
    // uncapped schedule and caps of 16 rows (a pair length, like 8,192) and
    // of 8 rows (the cutoff itself, like 4,096). Both provers give the same
    // bytes, the verifier accepts every publication and rejects every
    // tampered one, and no publication has a certificate above the cap.
    #[test]
    fn small_schedules_end_to_end() {
        let m = native_circuit();
        let (n, cutoff, batch) = (200, 8, 1);
        // The names only select the capped verifier code (cap: Some(_)) and
        // the eighth negative check; the caps themselves are the fields.
        for (name, cap) in [
            ("native-paired-bcgm-g20", None),
            ("native-paired-bcgm-g20-cap8192", Some(16)),
            ("native-paired-bcgm-g20-cap4096", Some(8)),
        ] {
            let longest = cap.map_or(n, |k: usize| k.min(n));
            let plans: BTreeMap<usize, Plan> = std::iter::successors(Some(cutoff), |&l| Some(2 * l))
                .take_while(|&l| l <= longest)
                .map(|l| (l, tiny(l)))
                .collect();
            let setup = setup_for(&m, &plans, name, n, cutoff, cap, None, 3, batch);
            let pubs = publish(&setup);
            let lowmem = setup_for(&m, &plans, name, n, cutoff, cap, Some(4), 3, batch);
            assert!(publish(&lowmem) == pubs, "{name}: the two provers differ");
            // The bounded-step provers (--bounded): the same publications,
            // and every job's ticks are its cost model's (asserted inside).
            for lowmem in [None, Some(4)] {
                let bounded = setup_with(&m, &plans, name, n, cutoff, cap, lowmem, 3, batch, true);
                assert!(publish(&bounded) == pubs, "{name}: the bounded prover differs ({lowmem:?})");
            }
            let mut most = 0;
            let mut cases = 0;
            for (i, msg) in pubs.iter().enumerate() {
                let t = i + 1;
                let pieces = setup.cover(setup.tick(t));
                assert!(pieces.iter().all(|s| s.len() <= longest));
                let certs = pieces.iter().filter(|&&s| setup.proved(s)).count();
                most = most.max(certs);
                if t % 9 == 0 || t == pubs.len() || certs > 0 && t > 150 && t % 3 == 0 {
                    cases += tampered(&setup, t, msg, &pubs[..i]);
                }
            }
            let y = replay([0; 32], n);
            let negative = negative_checks(&setup, [0; 32], setup.updates(), y, pubs.last().unwrap());
            assert_eq!(negative, 9);
            match cap {
                // Twelve ready 16-row spans by 200 (the 13th is ready at 212),
                // plus at most one 8-row span of the tail.
                Some(16) => assert_eq!(most, 12),
                // Twenty-four 8-row spans ready by 200.
                Some(8) => assert_eq!(most, 24),
                _ => assert!(most <= 8),
            }
            assert!(cases > 300, "{name}: {cases} tamper cases");
        }
    }

    // --batch on the small schedules above: with B hashes per publication
    // (the last possibly partial), every publication is byte for byte the
    // one of the same prefix at B = 1, so cadences agree wherever both
    // publish, and on the final presentation, which passes the driver's
    // negative checks. The proving schedule is the same for every B.
    #[test]
    fn cadences_publish_the_same_prefixes() {
        let m = native_circuit();
        let (n, cutoff) = (200, 8);
        for (name, cap) in [
            ("native-paired-bcgm-g20", None),
            ("native-paired-bcgm-g20-cap4096", Some(8)),
        ] {
            let longest = cap.map_or(n, |k: usize| k.min(n));
            let plans: BTreeMap<usize, Plan> = std::iter::successors(Some(cutoff), |&l| Some(2 * l))
                .take_while(|&l| l <= longest)
                .map(|l| (l, tiny(l)))
                .collect();
            let every = publish(&setup_for(&m, &plans, name, n, cutoff, cap, None, 3, 1));
            assert_eq!(every.len(), n);
            for batch in [7, 64, 200, 500] {
                let setup = setup_for(&m, &plans, name, n, cutoff, cap, None, 3, batch);
                let pubs = publish(&setup);
                assert_eq!(pubs.len(), n.div_ceil(batch), "{name}: batch {batch}");
                for (i, msg) in pubs.iter().enumerate() {
                    let h = setup.hashes(i + 1);
                    assert!(*msg == every[h - 1], "{name}: batch {batch}, publication of {h} hashes");
                }
                assert!(pubs.last() == every.last());
                let y = replay([0; 32], n);
                let negative = negative_checks(&setup, [0; 32], setup.updates(), y, pubs.last().unwrap());
                assert_eq!(negative, 9, "{name}: batch {batch}");
            }
            assert_eq!(
                setup_for(&m, &plans, name, n, cutoff, cap, None, 3, 7).schedule(),
                setup_for(&m, &plans, name, n, cutoff, cap, None, 3, 200).schedule(),
            );
        }
    }

    // The new modes on the small schedules above (200 hashes, cutoff 8, one
    // publication per hash, tiny plans). Setup::schedule lists exactly the
    // jobs the driver's Checkpoint runs to completion and leaves pending.
    // --one-proof's single span (0, L], by Setup::job polled to completion,
    // is the IVC run's certificate of (0, L], with either prover, and
    // verify_one accepts it and rejects every negative check. The split
    // verifier (IVC17_VERIFY_SPLIT) decides as the plain one and accounts
    // for every replayed hash and every certificate.
    #[test]
    fn one_proof_schedule_and_split_timing() {
        let m = native_circuit();
        let (n, cutoff, batch, seed) = (200, 8, 1, [0u8; 32]);
        for (name, cap) in [
            ("native-paired-bcgm-g20", None),
            ("native-paired-bcgm-g20-cap8192", Some(16)),
            ("native-paired-bcgm-g20-cap4096", Some(8)),
        ] {
            let longest = cap.map_or(n, |k: usize| k.min(n));
            let plans: BTreeMap<usize, Plan> = std::iter::successors(Some(cutoff), |&l| Some(2 * l))
                .take_while(|&l| l <= longest)
                .map(|l| (l, tiny(l)))
                .collect();
            let setup = setup_for(&m, &plans, name, n, cutoff, cap, None, 3, batch);
            let mut cp = Checkpoint::new(seed);
            let mut seen = BTreeSet::new();
            let mut pubs = vec![];
            for t in 1..=setup.updates() {
                let (state, msg, _) = cp.step(&setup, t);
                assert_eq!(state, replay(seed, setup.hashes(t)));
                seen.extend(cp.jobs.keys().copied());
                pubs.push(msg);
            }
            let (done, pending) = setup.schedule();
            let left: BTreeSet<Span> = cp.jobs.keys().copied().collect();
            let finished: BTreeSet<Span> = seen.difference(&left).copied().collect();
            assert_eq!(done.iter().copied().collect::<BTreeSet<_>>(), finished, "{name}");
            assert_eq!(done.len(), finished.len());
            assert_eq!(pending.iter().map(|&(s, _)| s).collect::<BTreeSet<_>>(), left, "{name}");
            assert!(pending.iter().all(|&(s, polls)| polls == n - s.end() && polls < setup.delay(s)));
            let work = setup.schedule_work();
            assert_eq!(work["proved_hashes"], done.iter().map(|s| s.len()).sum::<usize>());

            // Split timing: same decisions, every hash and certificate counted.
            for (i, msg) in pubs.iter().enumerate().filter(|(i, _)| i % 7 == 0 || *i == n - 1) {
                let t = i + 1;
                let y = replay(seed, setup.hashes(t));
                let mut split = Split::default();
                setup.verify_split(seed, t, y, msg, Some(&mut split)).unwrap();
                let pieces = setup.cover(setup.tick(t));
                let replayed: Vec<_> = pieces
                    .iter()
                    .filter(|&&s| !setup.proved(s))
                    .map(|s| (s.start, s.len()))
                    .collect();
                assert_eq!(split.replayed, replayed);
                assert_eq!(split.certificates, pieces.iter().filter(|&&s| setup.proved(s)).count());
                assert!(split.replay_ms >= 0.0 && split.check_ms >= 0.0);
                let mut bad = msg.clone();
                let at = bad.len() - 1;
                bad[at] ^= 4;
                let mut split = Split::default();
                let verdict = setup.verify(seed, t, y, &bad);
                assert!(verdict.is_err());
                assert_eq!(setup.verify_split(seed, t, y, &bad, Some(&mut split)), verdict);
            }

            // One proof of (0, L] for every proved length L whose span from
            // 0 some publication presents first: the same certificate.
            if cap.is_some() {
                continue;
            }
            let mut compared = 0;
            for &len in plans.keys() {
                let one_plans = BTreeMap::from([(len, tiny(len))]);
                let span = Span { start: 0, level: len.ilog2() as usize };
                let mut certs = vec![];
                for lowmem in [None, Some(4)] {
                    let one = setup_for(&m, &one_plans, name, len, cutoff, None, lowmem, 3, batch);
                    let end = replay(seed, len);
                    let mut job = std::pin::pin!(one.job(span, seed, end));
                    let mut polls = 0;
                    let cert = loop {
                        polls += 1;
                        if let Poll::Ready(c) = job.as_mut().poll(&mut Context::from_waker(Waker::noop())) {
                            break c;
                        }
                    };
                    assert_eq!(polls, one.delay(span));
                    let mut public = one.encode(end);
                    public.extend_from_slice(&cert);
                    one.verify_one(seed, end, &public).unwrap();
                    assert_eq!(one_negative_checks(&one, seed, end, &public), 11);
                    certs.push(cert);
                }
                assert!(certs[0] == certs[1], "the two provers differ at {len}");
                let k = certs[0].len();
                let shown = pubs.iter().enumerate().find(|(i, _)| {
                    let pieces = setup.cover(setup.tick(i + 1));
                    pieces[0] == span && setup.proved(span)
                });
                if let Some((_, msg)) = shown {
                    assert!(msg[32..32 + k] == certs[0][..], "one proof of {len} differs from the IVC certificate");
                    compared += 1;
                }
            }
            assert!(compared >= 4, "{compared} lengths compared");
        }
    }

    // Plans and setups of --one-proof and --schedule: every power of two
    // from 64 to 262,144 for the uncapped profile (to the cap for the
    // capped ones); the IVC work of the installed runs, from the schedule.
    #[test]
    fn one_proof_lengths_and_schedule_work() {
        let lengths = |name| installed_lengths(name).into_keys().collect::<Vec<_>>();
        let powers = |hi: usize| (6..=hi.ilog2()).map(|k| 1usize << k).collect::<Vec<_>>();
        assert_eq!(lengths("native-paired-bcgm-g20"), powers(262144));
        assert_eq!(lengths("native-paired-bcgm-g20-cap8192"), powers(8192));
        assert_eq!(lengths("native-paired-bcgm-g20-cap4096"), powers(4096));
        assert_eq!(lengths("native-t128"), [64, 128, 256, 512, 1024, 4096, 8192, 16384]);
        let cutoffs = installed_lengths("native-paired-bcgm-g20");
        for n in [1024, 4096, 16384, 65536, 262144] {
            assert_eq!(cutoffs[&n], cutoff_of("native-paired-bcgm-g20", n, true));
        }
        let m = native_circuit();
        let none = BTreeMap::new();
        // (profile, N, hashes proved by N, longest proved span).
        for (name, n, proved, longest) in [
            ("native-paired-bcgm-g20", 1024, 1024, 512),
            ("native-paired-bcgm-g20", 16384, 16384, 8192),
            ("native-paired-bcgm-g20", 65536, 155648, 32768),
            ("native-paired-bcgm-g20", 262144, 1007616, 131072),
            ("native-paired-bcgm-g20-cap8192", 16384, 16384, 8192),
            ("native-paired-bcgm-g20-cap8192", 65536, 90112, 8192),
            ("native-paired-bcgm-g20-cap8192", 262144, 385024, 8192),
        ] {
            let work = schedule_setup(name, n, &m, &none).schedule_work();
            assert_eq!((work["proved_hashes"].as_u64(), work["longest_proved"].as_u64()),
                       (Some(proved), Some(longest)), "{name} {n}");
            // At a power of two every job that ends before N is finished.
            assert_eq!(work["pending_hash_equivalents"].as_f64(), Some(0.0));
            assert!(work["pending"].as_array().unwrap().iter().all(|p| p["polls"] == 0));
        }
    }
}
