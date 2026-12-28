//! Byte accounting of the cubic build (cargo feature "cubic"): the Rust
//! certificate lengths against two independent calculators, without
//! running a prover. The 1,284-hash runs of the test profile check the
//! same lengths on real presentations.
#![cfg(feature = "cubic")]
use ivc17::{auth, Cut, Plan, Switch, DEG, EXT_BYTES};
use ivc17_hashchain::sha256_circuit::native_circuit;

fn plan(n: usize, (l, b, u, layers): (usize, usize, usize, &[(usize, usize, usize)])) -> Plan {
    Plan {
        n,
        g: 2048,
        l,
        b,
        u,
        layers: layers
            .iter()
            .map(|&(expansion, radix, u)| Switch {
                expansion,
                radix,
                u,
            })
            .collect(),
    }
}

// Short-tag sibling bytes of every opened tree of a plan.
fn siblings(a: &Plan) -> usize {
    let mut len = a.l;
    let mut total = auth::siblings(a.l * a.b, a.u);
    for s in &a.layers {
        total += auth::siblings(len / s.radix * s.expansion, s.u);
        len /= s.radix;
    }
    total
}

// test-cubic uses the plans of native-paired-bcgm-g20 (background_sha256
// ground_plan) with z = 20. Expected lengths computed independently.
#[test]
fn test_profile_certificate_lengths() {
    assert_eq!((DEG, EXT_BYTES), (3, 24));
    let m = native_circuit();
    let small: &[(usize, usize, usize)] = &[(16, 8, 88), (16, 8, 88)];
    let cases: [(
        usize,
        (usize, usize, usize, &[(usize, usize, usize)]),
        usize,
    ); 8] = [
        (64, (16384, 4, 176, small), 99063),
        (128, (16384, 4, 176, small), 110671),
        (256, (16384, 4, 176, small), 133543),
        (512, (16384, 4, 176, small), 178943),
        (1024, (16384, 4, 176, small), 269399),
        (
            4096,
            (262144, 32, 72, &[(128, 8, 51), (256, 8, 44), (512, 8, 39)]),
            113739,
        ),
        (
            8192,
            (524288, 16, 90, &[(64, 16, 59), (512, 8, 40), (512, 8, 39)]),
            135572,
        ),
        (
            16384,
            (524288, 4, 179, &[(16, 8, 89), (64, 8, 59), (256, 16, 44)]),
            233180,
        ),
    ];
    for (n, shape, bytes) in cases {
        let a = plan(n, shape);
        assert_eq!(
            Cut::grinding_nibbles(&m, &a, 64, 20).certificate_bytes(),
            bytes,
            "n = {n}"
        );
    }
}

// A configuration over Goldilocks^3 with nu <= 2^-130 and BCGM index
// m <= 152, with the 8,192- and 4,096-row plans of t128_cubic_plan
// (background_sha256): every part of its 243,952-byte presentation except
// the siblings, whose full-digest format is not in this crate, totals
// 106,544 bytes over the 8,192- and 4,096-row certificates and the 32-byte
// output.
#[test]
fn goldilocks3_presentation_without_siblings() {
    let m = native_circuit();
    let a8 = plan(
        8192,
        (524288, 16, 57, &[(64, 16, 38), (512, 16, 25), (512, 8, 25)]),
    );
    let a4 = plan(
        4096,
        (262144, 32, 46, &[(128, 8, 32), (512, 16, 25), (512, 8, 25)]),
    );
    let mut total = 32;
    for a in [&a8, &a4] {
        total += Cut::grinding_nibbles(&m, a, 64, 20).certificate_bytes() - siblings(a);
    }
    assert_eq!(total, 106544);
}
