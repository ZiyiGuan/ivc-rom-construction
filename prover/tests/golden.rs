//! Byte-identity of the existing endpoint and selective formats.
//! The digests below were produced by the crate before grinding was added,
//! from this same file. GOLDEN_CUBIC pins the same proofs in the cubic build
//! (feature "cubic"), from the first cubic build of this file; it has no
//! zero-switch rows, since that raw format is quartic only.
use ivc17::{mul, power, Cut, Layer, Machine, Pace, Plan, Switch, DEG, MOD};
use sha2::{Digest, Sha256};
use std::future::Future;
use std::task::{Context, Poll, Waker};

const LIVE: usize = 4;
const WIDTH: usize = 16;

// The rotating four-bit fixture of src/cut/tests.rs.
fn machine() -> Machine {
    let mut copy = vec![(0, vec![]); 32];
    for (i, row) in copy[..WIDTH].iter_mut().enumerate() {
        *row = (0, vec![(i, 1, 0)]);
    }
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

fn now<T>(task: impl Future<Output = T>) -> T {
    let mut task = std::pin::pin!(task);
    loop {
        if let Poll::Ready(v) = task.as_mut().poll(&mut Context::from_waker(Waker::noop())) {
            return v;
        }
    }
}

fn hex(x: &[u8]) -> String {
    x.iter().map(|b| format!("{b:02x}")).collect()
}

/// (label, SHA-256 of the proof) for every configuration.
fn digests() -> Vec<(String, String)> {
    let m = machine();
    let mut out = vec![];
    for layers in usize::from(DEG != 4)..=3 {
        let a = Plan {
            n: 32,
            g: WIDTH,
            l: 128,
            b: 4,
            u: 5 + layers,
            layers: (0..layers)
                .map(|i| Switch {
                    radix: if i == 0 { 4 } else { 2 },
                    expansion: if i == 1 { 16 } else { 4 },
                    u: 5,
                })
                .collect(),
        };
        let x = [1, 0, 0, 1, 0, 0, 0, 0];
        let y = (0..a.n).fold(x.to_vec(), |v, _| lift(&v).1);
        let mut add = |label: String, proof: Vec<u8>| {
            out.push((label, hex(&Sha256::digest(&proof))));
        };
        let selective = Cut::new(&m, &a, 8);
        let proof = now(selective.prove_paced(&x, &y, &mut Pace::new(usize::MAX), lift));
        selective.verify(&x, &y, &proof).unwrap();
        add(format!("selective layers={layers}"), proof);
        for rounds in [1, 8, 1024] {
            let cut = Cut::endpoint(&m, &a, 8, rounds).with_cache();
            let proof = now(cut.prove_paced(&x, &y, &mut Pace::new(usize::MAX), lift));
            cut.verify(&x, &y, &proof).unwrap();
            add(format!("endpoint layers={layers} rounds={rounds}"), proof);
        }
    }
    out
}

const GOLDEN: &[(&str, &str)] = &[
    (
        "selective layers=0",
        "947f2c3aeb75c6535601068cfccba2283c9c727525914159ae8ed2778aae3856",
    ),
    (
        "endpoint layers=0 rounds=1",
        "df15b4db35a1a34562f1a5020714bc1c40583444bb13ba539a55f4c6a683f894",
    ),
    (
        "endpoint layers=0 rounds=8",
        "02be3489584f79f1d63bb945288fdc412aa5f07ce6c421c9d8a5cd5bb1d3d23c",
    ),
    (
        "endpoint layers=0 rounds=1024",
        "0f71df828c3446a81434b1e46260b1e8b74caf2bfb15d3096527d2826f4de31f",
    ),
    (
        "selective layers=1",
        "a49e3687233e853604428037653dd62bb95d6a3a5d20e74ed38a7dc47514eee9",
    ),
    (
        "endpoint layers=1 rounds=1",
        "0d9b085a193216e2b1e921cc3fa1637015ca62ec5ad4be934ed2471ffa9d7361",
    ),
    (
        "endpoint layers=1 rounds=8",
        "1fc3736c8a4b0eeafcbf2f90e0ac4488d1b1c1956eab6316007be116423d7201",
    ),
    (
        "endpoint layers=1 rounds=1024",
        "99e10905d7fff83fa61908dc8627bbf3ed03bb98710deae95ffec5c164f4490e",
    ),
    (
        "selective layers=2",
        "5f04d70eae8bc2145022a7e2a01a3072ff1d2a22133aedc04679cbedf907bee5",
    ),
    (
        "endpoint layers=2 rounds=1",
        "fe32c29f6b0217e91515ffb45b6629c2858fc226ee54944056fca20b863dcaf4",
    ),
    (
        "endpoint layers=2 rounds=8",
        "bb03972e7d404e0f7c3a7dac996c80e07c84886e066079b0f87233e2c0f13527",
    ),
    (
        "endpoint layers=2 rounds=1024",
        "a2edeec177ab9a9c335ad3482a81653633fde0c16ffd987fb49f8ff97d9a0237",
    ),
    (
        "selective layers=3",
        "8b911bc6484b569cb4b987c988d238eee98f32f463d004ea963306ddb793a104",
    ),
    (
        "endpoint layers=3 rounds=1",
        "5da67f79c778659a2320d07557a0ee80d761179858c06fdc28162fcf65b15a3d",
    ),
    (
        "endpoint layers=3 rounds=8",
        "e4333f17d889d78d19d0949aa84ac2222889744f3b95d1c69237003818d3e932",
    ),
    (
        "endpoint layers=3 rounds=1024",
        "19615a88898fe935ec0539994736f8ba672123e19b84e58547865d69f590ebcf",
    ),
];

const GOLDEN_CUBIC: &[(&str, &str)] = &[
    (
        "selective layers=1",
        "6d4d851547ceac40b11c77c01cab28691a9c36e742c3fe7922b13e99eb9b0948",
    ),
    (
        "endpoint layers=1 rounds=1",
        "20db882bfe7d3c110349e186a4c28eec757d8b74515fbc8c73f484d677834149",
    ),
    (
        "endpoint layers=1 rounds=8",
        "f36578429604d0a1975eee30176b8b226b85877dcb199b6e618942ecab3a3afd",
    ),
    (
        "endpoint layers=1 rounds=1024",
        "ab3be531c48f0650aa6642ed914297f769b5c2fcfe6e91c63e2f7c47df63ad48",
    ),
    (
        "selective layers=2",
        "2496ac1277aee93881586b196a80e0332e554e11b0e01ecfb94be89656abe3fc",
    ),
    (
        "endpoint layers=2 rounds=1",
        "f3f6a2bd8695de3c9d108e63d8f64b8eebf8379b6d4c0698a68bc289aa580b9e",
    ),
    (
        "endpoint layers=2 rounds=8",
        "5cfb6709a8ef2210403f78c90bfa3440d43466eb3e68c24938dd1386d72c5ad7",
    ),
    (
        "endpoint layers=2 rounds=1024",
        "7bebb81ec527d5d3f330402214e447eefd2b6052a2e1964ff8bc1257f4e36f45",
    ),
    (
        "selective layers=3",
        "88cc735df41ace9d430820a66bc21dcaaa4890d8b55dd18ca72f425f178d1f3e",
    ),
    (
        "endpoint layers=3 rounds=1",
        "4ad2d9dda7f793ee96c2fe8f82bbd63b782e1036077c61312f76bff392c9157f",
    ),
    (
        "endpoint layers=3 rounds=8",
        "325e30ee143ed40e320cac254ad6ccadf68c945ce8c4ac256f3931c888567dfa",
    ),
    (
        "endpoint layers=3 rounds=1024",
        "1becb62558b1691abcb8d58fc37e4b5faa64ed6d29d328ffc955e63d243a4a94",
    ),
];

#[test]
fn existing_formats_are_unchanged() {
    let got = digests();
    for (label, digest) in &got {
        eprintln!("    (\"{label}\", \"{digest}\"),");
    }
    let golden = if DEG == 4 { GOLDEN } else { GOLDEN_CUBIC };
    assert_eq!(got.len(), golden.len());
    for ((label, digest), (l, d)) in got.iter().zip(golden) {
        assert_eq!((label.as_str(), digest.as_str()), (*l, *d));
    }
}
