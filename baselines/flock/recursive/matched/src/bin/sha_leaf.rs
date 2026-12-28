//! At the leaf level only: a SHA-256 chain leaf proved the way Flock's tower
//! proves its BLAKE3 chain leaf, outside the tower. Nothing here aggregates;
//! it shows which SHA-256 leaves the tower's leaf profile accepts and what
//! one costs.
//!
//! Statement (the compiler driver's, baselines/flock/compiler/chain:
//! `chain_compressions`, `build_circuit`, `public_words`): `h_{i+1} =
//! SHA-256(h_i)` on 32-byte values, one compression per hash with the
//! digest's big-endian words as the next message words M[0..8] and the fixed
//! padding as M[8..16]; public words `[IV x2, padding x2 | h_start x2 | h_end
//! x2]` with IV and padding fixed (digest-bound). Built with `ShapeBuilder`,
//! which is what a tower leaf has to be (the first-level node consumes a
//! built circuit), so the digest differs from the compiler driver's
//! hand-wired circuit while the statement is the same.
//!
//! Leaf settings copied from `tower::chain::leaf_pcs_params` and
//! `tower::gates_blake3`: the Chain128 leaf profile (FastAffine, rate 1/2),
//! BLAKE3 Merkle trees, the chained-BLAKE3 transcript under the leaf domain,
//! the AG boolean zerocheck on aarch64 unless TOWER_LEAF_ZC=rs.
//!
//! Partial leaves: the circuit has `--hashes` gates in a slot of height
//! `--nu` (rows past the count are zero dummies, which Flock's union supports
//! natively), and `--floor M` raises the committed size to `2^(M-7)` words
//! with the public `UnionInstance::set_dense_floor`, the mechanism the tower
//! uses to give its outer nodes one geometry. Prover and verifier construct
//! the instance alike.
//!
//!   sha_leaf --hashes N [--nu NU] [--floor M] [--reps R] [--record DIR]
//!
//! A JSON record on stdout. `h_end` is printed as big-endian hex so a caller
//! can check it against an independent SHA-256 (../../run_sha_leaf.py uses
//! Python's hashlib).

use std::{collections::BTreeMap, env, fs, path::PathBuf, time::Instant};

use flock_core::{
    circuit::builder::{GateType, ShapeBuilder, SlotWitness},
    field::F128,
    lincheck::LincheckCircuit,
    merkle::HashKind,
    pcs::{Commitment, PcsParams, ligerito::embedded_initial_k_or_default},
    proof::{R1csProofCircuitMerged, R1csProofCircuitMergedAg},
    schedule::{IoWord, TableType},
    union::UnionInstance,
    verifier::{verify_ligerito_union_circuit, verify_ligerito_union_circuit_ag},
};
#[cfg(target_arch = "aarch64")]
use flock_prover::prover::prove_fast_ligerito_union_circuit_ag;
use flock_prover::{
    challenger::FsChallenger,
    prover::{UnionSlotProverInput, prove_fast_ligerito_union_circuit},
    r1cs_hashes::sha2::{
        Compression, SHA256_IV, build_block_r1cs, generate_witness_batch_major_partial,
        sha256_compress,
    },
    tower::TowerConfig,
};
use serde::{Deserialize, Serialize};
use serde_json::json;

/// `tower::gates_blake3::DOMAIN`, the tower's leaf transcript domain.
const LEAF_DOMAIN: &[u8] = b"flock-circuit-merkle-v0";
/// SHA-256 padding of a 32-byte message: M[8..16].
const PAD_WORDS: [u32; 8] = [0x8000_0000, 0, 0, 0, 0, 0, 0, 256];

/// 4 u32 per 128-bit word, LSB-first (the compiler driver's `pack_u32_words`).
fn pack4(w: &[u32]) -> F128 {
    F128::new(
        w[0] as u64 | ((w[1] as u64) << 32),
        w[2] as u64 | ((w[3] as u64) << 32),
    )
}
fn unpack4(v: F128) -> [u32; 4] {
    [
        v.lo as u32,
        (v.lo >> 32) as u32,
        v.hi as u32,
        (v.hi >> 32) as u32,
    ]
}
fn pack8(w: &[u32; 8]) -> [F128; 2] {
    [pack4(&w[0..4]), pack4(&w[4..8])]
}

/// The compiler driver's gate schema: H_in (2 words), M (4 words), H_out (2).
fn sha2_schema() -> Vec<IoWord> {
    vec![
        IoWord::input(0),
        IoWord::input(1),
        IoWord::input(4),
        IoWord::input(5),
        IoWord::input(6),
        IoWord::input(7),
        IoWord::output(2),
        IoWord::output(3),
    ]
}

struct Sha256Gate {
    nu: usize,
}

impl GateType for Sha256Gate {
    type Row = Compression;
    type Hint = ();

    fn table(&self) -> TableType {
        TableType::from_block_r1cs(&build_block_r1cs(self.nu)).with_io_schema(sha2_schema())
    }

    fn eval(&self, inputs: &[F128], _hint: &(), outputs: &mut Vec<F128>) -> Self::Row {
        let (a, b) = (unpack4(inputs[0]), unpack4(inputs[1]));
        let h_in = [a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]];
        let mut m = [0u32; 16];
        for i in 0..4 {
            m[4 * i..4 * i + 4].copy_from_slice(&unpack4(inputs[2 + i]));
        }
        outputs.extend_from_slice(&pack8(&sha256_compress(&h_in, &m)));
        (h_in, m)
    }

    fn witness(&self, _rows: &[Self::Row], _nu: usize) -> SlotWitness {
        SlotWitness::DeferredToRows
    }
}

#[derive(Serialize, Deserialize)]
enum LeafProof {
    Rs(R1csProofCircuitMerged),
    Ag(R1csProofCircuitMergedAg),
}

fn leaf_ag() -> bool {
    cfg!(target_arch = "aarch64") && !matches!(env::var("TOWER_LEAF_ZC").as_deref(), Ok("rs"))
}

/// `tower::chain::leaf_pcs_params`.
fn leaf_pcs(union: &UnionInstance<'_>) -> PcsParams {
    let profile = TowerConfig::Chain128.leaf_profile();
    let batch = embedded_initial_k_or_default(union.dense_m(), profile);
    PcsParams {
        m: union.dense_m(),
        log_inv_rate: 1,
        profile,
        log_batch_size: batch,
        num_lanes: union.commit_lanes(batch),
        merkle_hash: HashKind::Blake3,
    }
}

fn public_words(h_start: &[u32; 8], h_end: &[u32; 8]) -> Vec<F128> {
    let mut p = pack8(&SHA256_IV).to_vec();
    p.extend(pack8(&PAD_WORDS));
    p.extend(pack8(h_start));
    p.extend(pack8(h_end));
    p
}

fn verify(
    union: &UnionInstance<'_>,
    circuit: &flock_core::circuit::Circuit,
    public: &[F128],
    lc: &dyn LincheckCircuit,
    pcs: &PcsParams,
    bytes: &[u8],
) -> Result<(), String> {
    let (c, p): (Commitment, LeafProof) =
        bincode::deserialize(bytes).map_err(|e| format!("deserialize: {e}"))?;
    let lcs: [&dyn LincheckCircuit; 1] = [lc];
    let mut ch = FsChallenger::with_chained_blake3(LEAF_DOMAIN);
    // The library verifier itself refuses a public segment whose fixed words
    // (IV, padding) differ from the circuit's (`check_public`, CircuitMismatch).
    let r = match &p {
        LeafProof::Ag(p) => {
            verify_ligerito_union_circuit_ag(union, circuit, public, &lcs, &c, p, pcs, &mut ch)
        }
        LeafProof::Rs(p) => {
            verify_ligerito_union_circuit(union, circuit, public, &lcs, &c, p, pcs, &mut ch)
        }
    };
    r.map(|_| ()).map_err(|e| format!("{e:?}"))
}

fn ms_since(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}
fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}
fn be_hex(w: &[u32; 8]) -> String {
    hex(&w.iter().flat_map(|x| x.to_be_bytes()).collect::<Vec<u8>>())
}
fn maxrss_bytes() -> u64 {
    let mut ru: libc::rusage = unsafe { std::mem::zeroed() };
    unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut ru) };
    let v = ru.ru_maxrss as u64;
    if cfg!(target_os = "macos") { v } else { v * 1024 }
}

fn main() {
    let argv: Vec<String> = env::args().skip(1).collect();
    let mut a = BTreeMap::new();
    for kv in argv.chunks(2) {
        let k = kv[0].strip_prefix("--").expect("--key value pairs");
        a.insert(k.to_string(), kv.get(1).cloned().expect("a value"));
    }
    let get = |k: &str, d: usize| a.get(k).map_or(d, |s| s.parse::<usize>().expect("an integer"));
    let n = get("hashes", 512);
    assert!(n >= 1, "at least one hash");
    let nu = get("nu", (7..).find(|&v| (1usize << v) >= n).unwrap());
    assert!(n <= 1 << nu, "{n} hashes do not fit a slot of height {nu}");
    let floor = a.get("floor").map(|s| s.parse::<usize>().expect("an integer"));
    let reps = get("reps", 3);

    // Setup: the circuit shape, the block R1CS and its lincheck circuit.
    let t = Instant::now();
    let mut sb = ShapeBuilder::new(nu);
    let slot = sb.slot(Sha256Gate { nu });
    let (iv, pad) = (pack8(&SHA256_IV), pack8(&PAD_WORDS));
    let iv_w = [sb.fixed_public_input(iv[0]), sb.fixed_public_input(iv[1])];
    let pad_w = [sb.fixed_public_input(pad[0]), sb.fixed_public_input(pad[1])];
    let mut m = [sb.public_input(), sb.public_input()];
    for _ in 0..n {
        let out = sb.gate(slot, &[iv_w[0], iv_w[1], m[0], m[1], pad_w[0], pad_w[1]]);
        m = [out[0], out[1]];
    }
    sb.publish(m[0]);
    sb.publish(m[1]);
    let shape = sb.finish().expect("the SHA-256 chain circuit builds");
    let shape_ms = ms_since(t);
    let t = Instant::now();
    let r1cs = build_block_r1cs(nu);
    let lc: &dyn LincheckCircuit = r1cs.csc_lincheck_circuit();
    let r1cs_ms = ms_since(t);
    let mut union = UnionInstance::new(&shape.registry, shape.counts.clone());
    let dense_m_unfloored = union.dense_m();
    if let Some(f) = floor {
        union.set_dense_floor(f);
    }
    let pcs = leaf_pcs(&union);
    let mut rec = json!({
        "cmd": "sha-leaf", "hashes": n, "nu": nu, "floor": floor,
        "dense_m_unfloored": dense_m_unfloored, "dense_m": pcs.m, "log_n": pcs.m - 7,
        "profile": pcs.profile.as_str(), "log_batch_size": pcs.log_batch_size,
        "num_lanes": pcs.num_lanes, "zerocheck": if leaf_ag() { "ag" } else { "rs" },
        "setup_ms": {"shape_ms": shape_ms, "block_r1cs_and_lincheck_ms": r1cs_ms},
        "circuit_digest": hex(&shape.circuit.digest()),
        "registry_digest": hex(&shape.registry.digest()),
        "n_public": shape.circuit.num_public(),
    });
    match pcs.ligerito_prover_config() {
        Err(e) => {
            rec["registered"] = json!(false);
            rec["refusal"] = json!(e);
        }
        Ok(_) => {
            rec["registered"] = json!(true);
            // Native chain from 32 zero bytes.
            let h_start = [0u32; 8];
            let mut h = h_start;
            for _ in 0..n {
                let mut mw = [0u32; 16];
                mw[..8].copy_from_slice(&h);
                mw[8..].copy_from_slice(&PAD_WORDS);
                h = sha256_compress(&SHA256_IV, &mw);
            }
            let h_end = h;
            let mut inputs = vec![iv[0], iv[1], pad[0], pad[1]];
            inputs.extend(pack8(&h_start));
            let mut runs = Vec::new();
            let mut proof_bytes = 0;
            let mut tamper = json!({});
            for rep in 0..reps {
                let t0 = Instant::now();
                let witness = shape.run(&inputs, &[]);
                let walk_ms = ms_since(t0);
                let public = witness.public.clone();
                assert_eq!(public, public_words(&h_start, &h_end), "the public segment");
                let t1 = Instant::now();
                let wit = generate_witness_batch_major_partial(witness.rows::<Sha256Gate>(slot), nu);
                let witgen_ms = ms_since(t1);
                let t2 = Instant::now();
                let mut ch = FsChallenger::with_chained_blake3(LEAF_DOMAIN);
                let slots = vec![UnionSlotProverInput::new(wit, lc)];
                let (proof, commitment) = if leaf_ag() {
                    #[cfg(target_arch = "aarch64")]
                    {
                        let (p, c, _) = prove_fast_ligerito_union_circuit_ag(
                            &union, &shape.circuit, &public, &pcs, slots, Vec::new(), &mut ch,
                        );
                        (LeafProof::Ag(p), c)
                    }
                    #[cfg(not(target_arch = "aarch64"))]
                    unreachable!("leaf_ag() is false off aarch64")
                } else {
                    let (p, c, _) = prove_fast_ligerito_union_circuit(
                        &union, &shape.circuit, &public, &pcs, slots, Vec::new(), &mut ch,
                    );
                    (LeafProof::Rs(p), c)
                };
                let prove_ms = ms_since(t2);
                let bytes = bincode::serialize(&(&commitment, &proof)).expect("serialize");
                proof_bytes = bytes.len();
                // The verifier rebuilds the public segment from the claim.
                let claimed = public_words(&h_start, &h_end);
                let t3 = Instant::now();
                let ok = verify(&union, &shape.circuit, &claimed, lc, &pcs, &bytes);
                let verify_ms = ms_since(t3);
                ok.expect("the SHA-256 leaf verifies");
                runs.push(json!({"walk_ms": walk_ms, "witgen_ms": witgen_ms,
                                 "prove_ms": prove_ms, "verify_ms": verify_ms}));
                if rep == 0 {
                    let mut wrong_end = h_end;
                    wrong_end[7] ^= 1;
                    let mut wrong_start = h_start;
                    wrong_start[0] ^= 1;
                    let mut wrong_iv = claimed.clone();
                    wrong_iv[0] = wrong_iv[0] + F128::ONE;
                    let mut cut = bytes.clone();
                    let k = cut.len() / 2;
                    cut[k] ^= 1;
                    let case = |p: &[F128], b: &[u8]| {
                        let r = verify(&union, &shape.circuit, p, lc, &pcs, b);
                        json!({"rejected": r.is_err(), "error": r.err()})
                    };
                    tamper = json!({
                        "wrong_h_end": case(&public_words(&h_start, &wrong_end), &bytes),
                        "wrong_h_start": case(&public_words(&wrong_start, &h_end), &bytes),
                        "wrong_fixed_iv_word": case(&wrong_iv, &bytes),
                        "flipped_proof_byte": case(&claimed, &cut),
                    });
                }
            }
            let all_rejected = tamper
                .as_object()
                .unwrap()
                .values()
                .all(|v| v["rejected"] == json!(true));
            rec["h_start_be"] = json!(be_hex(&h_start));
            rec["h_end_be"] = json!(be_hex(&h_end));
            rec["proof_bytes"] = json!(proof_bytes);
            rec["runs"] = json!(runs);
            rec["tamper"] = tamper;
            rec["tamper_all_rejected"] = json!(all_rejected);
        }
    }
    rec["maxrss_bytes"] = json!(maxrss_bytes());
    rec["rayon_threads"] = json!(rayon::current_num_threads());
    let s = serde_json::to_string_pretty(&rec).unwrap();
    if let Some(d) = a.get("record").map(PathBuf::from) {
        fs::create_dir_all(&d).unwrap();
        fs::write(d.join("record.json"), &s).unwrap();
    }
    println!("{s}");
}
