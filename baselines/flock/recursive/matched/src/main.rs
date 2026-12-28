//! Flock's recursion tower against the
//! same BLAKE3 chain leaves proved independently (no combining) and verified
//! as a list. Uses only the public API of the pinned Flock revision; the
//! upstream checkout is not modified.
//!
//! The workload is the tower example's: `h_{i+1} = compress(IV, h_i, 0, 64,
//! CHUNK_START | CHUNK_END | ROOT)` over 64-byte states (16 little-endian
//! words), starting from 64 zero bytes. One step is the first 64 bytes of
//! BLAKE3's extendable output on the 64-byte state.
//!
//! The leaf here is a copy of the tower's chain leaf (`tower/chain.rs`:
//! `build_chain_shape`, `chain_vals`, `leaf_pcs_params`, `prove_chain_walk`,
//! and `tower/gates_blake3.rs`: `Blake3Gate`, `DOMAIN`), rebuilt from public
//! pieces because those items are `pub(super)`. `leaves-verify` prints the
//! leaf circuit and registry digests and `tower-verify` prints the tower VK's
//! fingerprint, so a run can check that the two leaves are the same circuit.
//!
//! The copied items are Flock's code, Copyright (c) 2026 Succinct Labs,
//! Benedikt Bunz, and William Wang, under MIT OR Apache-2.0; copies of its
//! licence texts are `flock-LICENSE-MIT` and `flock-LICENSE-APACHE` in
//! `baselines/flock/lean/third-party/nullstar/`.
//!
//! Subcommands (a JSON record on stdout, and in DIR with --out):
//!   tower-prove   --leaves N [--blocks B] [--checked] --out DIR
//!   tower-verify  --file F [--blocks B] [--claim-h-end HEX --claim-n-blocks N] [--reps R] [--tamper]
//!   leaves-prove  --leaves N [--blocks B] --out DIR
//!   leaves-verify --file F [--blocks B] [--claim-h-end HEX --claim-n-blocks N] [--reps R] [--tamper]
//!   native        --leaves N [--blocks B]
//!   ladders       (which leaf sizes the tower's leaf profile accepts)

use std::{
    collections::BTreeMap,
    env, fs,
    path::{Path, PathBuf},
    time::Instant,
};

use flock_core::{
    circuit::builder::{CircuitShape, GateType, ShapeBuilder, SlotId, SlotWitness, Wire},
    field::F128,
    lincheck::LincheckCircuit,
    merkle::HashKind,
    pcs::{Commitment, PcsParams, ligerito::embedded_initial_k_or_default},
    proof::{R1csProofCircuitMerged, R1csProofCircuitMergedAg},
    schedule::TableType,
    union::UnionInstance,
    verifier::{verify_ligerito_union_circuit, verify_ligerito_union_circuit_ag},
};
use flock_hash::blake3_compress;
#[cfg(target_arch = "aarch64")]
use flock_prover::prover::prove_fast_ligerito_union_circuit_ag;
use flock_prover::{
    challenger::FsChallenger,
    proof_io::TowerRootBundle,
    prover::{UnionSlotProverInput, prove_fast_ligerito_union_circuit},
    r1cs_hashes::blake3::{
        BLAKE3_IV, Compression, build_block_r1cs, generate_witness_batch_major_partial, io_schema,
    },
    tower::{SelfCheck, TowerConfig, TowerProver, TowerVk, verify_root_bytes},
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

// ---------------------------------------------------------------------------
// The tower's chain leaf, rebuilt from public pieces
// ---------------------------------------------------------------------------

/// `tower::gates_blake3::DOMAIN`: the chain leaf's transcript domain.
const LEAF_DOMAIN: &[u8] = b"flock-circuit-merkle-v0";
const CHUNK_START: u32 = 1 << 0;
const CHUNK_END: u32 = 1 << 1;
const ROOT: u32 = 1 << 3;
/// `tower::chain::CHAIN_FLAGS`: every step is a standalone single-block root.
const CHAIN_FLAGS: u32 = CHUNK_START | CHUNK_END | ROOT;
const CFG: TowerConfig = TowerConfig::Chain128;
const LIST_MAGIC: &[u8; 8] = b"FLKLEAF1";

fn pack4(w: [u32; 4]) -> F128 {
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
fn pack8(w: &[u32]) -> [F128; 2] {
    [
        pack4([w[0], w[1], w[2], w[3]]),
        pack4([w[4], w[5], w[6], w[7]]),
    ]
}
fn pack_params(counter: u64, block_len: u32, flags: u32) -> F128 {
    F128::new(counter, block_len as u64 | ((flags as u64) << 32))
}
fn unpack_params(v: F128) -> (u64, u32, u32) {
    (v.lo, v.hi as u32, (v.hi >> 32) as u32)
}
fn state_words(h: &[u32; 16]) -> [F128; 4] {
    std::array::from_fn(|j| pack4(h[4 * j..4 * j + 4].try_into().unwrap()))
}

/// `tower::gates_blake3::Blake3Gate`, verbatim.
struct Blake3Gate {
    nu: usize,
}

impl GateType for Blake3Gate {
    type Row = Compression;
    type Hint = ();

    fn table(&self) -> TableType {
        TableType::from_block_r1cs(&build_block_r1cs(self.nu)).with_io_schema(io_schema())
    }

    fn eval(&self, inputs: &[F128], _hint: &(), outputs: &mut Vec<F128>) -> Self::Row {
        let cv: [u32; 8] = {
            let (a, b) = (unpack4(inputs[0]), unpack4(inputs[1]));
            [a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]]
        };
        let mut m = [0u32; 16];
        for i in 0..4 {
            m[4 * i..4 * i + 4].copy_from_slice(&unpack4(inputs[2 + i]));
        }
        let (counter, block_len, flags) = unpack_params(inputs[6]);
        let out = blake3_compress(&cv, &m, counter, block_len, flags);
        let lo = pack8(&out[0..8]);
        let hi = pack8(&out[8..16]);
        outputs.extend_from_slice(&[lo[0], lo[1], hi[0], hi[1]]);
        (cv, m, counter, block_len, flags)
    }

    fn witness(&self, _rows: &[Self::Row], _nu: usize) -> SlotWitness {
        SlotWitness::DeferredToRows
    }
}

/// `tower::chain::build_chain_shape`: one b3 slot, the full 64-byte output fed
/// back as the next message, the 11-word statement
/// `[iv0, iv1, params, h_start x4 | h_end x4]`.
struct LeafShape {
    shape: CircuitShape,
    hash: SlotId,
    nu: usize,
}

fn build_leaf_shape(n_blocks: usize) -> LeafShape {
    let nu = n_blocks.trailing_zeros() as usize;
    assert_eq!(1usize << nu, n_blocks, "block count is a power of two");
    let mut sb = ShapeBuilder::new(nu);
    let hash = sb.slot(Blake3Gate { nu });
    let cv = [sb.public_input(), sb.public_input()];
    let params = sb.public_input();
    let mut m: Vec<Wire> = (0..4).map(|_| sb.public_input()).collect();
    let mut out = Vec::new();
    for _ in 0..n_blocks {
        let mut hash_in = vec![cv[0], cv[1]];
        hash_in.extend_from_slice(&m);
        hash_in.push(params);
        out = sb.gate(hash, &hash_in);
        m = out.clone();
    }
    for w in &out {
        sb.publish(*w);
    }
    LeafShape {
        shape: sb.finish().expect("the chain circuit builds"),
        hash,
        nu,
    }
}

/// `tower::chain::chain_vals`: the declared inputs.
fn leaf_inputs(h_start: &[u32; 16]) -> Vec<F128> {
    let iv = pack8(&BLAKE3_IV);
    let mut v = vec![iv[0], iv[1], pack_params(0, 64, CHAIN_FLAGS)];
    v.extend(state_words(h_start));
    v
}

/// The public segment a verifier rebuilds from a claimed segment.
fn leaf_public(h_start: &[u32; 16], h_end: &[u32; 16]) -> Vec<F128> {
    let mut v = leaf_inputs(h_start);
    v.extend(state_words(h_end));
    v
}

/// `tower::chain::leaf_pcs_params`.
fn leaf_pcs(union: &UnionInstance<'_>) -> PcsParams {
    let profile = CFG.leaf_profile();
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

/// `tower::config::leaf_zerocheck_ag`.
fn leaf_ag() -> bool {
    cfg!(target_arch = "aarch64") && !matches!(env::var("TOWER_LEAF_ZC").as_deref(), Ok("rs"))
}

#[derive(Serialize, Deserialize)]
enum LeafProof {
    Rs(R1csProofCircuitMerged),
    Ag(R1csProofCircuitMergedAg),
}

/// Statement-independent material for proving or verifying leaves.
struct LeafSetup {
    shape: LeafShape,
    r1cs: flock_core::r1cs::BlockR1cs,
    blocks: usize,
    ms: BTreeMap<&'static str, f64>,
}

impl LeafSetup {
    fn new(blocks: usize) -> LeafSetup {
        let mut ms = BTreeMap::new();
        let t = Instant::now();
        let shape = build_leaf_shape(blocks);
        ms.insert("shape_ms", ms_since(t));
        let t = Instant::now();
        let r1cs = build_block_r1cs(shape.nu);
        ms.insert("block_r1cs_ms", ms_since(t));
        let t = Instant::now();
        let _ = r1cs.csc_lincheck_circuit();
        ms.insert("csc_lincheck_ms", ms_since(t));
        LeafSetup {
            shape,
            r1cs,
            blocks,
            ms,
        }
    }
    fn lc(&self) -> &dyn LincheckCircuit {
        self.r1cs.csc_lincheck_circuit()
    }
    fn union(&self) -> UnionInstance<'_> {
        UnionInstance::new(&self.shape.shape.registry, self.shape.shape.counts.clone())
    }
    fn info(&self) -> Value {
        let u = self.union();
        let p = leaf_pcs(&u);
        json!({
            "blocks_per_leaf": self.blocks, "nu": self.shape.nu, "dense_m": p.m,
            "log_batch_size": p.log_batch_size, "num_lanes": p.num_lanes,
            "profile": p.profile.as_str(), "zerocheck": if leaf_ag() { "ag" } else { "rs" },
            "circuit_digest": hex(&self.shape.shape.circuit.digest()),
            "registry_digest": hex(&self.shape.shape.registry.digest()),
            "pcs_prover_config_ok": p.ligerito_prover_config().is_ok(),
            "setup_ms": self.ms,
        })
    }

    /// Walk, witgen and prove one leaf from `h_start` (the tower's
    /// `walk_chain` + `prove_chain_walk` online phase, without the deferred
    /// verify a first-level node needs).
    fn prove(&self, h_start: [u32; 16]) -> (Vec<u8>, [u32; 16], Value) {
        let s = &self.shape;
        let t_all = Instant::now();
        let t = Instant::now();
        let witness = s.shape.run(&leaf_inputs(&h_start), &[]);
        let walk_ms = ms_since(t);
        let public = witness.public.clone();
        let mut h_end = [0u32; 16];
        for j in 0..4 {
            h_end[4 * j..4 * j + 4].copy_from_slice(&unpack4(public[public.len() - 4 + j]));
        }
        assert_eq!(public, leaf_public(&h_start, &h_end), "the public segment layout");
        let union = self.union();
        let pcs = leaf_pcs(&union);
        let t = Instant::now();
        let wit = generate_witness_batch_major_partial(witness.rows::<Blake3Gate>(s.hash), s.nu);
        let witgen_ms = ms_since(t);
        let t = Instant::now();
        let mut ch = FsChallenger::with_chained_blake3(LEAF_DOMAIN);
        let slots = vec![UnionSlotProverInput::new(wit, self.lc())];
        let (proof, commitment) = if leaf_ag() {
            #[cfg(target_arch = "aarch64")]
            {
                let (p, c, _) = prove_fast_ligerito_union_circuit_ag(
                    &union,
                    &s.shape.circuit,
                    &public,
                    &pcs,
                    slots,
                    Vec::new(),
                    &mut ch,
                );
                (LeafProof::Ag(p), c)
            }
            #[cfg(not(target_arch = "aarch64"))]
            unreachable!("leaf_ag() is false off aarch64")
        } else {
            let (p, c, _) = prove_fast_ligerito_union_circuit(
                &union,
                &s.shape.circuit,
                &public,
                &pcs,
                slots,
                Vec::new(),
                &mut ch,
            );
            (LeafProof::Rs(p), c)
        };
        let prove_ms = ms_since(t);
        let t = Instant::now();
        let bytes = bincode::serialize(&(&commitment, &proof)).expect("serialize a leaf");
        let serialize_ms = ms_since(t);
        let rec = json!({
            "walk_ms": walk_ms, "witgen_ms": witgen_ms, "prove_ms": prove_ms,
            "serialize_ms": serialize_ms, "total_ms": ms_since(t_all), "proof_bytes": bytes.len(),
        });
        (bytes, h_end, rec)
    }

    /// The full (non-deferred) circuit verify of one leaf against a claimed
    /// segment: every matrix and sigma assertion is discharged natively.
    fn verify(&self, h_start: &[u32; 16], h_end: &[u32; 16], bytes: &[u8]) -> Result<(), String> {
        let (commitment, proof): (Commitment, LeafProof) =
            bincode::deserialize(bytes).map_err(|e| format!("deserialize: {e}"))?;
        let union = self.union();
        let pcs = leaf_pcs(&union);
        let public = leaf_public(h_start, h_end);
        let lcs: [&dyn LincheckCircuit; 1] = [self.lc()];
        let circuit = &self.shape.shape.circuit;
        let mut ch = FsChallenger::with_chained_blake3(LEAF_DOMAIN);
        let r = match &proof {
            LeafProof::Ag(p) => verify_ligerito_union_circuit_ag(
                &union, circuit, &public, &lcs, &commitment, p, &pcs, &mut ch,
            ),
            LeafProof::Rs(p) => verify_ligerito_union_circuit(
                &union, circuit, &public, &lcs, &commitment, p, &pcs, &mut ch,
            ),
        };
        r.map(|_| ()).map_err(|e| format!("{e:?}"))
    }
}

// ---------------------------------------------------------------------------
// The list of leaf proofs on the wire
// ---------------------------------------------------------------------------
//
//   "FLKLEAF1" | u64 blocks_per_leaf | u64 n_leaves
//   | (n_leaves + 1) boundary states h_0 .. h_n, 64 bytes each (16 LE words)
//   | n_leaves x (u64 length | bincode((Commitment, LeafProof)))
//
// All integers little-endian. Each boundary state is stored once, so leaf i's
// h_end and leaf i+1's h_start are the same bytes: adjacency is structural.
// The claimed statement is (h_0, h_n, n_leaves * blocks_per_leaf).

struct LeafList {
    blocks: u64,
    states: Vec<[u32; 16]>,
    proofs: Vec<Vec<u8>>,
}

fn state_bytes(h: &[u32; 16]) -> [u8; 64] {
    let mut out = [0u8; 64];
    for (i, w) in h.iter().enumerate() {
        out[4 * i..4 * i + 4].copy_from_slice(&w.to_le_bytes());
    }
    out
}
fn state_from_bytes(b: &[u8]) -> [u32; 16] {
    std::array::from_fn(|i| u32::from_le_bytes(b[4 * i..4 * i + 4].try_into().unwrap()))
}

impl LeafList {
    fn encode(&self) -> Vec<u8> {
        assert_eq!(self.states.len(), self.proofs.len() + 1);
        let mut out = Vec::new();
        out.extend_from_slice(LIST_MAGIC);
        out.extend_from_slice(&self.blocks.to_le_bytes());
        out.extend_from_slice(&(self.proofs.len() as u64).to_le_bytes());
        for h in &self.states {
            out.extend_from_slice(&state_bytes(h));
        }
        for p in &self.proofs {
            out.extend_from_slice(&(p.len() as u64).to_le_bytes());
            out.extend_from_slice(p);
        }
        out
    }
    fn decode(b: &[u8]) -> Result<LeafList, String> {
        let mut pos = 0usize;
        let mut take = |n: usize| -> Result<&[u8], String> {
            if b.len() < pos + n {
                return Err(format!("truncated at byte {pos}"));
            }
            let s = &b[pos..pos + n];
            pos += n;
            Ok(s)
        };
        if take(8)? != LIST_MAGIC {
            return Err("bad magic".into());
        }
        let u64_at = |s: &[u8]| u64::from_le_bytes(s.try_into().unwrap());
        let blocks = u64_at(take(8)?);
        let n = u64_at(take(8)?) as usize;
        if n == 0 || n > 1 << 20 {
            return Err(format!("bad leaf count {n}"));
        }
        let mut states = Vec::with_capacity(n + 1);
        for _ in 0..=n {
            states.push(state_from_bytes(take(64)?));
        }
        let mut proofs = Vec::with_capacity(n);
        for _ in 0..n {
            let len = u64_at(take(8)?) as usize;
            proofs.push(take(len)?.to_vec());
        }
        if pos != b.len() {
            return Err(format!("{} trailing bytes", b.len() - pos));
        }
        Ok(LeafList {
            blocks,
            states,
            proofs,
        })
    }
}

/// The consumer check of a list: parse, then verify every leaf against its
/// two boundary states, then compare the list's statement with the claim.
fn verify_list(setup: &LeafSetup, bytes: &[u8], claim: &Claim) -> Result<Value, String> {
    let t_all = Instant::now();
    let t = Instant::now();
    let list = LeafList::decode(bytes)?;
    let parse_ms = ms_since(t);
    if list.blocks != setup.blocks as u64 {
        return Err(format!("leaf size {} is not this setup's {}", list.blocks, setup.blocks));
    }
    let n = list.proofs.len();
    let mut per_leaf_ms = Vec::with_capacity(n);
    for i in 0..n {
        let t = Instant::now();
        setup
            .verify(&list.states[i], &list.states[i + 1], &list.proofs[i])
            .map_err(|e| format!("leaf {i}: {e}"))?;
        per_leaf_ms.push(ms_since(t));
    }
    let n_blocks = n as u64 * list.blocks;
    let (h_start, h_end) = (list.states[0], list.states[n]);
    let ok_claim = claim.check(&h_start, &h_end, n_blocks);
    let total_ms = ms_since(t_all);
    if let Err(e) = ok_claim {
        return Err(format!("statement: {e}"));
    }
    Ok(json!({
        "parse_ms": parse_ms, "per_leaf_verify_ms": per_leaf_ms, "total_ms": total_ms,
        "statement": {"h_start": hex_state(&h_start), "h_end": hex_state(&h_end), "n_blocks": n_blocks},
        "n_leaves": n, "bytes": bytes.len(),
    }))
}

// ---------------------------------------------------------------------------
// Claims and the native reference
// ---------------------------------------------------------------------------

/// What the consumer was told: the start is the zero state; the end and the
/// count come from the command line (the harness's independent trace).
struct Claim {
    h_end: Option<[u32; 16]>,
    n_blocks: Option<u64>,
}

impl Claim {
    fn check(&self, h_start: &[u32; 16], h_end: &[u32; 16], n_blocks: u64) -> Result<(), String> {
        if *h_start != [0u32; 16] {
            return Err("h_start is not the zero state".into());
        }
        if let Some(e) = &self.h_end {
            if e != h_end {
                return Err("h_end differs from the claim".into());
            }
        }
        if let Some(n) = self.n_blocks {
            if n != n_blocks {
                return Err(format!("count {n_blocks} differs from the claim {n}"));
            }
        }
        Ok(())
    }
}

/// The chain natively, twice: through Flock's own compression and through the
/// `blake3` crate's extendable output. They must agree.
fn native_chain(h_start: [u32; 16], n: usize) -> [u32; 16] {
    let mut h = h_start;
    let mut b = state_bytes(&h_start);
    for _ in 0..n {
        h = blake3_compress(&BLAKE3_IV, &h, 0, 64, CHAIN_FLAGS);
        let mut hasher = blake3::Hasher::new();
        hasher.update(&b);
        let mut next = [0u8; 64];
        hasher.finalize_xof().fill(&mut next);
        b = next;
    }
    assert_eq!(state_bytes(&h), b, "flock_hash::blake3_compress disagrees with the blake3 crate");
    h
}

// ---------------------------------------------------------------------------
// Commands
// ---------------------------------------------------------------------------

fn cmd_tower_prove(a: &Args) -> Value {
    let n_leaves = a.usize("leaves", 4);
    let blocks = a.usize("blocks", 1024);
    let checks = if a.flag("checked") {
        SelfCheck::Full
    } else {
        SelfCheck::Skip
    };
    let out = a.path("out");
    let t = Instant::now();
    let prover = TowerProver::setup(CFG, blocks);
    let setup_s = secs_since(t);
    let rss_after_setup = maxrss_bytes();
    let t = Instant::now();
    let tower = prover.prove(checks, [0u32; 16], n_leaves);
    let prove_s = secs_since(t);
    let t = Instant::now();
    tower
        .discharge_root()
        .expect("the root-side residue discharges");
    let discharge_s = secs_since(t);
    let t = Instant::now();
    let bytes = tower.root_bundle_bytes();
    let encode_s = secs_since(t);
    fs::create_dir_all(&out).expect("mkdir");
    fs::write(out.join("root.bin"), &bytes).expect("write root.bin");
    let st = tower.statement();
    json!({
        "cmd": "tower-prove", "n_leaves": n_leaves, "blocks_per_leaf": blocks,
        "self_checks": format!("{checks:?}"),
        "setup_s": setup_s, "online_prove_s": prove_s, "root_discharge_s": discharge_s,
        "encode_s": encode_s,
        "root_proof_kib": tower.root_proof_kib(), "root_bundle_bytes": bytes.len(),
        "statement": {"h_start": hex_state(&st.h_start), "h_end": hex_state(&st.h_end),
                      "n_blocks": st.n_blocks},
        "maxrss_bytes_after_setup": rss_after_setup, "maxrss_bytes": maxrss_bytes(),
        "build": build_info(),
    })
}

fn cmd_tower_verify(a: &Args) -> Value {
    let blocks = a.usize("blocks", 1024);
    let reps = a.usize("reps", 1);
    let claim = a.claim();
    let t = Instant::now();
    let bytes = fs::read(a.path("file")).expect("read the root bundle");
    let read_s = secs_since(t);
    let t = Instant::now();
    let vk = TowerVk::generate(CFG, blocks);
    let vk_s = secs_since(t);
    let rss_after_vk = maxrss_bytes();
    let fp = vk.fingerprint();
    let mut verify_s = Vec::with_capacity(reps);
    let mut statement = None;
    for _ in 0..reps {
        let t = Instant::now();
        let st = verify_root_bytes(&vk, &bytes).expect("the root bundle verifies standalone");
        let ok = claim.check(&st.h_start, &st.h_end, st.n_blocks as u64);
        verify_s.push(secs_since(t));
        ok.expect("the verified statement is the claimed one");
        statement = Some(st);
    }
    let st = statement.expect("one verification at least");
    let mut rec = json!({
        "cmd": "tower-verify", "blocks_per_leaf": blocks, "bytes": bytes.len(), "read_s": read_s,
        "vk_generate_s": vk_s, "verify_s": verify_s,
        "statement": {"h_start": hex_state(&st.h_start), "h_end": hex_state(&st.h_end),
                      "n_blocks": st.n_blocks},
        "vk_fingerprint": {
            "config": format!("{:?}", fp.config), "blocks_per_leaf": fp.blocks_per_leaf,
            "chain_circuit": hex(&fp.chain_circuit), "fl_circuit": hex(&fp.fl_circuit),
            "base_circuit": hex(&fp.base_circuit), "steady_circuit": hex(&fp.steady_circuit),
            "chain_registry": hex(&fp.chain_registry), "outer_registry": hex(&fp.outer_registry),
            "publics_len": fp.publics_len,
        },
        "maxrss_bytes_after_vk": rss_after_vk,
    });
    if a.flag("tamper") {
        rec["tamper"] = tower_tamper(&vk, &bytes, &claim, blocks);
    }
    rec["maxrss_bytes"] = json!(maxrss_bytes());
    rec["build"] = build_info();
    rec
}

/// Negative tests on the root bundle. Each case must be refused, either by
/// `verify_root_bytes` or by the consumer's comparison with the claim.
fn tower_tamper(vk: &TowerVk, bytes: &[u8], claim: &Claim, blocks: usize) -> Value {
    let decode = || TowerRootBundle::from_bytes(bytes).expect("an honest bundle decodes");
    let mut cases: Vec<(&str, Vec<u8>, Claim)> = Vec::new();
    let same = || Claim {
        h_end: claim.h_end,
        n_blocks: claim.n_blocks,
    };
    let mut b = decode();
    b.statement.h_end[0] ^= 1;
    cases.push(("statement h_end word 0 flipped", b.to_bytes(), Claim { h_end: None, ..same() }));
    let mut b = decode();
    b.statement.h_start[5] ^= 1 << 7;
    cases.push(("statement h_start word 5 flipped", b.to_bytes(), Claim { h_end: None, ..same() }));
    let mut b = decode();
    b.statement.n_blocks += 2 * blocks;
    cases.push(("count + one leaf pair", b.to_bytes(), Claim { n_blocks: None, ..same() }));
    let mut b = decode();
    b.statement.n_blocks -= 2 * blocks;
    cases.push(("count - one leaf pair", b.to_bytes(), Claim { n_blocks: None, ..same() }));
    let mut b = decode();
    b.statement.n_blocks += 1;
    cases.push(("count + 1", b.to_bytes(), Claim { n_blocks: None, ..same() }));
    let mut b = decode();
    b.blocks_per_leaf *= 2;
    cases.push(("leaf-size tag doubled", b.to_bytes(), same()));
    let mut b = decode();
    let k = b.public.len() - 3;
    b.public[k] = b.public[k] + F128::ONE;
    cases.push(("app block word 7 (h_end) changed in publics", b.to_bytes(), same()));
    let mut b = decode();
    let k = b.public.len() / 2;
    b.public[k] = b.public[k] + F128::ONE;
    cases.push(("middle public word changed", b.to_bytes(), same()));
    let mut t = bytes.to_vec();
    let k = t.len() - 4096;
    t[k] ^= 0x01;
    cases.push(("proof byte flipped near the end", t, same()));
    let mut t = bytes.to_vec();
    t.truncate(bytes.len() - 1);
    cases.push(("truncated by one byte", t, same()));
    let mut wrong = same();
    wrong.h_end = Some({
        let mut h = claim.h_end.unwrap_or([0u32; 16]);
        h[15] ^= 1;
        h
    });
    cases.push(("honest bundle, wrong claimed h_end", bytes.to_vec(), wrong));
    let mut wrong = same();
    wrong.n_blocks = Some(claim.n_blocks.unwrap_or(0) + 2 * blocks as u64);
    cases.push(("honest bundle, wrong claimed count", bytes.to_vec(), wrong));
    let rows: Vec<Value> = cases
        .into_iter()
        .map(|(name, bad, c)| {
            let t = Instant::now();
            let r = verify_root_bytes(vk, &bad)
                .map_err(|e| format!("{e:?}"))
                .and_then(|st| c.check(&st.h_start, &st.h_end, st.n_blocks as u64));
            json!({"case": name, "rejected": r.is_err(),
                   "error": r.err(), "ms": ms_since(t)})
        })
        .collect();
    let all = rows.iter().all(|r| r["rejected"] == json!(true));
    json!({"all_rejected": all, "cases": rows})
}

fn cmd_leaves_prove(a: &Args) -> Value {
    let n_leaves = a.usize("leaves", 4);
    let blocks = a.usize("blocks", 1024);
    let out = a.path("out");
    let t = Instant::now();
    let setup = LeafSetup::new(blocks);
    let setup_s = secs_since(t);
    let t = Instant::now();
    let mut states = vec![[0u32; 16]];
    let mut proofs = Vec::with_capacity(n_leaves);
    let mut per_leaf = Vec::with_capacity(n_leaves);
    for _ in 0..n_leaves {
        let h = *states.last().unwrap();
        let (bytes, h_end, rec) = setup.prove(h);
        states.push(h_end);
        proofs.push(bytes);
        per_leaf.push(rec);
    }
    let prove_s = secs_since(t);
    let t = Instant::now();
    let list = LeafList {
        blocks: blocks as u64,
        states,
        proofs,
    };
    let bytes = list.encode();
    let encode_s = secs_since(t);
    fs::create_dir_all(&out).expect("mkdir");
    fs::write(out.join("leaves.bin"), &bytes).expect("write leaves.bin");
    let n = list.proofs.len();
    let proof_bytes: usize = list.proofs.iter().map(Vec::len).sum();
    json!({
        "cmd": "leaves-prove", "n_leaves": n_leaves, "blocks_per_leaf": blocks,
        "setup_s": setup_s, "online_prove_s": prove_s, "encode_s": encode_s,
        "list_bytes": bytes.len(), "proof_bytes": proof_bytes,
        "state_bytes": 64 * (n + 1), "framing_bytes": bytes.len() - proof_bytes - 64 * (n + 1),
        "statement": {"h_start": hex_state(&list.states[0]), "h_end": hex_state(&list.states[n]),
                      "n_blocks": n * blocks},
        "per_leaf": per_leaf, "leaf": setup.info(),
        "maxrss_bytes": maxrss_bytes(), "build": build_info(),
    })
}

fn cmd_leaves_verify(a: &Args) -> Value {
    let blocks = a.usize("blocks", 1024);
    let reps = a.usize("reps", 1);
    let claim = a.claim();
    let t = Instant::now();
    let bytes = fs::read(a.path("file")).expect("read the leaf list");
    let read_s = secs_since(t);
    let t = Instant::now();
    let setup = LeafSetup::new(blocks);
    let setup_s = secs_since(t);
    let rss_after_setup = maxrss_bytes();
    let mut runs = Vec::with_capacity(reps);
    for _ in 0..reps {
        let t = Instant::now();
        let r = verify_list(&setup, &bytes, &claim).expect("the leaf list verifies");
        runs.push(json!({"verify_s": secs_since(t), "detail": r}));
    }
    let statement = runs.last().expect("one verification at least")["detail"]["statement"].clone();
    let mut rec = json!({
        "cmd": "leaves-verify", "blocks_per_leaf": blocks, "bytes": bytes.len(), "read_s": read_s,
        "setup_s": setup_s, "verify_s": runs.iter().map(|r| r["verify_s"].clone()).collect::<Vec<_>>(),
        "statement": statement,
        "runs": runs, "leaf": setup.info(), "maxrss_bytes_after_setup": rss_after_setup,
    });
    if a.flag("tamper") {
        rec["tamper"] = leaves_tamper(&setup, &bytes, &claim);
    }
    rec["maxrss_bytes"] = json!(maxrss_bytes());
    rec["build"] = build_info();
    rec
}

/// Negative tests on the leaf list; every case must be refused.
fn leaves_tamper(setup: &LeafSetup, bytes: &[u8], claim: &Claim) -> Value {
    let list = || LeafList::decode(bytes).expect("an honest list decodes");
    let same = || Claim {
        h_end: claim.h_end,
        n_blocks: claim.n_blocks,
    };
    let mut cases: Vec<(&str, Vec<u8>, Claim)> = Vec::new();
    let mut l = list();
    l.states[1][0] ^= 1;
    cases.push(("interior boundary state h_1 flipped", l.encode(), same()));
    let mut l = list();
    let n = l.proofs.len();
    l.states[n][3] ^= 1 << 31;
    cases.push(("final state flipped, claim open", l.encode(), Claim { h_end: None, ..same() }));
    let mut l = list();
    l.states[0][0] ^= 1;
    cases.push(("initial state flipped", l.encode(), same()));
    let mut l = list();
    l.proofs.swap(0, 1);
    cases.push(("leaf proofs 0 and 1 swapped", l.encode(), same()));
    let mut l = list();
    l.proofs.pop();
    l.states.pop();
    cases.push(("last leaf dropped (claim kept)", l.encode(), same()));
    let mut l = list();
    l.proofs.remove(1);
    l.states.remove(1);
    cases.push(("leaf 1 removed, states closed up", l.encode(), same()));
    let mut l = list();
    let p = l.proofs[1].clone();
    l.proofs.push(p);
    let h = l.states[2];
    l.states.push(h);
    cases.push(("leaf 1 appended again", l.encode(), Claim { h_end: None, n_blocks: None }));
    let mut l = list();
    let k = l.proofs[1].len() / 2;
    l.proofs[1][k] ^= 0x10;
    cases.push(("proof byte flipped mid leaf 1", l.encode(), same()));
    let mut t = bytes.to_vec();
    t.truncate(bytes.len() - 1);
    cases.push(("truncated by one byte", t, same()));
    let mut wrong = same();
    wrong.n_blocks = Some(claim.n_blocks.unwrap_or(0) + setup.blocks as u64);
    cases.push(("honest list, wrong claimed count", bytes.to_vec(), wrong));
    let mut wrong = same();
    wrong.h_end = Some({
        let mut h = claim.h_end.unwrap_or([0u32; 16]);
        h[15] ^= 1;
        h
    });
    cases.push(("honest list, wrong claimed h_end", bytes.to_vec(), wrong));
    let rows: Vec<Value> = cases
        .into_iter()
        .map(|(name, bad, c)| {
            let t = Instant::now();
            let r = verify_list(setup, &bad, &c);
            json!({"case": name, "rejected": r.is_err(), "error": r.err(), "ms": ms_since(t)})
        })
        .collect();
    let all = rows.iter().all(|r| r["rejected"] == json!(true));
    json!({"all_rejected": all, "cases": rows})
}

/// Which leaf sizes the tower's leaf profile accepts, for the BLAKE3 chain
/// leaf and for a SHA-256 chain leaf built like the compiler driver's (one
/// gate row per hash, `nu = max(7, ceil(log2 n))`, exact count). This is the
/// check `tower::chain::assert_leaf_supported` makes before any work:
/// `PcsParams::ligerito_prover_config()` at the leaf's dense size, which for
/// an affine profile succeeds only at a shape listed in flock-core's
/// `AFFINE_LADDERS`.
fn cmd_ladders(_a: &Args) -> Value {
    use flock_core::{
        pcs::ligerito::LigeritoProfile,
        schedule::{IoWord, Registry},
    };
    use flock_prover::r1cs_hashes::sha2;
    // The compiler driver's SHA-256 gate schema (baselines/flock/compiler/chain).
    let sha2_schema = || {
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
    };
    let profiles = [
        LigeritoProfile::FastAffine,
        LigeritoProfile::Fast,
        LigeritoProfile::SlimAffine,
    ];
    let mut rows = Vec::new();
    let counts: Vec<usize> = [100, 128, 256, 512, 1024, 2048, 4096, 1 << 14, 1 << 16, 1 << 17]
        .into_iter()
        .chain([1 << 18, 1 << 19, 1 << 20])
        .collect();
    for family in ["blake3", "sha256"] {
        for &n in &counts {
            if family == "blake3" && !n.is_power_of_two() {
                continue; // the chain leaf asserts a power-of-two block count
            }
            let nu = if family == "blake3" {
                n.trailing_zeros() as usize
            } else {
                (7..).find(|&v| (1usize << v) >= n).unwrap()
            };
            let table = if family == "blake3" {
                TableType::from_block_r1cs(&build_block_r1cs(nu)).with_io_schema(io_schema())
            } else {
                TableType::from_block_r1cs(&sha2::build_block_r1cs(nu)).with_io_schema(sha2_schema())
            };
            let reg = Registry::new(vec![table], nu);
            let union = UnionInstance::new(&reg, vec![n]);
            let m = union.dense_m();
            let mut ok = BTreeMap::new();
            for p in profiles {
                let batch = embedded_initial_k_or_default(m, p);
                let pcs = PcsParams {
                    m,
                    log_inv_rate: p.log_inv_rate(),
                    profile: p,
                    log_batch_size: batch,
                    num_lanes: union.commit_lanes(batch),
                    merkle_hash: HashKind::Blake3,
                };
                ok.insert(
                    p.as_str().to_string(),
                    json!({"initial_k": batch, "registered": pcs.ligerito_prover_config().is_ok()}),
                );
            }
            rows.push(json!({
                "family": family, "hashes_per_leaf": n, "nu": nu, "dense_m": m,
                "log_n": m - 7, "registry_digest": hex(&reg.digest()), "profiles": ok,
            }));
        }
    }
    json!({"cmd": "ladders", "rows": rows,
           "leaf_shape_registry_digest_at_1024": hex(&build_leaf_shape(1024).shape.registry.digest())})
}

fn cmd_native(a: &Args) -> Value {
    let n_leaves = a.usize("leaves", 4);
    let blocks = a.usize("blocks", 1024);
    let t = Instant::now();
    let mut h = [0u32; 16];
    let mut boundaries = vec![hex_state(&h)];
    for _ in 0..n_leaves {
        h = native_chain(h, blocks);
        boundaries.push(hex_state(&h));
    }
    json!({"cmd": "native", "n_leaves": n_leaves, "blocks_per_leaf": blocks,
           "n_blocks": n_leaves * blocks, "boundaries": boundaries, "ms": ms_since(t)})
}

// ---------------------------------------------------------------------------
// Plumbing
// ---------------------------------------------------------------------------

fn ms_since(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}
fn secs_since(t: Instant) -> f64 {
    t.elapsed().as_secs_f64()
}
fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}
/// A state as 128 hex digits of its 64 little-endian bytes.
fn hex_state(h: &[u32; 16]) -> String {
    hex(&state_bytes(h))
}
fn unhex_state(s: &str) -> [u32; 16] {
    assert_eq!(s.len(), 128, "a state is 128 hex digits");
    let b: Vec<u8> = (0..64)
        .map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).expect("hex"))
        .collect();
    state_from_bytes(&b)
}
/// Peak RSS of this process so far (getrusage; bytes on macOS, KiB on Linux).
fn maxrss_bytes() -> u64 {
    let mut ru: libc::rusage = unsafe { std::mem::zeroed() };
    unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut ru) };
    let v = ru.ru_maxrss as u64;
    if cfg!(target_os = "macos") { v } else { v * 1024 }
}
fn build_info() -> Value {
    json!({
        "target_arch": env::consts::ARCH, "os": env::consts::OS,
        "debug_assertions": cfg!(debug_assertions), "neon": cfg!(target_feature = "neon"),
        "rayon_threads": rayon::current_num_threads(),
        "env_RAYON_NUM_THREADS": env::var("RAYON_NUM_THREADS").ok(),
        "env_TOWER_LEAF_ZC": env::var("TOWER_LEAF_ZC").ok(),
        "env_TOWER_OUTER_ZC": env::var("TOWER_OUTER_ZC").ok(),
        "leaf_zerocheck": if leaf_ag() { "ag" } else { "rs" },
    })
}

struct Args(BTreeMap<String, String>);
impl Args {
    fn parse(v: &[String]) -> Self {
        let mut m = BTreeMap::new();
        let mut i = 0;
        while i < v.len() {
            let k = v[i]
                .strip_prefix("--")
                .unwrap_or_else(|| panic!("bad argument {}", v[i]))
                .to_string();
            if i + 1 < v.len() && !v[i + 1].starts_with("--") {
                m.insert(k, v[i + 1].clone());
                i += 2;
            } else {
                m.insert(k, "1".to_string());
                i += 1;
            }
        }
        Args(m)
    }
    fn usize(&self, k: &str, d: usize) -> usize {
        self.0.get(k).map_or(d, |s| s.parse().expect("an integer"))
    }
    fn flag(&self, k: &str) -> bool {
        self.0.contains_key(k)
    }
    fn path(&self, k: &str) -> PathBuf {
        PathBuf::from(self.0.get(k).unwrap_or_else(|| panic!("--{k} is required")))
    }
    fn claim(&self) -> Claim {
        Claim {
            h_end: self.0.get("claim-h-end").map(|s| unhex_state(s)),
            n_blocks: self.0.get("claim-n-blocks").map(|s| s.parse().expect("an integer")),
        }
    }
}

fn emit(out: Option<&Path>, name: &str, v: &Value) {
    let s = serde_json::to_string_pretty(v).unwrap();
    if let Some(d) = out {
        fs::create_dir_all(d).unwrap();
        fs::write(d.join(name), &s).unwrap();
    }
    println!("{s}");
}

fn main() {
    let argv: Vec<String> = env::args().skip(1).collect();
    let (cmd, rest) = argv.split_first().expect("a subcommand");
    let a = Args::parse(rest);
    let rec = match cmd.as_str() {
        "tower-prove" => cmd_tower_prove(&a),
        "tower-verify" => cmd_tower_verify(&a),
        "leaves-prove" => cmd_leaves_prove(&a),
        "leaves-verify" => cmd_leaves_verify(&a),
        "native" => cmd_native(&a),
        "ladders" => cmd_ladders(&a),
        other => panic!("unknown subcommand {other}"),
    };
    let record = a.0.get("record").map(PathBuf::from);
    emit(record.as_deref(), "record.json", &rec);
}
