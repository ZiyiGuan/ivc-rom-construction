//! Iterated SHA-256 (h_{i+1} = SHA-256(h_i), 32-byte values) proved with
//! Flock's CIRCUIT prover: one SHA-256 compression gate per hash, consecutive
//! gates linked by copy constraints (Flock's wiring argument), so the
//! intermediate states stay inside the committed witness.
//!
//! Statement of one proof: (N, h_start, h_end) with h_end = SHA-256^N(h_start).
//! Public words of the circuit (8 x 128-bit):
//!   0,1  the SHA-256 IV            (fixed, digest-bound)
//!   2,3  the padding words M[8..16] = 0x80000000,0,..,0,256 (fixed, digest-bound)
//!   4,5  h_start as message words  (statement)
//!   6,7  h_end as output words     (statement)
//! Wires: IV -> every gate's H_in; padding -> every gate's M[8..16];
//! h_start -> gate 0's M[0..8]; gate g's H_out -> gate g+1's M[0..8];
//! gate N-1's H_out -> h_end.  This is the same mechanism as Flock's own
//! `sha256_binary_tree_circuit` test (crates/flock-prover/tests/circuit_wiring.rs).
//!
//! Subcommands (JSON on stdout or in the --out directory):
//!   prove    --n N [--h0 HEX] --out DIR [--opt]
//!   verify   --dir DIR [--reps R]
//!   tamper   --dir DIR
//!   naive    --n N [--every 100] --out DIR [--opt]
//!   binary   --n N [--every 100] [--min-hashes M] --out DIR [--opt]
//!   incremental --n N [--every 100] [--min-hashes M] [--max-hashes X] --out DIR [--opt]
//!               [--prefix-write all|last|none]
//!   final    --n N [--every 100] [--min-hashes M] [--max-hashes X] --out DIR [--opt]
//!               (one release at the end: the last release of incremental, nothing before it)
//!   verify-prefix  --file F --every E --min-hashes M [--max-hashes X] [--opt] [--reps R]
//!   verify-prefixes --dir D --every E --min-hashes M [--max-hashes X] [--opt] [--reps R] [--follow] [--out F]
//!   prefix-tamper   --file F --every E --min-hashes M [--max-hashes X] [--opt]
//!   cover    --n N [--every 100] [--min-hashes M] [--max-hashes X] [--t T] [--all]
//!   replay   --n N [--every E] [--reps R]   (native recomputation control)
//!   selftest [--n N]
//! The prefix encoding, its schedule and its verifier are in prefix.rs.
//!
//! The application hash is a build option. The default
//! build is the SHA-256 chain above (sha.rs). With `--features blake3-chain` the same driver proves the
//! BLAKE3 compression chain of Flock's recursion tower instead (blake.rs: 64-byte states, the tower leaf's
//! circuit and statement). Schedules, prefix encoding, verification and logs are shared; prefixes of the
//! two chains are told apart by their parameters and a header flag.

#[cfg_attr(not(feature = "blake3-chain"), path = "sha.rs")]
#[cfg_attr(feature = "blake3-chain", path = "blake.rs")]
mod hash;
mod prefix;

use hash::{DOMAIN, MIN_NU, STATE_BYTES, St, build_circuit, chain_compressions, native_chain, public_words};

use std::{
    borrow::Cow,
    collections::{BTreeMap, BTreeSet},
    env, fs,
    io::Write,
    path::{Path, PathBuf},
    time::Instant,
};

use flock_core::{
    field::F128,
    lincheck::LincheckCircuit,
    pcs::{
        PcsParams,
        ligerito::{LigeritoProfile, embedded_initial_k_or_default},
    },
    proof::R1csProofCircuitMerged,
    r1cs::BlockR1cs,
};
use flock_prover::{
    challenger::FsChallenger,
    pcs::Commitment,
    prover::{UnionSlotProverInput, prove_fast_ligerito_union_circuit},
    schedule::{Registry, TableType},
    union::UnionInstance,
    verifier::verify_ligerito_union_circuit,
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}

fn proc_status_kib(key: &str) -> Option<u64> {
    let s = fs::read_to_string("/proc/self/status").ok()?;
    for line in s.lines() {
        if let Some(rest) = line.strip_prefix(key) {
            return rest.trim_start_matches(':').split_whitespace().next()?.parse().ok();
        }
    }
    None
}
fn mem() -> Value {
    json!({
        "vmrss_mib": proc_status_kib("VmRSS").map(|k| k as f64 / 1024.0),
        "vmhwm_mib": proc_status_kib("VmHWM").map(|k| k as f64 / 1024.0),
        "process_peak_mib": process_peak_mib(),
    })
}

/// Process-wide resident peak, kept across the per-proof resets of VmHWM below.
static PROC_PEAK_KIB: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
fn hwm_read_kib() -> u64 {
    let h = proc_status_kib("VmHWM").unwrap_or(0);
    PROC_PEAK_KIB.fetch_max(h, std::sync::atomic::Ordering::Relaxed);
    h
}
/// Fold the current VmHWM into the process peak, then reset VmHWM to the
/// current RSS (`echo 5 > /proc/self/clear_refs`), so the next read gives the
/// peak of the phase that follows.
fn hwm_reset() -> bool {
    hwm_read_kib();
    // FLOCK_CHAIN_HWM_RESET=0 keeps the kernel's peak untouched, so that
    // /usr/bin/time's max RSS stays the process peak; peak_rss_mib is then the
    // running process peak rather than the peak of one proof.
    if env::var("FLOCK_CHAIN_HWM_RESET").as_deref() == Ok("0") {
        return false;
    }
    fs::write("/proc/self/clear_refs", "5").is_ok()
}
fn process_peak_mib() -> f64 {
    hwm_read_kib();
    PROC_PEAK_KIB.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1024.0
}
/// (user, sys) CPU seconds of this process so far (getrusage RUSAGE_SELF).
fn cpu_s() -> (f64, f64) {
    let mut ru: libc::rusage = unsafe { std::mem::zeroed() };
    unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut ru) };
    let tv = |t: libc::timeval| t.tv_sec as f64 + t.tv_usec as f64 * 1e-6;
    (tv(ru.ru_utime), tv(ru.ru_stime))
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}
/// A chain state from hex (STATE_BYTES bytes).
fn unhex_state(s: &str) -> St {
    assert_eq!(s.len(), 2 * STATE_BYTES, "expected {} hex chars", 2 * STATE_BYTES);
    let mut out = [0u8; STATE_BYTES];
    for i in 0..STATE_BYTES {
        out[i] = u8::from_str_radix(&s[2 * i..2 * i + 2], 16).expect("hex");
    }
    out
}

/// 4 u32 per 128-bit word, LSB-first (Flock's BatchMajor bit layout, as in
/// its circuit_wiring test's `pack_u32_words`).
pub(crate) fn pack_u32_words(u32s: &[u32]) -> Vec<F128> {
    assert!(u32s.len() % 4 == 0);
    u32s.chunks(4)
        .map(|c| F128::new(c[0] as u64 | ((c[1] as u64) << 32), c[2] as u64 | ((c[3] as u64) << 32)))
        .collect()
}

fn nu_for(n: usize) -> usize {
    // One gate row per hash; nu >= MIN_NU keeps the commitment at or above Flock's smallest
    // embedded Ligerito config (union::MIN_DENSE_M; 7 for SHA-256, 8 for BLAKE3).
    let mut nu = MIN_NU;
    while (1usize << nu) < n {
        nu += 1;
    }
    nu
}

/// The SHA-256 block R1CS (independent of the statement and of the height:
/// the per-block matrices A_0, B_0, C_0 are shared by every clone through
/// their Arc storage, and the lincheck's CSC transpose is per block) plus one
/// registry per height nu (its digest binds nu and hashes the matrices).
/// `Shapes::new(nu)` + `ensure(nu)` is exactly the per-height setup of Flock's
/// own circuit tests (`build_block_r1cs(nu)`); the naive and binary schedules
/// build the block R1CS once and add one registry per height they need.
struct Shapes {
    r1cs: BlockR1cs,
    regs: BTreeMap<usize, Registry>,
    log: Vec<Value>,
}
impl Shapes {
    fn new(nu0: usize) -> Self {
        let m0 = mem();
        let t = Instant::now();
        let r1cs = hash::build_block_r1cs(nu0);
        let r1cs_ms = ms(t);
        let t = Instant::now();
        let _ = r1cs.csc_lincheck_circuit();
        let csc_ms = ms(t);
        let log = vec![json!({"what": "block_r1cs", "nu0": nu0, "build_block_r1cs_ms": r1cs_ms,
                              "csc_lincheck_circuit_ms": csc_ms, "mem_before": m0, "mem_after": mem()})];
        Shapes { r1cs, regs: BTreeMap::new(), log }
    }
    /// Make sure the registry of height nu exists; returns the ms spent.
    fn ensure(&mut self, nu: usize) -> f64 {
        if self.regs.contains_key(&nu) {
            return 0.0;
        }
        let t = Instant::now();
        let reg = Registry::new(
            vec![TableType::from_block_r1cs(&self.r1cs).with_io_schema(hash::schema())],
            nu,
        );
        let new_ms = ms(t);
        let t = Instant::now();
        let _ = reg.digest();
        let digest_ms = ms(t);
        self.regs.insert(nu, reg);
        self.log.push(json!({"what": "registry", "nu": nu, "new_ms": new_ms, "digest_ms": digest_ms, "mem_after": mem()}));
        new_ms + digest_ms
    }
    fn total_ms(&self) -> f64 {
        self.log.iter().map(|v| {
            ["build_block_r1cs_ms", "csc_lincheck_circuit_ms", "new_ms", "digest_ms"].iter()
                .map(|k| v[*k].as_f64().unwrap_or(0.0)).sum::<f64>()
        }).sum()
    }
}

/// What one proof needs from the setup.
struct Shape<'a> {
    nu: usize,
    registry: &'a Registry,
    lc: &'a dyn LincheckCircuit,
}
impl Shapes {
    fn get(&self, nu: usize) -> Shape<'_> {
        Shape { nu, registry: &self.regs[&nu], lc: self.r1cs.csc_lincheck_circuit() }
    }
}

#[derive(Clone)]
struct Statement {
    n: usize,
    h_start: St,
    h_end: St,
}
impl Statement {
    fn to_json(&self) -> Value {
        json!({"n": self.n, "h_start": hex(&self.h_start), "h_end": hex(&self.h_end),
               "domain": String::from_utf8_lossy(DOMAIN)})
    }
    fn from_json(v: &Value) -> Self {
        Statement {
            n: v["n"].as_u64().expect("n") as usize,
            h_start: unhex_state(v["h_start"].as_str().expect("h_start")),
            h_end: unhex_state(v["h_end"].as_str().expect("h_end")),
        }
    }
}

fn pcs_params(union: &UnionInstance<'_>) -> PcsParams {
    // Same parameters as Flock's Sha256HybridSetup::new / its circuit tests:
    // the default `Fast` Ligerito profile, rate 1/2, default Merkle hash.
    let m = union.dense_m();
    let profile = LigeritoProfile::Fast;
    let batch = embedded_initial_k_or_default(m, profile);
    PcsParams {
        m,
        log_inv_rate: profile.log_inv_rate(),
        log_batch_size: batch,
        profile,
        num_lanes: union.commit_lanes(batch),
        merkle_hash: Default::default(),
    }
}

struct Proved {
    bytes: Vec<u8>,
    rec: Value,
}

/// Prove one statement from its boundary state: recompute the N compressions
/// from h_start (native), build the circuit, generate the witness in place,
/// prove, serialize.
fn prove_statement(shape: &Shape<'_>, h_start: &St, n: usize, opt: bool) -> (Statement, Proved) {
    let rss_before = proc_status_kib("VmRSS").map(|k| k as f64 / 1024.0);
    let reset_ok = hwm_reset();
    let (u0, s0) = cpu_s();
    let t_all = Instant::now();
    let t = Instant::now();
    let (comps, h_end) = chain_compressions(h_start, n);
    let native_ms = ms(t);
    let st = Statement { n, h_start: *h_start, h_end };
    let t = Instant::now();
    let circuit = build_circuit(shape, n, opt);
    let union = UnionInstance::new(shape.registry, vec![n]);
    let params = pcs_params(&union);
    let public = public_words(&st);
    let circuit_ms = ms(t);
    let lc = shape.lc;
    let nu = shape.nu;
    let t = Instant::now();
    let mut ch = FsChallenger::new(DOMAIN);
    let comps_ref: &[hash::Compression] = &comps;
    let slot = UnionSlotProverInput::in_place(
        move |dst| hash::witness_into(comps_ref, nu, dst),
        lc,
    );
    let (proof, commitment, _claims) =
        prove_fast_ligerito_union_circuit(&union, &circuit, &public, &params, vec![slot], Vec::new(), &mut ch);
    let prove_ms = ms(t);
    let t = Instant::now();
    let bytes = bincode::serialize(&(&commitment, &proof)).expect("serialize");
    let ser_ms = ms(t);
    let total_ms = ms(t_all);
    let (u1, s1) = cpu_s();
    let peak_mib = hwm_read_kib() as f64 / 1024.0;
    drop(proof);
    drop(commitment);
    let rec = json!({
        "rss_before_mib": rss_before, "peak_rss_mib": peak_mib, "hwm_reset_ok": reset_ok,
        "cpu_user_s": u1 - u0, "cpu_sys_s": s1 - s0,
        "n": n, "nu": nu, "dense_m": params.m, "log_batch_size": params.log_batch_size,
        "num_lanes": params.num_lanes, "profile": params.profile.as_str(),
        "merkle_hash": format!("{:?}", params.merkle_hash),
        "h_start": hex(h_start), "h_end": hex(&h_end),
        "native_ms": native_ms, "circuit_ms": circuit_ms, "prove_ms": prove_ms, "serialize_ms": ser_ms,
        "total_ms": total_ms, "proof_bytes": bytes.len(), "mem_after": mem(),
    });
    (st, Proved { bytes, rec })
}

/// Prove a CLAIMED statement from an arbitrary witness (for the tamper tests:
/// an honest prover asked to prove a false claim, or a witness whose
/// consecutive gates are not linked).
fn prove_bytes_raw(shape: &Shape<'_>, st: &Statement, comps: &[hash::Compression], opt: bool) -> Vec<u8> {
    let circuit = build_circuit(shape, st.n, opt);
    let union = UnionInstance::new(shape.registry, vec![st.n]);
    let params = pcs_params(&union);
    let public = public_words(st);
    let nu = shape.nu;
    let mut ch = FsChallenger::new(DOMAIN);
    let slot = UnionSlotProverInput::in_place(
        move |dst| hash::witness_into(comps, nu, dst),
        shape.lc,
    );
    let (proof, commitment, _) =
        prove_fast_ligerito_union_circuit(&union, &circuit, &public, &params, vec![slot], Vec::new(), &mut ch);
    bincode::serialize(&(&commitment, &proof)).expect("serialize")
}

fn verify_bytes(shape: &Shape<'_>, st: &Statement, bytes: &[u8], opt: bool) -> Result<(), String> {
    let (commitment, proof): (Commitment, R1csProofCircuitMerged) =
        bincode::deserialize(bytes).map_err(|e| format!("deserialize: {e}"))?;
    verify_parsed(shape, st, &commitment, &proof, opt)
}

fn verify_parsed(
    shape: &Shape<'_>,
    st: &Statement,
    commitment: &Commitment,
    proof: &R1csProofCircuitMerged,
    opt: bool,
) -> Result<(), String> {
    let circuit = build_circuit(shape, st.n, opt);
    let union = UnionInstance::new(shape.registry, vec![st.n]);
    let params = pcs_params(&union);
    let public = public_words(st);
    let lcs: [&dyn LincheckCircuit; 1] = [shape.lc];
    let mut ch = FsChallenger::new(DOMAIN);
    verify_ligerito_union_circuit(&union, &circuit, &public, &lcs, commitment, proof, &params, &mut ch)
        .map(|_| ())
        .map_err(|e| format!("{e:?}"))
}

fn write_proof(dir: &Path, stem: &str, st: &Statement, opt: bool, bytes: &[u8]) {
    fs::create_dir_all(dir).expect("mkdir");
    fs::write(dir.join(format!("{stem}.bin")), bytes).expect("write proof");
    let mut s = st.to_json();
    s["opt"] = json!(opt);
    s["proof_file"] = json!(format!("{stem}.bin"));
    fs::write(dir.join(format!("{stem}.json")), serde_json::to_string_pretty(&s).unwrap()).expect("write stmt");
}

fn build_info() -> Value {
    json!({
        "target_features": {
            "avx2": cfg!(target_feature = "avx2"), "avx512f": cfg!(target_feature = "avx512f"),
            "vpclmulqdq": cfg!(target_feature = "vpclmulqdq"), "pclmulqdq": cfg!(target_feature = "pclmulqdq"),
            "gfni": cfg!(target_feature = "gfni"), "sha": cfg!(target_feature = "sha"),
            "neon": cfg!(target_feature = "neon"),
        },
        "debug_assertions": cfg!(debug_assertions),
        "rayon_threads": rayon::current_num_threads(),
        "env_RAYON_NUM_THREADS": env::var("RAYON_NUM_THREADS").ok(),
        "env_PCS_TRACE": env::var("PCS_TRACE").ok(),
        "domain": String::from_utf8_lossy(DOMAIN),
        "hash": hash::NAME,
    })
}

struct Args(BTreeMap<String, String>);
impl Args {
    fn parse(v: &[String]) -> Self {
        let mut m = BTreeMap::new();
        let mut i = 0;
        while i < v.len() {
            let k = v[i].strip_prefix("--").unwrap_or_else(|| panic!("bad arg {}", v[i])).to_string();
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
    fn get(&self, k: &str) -> Option<&str> {
        self.0.get(k).map(|s| s.as_str())
    }
    fn usize(&self, k: &str, d: usize) -> usize {
        self.get(k).map(|s| s.parse().expect("integer")).unwrap_or(d)
    }
    fn flag(&self, k: &str) -> bool {
        self.0.contains_key(k)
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

/// Canonical setup for one height (as in Flock's tests): build_block_r1cs(nu) + its registry.
fn canonical(nu: usize) -> Shapes {
    let mut sh = Shapes::new(nu);
    sh.ensure(nu);
    sh
}

/// Setup only (the statement-independent part of every prove/verify process),
/// so that its cost can be measured on its own.
fn cmd_setup(a: &Args) {
    let t_proc = Instant::now();
    let nu = nu_for(a.usize("n", 0));
    let (u0, s0) = cpu_s();
    let shapes = canonical(nu);
    let (u1, s1) = cpu_s();
    let rec = json!({"mode": "setup", "nu": nu, "setup_ms": shapes.total_ms(), "setup_log": shapes.log,
                     "cpu_user_s": u1 - u0, "cpu_sys_s": s1 - s0, "process_ms_to_here": ms(t_proc),
                     "mem_end": mem(), "build": build_info()});
    println!("{}", serde_json::to_string_pretty(&rec).unwrap());
}

fn cmd_prove(a: &Args) {
    let t_proc = Instant::now();
    let n = a.usize("n", 0);
    let opt = a.flag("opt");
    let out = PathBuf::from(a.get("out").expect("--out"));
    let h0 = a.get("h0").map(unhex_state).unwrap_or([0u8; STATE_BYTES]);
    let mem0 = mem();
    let nu = nu_for(n);
    let shapes = canonical(nu);
    let mem_setup = mem();
    let (st, p) = prove_statement(&shapes.get(nu), &h0, n, opt);
    let t = Instant::now();
    write_proof(&out, "proof", &st, opt, &p.bytes);
    let write_ms = ms(t);
    let rec = json!({
        "mode": "prove", "opt": opt, "build": build_info(), "setup_ms": shapes.total_ms(), "setup_log": shapes.log,
        "mem_start": mem0, "mem_after_setup": mem_setup, "proof": p.rec, "write_ms": write_ms,
        "process_ms_to_here": ms(t_proc), "mem_end": mem(),
    });
    emit(Some(&out), "prove.json", &rec);
}

fn cmd_verify(a: &Args) {
    let t_proc = Instant::now();
    let dir = PathBuf::from(a.get("dir").expect("--dir"));
    let stem = a.get("stem").unwrap_or("proof").to_string();
    let reps = a.usize("reps", 1);
    let sj: Value = serde_json::from_str(&fs::read_to_string(dir.join(format!("{stem}.json"))).unwrap()).unwrap();
    let st = Statement::from_json(&sj);
    let opt = sj["opt"].as_bool().unwrap_or(false);
    let t = Instant::now();
    let bytes = fs::read(dir.join(format!("{stem}.bin"))).expect("read proof");
    let read_ms = ms(t);
    let t = Instant::now();
    let nu = nu_for(st.n);
    let shapes = canonical(nu);
    let shape_ms = ms(t);
    let mem_setup = mem();
    let mut runs = Vec::new();
    let mut all_ok = true;
    for _ in 0..reps {
        let t = Instant::now();
        let r = verify_bytes(&shapes.get(nu), &st, &bytes, opt);
        let v_ms = ms(t);
        all_ok &= r.is_ok();
        runs.push(json!({"verify_ms": v_ms, "ok": r.is_ok(), "err": r.err()}));
    }
    let rec = json!({
        "mode": "verify", "stem": stem, "statement": st.to_json(), "opt": opt, "proof_bytes": bytes.len(),
        "read_ms": read_ms, "verifier_setup_ms": shape_ms, "setup_log": shapes.log, "mem_after_setup": mem_setup,
        "runs": runs, "accepted": all_ok, "process_ms_to_here": ms(t_proc), "mem_end": mem(), "build": build_info(),
    });
    println!("{}", serde_json::to_string_pretty(&rec).unwrap());
    if !all_ok {
        std::process::exit(1);
    }
}

fn cmd_tamper(a: &Args) {
    let dir = PathBuf::from(a.get("dir").expect("--dir"));
    let stem = a.get("stem").unwrap_or("proof").to_string();
    let sj: Value = serde_json::from_str(&fs::read_to_string(dir.join(format!("{stem}.json"))).unwrap()).unwrap();
    let st = Statement::from_json(&sj);
    let opt = sj["opt"].as_bool().unwrap_or(false);
    let bytes = fs::read(dir.join(format!("{stem}.bin"))).expect("read proof");
    let nu = nu_for(st.n);
    let mut shapes = canonical(nu);
    let mut res = serde_json::Map::new();
    let r0 = verify_bytes(&shapes.get(nu), &st, &bytes, opt);
    res.insert("untampered_before".into(), json!({"accepted": r0.is_ok(), "err": r0.err()}));
    // (1) one bit flip in the middle of the proof bytes
    {
        let mut b = bytes.clone();
        let pos = b.len() / 2;
        b[pos] ^= 0x01;
        let r = verify_bytes(&shapes.get(nu), &st, &b, opt);
        res.insert("bitflip_middle".into(), json!({"byte": pos, "bit": 0, "accepted": r.is_ok(), "err": r.err()}));
    }
    // (2) 32 more single-bit flips spread over the whole proof
    {
        let k = 32usize;
        let mut accepted = Vec::new();
        let mut reasons: BTreeMap<String, usize> = BTreeMap::new();
        for i in 0..k {
            let pos = (i * bytes.len()) / k + (i % 7);
            let pos = pos.min(bytes.len() - 1);
            let mut b = bytes.clone();
            b[pos] ^= 1 << (i % 8);
            match verify_bytes(&shapes.get(nu), &st, &b, opt) {
                Ok(()) => accepted.push(pos),
                Err(e) => {
                    let key: String = e.chars().take_while(|c| *c != '(' && *c != ':' && *c != ' ').collect();
                    *reasons.entry(key).or_default() += 1;
                }
            }
        }
        res.insert("bitflips_spread".into(), json!({"flips": k, "accepted_positions": accepted, "reject_reasons": reasons}));
    }
    // (3) a wrong h_N (one bit of the claimed digest flipped)
    {
        let mut bad = st.clone();
        bad.h_end[31] ^= 0x01;
        let r = verify_bytes(&shapes.get(nu), &bad, &bytes, opt);
        res.insert("wrong_h_end".into(), json!({"h_end": hex(&bad.h_end), "accepted": r.is_ok(), "err": r.err()}));
    }
    // (4) a wrong h_0
    {
        let mut bad = st.clone();
        bad.h_start[0] ^= 0x80;
        let r = verify_bytes(&shapes.get(nu), &bad, &bytes, opt);
        res.insert("wrong_h_start".into(), json!({"accepted": r.is_ok(), "err": r.err()}));
    }
    // (5) a wrong N
    {
        let mut bad = st.clone();
        bad.n = st.n - 1;
        let nu2 = nu_for(bad.n);
        shapes.ensure(nu2);
        let r = verify_bytes(&shapes.get(nu2), &bad, &bytes, opt);
        res.insert("wrong_n".into(), json!({"n": bad.n, "accepted": r.is_ok(), "err": r.err()}));
    }
    // (6) an honest prover asked to prove a FALSE h_N (true witness, wrong public output)
    let (comps, h_end) = chain_compressions(&st.h_start, st.n);
    assert_eq!(h_end, st.h_end);
    {
        let mut bad = st.clone();
        bad.h_end[31] ^= 0x01;
        let b = prove_bytes_raw(&shapes.get(nu), &bad, &comps, opt);
        let r = verify_bytes(&shapes.get(nu), &bad, &b, opt);
        res.insert("prover_claims_false_h_end".into(), json!({"accepted": r.is_ok(), "err": r.err()}));
    }
    // (7) a TRUE statement proved from a witness with one broken link: gate n/2
    //     hashes a different message (every gate still satisfies SHA-256)
    {
        let mut c2 = comps.clone();
        c2[st.n / 2].1[0] ^= 1;
        let b = prove_bytes_raw(&shapes.get(nu), &st, &c2, opt);
        let r = verify_bytes(&shapes.get(nu), &st, &b, opt);
        res.insert("broken_link_witness".into(), json!({"gate": st.n / 2, "accepted": r.is_ok(), "err": r.err()}));
    }
    // (8) the honest proof re-made in this process verifies (determinism check)
    {
        let b = prove_bytes_raw(&shapes.get(nu), &st, &comps, opt);
        let r = verify_bytes(&shapes.get(nu), &st, &b, opt);
        res.insert("honest_reproved".into(), json!({"accepted": r.is_ok(), "err": r.err(), "same_bytes_as_file": b == bytes}));
    }
    let r1 = verify_bytes(&shapes.get(nu), &st, &bytes, opt);
    res.insert("untampered_after".into(), json!({"accepted": r1.is_ok(), "err": r1.err()}));
    let ok = res["untampered_before"]["accepted"] == json!(true)
        && res["untampered_after"]["accepted"] == json!(true)
        && res["bitflip_middle"]["accepted"] == json!(false)
        && res["bitflips_spread"]["accepted_positions"].as_array().map(|v| v.is_empty()) == Some(true)
        && res["wrong_h_end"]["accepted"] == json!(false)
        && res["wrong_h_start"]["accepted"] == json!(false)
        && res["wrong_n"]["accepted"] == json!(false)
        && res["prover_claims_false_h_end"]["accepted"] == json!(false)
        && res["broken_link_witness"]["accepted"] == json!(false)
        && res["honest_reproved"]["accepted"] == json!(true);
    let rec = json!({"mode": "tamper", "stem": stem, "statement": st.to_json(), "proof_bytes": bytes.len(), "results": res, "all_as_expected": ok});
    println!("{}", serde_json::to_string_pretty(&rec).unwrap());
    if !ok {
        std::process::exit(1);
    }
}

fn publications(n: usize, every: usize) -> Vec<usize> {
    let mut v: Vec<usize> = (1..).map(|t| t * every).take_while(|&b| b < n).collect();
    v.push(n);
    v
}

/// Naive IVC: after every publication, prove the whole prefix from h_0.
/// The block R1CS is built once; a registry is added the first time a height
/// is needed (that setup time is part of that publication's latency).
fn cmd_naive(a: &Args) {
    let t_proc = Instant::now();
    let n = a.usize("n", 0);
    let every = a.usize("every", 100);
    let opt = a.flag("opt");
    let out = PathBuf::from(a.get("out").expect("--out"));
    let pdir = out.join("proofs");
    fs::create_dir_all(&pdir).unwrap();
    let bounds = publications(n, every);
    let h0 = [0u8; STATE_BYTES];
    let mut log = fs::File::create(out.join("naive.jsonl")).unwrap();
    let t = Instant::now();
    let mut shapes = Shapes::new(nu_for(bounds[0]));
    let r1cs_ms = ms(t);
    let mut h_cur = h0;
    let mut done = 0usize;
    for (i, &b) in bounds.iter().enumerate() {
        let t_pub = Instant::now();
        // the chain itself (what the publisher computes anyway)
        let t = Instant::now();
        h_cur = native_chain(&h_cur, b - done);
        done = b;
        let chain_ms = ms(t);
        let nu = nu_for(b);
        let shape_ms = shapes.ensure(nu);
        let (st, p) = prove_statement(&shapes.get(nu), &h0, b, opt);
        assert_eq!(st.h_end, h_cur, "proved digest differs from the published chain value");
        let t = Instant::now();
        write_proof(&pdir, &format!("pub-{:04}", i + 1), &st, opt, &p.bytes);
        let write_ms = ms(t);
        let latency_ms = ms(t_pub);
        let rec = json!({"publication": i + 1, "hashes": b, "chain_ms": chain_ms, "registry_built": shape_ms > 0.0,
                         "registry_ms": shape_ms, "write_ms": write_ms, "latency_ms": latency_ms,
                         "since_start_s": t_proc.elapsed().as_secs_f64(), "proof": p.rec});
        writeln!(log, "{}", serde_json::to_string(&rec).unwrap()).unwrap();
        log.flush().unwrap();
        eprintln!("[naive] pub {}/{} hashes={} latency={:.1} ms bytes={}", i + 1, bounds.len(), b, latency_ms, p.bytes.len());
    }
    let rec = json!({"mode": "naive", "n": n, "every": every, "opt": opt, "publications": bounds.len(),
                     "block_r1cs_ms": r1cs_ms, "setup_log": shapes.log,
                     "h_final": hex(&h_cur), "process_ms_to_here": ms(t_proc), "mem_end": mem(), "build": build_info()});
    emit(Some(&out), "naive-summary.json", &rec);
}

/// The paper's binary (Bentley-Saxe-style) schedule with Flock as the interval
/// SNARG: when publication t completes, every aligned interval of 2^k
/// publications (k >= 1) ending at t is proved once, from scratch, from its
/// stored boundary state. Run sequentially in schedule order (shortest first);
/// the spreading over the next 2^{k-1} publications is computed afterwards
/// from the measured interval times.
fn cmd_binary(a: &Args) {
    let t_proc = Instant::now();
    let n = a.usize("n", 0);
    let every = a.usize("every", 100);
    let opt = a.flag("opt");
    // Cutoff: intervals of fewer than min_hashes hashes are never
    // proved; the verifier recomputes them, as in our own compiler with b0 = min_hashes. 0 = the old schedule.
    let min_hashes = a.usize("min-hashes", 0);
    let out = PathBuf::from(a.get("out").expect("--out"));
    let pdir = out.join("proofs");
    fs::create_dir_all(&pdir).unwrap();
    let bounds = publications(n, every);
    let mut states: Vec<St> = vec![[0u8; STATE_BYTES]]; // states[t] = state after publication t
    let mut log = fs::File::create(out.join("binary.jsonl")).unwrap();
    let t = Instant::now();
    let mut shapes = Shapes::new(nu_for(2 * every));
    let r1cs_ms = ms(t);
    let mut done = 0usize;
    for (i, &b) in bounds.iter().enumerate() {
        let t = i + 1;
        let tc = Instant::now();
        let h = native_chain(states.last().unwrap(), b - done);
        done = b;
        states.push(h);
        let chain_ms = ms(tc);
        let mut k = 1usize;
        while (1usize << k) <= t && t % (1usize << k) == 0 {
            let s = t - (1usize << k); // interval (s, t] in publications
            let (ha, hb) = (bounds_at(&bounds, s), b);
            let len = hb - ha;
            if len < min_hashes {
                k += 1;
                continue;
            }
            let nu = nu_for(len);
            let ti = Instant::now();
            let shape_ms = shapes.ensure(nu);
            let (st, p) = prove_statement(&shapes.get(nu), &states[s], len, opt);
            assert_eq!(st.h_end, states[t], "interval proof end state mismatch");
            write_proof(&pdir, &format!("int-{:04}-{:04}", s, t), &st, opt, &p.bytes);
            let interval_ms = ms(ti);
            let rec = json!({"completed_at": t, "k": k, "pub_start": s, "pub_end": t, "hash_start": ha,
                             "hash_end": hb, "hashes": len, "registry_built": shape_ms > 0.0, "registry_ms": shape_ms,
                             "interval_ms": interval_ms, "chain_ms": chain_ms,
                             "since_start_s": t_proc.elapsed().as_secs_f64(), "proof": p.rec});
            writeln!(log, "{}", serde_json::to_string(&rec).unwrap()).unwrap();
            log.flush().unwrap();
            eprintln!("[binary] t={} k={} ({}, {}] hashes={} {:.1} ms bytes={}", t, k, s, t, len, interval_ms, p.bytes.len());
            k += 1;
        }
    }
    let st_json: Vec<String> = states.iter().map(|h| hex(h)).collect();
    fs::write(out.join("states.json"), serde_json::to_string(&json!({"bounds": bounds, "states": st_json})).unwrap()).unwrap();
    let rec = json!({"mode": "binary", "n": n, "every": every, "min_hashes": min_hashes, "opt": opt, "publications": bounds.len(),
                     "block_r1cs_ms": r1cs_ms, "setup_log": shapes.log,
                     "h_final": hex(states.last().unwrap()), "process_ms_to_here": ms(t_proc), "mem_end": mem(),
                     "build": build_info()});
    emit(Some(&out), "binary-summary.json", &rec);
}

/// Our compiler with Flock as the span SNARG, run incrementally.
/// The main thread computes the chain and releases publication t as soon as every interval proof due by t
/// is done. An interval (s, t] of 2^k publications (k >= 1) is due at publication t + 2^(k-1), the
/// readiness rule that run.py uses for the final partition. One background worker proves the pending
/// intervals earliest deadline first, each with all RAYON_NUM_THREADS threads, from its stored boundary
/// state. Intervals of fewer than --min-hashes hashes are never proved; the verifier recomputes them.
/// The run ends when the last publication is released: intervals still pending then are abandoned, as in
/// our own prover, and the process exits without waiting for an abandoned proof.
/// Latency of publication t = time from the end of its hashing to its release.
///
/// Prefix proofs: after the wait, release t takes the cover
/// of its prefix (prefix::cover) from the interval proofs kept in memory and encodes it (prefix.rs).
/// `release_latency_ms` runs from the end of the hashing to the end of the encoding, the release time;
/// `latency_ms` keeps its earlier meaning, the wait alone (also logged as `wait_ms`). After the release
/// the prefix is written to prefixes/pfx-TTTT.bin (--prefix-write all, the default; `last`: only the
/// final release; `none`). A proof inside an interval of the released cover is dropped from memory, since
/// no later cover uses it. --max-hashes X (default 0, no maximum) never proves intervals of more than X hashes.
fn cmd_incremental(a: &Args) {
    use std::sync::{Arc, Condvar, Mutex};
    let t_proc = Instant::now();
    let n = a.usize("n", 0);
    assert!(n >= 1, "--n must be positive");
    let every = a.usize("every", 100);
    let min_hashes = a.usize("min-hashes", 0);
    let max_hashes = a.usize("max-hashes", 0);
    let opt = a.flag("opt");
    let prefix_write = a.get("prefix-write").unwrap_or("all").to_string();
    assert!(matches!(prefix_write.as_str(), "all" | "last" | "none"), "--prefix-write all|last|none");
    let out = PathBuf::from(a.get("out").expect("--out"));
    let pdir = out.join("proofs");
    fs::create_dir_all(&pdir).unwrap();
    let xdir = out.join("prefixes");
    if prefix_write != "none" {
        fs::create_dir_all(&xdir).unwrap();
    }
    let bounds = publications(n, every);
    let params = prefix::Params { every, min_hashes, max_hashes, opt, h0: [0u8; STATE_BYTES] };

    #[derive(Clone)]
    struct Job {
        deadline: usize,
        s: usize,
        t: usize,
        k: usize,
        ha: usize,
        hb: usize,
        h_start: St,
        h_end: St,
    }
    struct Queue {
        pending: Vec<Job>,
        running: Option<(usize, usize, usize)>, // (deadline, s, t)
        done: usize,
        stop: bool,
        /// Completed interval proofs that a later cover may still use, by (s, t).
        proofs: BTreeMap<(usize, usize), Arc<Vec<u8>>>,
        store_bytes: usize,
        store_peak_bytes: usize,
    }
    let q = Arc::new((
        Mutex::new(Queue {
            pending: Vec::new(),
            running: None,
            done: 0,
            stop: false,
            proofs: BTreeMap::new(),
            store_bytes: 0,
            store_peak_bytes: 0,
        }),
        Condvar::new(),
    ));

    // The block R1CS once; the worker adds a registry the first time it needs a height.
    let t = Instant::now();
    let shapes = Shapes::new(nu_for(2 * every));
    let r1cs_ms = ms(t);
    let setup_log = shapes.log.clone();

    let ilog = Arc::new(Mutex::new(fs::File::create(out.join("incremental.jsonl")).unwrap()));
    {
        let q = Arc::clone(&q);
        let ilog = Arc::clone(&ilog);
        let pdir = pdir.clone();
        let mut shapes = shapes;
        std::thread::spawn(move || loop {
            let job = {
                let (m, cv) = &*q;
                let mut g = m.lock().unwrap();
                while g.pending.is_empty() && !g.stop {
                    g = cv.wait(g).unwrap();
                }
                if g.pending.is_empty() {
                    return;
                }
                let i = (0..g.pending.len()).min_by_key(|&i| (g.pending[i].deadline, g.pending[i].t)).unwrap();
                let job = g.pending.swap_remove(i);
                g.running = Some((job.deadline, job.s, job.t));
                job
            };
            let started_s = t_proc.elapsed().as_secs_f64();
            let len = job.hb - job.ha;
            let nu = nu_for(len);
            let ti = Instant::now();
            let shape_ms = shapes.ensure(nu);
            let (st, p) = prove_statement(&shapes.get(nu), &job.h_start, len, opt);
            assert_eq!(st.h_end, job.h_end, "interval proof end state mismatch");
            let Proved { bytes, rec: prec } = p;
            write_proof(&pdir, &format!("int-{:04}-{:04}", job.s, job.t), &st, opt, &bytes);
            let interval_ms = ms(ti);
            let nbytes = bytes.len();
            let rec = json!({"completed_at": job.t, "k": job.k, "pub_start": job.s, "pub_end": job.t,
                             "deadline": job.deadline, "hash_start": job.ha, "hash_end": job.hb, "hashes": len,
                             "registry_built": shape_ms > 0.0, "registry_ms": shape_ms, "interval_ms": interval_ms,
                             "started_s": started_s, "finished_s": t_proc.elapsed().as_secs_f64(), "proof": prec});
            {
                let mut f = ilog.lock().unwrap();
                writeln!(f, "{}", serde_json::to_string(&rec).unwrap()).unwrap();
                f.flush().unwrap();
            }
            eprintln!("[incremental] proved ({}, {}] k={} hashes={} deadline={} {:.1} ms bytes={}",
                      job.s, job.t, job.k, len, job.deadline, interval_ms, nbytes);
            let (m, cv) = &*q;
            let mut g = m.lock().unwrap();
            g.proofs.insert((job.s, job.t), Arc::new(bytes));
            g.store_bytes += nbytes;
            g.store_peak_bytes = g.store_peak_bytes.max(g.store_bytes);
            g.running = None;
            g.done += 1;
            cv.notify_all();
        });
    }

    struct Taken {
        wait_ms: f64,
        assemble_ms: f64,
        cover: Vec<prefix::Piece>,
        parts: Vec<(usize, usize, Arc<Vec<u8>>)>,
        store_bytes: usize,
        store_proofs: usize,
        dropped: usize,
        pending_jobs: usize,
        running_job: Value,
    }
    let mut plog = fs::File::create(out.join("publications.jsonl")).unwrap();
    let mut states: Vec<St> = vec![[0u8; STATE_BYTES]]; // states[t] = state after publication t
    let mut done_h = 0usize;
    let mut lat: Vec<f64> = Vec::with_capacity(bounds.len());
    let mut rlat: Vec<f64> = Vec::with_capacity(bounds.len());
    let mut gaps: Vec<f64> = Vec::with_capacity(bounds.len());
    let mut prev_release: Option<Instant> = None;
    let mut sent: BTreeSet<(usize, usize)> = BTreeSet::new();
    let (mut cum_prefix_bytes, mut cum_follower_bytes, mut max_prefix_bytes) = (0usize, 0usize, 0usize);
    let mut last_release = Value::Null;
    for (i, &b) in bounds.iter().enumerate() {
        let t = i + 1;
        let tc = Instant::now();
        let h = native_chain(states.last().unwrap(), b - done_h);
        done_h = b;
        states.push(h);
        let chain_ms = ms(tc);
        let t_hashed = Instant::now();
        let mut new_jobs = 0usize;
        let taken = {
            let (m, cv) = &*q;
            let mut g = m.lock().unwrap();
            let mut k = 1usize;
            while (1usize << k) <= t && t % (1usize << k) == 0 {
                let s = t - (1usize << k);
                let ha = bounds_at(&bounds, s);
                if params.eligible(b - ha) {
                    g.pending.push(Job { deadline: t + (1usize << (k - 1)), s, t, k, ha, hb: b, h_start: states[s], h_end: h });
                    new_jobs += 1;
                }
                k += 1;
            }
            cv.notify_all();
            loop {
                let due_pending = g.pending.iter().any(|j| j.deadline <= t);
                let due_running = g.running.map_or(false, |(d, _, _)| d <= t);
                if !due_pending && !due_running {
                    break;
                }
                g = cv.wait(g).unwrap();
            }
            let wait_ms = ms(t_hashed);
            let ta = Instant::now();
            let cover = prefix::cover(t, &|u| bounds_at(&bounds, u), &params);
            let parts: Vec<(usize, usize, Arc<Vec<u8>>)> = cover
                .iter()
                .filter(|p| p.proved)
                .map(|p| {
                    let pr = g.proofs.get(&(p.s, p.e))
                        .unwrap_or_else(|| panic!("interval ({}, {}] is due at release {t} but has no proof", p.s, p.e));
                    (p.s, p.e, Arc::clone(pr))
                })
                .collect();
            let before = g.proofs.len();
            let mut freed = 0usize;
            g.proofs.retain(|&(s, e), pr| {
                let inside = cover.iter().any(|p| p.proved && p.s <= s && e <= p.e && (p.s, p.e) != (s, e));
                if inside {
                    freed += pr.len();
                }
                !inside
            });
            g.store_bytes -= freed;
            let assemble_ms = ms(ta);
            Taken {
                wait_ms,
                assemble_ms,
                cover,
                parts,
                store_bytes: g.store_bytes,
                store_proofs: g.proofs.len(),
                dropped: before - g.proofs.len(),
                pending_jobs: g.pending.len(),
                running_job: g.running.map_or(Value::Null, |(d, s, e)| json!({"pub_start": s, "pub_end": e, "deadline": d})),
            }
        };
        let te = Instant::now();
        let raw = prefix::Raw::new(
            &params,
            t,
            b,
            h,
            taken.parts.iter().map(|x| (x.0, x.1)).collect(),
            taken.parts.iter().filter(|x| x.1 < t).map(|x| states[x.1]).collect(),
            taken.parts.iter().map(|x| Cow::Borrowed(x.2.as_slice())).collect(),
        );
        let enc = raw.encode();
        let encode_ms = ms(te);
        let release_latency_ms = ms(t_hashed);
        let released = Instant::now();
        // Released. Everything below happens after the release timestamp.
        let since_prev = prev_release.map(|p| (released - p).as_secs_f64() * 1e3);
        prev_release = Some(released);
        let write = prefix_write == "all" || (prefix_write == "last" && t == bounds.len());
        let tw = Instant::now();
        if write {
            fs::write(xdir.join(format!("pfx-{t:04}.bin")), &enc).expect("write prefix");
        }
        let write_ms = ms(tw);
        let ts = Instant::now();
        let sha = hex(&Sha256::digest(&enc));
        let sha_ms = ms(ts);
        let proof_bytes = raw.proof_bytes();
        let state_bytes = 32 * raw.states.len();
        let new_proof_bytes: usize = taken.parts.iter().filter(|x| sent.insert((x.0, x.1))).map(|x| x.2.len()).sum();
        cum_prefix_bytes += enc.len();
        cum_follower_bytes += enc.len() - (proof_bytes - new_proof_bytes);
        max_prefix_bytes = max_prefix_bytes.max(enc.len());
        let replay_hashes: usize = taken.cover.iter().filter(|p| !p.proved)
            .map(|p| bounds_at(&bounds, p.e) - bounds_at(&bounds, p.s)).sum();
        lat.push(taken.wait_ms);
        rlat.push(release_latency_ms);
        if let Some(g) = since_prev {
            gaps.push(g);
        }
        let rec = json!({"publication": t, "hashes": b, "chain_ms": chain_ms, "new_jobs": new_jobs,
                         "latency_ms": taken.wait_ms, "wait_ms": taken.wait_ms, "assemble_ms": taken.assemble_ms,
                         "encode_ms": encode_ms, "release_latency_ms": release_latency_ms,
                         "since_prev_release_ms": since_prev, "write_ms": write_ms, "sha256_ms": sha_ms,
                         "prefix_written": write, "prefix_bytes": enc.len(), "prefix_sha256": sha,
                         "proof_bytes": proof_bytes, "state_bytes": state_bytes,
                         "meta_bytes": enc.len() - proof_bytes - state_bytes, "new_proof_bytes": new_proof_bytes,
                         "n_proofs": taken.parts.len(), "proved_hashes": b - replay_hashes, "replay_hashes": replay_hashes,
                         "cover": taken.cover.iter().map(|p| json!([p.s, p.e, p.proved])).collect::<Vec<_>>(),
                         "digest": hex(&h), "store_bytes": taken.store_bytes, "store_proofs": taken.store_proofs,
                         "dropped_proofs": taken.dropped, "pending_jobs": taken.pending_jobs,
                         "running_job": taken.running_job, "since_start_s": t_proc.elapsed().as_secs_f64()});
        writeln!(plog, "{}", serde_json::to_string(&rec).unwrap()).unwrap();
        if t == bounds.len() {
            last_release = json!({"publication": t, "hashes": b, "prefix_bytes": enc.len(), "proof_bytes": proof_bytes,
                                  "state_bytes": state_bytes, "n_proofs": taken.parts.len(), "replay_hashes": replay_hashes,
                                  "prefix_sha256": sha});
        }
    }
    let released_last_ms = ms(t_proc);
    plog.flush().unwrap();
    let (abandoned_pending, abandoned_running, done, store_peak_bytes) = {
        let mut g = q.0.lock().unwrap();
        g.stop = true;
        let p: Vec<Value> = g.pending.iter()
            .map(|j| json!({"pub_start": j.s, "pub_end": j.t, "hashes": j.hb - j.ha, "deadline": j.deadline})).collect();
        let r = g.running.map(|(d, s, t)| json!({"pub_start": s, "pub_end": t, "deadline": d}));
        g.pending.clear();
        (p, r, g.done, g.store_peak_bytes)
    };
    let stats = |v: &[f64]| {
        if v.is_empty() {
            return Value::Null;
        }
        let mut s = v.to_vec();
        s.sort_by(|x, y| x.partial_cmp(y).unwrap());
        let pick = |p: f64| s[((s.len() - 1) as f64 * p).round() as usize];
        json!({"median": pick(0.5), "p95": pick(0.95), "p99": pick(0.99), "max": s[s.len() - 1], "n": s.len()})
    };
    let mut sorted = lat.clone();
    sorted.sort_by(|x, y| x.partial_cmp(y).unwrap());
    let pick = |p: f64| sorted[((sorted.len() - 1) as f64 * p).round() as usize];
    let st_json: Vec<String> = states.iter().map(|h| hex(h)).collect();
    fs::write(out.join("states.json"), serde_json::to_string(&json!({"bounds": bounds, "states": st_json})).unwrap()).unwrap();
    let rec = json!({"mode": "incremental", "n": n, "every": every, "min_hashes": min_hashes, "max_hashes": max_hashes,
                     "opt": opt, "publications": bounds.len(), "block_r1cs_ms": r1cs_ms, "setup_log": setup_log,
                     "h_final": hex(states.last().unwrap()), "released_last_ms": released_last_ms,
                     "intervals_done": done, "abandoned_pending": abandoned_pending,
                     "abandoned_running": abandoned_running,
                     "latency_max_ms": sorted[sorted.len() - 1], "latency_p99_ms": pick(0.99),
                     "latency_median_ms": pick(0.5),
                     "publications_released_within_1ms": lat.iter().filter(|&&x| x < 1.0).count(),
                     "prefix": {"params": params.to_json(), "write": prefix_write, "wait_ms": stats(&lat),
                                "release_latency_ms": stats(&rlat), "between_releases_ms": stats(&gaps),
                                "final": last_release, "max_prefix_bytes": max_prefix_bytes,
                                "cumulative_prefix_bytes": cum_prefix_bytes,
                                "cumulative_follower_bytes": cum_follower_bytes,
                                "proof_store_peak_bytes": store_peak_bytes},
                     "process_ms_to_here": ms(t_proc), "mem_end": mem(), "build": build_info()});
    emit(Some(&out), "incremental-summary.json", &rec);
    std::io::stdout().flush().unwrap();
    std::process::exit(0);
}

/// Our compiler as a one-shot prover, for comparison with systems that give one proof of the whole chain,
/// such as Flock's own recursion. The schedule is that of `incremental`, but nothing is released before
/// the end: only the intervals of the last release's cover (prefix::cover at t = T) are proved, one after the other,
/// each with all RAYON_NUM_THREADS threads from its stored boundary state, and the release is assembled and encoded
/// as in `incremental`. Flock's proofs are deterministic, so the released file equals, byte for byte, the last
/// release of an incremental run with the same --n, --every, --min-hashes and --max-hashes. The chain is hashed
/// natively once, keeping only the states at the cover's boundaries. Writes proofs/int-*.bin, prefixes/pfx-TTTT.bin
/// and final-summary.json.
fn cmd_final(a: &Args) {
    let t_proc = Instant::now();
    let n = a.usize("n", 0);
    assert!(n >= 1, "--n must be positive");
    let every = a.usize("every", 100);
    let min_hashes = a.usize("min-hashes", 0);
    let max_hashes = a.usize("max-hashes", 0);
    let opt = a.flag("opt");
    let out = PathBuf::from(a.get("out").expect("--out"));
    let (pdir, xdir) = (out.join("proofs"), out.join("prefixes"));
    fs::create_dir_all(&pdir).unwrap();
    fs::create_dir_all(&xdir).unwrap();
    let bounds = publications(n, every);
    let t = bounds.len();
    let params = prefix::Params { every, min_hashes, max_hashes, opt, h0: [0u8; STATE_BYTES] };
    let cover = prefix::cover(t, &|u| bounds_at(&bounds, u), &params);

    // The block R1CS once, and a registry the first time a height is needed, as in incremental.
    let ts = Instant::now();
    let mut shapes = Shapes::new(nu_for(2 * every));
    let r1cs_ms = ms(ts);

    let tc = Instant::now();
    let keep: BTreeSet<usize> = cover.iter().filter(|p| p.proved).flat_map(|p| [p.s, p.e]).chain([t]).collect();
    let mut states: BTreeMap<usize, St> = BTreeMap::from([(0, [0u8; STATE_BYTES])]);
    let (mut h, mut done_h) = ([0u8; STATE_BYTES], 0usize);
    for (i, &b) in bounds.iter().enumerate() {
        if keep.contains(&(i + 1)) {
            h = native_chain(&h, b - done_h);
            done_h = b;
            states.insert(i + 1, h);
        }
    }
    let chain_ms = ms(tc);

    let mut parts: Vec<(usize, usize, Vec<u8>)> = Vec::new();
    let mut intervals: Vec<Value> = Vec::new();
    let mut proved_hashes = 0usize;
    for p in cover.iter().filter(|p| p.proved) {
        let (ha, hb) = (bounds_at(&bounds, p.s), bounds_at(&bounds, p.e));
        let len = hb - ha;
        let nu = nu_for(len);
        let ti = Instant::now();
        let shape_ms = shapes.ensure(nu);
        let (st, pr) = prove_statement(&shapes.get(nu), &states[&p.s], len, opt);
        assert_eq!(st.h_end, states[&p.e], "interval proof end state mismatch");
        let Proved { bytes, rec: prec } = pr;
        write_proof(&pdir, &format!("int-{:04}-{:04}", p.s, p.e), &st, opt, &bytes);
        let interval_ms = ms(ti);
        eprintln!("[final] proved ({}, {}] hashes={} {:.1} ms bytes={}", p.s, p.e, len, interval_ms, bytes.len());
        intervals.push(json!({"pub_start": p.s, "pub_end": p.e, "hash_start": ha, "hash_end": hb, "hashes": len,
                              "registry_built": shape_ms > 0.0, "registry_ms": shape_ms, "interval_ms": interval_ms,
                              "proof_bytes": bytes.len(), "proof": prec}));
        proved_hashes += len;
        parts.push((p.s, p.e, bytes));
    }

    let te = Instant::now();
    let raw = prefix::Raw::new(
        &params,
        t,
        n,
        states[&t],
        parts.iter().map(|x| (x.0, x.1)).collect(),
        parts.iter().filter(|x| x.1 < t).map(|x| states[&x.1]).collect(),
        parts.iter().map(|x| Cow::Borrowed(x.2.as_slice())).collect(),
    );
    let enc = raw.encode();
    let encode_ms = ms(te);
    // The release time. Writing it, hashing it and the summary come after.
    let released_ms = ms(t_proc);
    fs::write(xdir.join(format!("pfx-{t:04}.bin")), &enc).expect("write prefix");
    let replay_hashes: usize = cover.iter().filter(|p| !p.proved)
        .map(|p| bounds_at(&bounds, p.e) - bounds_at(&bounds, p.s)).sum();
    let rec = json!({"mode": "final", "n": n, "every": every, "min_hashes": min_hashes, "max_hashes": max_hashes,
                     "opt": opt, "publications": t, "block_r1cs_ms": r1cs_ms, "setup_log": shapes.log,
                     "chain_ms": chain_ms, "intervals": intervals, "intervals_done": parts.len(),
                     "hashes_proved": proved_hashes, "replay_hashes": replay_hashes, "encode_ms": encode_ms,
                     "released_ms": released_ms, "prefix_bytes": enc.len(), "proof_bytes": raw.proof_bytes(),
                     "state_bytes": 32 * raw.states.len(), "prefix_sha256": hex(&Sha256::digest(&enc)),
                     "h_final": hex(&states[&t]), "params": params.to_json(), "process_ms_to_here": ms(t_proc),
                     "mem_end": mem(), "build": build_info()});
    emit(Some(&out), "final-summary.json", &rec);
}

fn bounds_at(bounds: &[usize], t: usize) -> usize {
    if t == 0 { 0 } else { bounds[t - 1] }
}

fn cmd_selftest(a: &Args) {
    let n = a.usize("n", 100);
    let nu = nu_for(n);
    for opt in [false, true] {
        let shapes = canonical(nu);
        let shape = shapes.get(nu);
        let (st, p) = prove_statement(&shape, &[0u8; STATE_BYTES], n, opt);
        assert_eq!(st.h_end, native_chain(&[0u8; STATE_BYTES], n));
        let ok = verify_bytes(&shape, &st, &p.bytes, opt);
        let mut bad = st.clone();
        bad.h_end[0] ^= 1;
        let bad_r = verify_bytes(&shape, &bad, &p.bytes, opt);
        let mut flipped = p.bytes.clone();
        let mid = flipped.len() / 2;
        flipped[mid] ^= 4;
        let flip_r = verify_bytes(&shape, &st, &flipped, opt);
        println!("{}", serde_json::to_string_pretty(&json!({
            "opt": opt, "n": n, "h_end": hex(&st.h_end), "proof": p.rec, "verify_ok": ok.is_ok(), "verify_err": ok.err(),
            "wrong_h_end_rejected": bad_r.is_err(), "wrong_h_end_err": bad_r.err(),
            "bitflip_rejected": flip_r.is_err(), "bitflip_err": flip_r.err(), "setup_log": shapes.log,
            "build": build_info()})).unwrap());
    }
}

fn main() {
    let argv: Vec<String> = env::args().collect();
    let cmd = argv.get(1).map(|s| s.as_str()).unwrap_or("");
    let a = Args::parse(&argv[2.min(argv.len())..]);
    match cmd {
        "prove" => cmd_prove(&a),
        "setup" => cmd_setup(&a),
        "verify" => cmd_verify(&a),
        "tamper" => cmd_tamper(&a),
        "naive" => cmd_naive(&a),
        "binary" => cmd_binary(&a),
        "incremental" => cmd_incremental(&a),
        "final" => cmd_final(&a),
        "verify-prefix" => prefix::cmd_verify_prefix(&a),
        "verify-prefixes" => prefix::cmd_verify_prefixes(&a),
        "prefix-tamper" => prefix::cmd_prefix_tamper(&a),
        "cover" => prefix::cmd_cover(&a),
        "replay" => prefix::cmd_replay(&a),
        "selftest" => cmd_selftest(&a),
        _ => {
            eprintln!("usage: flock-chain prove|verify|tamper|naive|binary|incremental|final|verify-prefix|verify-prefixes|prefix-tamper|cover|replay|selftest [--n N] [--out DIR] [--dir DIR]");
            std::process::exit(2);
        }
    }
}
