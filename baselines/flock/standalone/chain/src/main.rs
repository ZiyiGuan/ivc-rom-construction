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
//!   binary   --n N [--every 100] --out DIR [--opt]
//!   selftest [--n N]

use std::{
    collections::BTreeMap,
    env, fs,
    io::Write,
    path::{Path, PathBuf},
    time::Instant,
};

use flock_core::{
    circuit::{Cell, Circuit},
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
    r1cs_hashes::sha2::{
        SHA256_IV, build_block_r1cs, generate_witness_batch_major_partial_into, sha256_compress,
    },
    schedule::{IoWord, Registry, TableType},
    union::UnionInstance,
    verifier::verify_ligerito_union_circuit,
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

const DOMAIN: &[u8] = b"flock-sha256-chain-v1";
/// SHA-256 padding of a 32-byte message: M[8] = 0x80000000, M[15] = 256 bits.
const PAD_WORDS: [u32; 8] = [0x8000_0000, 0, 0, 0, 0, 0, 0, 256];

type Compression = ([u32; 8], [u32; 16]);

// SHA-256 gate IO schema in 128-bit words of the row (same as Flock's test):
// h0,h1 = H_in (word cols 0,1); m0..m3 = M (cols 4..7); o0,o1 = H_out (cols 2,3).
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
const SHA_H0: usize = 0;
const SHA_M0: usize = 2;
const SHA_O0: usize = 6;
const N_GATE_SLOTS: usize = 8;
const N_PUBLIC: usize = 8;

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
fn unhex32(s: &str) -> [u8; 32] {
    assert_eq!(s.len(), 64, "expected 64 hex chars");
    let mut out = [0u8; 32];
    for i in 0..32 {
        out[i] = u8::from_str_radix(&s[2 * i..2 * i + 2], 16).expect("hex");
    }
    out
}

fn be_words(h: &[u8; 32]) -> [u32; 8] {
    std::array::from_fn(|w| u32::from_be_bytes([h[4 * w], h[4 * w + 1], h[4 * w + 2], h[4 * w + 3]]))
}
fn words_to_be_bytes(w: &[u32; 8]) -> [u8; 32] {
    let mut out = [0u8; 32];
    for i in 0..8 {
        out[4 * i..4 * i + 4].copy_from_slice(&w[i].to_be_bytes());
    }
    out
}

/// 4 u32 per 128-bit word, LSB-first (Flock's BatchMajor bit layout, as in
/// its circuit_wiring test's `pack_u32_words`).
fn pack_u32_words(u32s: &[u32]) -> Vec<F128> {
    assert!(u32s.len() % 4 == 0);
    u32s.chunks(4)
        .map(|c| F128::new(c[0] as u64 | ((c[1] as u64) << 32), c[2] as u64 | ((c[3] as u64) << 32)))
        .collect()
}

/// The compressions of N chain steps from h_start, and h_end. Every step is
/// also checked against the `sha2` crate's SHA-256 of the 32-byte value.
fn chain_compressions(h_start: &[u8; 32], n: usize) -> (Vec<Compression>, [u8; 32]) {
    let mut h = *h_start;
    let mut v = Vec::with_capacity(n);
    for _ in 0..n {
        let mut m = [0u32; 16];
        m[..8].copy_from_slice(&be_words(&h));
        m[8..].copy_from_slice(&PAD_WORDS);
        let out = sha256_compress(&SHA256_IV, &m);
        let next = words_to_be_bytes(&out);
        let reference: [u8; 32] = Sha256::digest(h).into();
        assert_eq!(next, reference, "Flock's sha256_compress disagrees with the sha2 crate");
        v.push((SHA256_IV, m));
        h = next;
    }
    (v, h)
}

fn native_chain(h_start: &[u8; 32], n: usize) -> [u8; 32] {
    let mut h = *h_start;
    for _ in 0..n {
        h = Sha256::digest(h).into();
    }
    h
}

fn nu_for(n: usize) -> usize {
    // One gate row per hash; >= 7 keeps M = 15 + nu >= 22 (Flock's smallest
    // embedded Ligerito config, union::MIN_DENSE_M).
    let mut nu = 7;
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
        let r1cs = build_block_r1cs(nu0);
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
            vec![TableType::from_block_r1cs(&self.r1cs).with_io_schema(sha2_schema())],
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
    h_start: [u8; 32],
    h_end: [u8; 32],
}
impl Statement {
    fn to_json(&self) -> Value {
        json!({"n": self.n, "h_start": hex(&self.h_start), "h_end": hex(&self.h_end),
               "domain": String::from_utf8_lossy(DOMAIN)})
    }
    fn from_json(v: &Value) -> Self {
        Statement {
            n: v["n"].as_u64().expect("n") as usize,
            h_start: unhex32(v["h_start"].as_str().expect("h_start")),
            h_end: unhex32(v["h_end"].as_str().expect("h_end")),
        }
    }
}

fn pub_cell(p: usize, nu: usize) -> Cell {
    Cell::new(N_GATE_SLOTS + (p >> nu), p & ((1 << nu) - 1))
}

fn fixed_publics() -> Vec<Option<F128>> {
    let iv = pack_u32_words(&SHA256_IV);
    let pad = pack_u32_words(&PAD_WORDS);
    vec![Some(iv[0]), Some(iv[1]), Some(pad[0]), Some(pad[1]), None, None, None, None]
}

fn public_words(st: &Statement) -> Vec<F128> {
    let mut p = pack_u32_words(&SHA256_IV);
    p.extend(pack_u32_words(&PAD_WORDS));
    p.extend(pack_u32_words(&be_words(&st.h_start)));
    p.extend(pack_u32_words(&be_words(&st.h_end)));
    assert_eq!(p.len(), N_PUBLIC);
    p
}

fn build_circuit(shape: &Shape<'_>, n: usize, opt: bool) -> Circuit {
    assert!(n >= 2);
    let nu = shape.nu;
    let mut wires: Vec<Vec<Cell>> = Vec::with_capacity(2 * n + 8);
    for w in 0..2 {
        // IV -> every gate's H_in word w
        let mut c = vec![pub_cell(w, nu)];
        c.extend((0..n).map(|g| Cell::new(SHA_H0 + w, g)));
        wires.push(c);
    }
    for w in 0..2 {
        // padding -> every gate's M word 2+w (message bits 256..512)
        let mut c = vec![pub_cell(2 + w, nu)];
        c.extend((0..n).map(|g| Cell::new(SHA_M0 + 2 + w, g)));
        wires.push(c);
    }
    for w in 0..2 {
        wires.push(vec![pub_cell(4 + w, nu), Cell::new(SHA_M0 + w, 0)]);
    }
    for g in 0..n - 1 {
        for w in 0..2 {
            wires.push(vec![Cell::new(SHA_O0 + w, g), Cell::new(SHA_M0 + w, g + 1)]);
        }
    }
    for w in 0..2 {
        wires.push(vec![Cell::new(SHA_O0 + w, n - 1), pub_cell(6 + w, nu)]);
    }
    let c = Circuit::new_with_fixed_public(shape.registry, vec![n], fixed_publics(), wires)
        .unwrap_or_else(|e| panic!("chain circuit invalid: {e:?}"));
    assert_eq!(c.cells().num_gate_slots(), N_GATE_SLOTS);
    if opt { c.with_public_columns_opened().with_live_slots_packed() } else { c }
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
fn prove_statement(shape: &Shape<'_>, h_start: &[u8; 32], n: usize, opt: bool) -> (Statement, Proved) {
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
    let comps_ref: &[Compression] = &comps;
    let slot = UnionSlotProverInput::in_place(
        move |dst| generate_witness_batch_major_partial_into(comps_ref, nu, dst),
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
fn prove_bytes_raw(shape: &Shape<'_>, st: &Statement, comps: &[Compression], opt: bool) -> Vec<u8> {
    let circuit = build_circuit(shape, st.n, opt);
    let union = UnionInstance::new(shape.registry, vec![st.n]);
    let params = pcs_params(&union);
    let public = public_words(st);
    let nu = shape.nu;
    let mut ch = FsChallenger::new(DOMAIN);
    let slot = UnionSlotProverInput::in_place(
        move |dst| generate_witness_batch_major_partial_into(comps, nu, dst),
        shape.lc,
    );
    let (proof, commitment, _) =
        prove_fast_ligerito_union_circuit(&union, &circuit, &public, &params, vec![slot], Vec::new(), &mut ch);
    bincode::serialize(&(&commitment, &proof)).expect("serialize")
}

fn verify_bytes(shape: &Shape<'_>, st: &Statement, bytes: &[u8], opt: bool) -> Result<(), String> {
    let (commitment, proof): (Commitment, R1csProofCircuitMerged) =
        bincode::deserialize(bytes).map_err(|e| format!("deserialize: {e}"))?;
    let circuit = build_circuit(shape, st.n, opt);
    let union = UnionInstance::new(shape.registry, vec![st.n]);
    let params = pcs_params(&union);
    let public = public_words(st);
    let lcs: [&dyn LincheckCircuit; 1] = [shape.lc];
    let mut ch = FsChallenger::new(DOMAIN);
    verify_ligerito_union_circuit(&union, &circuit, &public, &lcs, &commitment, &proof, &params, &mut ch)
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
    let h0 = a.get("h0").map(unhex32).unwrap_or([0u8; 32]);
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
    let h0 = [0u8; 32];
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
    let out = PathBuf::from(a.get("out").expect("--out"));
    let pdir = out.join("proofs");
    fs::create_dir_all(&pdir).unwrap();
    let bounds = publications(n, every);
    let mut states: Vec<[u8; 32]> = vec![[0u8; 32]]; // states[t] = state after publication t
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
    let rec = json!({"mode": "binary", "n": n, "every": every, "opt": opt, "publications": bounds.len(),
                     "block_r1cs_ms": r1cs_ms, "setup_log": shapes.log,
                     "h_final": hex(states.last().unwrap()), "process_ms_to_here": ms(t_proc), "mem_end": mem(),
                     "build": build_info()});
    emit(Some(&out), "binary-summary.json", &rec);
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
        let (st, p) = prove_statement(&shape, &[0u8; 32], n, opt);
        assert_eq!(st.h_end, native_chain(&[0u8; 32], n));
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
        "selftest" => cmd_selftest(&a),
        _ => {
            eprintln!("usage: flock-chain prove|verify|tamper|naive|binary|selftest [--n N] [--out DIR] [--dir DIR]");
            std::process::exit(2);
        }
    }
}
