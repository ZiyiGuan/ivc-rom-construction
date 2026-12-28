//! Flock's recursion tower over the paper's SHA-256 chain.
//!
//! Needs the pinned revision (d5050a6) with `../patches/sha256-tower.patch`
//! applied; `../run_sha_tower.py` exports, patches and builds. The patch adds
//! `TowerConfig::Sha256Chain128`: the same 128-bit tower (FastAffine rate-1/2
//! leaves, SlimAffine outers at the m* = 29 / nu* = 14 envelope) over SHA-256
//! leaves of 512 hashes (nu = 9, m24, the registered (Fast, 17, 6) ladder).
//!
//! The chain: `h_0` = 32 zero bytes, `h_{i+1} = SHA-256(h_i)`, one compression
//! of the 32 raw bytes with standard padding per hash. A tower state is 16
//! words: the digest's eight big-endian words, then the binding tag (the
//! BLAKE3 hash of the 64-byte message `SHA256_IV || PAD`, 16 little-endian
//! words), which the first-level nodes compute in-circuit from their leaves'
//! IV and padding words and the root's statement check compares.
//!
//! Subcommands (a JSON record on stdout, and in DIR with --record DIR):
//!   native  --hashes N
//!   prove   --leaves K [--hashes-per-leaf 512] [--checked] --out DIR
//!   verify  --file F [--hashes-per-leaf 512] [--claim-h-end HEX] [--claim-n N]
//!           [--reps R] [--tamper]
//!
//! `prove` runs the setup (`TowerProver::setup`, a six-leaf reference tower),
//! the online prove, the root discharge, and writes the wire bundle
//! (`root_bundle_bytes`) to DIR/root.bin. `verify` is the consumer: it runs in
//! its own process, generates the verification key (`TowerVk::generate`), runs
//! `verify_root_bytes` on the file, and checks the certified statement against
//! the claim (h_start = 32 zero bytes, the tag, and the claimed h_end and
//! count). Digests print as hex: a SHA-256 value as its 32 big-endian bytes,
//! the tag as its 32 little-endian bytes (the BLAKE3 digest).

use std::{
    collections::BTreeMap,
    env, fs,
    path::{Path, PathBuf},
    time::Instant,
};

use flock_core::field::F128;
use flock_hash::blake3_compress;
use flock_prover::{
    proof_io::TowerRootBundle,
    r1cs_hashes::sha2::SHA256_IV,
    tower::{
        SHA256_PAD32, SelfCheck, TowerConfig, TowerProver, TowerVk, sha256_step,
        sha256_tower_state, sha256_tower_tag, verify_root_bytes,
    },
};
use serde_json::{Value, json};

const CFG: TowerConfig = TowerConfig::Sha256Chain128;
const BLAKE3_IV: [u32; 8] = [
    0x6A09_E667,
    0xBB67_AE85,
    0x3C6E_F372,
    0xA54F_F53A,
    0x510E_527F,
    0x9B05_688C,
    0x1F83_D9AB,
    0x5BE0_CD19,
];
/// CHUNK_START | CHUNK_END | ROOT: a standalone single-block BLAKE3 hash.
const TAG_FLAGS: u32 = 1 | 2 | 8;

// ---------------------------------------------------------------------------
// Native references
// ---------------------------------------------------------------------------

/// `n` SHA-256 hashes from 32 zero bytes, as eight big-endian words.
fn native_chain(n: usize) -> [u32; 8] {
    let mut h = [0u32; 8];
    for _ in 0..n {
        h = sha256_step(&h);
    }
    h
}

/// The binding tag under a given IV and padding: the first eight words of
/// BLAKE3's compression of `iv || pad` (counter 0, 64 bytes, CHUNK_START |
/// CHUNK_END | ROOT).
fn tag_for(iv: &[u32; 8], pad: &[u32; 8]) -> [u32; 8] {
    let mut m = [0u32; 16];
    m[..8].copy_from_slice(iv);
    m[8..].copy_from_slice(pad);
    blake3_compress(&BLAKE3_IV, &m, 0, 64, TAG_FLAGS)[..8]
        .try_into()
        .unwrap()
}

/// The tag through the `blake3` crate: BLAKE3 of the 64 bytes `iv || pad`
/// (little-endian words), an independent check of `sha256_tower_tag`.
fn tag_blake3_crate() -> [u32; 8] {
    let mut b = Vec::with_capacity(64);
    for w in SHA256_IV.iter().chain(SHA256_PAD32.iter()) {
        b.extend_from_slice(&w.to_le_bytes());
    }
    let d = blake3::hash(&b);
    std::array::from_fn(|i| u32::from_le_bytes(d.as_bytes()[4 * i..4 * i + 4].try_into().unwrap()))
}

fn be_hex(w: &[u32]) -> String {
    w.iter().map(|x| format!("{x:08x}")).collect()
}
fn le_hex(w: &[u32]) -> String {
    w.iter().flat_map(|x| x.to_le_bytes()).map(|b| format!("{b:02x}")).collect()
}
fn unbe_hex(s: &str) -> [u32; 8] {
    assert_eq!(s.len(), 64, "a SHA-256 value is 64 hex digits");
    std::array::from_fn(|i| u32::from_str_radix(&s[8 * i..8 * i + 8], 16).expect("hex"))
}
fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn statement_json(h_start: &[u32; 16], h_end: &[u32; 16], n: usize) -> Value {
    json!({
        "h_start": be_hex(&h_start[..8]), "h_end": be_hex(&h_end[..8]),
        "tag_h_start": le_hex(&h_start[8..]), "tag_h_end": le_hex(&h_end[8..]),
        "n_hashes": n,
    })
}

// ---------------------------------------------------------------------------
// The consumer's claim
// ---------------------------------------------------------------------------

/// What the consumer holds beside the bundle. `None` skips that comparison,
/// so a tamper case can show that the proof check alone refuses it.
#[derive(Clone)]
struct Claim {
    h_start: Option<[u32; 8]>,
    tag: Option<[u32; 8]>,
    h_end: Option<[u32; 8]>,
    n: Option<usize>,
}

impl Claim {
    fn check(&self, h_start: &[u32; 16], h_end: &[u32; 16], n: usize) -> Result<(), String> {
        if let Some(h) = self.h_start {
            if h_start[..8] != h[..] {
                return Err(format!("h_start {} is not the claimed {}", be_hex(&h_start[..8]), be_hex(&h)));
            }
        }
        if let Some(t) = self.tag {
            if h_start[8..] != t[..] || h_end[8..] != t[..] {
                return Err("the certified states do not carry the expected binding tag".into());
            }
        }
        if let Some(h) = self.h_end {
            if h_end[..8] != h[..] {
                return Err(format!("h_end {} is not the claimed {}", be_hex(&h_end[..8]), be_hex(&h)));
            }
        }
        if let Some(c) = self.n {
            if n != c {
                return Err(format!("n_hashes {n} is not the claimed {c}"));
            }
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Commands
// ---------------------------------------------------------------------------

fn cmd_native(a: &Args) -> Value {
    let n = a.usize("hashes", 4096);
    let t = Instant::now();
    let h = native_chain(n);
    let ms = ms_since(t);
    let tag = sha256_tower_tag();
    json!({
        "cmd": "native", "n_hashes": n, "h_end": be_hex(&h), "native_ms": ms,
        "h_1": be_hex(&native_chain(1)),
        "tag": le_hex(&tag),
        "tag_recomputed": le_hex(&tag_for(&SHA256_IV, &SHA256_PAD32)),
        "tag_blake3_crate": le_hex(&tag_blake3_crate()),
        "tag_agrees": tag == tag_for(&SHA256_IV, &SHA256_PAD32) && tag == tag_blake3_crate(),
    })
}

fn cmd_prove(a: &Args) -> Value {
    let n_leaves = a.usize("leaves", 8);
    let per_leaf = a.usize("hashes-per-leaf", 512);
    let checks = if a.flag("checked") {
        SelfCheck::Full
    } else {
        SelfCheck::Skip
    };
    let out = a.path("out");
    let t = Instant::now();
    let prover = TowerProver::setup(CFG, per_leaf);
    let setup_s = secs_since(t);
    let rss_after_setup = maxrss_bytes();
    let h_start = sha256_tower_state(&[0u32; 8]);
    let t = Instant::now();
    let tower = prover.prove(checks, h_start, n_leaves);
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
    let native = native_chain(n_leaves * per_leaf);
    assert_eq!(st.h_end[..8], native[..], "the tower's h_end is the native SHA-256 chain's");
    assert_eq!(st.n_blocks, n_leaves * per_leaf, "the count");
    json!({
        "cmd": "prove", "config": format!("{CFG:?}"), "n_leaves": n_leaves,
        "hashes_per_leaf": per_leaf, "self_checks": format!("{checks:?}"),
        "setup_s": setup_s, "online_prove_s": prove_s, "root_discharge_s": discharge_s,
        "encode_s": encode_s,
        "root_proof_kib": tower.root_proof_kib(), "root_bundle_bytes": bytes.len(),
        "statement": statement_json(&st.h_start, &st.h_end, st.n_blocks),
        "native_h_end": be_hex(&native),
        "maxrss_bytes_after_setup": rss_after_setup, "maxrss_bytes": maxrss_bytes(),
        "vmhwm_bytes": vmhwm_bytes(),
        "build": build_info(),
    })
}

fn cmd_verify(a: &Args) -> Value {
    let per_leaf = a.usize("hashes-per-leaf", 512);
    let reps = a.usize("reps", 1);
    let claim = Claim {
        h_start: Some([0u32; 8]),
        tag: Some(tag_for(&SHA256_IV, &SHA256_PAD32)),
        h_end: a.0.get("claim-h-end").map(|s| unbe_hex(s)),
        n: a.0.get("claim-n").map(|s| s.parse().expect("an integer")),
    };
    let t = Instant::now();
    let bytes = fs::read(a.path("file")).expect("read the root bundle");
    let read_s = secs_since(t);
    let t = Instant::now();
    let vk = TowerVk::generate(CFG, per_leaf);
    let vk_s = secs_since(t);
    let rss_after_vk = maxrss_bytes();
    let fp = vk.fingerprint();
    let mut verify_s = Vec::with_capacity(reps);
    let mut statement = None;
    for _ in 0..reps {
        let t = Instant::now();
        let st = verify_root_bytes(&vk, &bytes).expect("the root bundle verifies standalone");
        let ok = claim.check(&st.h_start, &st.h_end, st.n_blocks);
        verify_s.push(secs_since(t));
        ok.expect("the verified statement is the claimed one");
        statement = Some(st);
    }
    let st = statement.expect("one verification at least");
    let mut rec = json!({
        "cmd": "verify", "config": format!("{CFG:?}"), "hashes_per_leaf": per_leaf,
        "bytes": bytes.len(), "bundle_sha256": sha256_hex(&bytes), "read_s": read_s,
        "vk_generate_s": vk_s, "verify_s": verify_s, "accepted": true,
        "claim": {"h_end": claim.h_end.map(|h| be_hex(&h)), "n_hashes": claim.n},
        "statement": statement_json(&st.h_start, &st.h_end, st.n_blocks),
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
        rec["tamper"] = tamper(&vk, &bytes, &claim, per_leaf);
    }
    rec["maxrss_bytes"] = json!(maxrss_bytes());
    rec["vmhwm_bytes"] = json!(vmhwm_bytes());
    rec["build"] = build_info();
    rec
}

/// Negative tests on the root bundle. Each case must be refused, by
/// `verify_root_bytes` or by the consumer's comparison with the claim; the
/// claim fields a case tampers with are dropped, so the proof check alone
/// has to refuse it.
fn tamper(vk: &TowerVk, bytes: &[u8], claim: &Claim, per_leaf: usize) -> Value {
    let decode = || TowerRootBundle::from_bytes(bytes).expect("an honest bundle decodes");
    let honest = claim.clone();
    let open = Claim {
        h_start: None,
        tag: None,
        h_end: None,
        n: None,
    };
    let mut cases: Vec<(&str, Vec<u8>, Claim)> = Vec::new();

    let mut b = decode();
    b.statement.h_end[0] ^= 1;
    cases.push(("statement h_end (SHA-256 word 0) flipped", b.to_bytes(), open.clone()));
    let mut b = decode();
    b.statement.h_end[7] ^= 1 << 31;
    cases.push(("statement h_end (SHA-256 word 7, top bit) flipped", b.to_bytes(), open.clone()));
    let mut b = decode();
    b.statement.h_start[0] ^= 1;
    cases.push(("statement h_start (SHA-256 word 0) flipped", b.to_bytes(), open.clone()));
    let mut b = decode();
    b.statement.h_start[5] ^= 1 << 7;
    cases.push(("statement h_start (SHA-256 word 5) flipped", b.to_bytes(), open.clone()));
    // The IV and padding are bound through the tag: a statement under any
    // other IV or padding carries that IV's tag.
    let mut iv_bad = SHA256_IV;
    iv_bad[0] ^= 1;
    let mut pad_bad = SHA256_PAD32;
    pad_bad[7] = 512;
    let mut pad_bad0 = SHA256_PAD32;
    pad_bad0[0] = 0;
    for (name, t) in [
        ("statement under a wrong IV word (tag of IV[0] ^ 1)", tag_for(&iv_bad, &SHA256_PAD32)),
        ("statement under a wrong padding word (tag of PAD[15] = 512)", tag_for(&SHA256_IV, &pad_bad)),
        ("statement under a wrong padding word (tag of PAD[8] = 0)", tag_for(&SHA256_IV, &pad_bad0)),
    ] {
        let mut b = decode();
        b.statement.h_start[8..].copy_from_slice(&t);
        b.statement.h_end[8..].copy_from_slice(&t);
        cases.push((name, b.to_bytes(), open.clone()));
    }
    let mut b = decode();
    b.statement.h_end[8] ^= 1;
    cases.push(("statement h_end tag word 0 flipped", b.to_bytes(), open.clone()));
    let mut b = decode();
    b.statement.n_blocks += 2 * per_leaf;
    cases.push(("count + one leaf pair", b.to_bytes(), open.clone()));
    let mut b = decode();
    b.statement.n_blocks -= 2 * per_leaf;
    cases.push(("count - one leaf pair", b.to_bytes(), open.clone()));
    let mut b = decode();
    b.statement.n_blocks += 1;
    cases.push(("count + 1", b.to_bytes(), open.clone()));
    let mut b = decode();
    b.blocks_per_leaf *= 2;
    cases.push(("leaf-size tag doubled", b.to_bytes(), open.clone()));
    let mut b = decode();
    b.config = TowerConfig::Chain128;
    cases.push(("config tag set to the BLAKE3 tower", b.to_bytes(), open.clone()));
    let app = decode().public.len() - 10;
    for (name, k) in [
        ("root public: app word 0 (h_start) changed", app),
        ("root public: app word 2 (tag) changed", app + 2),
        ("root public: app word 4 (h_end) changed", app + 4),
        ("root public: app word 7 (tag) changed", app + 7),
        ("root public: app word 9 (counter base) changed", app + 9),
    ] {
        let mut b = decode();
        b.public[k] = b.public[k] + F128::ONE;
        cases.push((name, b.to_bytes(), open.clone()));
    }
    let mut b = decode();
    let k = b.public.len() / 2;
    b.public[k] = b.public[k] + F128::ONE;
    cases.push(("root public: middle word changed", b.to_bytes(), open.clone()));
    for (name, k) in [
        ("proof byte flipped near the end", bytes.len() - 4096),
        ("proof byte flipped in the middle", bytes.len() / 2),
    ] {
        let mut t = bytes.to_vec();
        t[k] ^= 0x01;
        cases.push((name, t, open.clone()));
    }
    let mut t = bytes.to_vec();
    t.truncate(bytes.len() - 1);
    cases.push(("truncated by one byte", t, open.clone()));
    let mut wrong = honest.clone();
    wrong.h_end = Some({
        let mut h = honest.h_end.unwrap_or([0u32; 8]);
        h[7] ^= 1;
        h
    });
    cases.push(("honest bundle, wrong claimed h_end", bytes.to_vec(), wrong));
    let mut wrong = honest.clone();
    wrong.n = Some(honest.n.unwrap_or(0) + 2 * per_leaf);
    cases.push(("honest bundle, wrong claimed count", bytes.to_vec(), wrong));
    let mut wrong = honest.clone();
    wrong.tag = Some(tag_for(&iv_bad, &SHA256_PAD32));
    cases.push(("honest bundle, consumer expects the wrong-IV tag", bytes.to_vec(), wrong));

    let rows: Vec<Value> = cases
        .into_iter()
        .map(|(name, bad, c)| {
            let t = Instant::now();
            let r = verify_root_bytes(vk, &bad)
                .map_err(|e| format!("verify_root_bytes: {e:?}"))
                .and_then(|st| {
                    c.check(&st.h_start, &st.h_end, st.n_blocks)
                        .map_err(|e| format!("consumer: {e}"))
                });
            json!({"case": name, "rejected": r.is_err(), "error": r.err(), "ms": ms_since(t)})
        })
        .collect();
    let all = rows.iter().all(|r| r["rejected"] == json!(true));
    json!({"all_rejected": all, "n_cases": rows.len(), "cases": rows})
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn ms_since(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}
fn secs_since(t: Instant) -> f64 {
    t.elapsed().as_secs_f64()
}
fn sha256_hex(b: &[u8]) -> String {
    // The bundle's SHA-256 through the chain's own compression (a full
    // Merkle-Damgard pass), so the record needs no extra dependency.
    let mut h = SHA256_IV;
    let mut msg = b.to_vec();
    let bits = (b.len() as u64) * 8;
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bits.to_be_bytes());
    for blk in msg.chunks(64) {
        let m: [u32; 16] =
            std::array::from_fn(|i| u32::from_be_bytes(blk[4 * i..4 * i + 4].try_into().unwrap()));
        h = flock_prover::r1cs_hashes::sha2::sha256_compress(&h, &m);
    }
    be_hex(&h)
}
/// Peak RSS of this process so far (getrusage; bytes on macOS, KiB on Linux).
fn maxrss_bytes() -> u64 {
    let mut ru: libc::rusage = unsafe { std::mem::zeroed() };
    unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut ru) };
    let v = ru.ru_maxrss as u64;
    if cfg!(target_os = "macos") { v } else { v * 1024 }
}
/// Linux: VmHWM from /proc/self/status, in bytes (None elsewhere).
fn vmhwm_bytes() -> Option<u64> {
    let s = fs::read_to_string("/proc/self/status").ok()?;
    let line = s.lines().find(|l| l.starts_with("VmHWM:"))?;
    let kb: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
    Some(kb * 1024)
}
fn build_info() -> Value {
    json!({
        "target_arch": env::consts::ARCH, "os": env::consts::OS,
        "debug_assertions": cfg!(debug_assertions), "neon": cfg!(target_feature = "neon"),
        "avx2": cfg!(target_feature = "avx2"), "avx512f": cfg!(target_feature = "avx512f"),
        "rayon_threads": rayon::current_num_threads(),
        "env_RAYON_NUM_THREADS": env::var("RAYON_NUM_THREADS").ok(),
        "env_TOWER_LEAF_ZC": env::var("TOWER_LEAF_ZC").ok(),
        "env_TOWER_OUTER_ZC": env::var("TOWER_OUTER_ZC").ok(),
        "zerocheck": if cfg!(target_arch = "aarch64")
            && !matches!(env::var("TOWER_LEAF_ZC").as_deref(), Ok("rs")) { "ag" } else { "rs" },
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
    let (cmd, rest) = argv.split_first().expect("a subcommand: native | prove | verify");
    let a = Args::parse(rest);
    let rec = match cmd.as_str() {
        "native" => cmd_native(&a),
        "prove" => cmd_prove(&a),
        "verify" => cmd_verify(&a),
        other => panic!("unknown subcommand {other}"),
    };
    let record = a.0.get("record").map(PathBuf::from);
    emit(record.as_deref(), "record.json", &rec);
}
