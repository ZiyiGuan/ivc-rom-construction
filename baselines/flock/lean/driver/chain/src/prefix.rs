//! Prefix proofs for the Flock compiler run.
//!
//! `incremental` releases at every publication t one self-contained proof that
//! h_{B_t} = H^{B_t}(h_0), for the chain hash H of the build (SHA-256 by default, see main.rs). `verify-prefix` and `verify-prefixes` check such proofs
//! without the prover's interval directory or logs: they derive the expected intervals from
//! the public schedule. `prefix-tamper` runs the negative tests and `cover` prints the schedule.
//!
//! Schedule `dyadic-publications-ready-half-v1` (the rule `incremental` has always used):
//! publication t ends after B_t hashes, B_t = t * every for t < T and B_T = N. An interval
//! (s, e] of L = 2^k publications, k >= 1, with L | s, is proved iff its B_e - B_s hashes
//! lie in [min_hashes, max_hashes] (max_hashes = 0: no maximum). Its proof is due at release
//! e + L/2. The cover of release t is the set of maximal due intervals, in chain order; the
//! verifier recomputes every other publication. It is found by a walk from publication 0 that
//! takes the longest due interval starting at the current publication and otherwise replays
//! one publication, merging consecutive replays. This is the rule of run.py's
//! `final_partition_paper_rule`, applied at every release.
//!
//! Encoding "FLOCKPFX" version 1 (integers little-endian, no padding). S is the state size of the build's
//! chain: 32 bytes for SHA-256, 64 for the BLAKE3 chain (blake.rs), which also sets flag bit 1.
//!   magic        8  "FLOCKPFX"
//!   version      2  1
//!   flags        2  bit 0: the --opt circuit variant; bit 1: the BLAKE3 chain; the other bits are zero
//!   param_id    32  SHA-256 of Params::string(): proof system, statement and schedule
//!   every        8  hashes per publication
//!   min_hashes   8  shortest proved interval, in hashes
//!   max_hashes   8  longest proved interval, in hashes (0: no maximum)
//!   h0           S  initial state
//!   t            8  publications in the prefix (the release number)
//!   hashes       8  B_t, the number of hashes in the prefix
//!   digest       S  the claimed h_{B_t}
//!   n_intervals  4  then (start 8, end 8) per proved interval, in publications, in chain order
//!   n_states     4  then S bytes per state: the end state of each proved interval that ends
//!                   before publication t, in chain order. Each boundary appears once; h_0, the
//!                   digest and the states the verifier recomputes are not stored.
//!   proofs          per proved interval: length 8, then the bincode bytes of
//!                   (Commitment, R1csProofCircuitMerged) exactly as `prove` writes them
//!   Nothing may follow the last proof.

use std::{
    borrow::Cow,
    collections::HashSet,
    fs,
    panic::{AssertUnwindSafe, catch_unwind},
    path::{Path, PathBuf},
    time::Instant,
};

use bincode::Options;
use flock_core::proof::R1csProofCircuitMerged;
use flock_prover::pcs::Commitment;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::{
    Args, DOMAIN, STATE_BYTES, Shape, Shapes, St, Statement, build_info,
    hash::{NATIVE_IMPL, NATIVE_IMPL_KEY, PREFIX_FLAG, STATEMENT},
    hex, mem, ms, native_chain, nu_for, unhex_state, verify_parsed,
};

pub const MAGIC: &[u8; 8] = b"FLOCKPFX";
pub const VERSION: u16 = 1;
pub const SCHEDULE_ID: &str = "dyadic-publications-ready-half-v1";
/// The Flock revision that build.sh requires.
pub const FLOCK_REV: &str = "d5050a6baaccec3270c0609dd74c9f8d75dd5f24";
pub const HEADER_BYTES: usize = 8 + 2 + 2 + 32 + 8 + 8 + 8 + STATE_BYTES + 8 + 8 + STATE_BYTES;
/// A verifier refuses longer prefixes instead of walking or hashing for hours.
const MAX_PUBLICATIONS: u64 = 1 << 24;
const MAX_HASHES: u64 = 1 << 40;

/// The public parameters a verifier must know in advance.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Params {
    pub every: usize,
    pub min_hashes: usize,
    pub max_hashes: usize,
    pub opt: bool,
    pub h0: St,
}

impl Params {
    pub fn string(&self) -> String {
        format!(
            "flock-chain-prefix;version={VERSION};domain={};flock={FLOCK_REV};pcs=ligerito-fast;\
             statement={STATEMENT};schedule={SCHEDULE_ID};every={};min_hashes={};\
             max_hashes={};opt={};h0={}",
            String::from_utf8_lossy(DOMAIN),
            self.every,
            self.min_hashes,
            self.max_hashes,
            self.opt as u8,
            hex(&self.h0)
        )
    }
    pub fn id(&self) -> [u8; 32] {
        Sha256::digest(self.string().as_bytes()).into()
    }
    /// Is an interval of this many hashes ever proved?
    pub fn eligible(&self, hashes: usize) -> bool {
        hashes >= self.min_hashes && (self.max_hashes == 0 || hashes <= self.max_hashes)
    }
    /// Verifier parameters from the command line. --every and --min-hashes are required so that a
    /// verifier never silently assumes the prover's defaults.
    pub fn from_args(a: &Args) -> Self {
        let need = |k: &str| -> usize {
            a.get(k).unwrap_or_else(|| panic!("--{k} is required")).parse().unwrap_or_else(|_| panic!("--{k}: integer"))
        };
        let p = Params {
            every: need("every"),
            min_hashes: need("min-hashes"),
            max_hashes: a.usize("max-hashes", 0),
            opt: a.flag("opt"),
            h0: a.get("h0").map(unhex_state).unwrap_or([0u8; STATE_BYTES]),
        };
        assert!(p.every > 0, "--every must be positive");
        p
    }
    pub fn to_json(&self) -> Value {
        json!({"every": self.every, "min_hashes": self.min_hashes, "max_hashes": self.max_hashes, "opt": self.opt,
               "h0": hex(&self.h0), "schedule": SCHEDULE_ID, "format_version": VERSION,
               "param_id": hex(&self.id()), "param_string": self.string()})
    }
}

/// One piece of a cover: publications (s, e], proved by one interval proof or recomputed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Piece {
    pub s: usize,
    pub e: usize,
    pub proved: bool,
}

/// Hashes after publication u, from the prover's list (bounds[u - 1]; 0 for u = 0).
pub fn bound_at(bounds: &[usize], u: usize) -> usize {
    if u == 0 { 0 } else { bounds[u - 1] }
}

/// The cover of release t. `b(u)` gives B_u, the hashes after publication u, for u <= t.
pub fn cover(t: usize, b: &dyn Fn(usize) -> usize, p: &Params) -> Vec<Piece> {
    let mut out: Vec<Piece> = Vec::new();
    let mut u = 0usize;
    while u < t {
        let mut k = 0u32;
        while u % (1usize << (k + 1)) == 0 && u + (1usize << (k + 1)) <= t {
            k += 1;
        }
        let mut pick = None;
        while k >= 1 {
            let l = 1usize << k;
            if u + l + l / 2 <= t && p.eligible(b(u + l) - b(u)) {
                pick = Some(u + l);
                break;
            }
            k -= 1;
        }
        match pick {
            Some(e) => {
                out.push(Piece { s: u, e, proved: true });
                u = e;
            }
            None => {
                match out.last_mut() {
                    Some(last) if !last.proved => last.e = u + 1,
                    _ => out.push(Piece { s: u, e: u + 1, proved: false }),
                }
                u += 1;
            }
        }
    }
    out
}

/// The fields of one encoded prefix, before any semantic check (decode checks only the framing).
#[derive(Clone, Debug)]
pub struct Raw<'a> {
    pub version: u16,
    pub flags: u16,
    pub param_id: [u8; 32],
    pub every: u64,
    pub min_hashes: u64,
    pub max_hashes: u64,
    pub h0: St,
    pub t: u64,
    pub hashes: u64,
    pub digest: St,
    pub intervals: Vec<(u64, u64)>,
    pub states: Vec<St>,
    pub proofs: Vec<Cow<'a, [u8]>>,
}

struct Rd<'a> {
    b: &'a [u8],
    i: usize,
}
impl<'a> Rd<'a> {
    fn left(&self) -> usize {
        self.b.len() - self.i
    }
    fn take(&mut self, n: usize, what: &str) -> Result<&'a [u8], String> {
        if n > self.left() {
            return Err(format!("truncated at byte {}: {what} needs {n} bytes, {} left", self.i, self.left()));
        }
        let s = &self.b[self.i..self.i + n];
        self.i += n;
        Ok(s)
    }
    fn u16(&mut self, w: &str) -> Result<u16, String> {
        Ok(u16::from_le_bytes(self.take(2, w)?.try_into().unwrap()))
    }
    fn u32(&mut self, w: &str) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4, w)?.try_into().unwrap()))
    }
    fn u64(&mut self, w: &str) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.take(8, w)?.try_into().unwrap()))
    }
    fn h(&mut self, w: &str) -> Result<[u8; 32], String> {
        Ok(self.take(32, w)?.try_into().unwrap())
    }
    fn state(&mut self, w: &str) -> Result<St, String> {
        Ok(self.take(STATE_BYTES, w)?.try_into().unwrap())
    }
}

impl<'a> Raw<'a> {
    /// The honest encoding of release t.
    pub fn new(
        p: &Params,
        t: usize,
        hashes: usize,
        digest: St,
        intervals: Vec<(usize, usize)>,
        states: Vec<St>,
        proofs: Vec<Cow<'a, [u8]>>,
    ) -> Self {
        Raw {
            version: VERSION,
            flags: p.opt as u16 | PREFIX_FLAG,
            param_id: p.id(),
            every: p.every as u64,
            min_hashes: p.min_hashes as u64,
            max_hashes: p.max_hashes as u64,
            h0: p.h0,
            t: t as u64,
            hashes: hashes as u64,
            digest,
            intervals: intervals.into_iter().map(|(s, e)| (s as u64, e as u64)).collect(),
            states,
            proofs,
        }
    }
    pub fn encoded_len(&self) -> usize {
        HEADER_BYTES + 4 + 16 * self.intervals.len() + 4 + STATE_BYTES * self.states.len()
            + self.proofs.iter().map(|x| 8 + x.len()).sum::<usize>()
    }
    pub fn proof_bytes(&self) -> usize {
        self.proofs.iter().map(|x| x.len()).sum()
    }
    /// Writes the fields as they are (tamper tests encode inconsistent fields on purpose).
    pub fn encode(&self) -> Vec<u8> {
        let mut v = Vec::with_capacity(self.encoded_len());
        v.extend_from_slice(MAGIC);
        v.extend_from_slice(&self.version.to_le_bytes());
        v.extend_from_slice(&self.flags.to_le_bytes());
        v.extend_from_slice(&self.param_id);
        v.extend_from_slice(&self.every.to_le_bytes());
        v.extend_from_slice(&self.min_hashes.to_le_bytes());
        v.extend_from_slice(&self.max_hashes.to_le_bytes());
        v.extend_from_slice(&self.h0);
        v.extend_from_slice(&self.t.to_le_bytes());
        v.extend_from_slice(&self.hashes.to_le_bytes());
        v.extend_from_slice(&self.digest);
        v.extend_from_slice(&(self.intervals.len() as u32).to_le_bytes());
        for (s, e) in &self.intervals {
            v.extend_from_slice(&s.to_le_bytes());
            v.extend_from_slice(&e.to_le_bytes());
        }
        v.extend_from_slice(&(self.states.len() as u32).to_le_bytes());
        for h in &self.states {
            v.extend_from_slice(h);
        }
        for p in &self.proofs {
            v.extend_from_slice(&(p.len() as u64).to_le_bytes());
            v.extend_from_slice(p);
        }
        v
    }
    pub fn decode(b: &'a [u8]) -> Result<Self, String> {
        let mut r = Rd { b, i: 0 };
        if r.take(8, "magic")? != MAGIC {
            return Err("bad magic: not a FLOCKPFX prefix proof".into());
        }
        let version = r.u16("version")?;
        if version != VERSION {
            return Err(format!("unsupported format version {version}"));
        }
        let flags = r.u16("flags")?;
        let param_id = r.h("param_id")?;
        let every = r.u64("every")?;
        let min_hashes = r.u64("min_hashes")?;
        let max_hashes = r.u64("max_hashes")?;
        let h0 = r.state("h0")?;
        let t = r.u64("t")?;
        let hashes = r.u64("hashes")?;
        let digest = r.state("digest")?;
        let ni = r.u32("n_intervals")? as usize;
        if ni > r.left() / 24 {
            return Err(format!("truncated: {ni} intervals need at least {} more bytes, {} left", 24 * ni, r.left()));
        }
        let mut intervals = Vec::with_capacity(ni);
        for _ in 0..ni {
            let s = r.u64("interval start")?;
            let e = r.u64("interval end")?;
            intervals.push((s, e));
        }
        let ns = r.u32("n_states")? as usize;
        if ns > r.left() / STATE_BYTES {
            return Err(format!("truncated: {ns} states need {} more bytes, {} left", STATE_BYTES * ns, r.left()));
        }
        let mut states = Vec::with_capacity(ns);
        for _ in 0..ns {
            states.push(r.state("state")?);
        }
        let mut proofs = Vec::with_capacity(ni);
        for j in 0..ni {
            let len = r.u64("proof length")?;
            if len > r.left() as u64 {
                return Err(format!("truncated: proof {j} claims {len} bytes, {} left", r.left()));
            }
            proofs.push(Cow::Borrowed(r.take(len as usize, "proof")?));
        }
        if r.left() != 0 {
            return Err(format!("{} bytes after the last proof", r.left()));
        }
        Ok(Raw { version, flags, param_id, every, min_hashes, max_hashes, h0, t, hashes, digest, intervals, states, proofs })
    }
}

/// One component proof: the bytes must be exactly one bincode (Commitment, proof), nothing after it.
fn verify_component(shape: &Shape<'_>, st: &Statement, bytes: &[u8], opt: bool) -> Result<(), String> {
    let (commitment, proof): (Commitment, R1csProofCircuitMerged) = bincode::DefaultOptions::new()
        .with_fixint_encoding()
        .reject_trailing_bytes()
        .deserialize(bytes)
        .map_err(|e| format!("deserialize: {e}"))?;
    verify_parsed(shape, st, &commitment, &proof, opt)
}

fn cache_key(st: &Statement, opt: bool, proof: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"flock-prefix-verified-component-v1");
    h.update((st.n as u64).to_le_bytes());
    h.update(st.h_start);
    h.update(st.h_end);
    h.update([opt as u8]);
    h.update(proof);
    h.finalize().into()
}

/// What one verification found, with its timings in ms.
#[derive(Default)]
pub struct Report {
    pub accepted: bool,
    pub stage: &'static str,
    pub err: Option<String>,
    pub t: Option<u64>,
    pub hashes: Option<u64>,
    pub digest: Option<St>,
    pub bytes: usize,
    pub proof_bytes: usize,
    pub state_bytes: usize,
    pub n_proofs: usize,
    pub n_states: usize,
    pub proved_hashes: usize,
    pub replay_hashes: usize,
    pub cached: usize,
    pub parse_ms: f64,
    pub cover_ms: f64,
    pub setup_ms: f64,
    pub check_ms: f64,
    pub replay_ms: f64,
    pub total_ms: f64,
    pub pieces: Vec<Value>,
}

impl Report {
    pub fn to_json(&self) -> Value {
        json!({"accepted": self.accepted, "stage": self.stage, "err": self.err,
               "t": self.t, "hashes": self.hashes, "digest": self.digest.map(|d| hex(&d)),
               "bytes": self.bytes, "proof_bytes": self.proof_bytes, "state_bytes": self.state_bytes,
               "meta_bytes": self.bytes.saturating_sub(self.proof_bytes + self.state_bytes),
               "n_proofs": self.n_proofs, "n_states": self.n_states, "proved_hashes": self.proved_hashes,
               "replay_hashes": self.replay_hashes, "cached_components": self.cached,
               "parse_ms": self.parse_ms, "cover_ms": self.cover_ms, "setup_ms": self.setup_ms,
               "check_ms": self.check_ms, "replay_ms": self.replay_ms, "total_ms": self.total_ms,
               "steady_ms": self.total_ms - self.setup_ms, "pieces": self.pieces})
    }
}

/// Verify one encoded prefix against the verifier's own parameters. `shapes` is the verifier's setup,
/// built on first use and kept by the caller (steady state); `cache` (follower mode) holds the
/// components this verifier has already checked, which it then skips.
pub fn verify(shapes: &mut Option<Shapes>, want: &Params, bytes: &[u8], mut cache: Option<&mut HashSet<[u8; 32]>>) -> Report {
    let t_all = Instant::now();
    let mut rep = Report { bytes: bytes.len(), ..Default::default() };
    let res = verify_inner(shapes, want, bytes, &mut cache, &mut rep);
    rep.total_ms = ms(t_all);
    match res {
        Ok(()) => {
            rep.accepted = true;
            rep.stage = "done";
        }
        Err((stage, e)) => {
            rep.stage = stage;
            rep.err = Some(e);
        }
    }
    rep
}

type Fail = (&'static str, String);

/// A framing error, with a note when the header's flag bit 1 names the other chain hash: the state width
/// differs between the builds, so such a prefix does not even parse here.
fn chain_hint(bytes: &[u8], e: String) -> String {
    match bytes.get(10..12) {
        Some(f) if bytes.starts_with(MAGIC) && (u16::from_le_bytes([f[0], f[1]]) & 2) != PREFIX_FLAG => {
            format!("{e} (flag bit 1 marks a prefix of the other chain hash; this verifier is the {} build)", crate::hash::NAME)
        }
        _ => e,
    }
}

fn verify_inner(
    shapes: &mut Option<Shapes>,
    want: &Params,
    bytes: &[u8],
    cache: &mut Option<&mut HashSet<[u8; 32]>>,
    rep: &mut Report,
) -> Result<(), Fail> {
    let t0 = Instant::now();
    let raw = Raw::decode(bytes).map_err(|e| ("parse", chain_hint(bytes, e)))?;
    rep.parse_ms = ms(t0);
    rep.t = Some(raw.t);
    rep.hashes = Some(raw.hashes);
    rep.digest = Some(raw.digest);
    rep.n_proofs = raw.intervals.len();
    rep.n_states = raw.states.len();
    rep.proof_bytes = raw.proof_bytes();
    rep.state_bytes = STATE_BYTES * raw.states.len();

    // The prefix must be for the verifier's own proof system, statement and schedule.
    let t0 = Instant::now();
    if raw.flags & !1 != PREFIX_FLAG {
        return Err(("params", format!("unknown flags {:#x}", raw.flags)));
    }
    let as_usize = |x: u64, what: &str| usize::try_from(x).map_err(|_| ("params", format!("{what} {x} does not fit")));
    let got = Params {
        every: as_usize(raw.every, "every")?,
        min_hashes: as_usize(raw.min_hashes, "min_hashes")?,
        max_hashes: as_usize(raw.max_hashes, "max_hashes")?,
        opt: raw.flags & 1 == 1,
        h0: raw.h0,
    };
    if got != *want {
        return Err(("params", format!("made for [{}], verifier expects [{}]", got.string(), want.string())));
    }
    if raw.param_id != want.id() {
        return Err(("params", "param_id does not match the parameters".into()));
    }

    // Release number and length, then the cover the schedule prescribes for them.
    if raw.t == 0 || raw.t > MAX_PUBLICATIONS {
        return Err(("schedule", format!("release number {} outside 1..={MAX_PUBLICATIONS}", raw.t)));
    }
    if raw.hashes > MAX_HASHES {
        return Err(("schedule", format!("{} hashes is beyond this verifier's limit", raw.hashes)));
    }
    let (t, n, every) = (raw.t as usize, raw.hashes as usize, want.every);
    let lo = (t - 1).checked_mul(every).ok_or(("schedule", "overflow".to_string()))?;
    let hi = t.checked_mul(every).ok_or(("schedule", "overflow".to_string()))?;
    if n <= lo || n > hi {
        return Err(("schedule", format!("{n} hashes cannot end publication {t} when publications end every {every} hashes")));
    }
    let b = |u: usize| if u < t { u * every } else { n };
    let cov = cover(t, &b, want);
    let expect: Vec<(u64, u64)> = cov.iter().filter(|p| p.proved).map(|p| (p.s as u64, p.e as u64)).collect();
    if raw.intervals != expect {
        let show = |v: &[(u64, u64)]| {
            let s: Vec<String> = v.iter().take(12).map(|(a, b)| format!("({a},{b}]")).collect();
            format!("{}{}", s.join(" "), if v.len() > 12 { " ..." } else { "" })
        };
        return Err(("schedule", format!("intervals {} differ from the schedule's {}", show(&raw.intervals), show(&expect))));
    }
    let want_states = cov.iter().filter(|p| p.proved && p.e < t).count();
    if raw.states.len() != want_states {
        return Err(("schedule", format!("{} boundary states, the schedule needs {want_states}", raw.states.len())));
    }
    rep.cover_ms = ms(t0);

    // Walk the chain: recompute the uncovered stretches, check each proof from the current state.
    let mut cur = want.h0;
    let (mut si, mut pi) = (0usize, 0usize);
    for pc in &cov {
        let len = b(pc.e) - b(pc.s);
        if !pc.proved {
            let t0 = Instant::now();
            cur = native_chain(&cur, len);
            let d = ms(t0);
            rep.replay_ms += d;
            rep.replay_hashes += len;
            rep.pieces.push(json!({"s": pc.s, "e": pc.e, "proved": false, "hashes": len, "replay_ms": d}));
            continue;
        }
        let h_end = if pc.e == t {
            raw.digest
        } else {
            si += 1;
            raw.states[si - 1]
        };
        let st = Statement { n: len, h_start: cur, h_end };
        let nu = nu_for(len);
        let t0 = Instant::now();
        let sh = shapes.get_or_insert_with(|| Shapes::new(nu_for(2 * every)));
        sh.ensure(nu);
        let setup = ms(t0);
        rep.setup_ms += setup;
        let proof: &[u8] = &raw.proofs[pi];
        pi += 1;
        let t0 = Instant::now();
        let key = cache.as_ref().map(|_| cache_key(&st, want.opt, proof));
        let hit = match (cache.as_ref(), key.as_ref()) {
            (Some(c), Some(k)) => c.contains(k),
            _ => false,
        };
        if hit {
            rep.cached += 1;
        } else {
            let shape = sh.get(nu);
            let r = catch_unwind(AssertUnwindSafe(|| verify_component(&shape, &st, proof, want.opt)));
            match r {
                Ok(Ok(())) => {}
                Ok(Err(e)) => return Err(("proof", format!("interval ({}, {}]: {e}", pc.s, pc.e))),
                Err(_) => return Err(("proof", format!("interval ({}, {}]: the Flock verifier panicked", pc.s, pc.e))),
            }
            if let (Some(c), Some(k)) = (cache.as_mut(), key) {
                c.insert(k);
            }
        }
        let check = ms(t0);
        rep.check_ms += check;
        rep.proved_hashes += len;
        rep.pieces.push(json!({"s": pc.s, "e": pc.e, "proved": true, "hashes": len, "nu": nu,
                               "setup_ms": setup, "check_ms": check, "cached": hit, "proof_bytes": proof.len()}));
        cur = h_end;
    }
    if cur != raw.digest {
        return Err(("endpoint", "the chain does not reach the claimed digest".into()));
    }
    Ok(())
}

/// verify-prefix --file F --every E --min-hashes M [--max-hashes X] [--opt] [--h0 HEX] [--reps R]
/// One prefix in this process; the first repetition includes the setup (fresh verification).
pub fn cmd_verify_prefix(a: &Args) {
    let t_proc = Instant::now();
    let want = Params::from_args(a);
    let file = PathBuf::from(a.get("file").expect("--file"));
    let reps = a.usize("reps", 1).max(1);
    let t0 = Instant::now();
    let bytes = fs::read(&file).expect("read prefix");
    let read_ms = ms(t0);
    let sha = hex(&Sha256::digest(&bytes));
    let mut shapes = None;
    let mut runs = Vec::new();
    let mut ok = true;
    for _ in 0..reps {
        let r = verify(&mut shapes, &want, &bytes, None);
        ok &= r.accepted;
        runs.push(r.to_json());
    }
    let rec = json!({"mode": "verify-prefix", "file": file, "sha256": sha, "read_ms": read_ms, "params": want.to_json(),
                     "accepted": ok, "runs": runs, "setup_log": shapes.as_ref().map(|s| s.log.clone()),
                     "process_ms_to_here": ms(t_proc), "mem_end": mem(), "build": build_info()});
    println!("{}", serde_json::to_string_pretty(&rec).unwrap());
    if !ok {
        std::process::exit(1);
    }
}

/// The release number t of a file named `pfx-<t>.bin`, as main.rs names release t (`pfx-{t:04}.bin`: four digits
/// up to release 9,999, then five); None for any other name. ASCII digits only: u64's parser also accepts a '+'.
pub fn release_number(name: &str) -> Option<u64> {
    let digits = name.strip_prefix("pfx-")?.strip_suffix(".bin")?;
    if digits.is_empty() || !digits.bytes().all(|c| c.is_ascii_digit()) {
        return None;
    }
    digits.parse().ok()
}

/// The sort key of release files: the release number, then the names without one, by name. Name order alone is
/// wrong from 10,000 releases on (2^20 hashes, a release every 100): it puts pfx-10000.bin between pfx-1000.bin and
/// pfx-1001.bin, so `verify-prefixes --follow` would check release 10,000 before release 1,001.
pub fn release_order(name: &str) -> (bool, u64, String) {
    let t = release_number(name);
    (t.is_none(), t.unwrap_or(0), name.to_string())
}

/// Every pfx-*.bin in `dir`, in release order (release_order).
pub fn release_files(dir: &Path) -> Vec<PathBuf> {
    let mut files: Vec<PathBuf> = fs::read_dir(dir)
        .expect("read --dir")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.file_name().and_then(|x| x.to_str()).is_some_and(|x| x.starts_with("pfx-") && x.ends_with(".bin")))
        .collect();
    files.sort_by_cached_key(|p| release_order(p.file_name().and_then(|x| x.to_str()).unwrap_or_default()));
    files
}

/// verify-prefixes --dir D --every E --min-hashes M [--max-hashes X] [--opt] [--h0 HEX] [--reps R]
///                 [--follow] [--out FILE.jsonl]
/// Every pfx-*.bin in D, in release order (release_files), in one process that keeps its setup (steady state).
/// --follow: also keep the components already checked and skip them (a verifier that saw every
/// release); repetitions are then 1. One JSON line per prefix in --out; a summary on stdout.
pub fn cmd_verify_prefixes(a: &Args) {
    use std::io::Write;
    let t_proc = Instant::now();
    let want = Params::from_args(a);
    let dir = PathBuf::from(a.get("dir").expect("--dir"));
    let follow = a.flag("follow");
    let reps = if follow { 1 } else { a.usize("reps", 1).max(1) };
    let files = release_files(&dir);
    let mut log = a.get("out").map(|o| fs::File::create(o).expect("create --out"));
    let mut shapes = None;
    let mut cache: HashSet<[u8; 32]> = HashSet::new();
    let mut rejected = Vec::new();
    let (mut setup_ms, mut steady_ms, mut check_ms, mut replay_ms, mut read_total_ms, mut bytes_total) = (0.0, 0.0, 0.0, 0.0, 0.0, 0usize);
    for f in &files {
        let name = f.file_name().unwrap().to_string_lossy().to_string();
        let t0 = Instant::now();
        let bytes = fs::read(f).expect("read prefix");
        let read_ms = ms(t0);
        let sha = hex(&Sha256::digest(&bytes));
        let runs: Vec<Report> = (0..reps)
            .map(|_| verify(&mut shapes, &want, &bytes, if follow { Some(&mut cache) } else { None }))
            .collect();
        let first = &runs[0];
        let ok = runs.iter().all(|r| r.accepted);
        if !ok {
            rejected.push(json!({"file": name, "stage": first.stage, "err": first.err}));
        }
        read_total_ms += read_ms;
        bytes_total += bytes.len();
        setup_ms += runs.iter().map(|r| r.setup_ms).sum::<f64>();
        steady_ms += first.total_ms - first.setup_ms;
        check_ms += first.check_ms;
        replay_ms += first.replay_ms;
        let line = json!({"file": name, "sha256": sha, "read_ms": read_ms, "accepted": ok, "reps": reps,
                          "steady_ms_reps": runs.iter().map(|r| r.total_ms - r.setup_ms).collect::<Vec<_>>(),
                          "check_ms_reps": runs.iter().map(|r| r.check_ms).collect::<Vec<_>>(),
                          "replay_ms_reps": runs.iter().map(|r| r.replay_ms).collect::<Vec<_>>(),
                          "report": first.to_json()});
        if let Some(l) = log.as_mut() {
            writeln!(l, "{}", serde_json::to_string(&line).unwrap()).unwrap();
        }
    }
    let rec = json!({"mode": "verify-prefixes", "dir": dir, "follow": follow, "reps": reps, "params": want.to_json(),
                     "files": files.len(), "accepted": files.len() - rejected.len(), "rejected": rejected,
                     "bytes_total": bytes_total, "read_ms_total": read_total_ms, "setup_ms_total": setup_ms,
                     "steady_ms_total_first_rep": steady_ms, "check_ms_total_first_rep": check_ms,
                     "replay_ms_total_first_rep": replay_ms, "components_cached": cache.len(),
                     "setup_log": shapes.as_ref().map(|s| s.log.clone()), "process_ms_to_here": ms(t_proc),
                     "mem_end": mem(), "build": build_info()});
    println!("{}", serde_json::to_string_pretty(&rec).unwrap());
    if !rejected.is_empty() {
        std::process::exit(1);
    }
}

fn run_case(
    shapes: &mut Option<Shapes>,
    p: &Params,
    name: &str,
    bytes: &[u8],
    expect_accept: bool,
    res: &mut serde_json::Map<String, Value>,
) -> bool {
    let r = verify(shapes, p, bytes, None);
    let ok = r.accepted == expect_accept;
    res.insert(name.into(), json!({"expect": if expect_accept { "accept" } else { "reject" }, "accepted": r.accepted,
                                   "stage": r.stage, "err": r.err, "as_expected": ok}));
    ok
}

/// prefix-tamper --file F --every E --min-hashes M [--max-hashes X] [--opt] [--h0 HEX]
/// Negative tests of the prefix verifier on one honest prefix.
pub fn cmd_prefix_tamper(a: &Args) {
    let want = Params::from_args(a);
    let file = PathBuf::from(a.get("file").expect("--file"));
    let bytes = fs::read(&file).expect("read prefix");
    let honest = Raw::decode(&bytes).expect("the honest prefix must decode");
    let mut shapes = None;
    let mut res = serde_json::Map::new();
    let mut ok = true;
    let enc = |f: &dyn Fn(&mut Raw)| {
        let mut r = honest.clone();
        f(&mut r);
        r.encode()
    };
    let ni = honest.intervals.len();
    let first_has_state = ni >= 1 && honest.intervals[0].1 < honest.t;
    let last_has_state = ni >= 1 && honest.intervals[ni - 1].1 < honest.t;
    let every = want.every as u64;

    ok &= run_case(&mut shapes, &want, "untampered", &bytes, true, &mut res);
    // Count and endpoint.
    ok &= run_case(&mut shapes, &want, "wrong_count_plus_one", &enc(&|r| r.hashes += 1), false, &mut res);
    ok &= run_case(&mut shapes, &want, "wrong_count_minus_one", &enc(&|r| r.hashes -= 1), false, &mut res);
    ok &= run_case(&mut shapes, &want, "wrong_count_next_release",
                   &enc(&|r| { r.t += 1; r.hashes = r.hashes.div_ceil(every) * every + every; }), false, &mut res);
    ok &= run_case(&mut shapes, &want, "wrong_release_number", &enc(&|r| r.t += 1), false, &mut res);
    ok &= run_case(&mut shapes, &want, "wrong_endpoint", &enc(&|r| r.digest[31] ^= 1), false, &mut res);
    ok &= run_case(&mut shapes, &want, "wrong_initial_state", &enc(&|r| r.h0[0] ^= 0x80), false, &mut res);
    // Intervals, states and component proofs.
    let mut skipped: Vec<&str> = Vec::new();
    if ni >= 1 {
        ok &= run_case(&mut shapes, &want, "missing_first_interval", &enc(&|r| {
            r.intervals.remove(0);
            r.proofs.remove(0);
            if first_has_state { r.states.remove(0); }
        }), false, &mut res);
        ok &= run_case(&mut shapes, &want, "missing_last_interval", &enc(&|r| {
            r.intervals.pop();
            r.proofs.pop();
            if last_has_state { r.states.pop(); }
        }), false, &mut res);
        ok &= run_case(&mut shapes, &want, "missing_all_intervals", &enc(&|r| {
            r.intervals.clear();
            r.proofs.clear();
            r.states.clear();
        }), false, &mut res);
        ok &= run_case(&mut shapes, &want, "extra_interval", &enc(&|r| {
            let (iv, pf) = (r.intervals[ni - 1], r.proofs[ni - 1].clone());
            r.intervals.push(iv);
            r.proofs.push(pf);
            if let Some(s) = r.states.last().copied() { r.states.push(s); }
        }), false, &mut res);
        ok &= run_case(&mut shapes, &want, "misaligned_interval_end", &enc(&|r| r.intervals[0].1 -= 1), false, &mut res);
        ok &= run_case(&mut shapes, &want, "bitflip_in_proof", &enc(&|r| {
            let mut v = r.proofs[0].to_vec();
            let mid = v.len() / 2;
            v[mid] ^= 1;
            r.proofs[0] = Cow::Owned(v);
        }), false, &mut res);
        ok &= run_case(&mut shapes, &want, "truncated_component", &enc(&|r| {
            let v = r.proofs[0][..r.proofs[0].len() - 1].to_vec();
            r.proofs[0] = Cow::Owned(v);
        }), false, &mut res);
        ok &= run_case(&mut shapes, &want, "trailing_byte_in_component", &enc(&|r| {
            let mut v = r.proofs[0].to_vec();
            v.push(0);
            r.proofs[0] = Cow::Owned(v);
        }), false, &mut res);
        if !honest.states.is_empty() {
            ok &= run_case(&mut shapes, &want, "wrong_boundary_state", &enc(&|r| r.states[0][0] ^= 1), false, &mut res);
        } else {
            skipped.push("wrong_boundary_state");
        }
    } else {
        skipped.extend(["missing_first_interval", "missing_last_interval", "missing_all_intervals", "extra_interval",
                        "misaligned_interval_end", "bitflip_in_proof", "truncated_component",
                        "trailing_byte_in_component", "wrong_boundary_state"]);
    }
    if ni >= 2 {
        ok &= run_case(&mut shapes, &want, "reordered_intervals", &enc(&|r| {
            r.intervals.swap(0, 1);
            r.proofs.swap(0, 1);
            if r.states.len() >= 2 { r.states.swap(0, 1); }
        }), false, &mut res);
        ok &= run_case(&mut shapes, &want, "swapped_component_proofs", &enc(&|r| r.proofs.swap(0, 1)), false, &mut res);
    } else {
        skipped.extend(["reordered_intervals", "swapped_component_proofs"]);
    }
    // Framing.
    let body = HEADER_BYTES + 4 + 16 * ni + 4 + STATE_BYTES * honest.states.len();
    let mut cuts = vec![("header", HEADER_BYTES / 2), ("before_interval_list", HEADER_BYTES + 2), ("last_byte", bytes.len() - 1)];
    if ni >= 1 {
        cuts.push(("interval_list", HEADER_BYTES + 4 + 8));
        cuts.push(("first_proof", body + 8 + honest.proofs[0].len() / 2));
    }
    for (label, cut) in cuts {
        ok &= run_case(&mut shapes, &want, &format!("truncated_file_{label}"), &bytes[..cut], false, &mut res);
    }
    let mut longer = bytes.clone();
    longer.push(0);
    ok &= run_case(&mut shapes, &want, "trailing_byte_in_file", &longer, false, &mut res);
    let mut bad = bytes.clone();
    bad[0] ^= 1;
    ok &= run_case(&mut shapes, &want, "bad_magic", &bad, false, &mut res);
    ok &= run_case(&mut shapes, &want, "unsupported_version", &enc(&|r| r.version = VERSION + 1), false, &mut res);
    // A flag bit no build defines (bit 1 for the SHA-256 build, as before the BLAKE3 build existed).
    let probe: u16 = if PREFIX_FLAG == 0 { 2 } else { 4 };
    ok &= run_case(&mut shapes, &want, "unknown_flag", &enc(&|r| r.flags |= probe), false, &mut res);
    ok &= run_case(&mut shapes, &want, "wrong_param_id", &enc(&|r| r.param_id[0] ^= 1), false, &mut res);
    // A prefix made for other parameters, with a consistent param_id.
    let other = Params { min_hashes: want.min_hashes + 1, ..want.clone() };
    ok &= run_case(&mut shapes, &want, "other_parameters_consistent_id",
                   &enc(&|r| { r.min_hashes = other.min_hashes as u64; r.param_id = other.id(); }), false, &mut res);
    // The honest prefix under a verifier with other parameters.
    let mut wrong: Vec<(&str, Params)> = vec![
        ("verifier_other_every", Params { every: want.every + 1, ..want.clone() }),
        ("verifier_other_min_hashes", Params { min_hashes: want.min_hashes + 1, ..want.clone() }),
        ("verifier_other_max_hashes", Params { max_hashes: if want.max_hashes == 0 { 1 << 30 } else { 0 }, ..want.clone() }),
        ("verifier_other_opt", Params { opt: !want.opt, ..want.clone() }),
    ];
    let mut h0 = want.h0;
    h0[0] ^= 0x80;
    wrong.push(("verifier_other_h0", Params { h0, ..want.clone() }));
    for (name, p) in &wrong {
        ok &= run_case(&mut shapes, p, name, &bytes, false, &mut res);
    }
    ok &= run_case(&mut shapes, &want, "untampered_after", &bytes, true, &mut res);
    let rec = json!({"mode": "prefix-tamper", "file": file, "params": want.to_json(), "t": honest.t, "hashes": honest.hashes,
                     "n_intervals": ni, "skipped_not_applicable": skipped, "cases": res, "all_as_expected": ok});
    println!("{}", serde_json::to_string_pretty(&rec).unwrap());
    if !ok {
        std::process::exit(1);
    }
}

/// cover --n N [--every 100] [--min-hashes M] [--max-hashes X] [--t T] [--all]
/// The schedule alone: the cover of release T (default the last), and with --all one line per release.
pub fn cmd_cover(a: &Args) {
    let n = a.usize("n", 0);
    let every = a.usize("every", 100);
    assert!(n >= 1 && every >= 1);
    let p = Params { every, min_hashes: a.usize("min-hashes", 0), max_hashes: a.usize("max-hashes", 0), opt: false, h0: [0u8; STATE_BYTES] };
    let bounds = crate::publications(n, every);
    let b = |u: usize| bound_at(&bounds, u);
    let last = bounds.len();
    let tt = a.usize("t", last);
    assert!(tt >= 1 && tt <= last, "--t must be a release number");
    let summary = |t: usize| {
        let c = cover(t, &b, &p);
        let proved: Vec<Value> = c.iter().filter(|x| x.proved).map(|x| json!([x.s, x.e])).collect();
        let replay: usize = c.iter().filter(|x| !x.proved).map(|x| b(x.e) - b(x.s)).sum();
        json!({"t": t, "hashes": b(t), "proofs": proved.len(), "replay_hashes": replay, "intervals": proved})
    };
    let c = cover(tt, &b, &p);
    let mut rec = json!({"n": n, "every": every, "min_hashes": p.min_hashes, "max_hashes": p.max_hashes, "publications": last,
                         "last_update_hashes": b(last) - b(last - 1), "schedule": SCHEDULE_ID, "release": summary(tt),
                         "cover": c.iter().map(|x| json!({"s": x.s, "e": x.e, "proved": x.proved, "hashes": b(x.e) - b(x.s)})).collect::<Vec<_>>()});
    let first_proof = (1..=last).find(|&t| cover(t, &b, &p).iter().any(|x| x.proved));
    rec["first_release_with_a_proof"] = json!(first_proof);
    if a.flag("all") {
        rec["releases"] = json!((1..=last).map(summary).collect::<Vec<_>>());
    }
    println!("{}", serde_json::to_string_pretty(&rec).unwrap());
}

/// replay --n N [--every E] [--reps R] [--h0 HEX]
/// The native control, with the verifier's own chain hash (NATIVE_IMPL, as built here):
/// the median of R recomputations of all N hashes from h_0, and with --every, for every release t,
/// recomputing its whole prefix from h_0 (a new verifier) and only its new hashes from h_{B_{t-1}}
/// (a verifier that trusts the previous endpoint). Each result is compared with the full chain.
pub fn cmd_replay(a: &Args) {
    let n = a.usize("n", 0);
    assert!(n >= 1, "--n must be positive");
    let reps = a.usize("reps", 5).max(1);
    let h0 = a.get("h0").map(unhex_state).unwrap_or([0u8; STATE_BYTES]);
    let median = |mut v: Vec<f64>| {
        v.sort_by(|x, y| x.partial_cmp(y).unwrap());
        v[v.len() / 2]
    };
    let time = |from: &St, k: usize| {
        let mut out = [0u8; STATE_BYTES];
        let v: Vec<f64> = (0..reps)
            .map(|_| {
                let t0 = Instant::now();
                out = std::hint::black_box(native_chain(std::hint::black_box(from), k));
                ms(t0)
            })
            .collect();
        (median(v.clone()), v, out)
    };
    // One untimed pass first: the first timed passes otherwise include the clock and cache warm-up.
    std::hint::black_box(native_chain(&h0, n));
    let (full_ms, full_runs, digest) = time(&h0, n);
    let mut rec = json!({"mode": "replay", "n": n, "reps": reps, "h0": hex(&h0), "digest": hex(&digest),
                         "full_ms_median": full_ms, "full_ms_runs": full_runs, "ns_per_hash": full_ms * 1e6 / n as f64,
                         "build": build_info()});
    rec[NATIVE_IMPL_KEY] = json!(NATIVE_IMPL);
    if let Some(every) = a.get("every").map(|s| s.parse::<usize>().expect("--every")) {
        let bounds = crate::publications(n, every);
        let mut prev = h0;
        let mut rows = Vec::with_capacity(bounds.len());
        for (i, &b) in bounds.iter().enumerate() {
            let before = bound_at(&bounds, i);
            let (prefix_ms, _, hp) = time(&h0, b);
            let (new_ms, _, hn) = time(&prev, b - before);
            assert_eq!(hp, hn, "replays disagree at release {}", i + 1);
            rows.push(json!({"t": i + 1, "hashes": b, "prefix_ms": prefix_ms, "new_hashes": b - before, "new_ms": new_ms,
                             "digest": hex(&hp)}));
            prev = hp;
        }
        assert_eq!(prev, digest);
        rec["every"] = json!(every);
        rec["releases"] = json!(rows);
    }
    println!("{}", serde_json::to_string_pretty(&rec).unwrap());
}

#[cfg(test)]
mod tests {
    use super::*;

    fn params(every: usize, min_hashes: usize, max_hashes: usize) -> Params {
        Params { every, min_hashes, max_hashes, opt: false, h0: [0u8; STATE_BYTES] }
    }
    fn cover_of(n: usize, every: usize, min_hashes: usize, max_hashes: usize, t: Option<usize>) -> (Vec<Piece>, Vec<usize>) {
        let bounds = crate::publications(n, every);
        let t = t.unwrap_or(bounds.len());
        let c = cover(t, &|u| bound_at(&bounds, u), &params(every, min_hashes, max_hashes));
        (c, bounds)
    }
    fn proved(c: &[Piece]) -> Vec<(usize, usize)> {
        c.iter().filter(|p| p.proved).map(|p| (p.s, p.e)).collect()
    }
    fn replayed(c: &[Piece], bounds: &[usize]) -> usize {
        c.iter().filter(|p| !p.proved).map(|p| bound_at(bounds, p.e) - bound_at(bounds, p.s)).sum()
    }

    #[test]
    fn regression_2_14_cutoff_4096() {
        let (c, b) = cover_of(16384, 100, 4096, 0, None);
        assert_eq!(b.len(), 164);
        assert_eq!(proved(&c), vec![(0, 64), (64, 128)]);
        assert_eq!(replayed(&c, &b), 3584);
        let first = (1..=164).find(|&t| !proved(&cover_of(16384, 100, 4096, 0, Some(t)).0).is_empty());
        assert_eq!(first, Some(96));
    }

    #[test]
    fn regression_2_14_zero_cutoff() {
        let (c, b) = cover_of(16384, 100, 0, 0, None);
        assert_eq!(proved(&c), vec![(0, 64), (64, 128), (128, 144), (144, 152), (152, 160), (160, 162)]);
        assert_eq!(replayed(&c, &b), 184);
    }

    #[test]
    fn small_cases() {
        for (n, releases) in [(100, 1), (101, 2), (200, 2), (201, 3)] {
            for min_hashes in [0, n / 4] {
                let (c, b) = cover_of(n, 100, min_hashes, 0, None);
                assert_eq!(b.len(), releases, "n = {n}");
                if n == 201 {
                    assert_eq!(proved(&c), vec![(0, 2)]);
                    assert_eq!(replayed(&c, &b), 1);
                } else {
                    assert!(proved(&c).is_empty());
                    assert_eq!(replayed(&c, &b), n - bound_at(&b, 0));
                }
            }
        }
    }

    /// Against an independent description: the cover's proved pieces are exactly the maximal due
    /// eligible aligned intervals; the pieces partition the prefix; covers only coarsen over time.
    #[test]
    fn covers_are_maximal_partitions_and_monotone() {
        for (n, every) in [(1, 1), (2, 1), (5, 1), (300, 1), (99, 100), (1024, 100), (4096, 100), (5000, 7), (16384, 100)] {
            for (mn, mx) in [(0, 0), (256, 0), (0, 800), (300, 1700), (4096, 0)] {
                let p = params(every, mn, mx);
                let bounds = crate::publications(n, every);
                let b = |u: usize| bound_at(&bounds, u);
                let tt = bounds.len();
                let mut prev: Vec<(usize, usize)> = Vec::new();
                for t in 1..=tt {
                    let c = cover(t, &b, &p);
                    let mut u = 0;
                    for pc in &c {
                        assert_eq!(pc.s, u);
                        assert!(pc.e > pc.s);
                        u = pc.e;
                    }
                    assert_eq!(u, t);
                    for w in c.windows(2) {
                        assert!(w[0].proved || w[1].proved, "replays merge");
                    }
                    let due = |s: usize, l: usize| s % l == 0 && s + l + l / 2 <= t && p.eligible(b(s + l) - b(s));
                    let mut maximal = Vec::new();
                    let mut l = 2;
                    while l <= t {
                        for s in (0..t).step_by(l) {
                            if s + l > t || !due(s, l) {
                                continue;
                            }
                            let mut big = 2 * l;
                            let mut inside = false;
                            while big <= t {
                                let s2 = s - s % big;
                                if s2 + big <= t && due(s2, big) {
                                    inside = true;
                                }
                                big *= 2;
                            }
                            if !inside {
                                maximal.push((s, s + l));
                            }
                        }
                        l *= 2;
                    }
                    maximal.sort();
                    let got = proved(&c);
                    assert_eq!(got, maximal, "n={n} every={every} min={mn} max={mx} t={t}");
                    for (s, e) in &prev {
                        assert!(got.iter().any(|(s2, e2)| s2 <= s && e <= e2), "an interval left the cover at t={t}");
                    }
                    prev = got;
                }
            }
        }
    }

    fn sample_raw() -> Raw<'static> {
        let p = params(100, 0, 0);
        Raw::new(&p, 3, 201, [7u8; STATE_BYTES], vec![(0, 2)], vec![[9u8; STATE_BYTES]], vec![Cow::Owned(vec![1, 2, 3, 4, 5])])
    }

    #[test]
    fn encoding_round_trips_and_rejects_bad_framing() {
        let r = sample_raw();
        let e = r.encode();
        assert_eq!(e.len(), r.encoded_len());
        assert_eq!(e.len(), HEADER_BYTES + 4 + 16 + 4 + STATE_BYTES + 8 + 5);
        let d = Raw::decode(&e).unwrap();
        assert_eq!(d.encode(), e);
        assert_eq!((d.t, d.hashes, d.intervals.clone(), d.states.clone()), (3, 201, vec![(0, 2)], vec![[9u8; STATE_BYTES]]));
        for cut in 0..e.len() {
            assert!(Raw::decode(&e[..cut]).is_err(), "a prefix of {cut} bytes decoded");
        }
        let mut longer = e.clone();
        longer.push(0);
        assert!(Raw::decode(&longer).is_err());
        let mut v2 = e.clone();
        v2[8] = 2;
        assert!(Raw::decode(&v2).is_err());
    }

    #[test]
    fn prefixes_with_no_proof_verify_by_recomputation() {
        let p = params(100, 0, 0);
        for (t, n) in [(1usize, 100usize), (1, 37), (2, 101), (2, 200)] {
            let digest = native_chain(&[0u8; STATE_BYTES], n);
            let e = Raw::new(&p, t, n, digest, vec![], vec![], vec![]).encode();
            let mut shapes = None;
            let r = verify(&mut shapes, &p, &e, None);
            assert!(r.accepted, "t={t} n={n}: {:?}", r.err);
            assert_eq!(r.replay_hashes, n);
            assert!(shapes.is_none(), "no setup without a proof");
            let mut bad = digest;
            bad[0] ^= 1;
            let e2 = Raw::new(&p, t, n, bad, vec![], vec![], vec![]).encode();
            assert_eq!(verify(&mut shapes, &p, &e2, None).stage, "endpoint");
            // The digest of n hashes claimed for n + 1 hashes.
            let e3 = Raw::new(&p, t, n + 1, digest, vec![], vec![], vec![]).encode();
            assert!(!verify(&mut shapes, &p, &e3, None).accepted);
        }
        // Release 3 of 201 hashes needs the proof of (0, 2]: a proofless encoding is refused by schedule.
        let e = Raw::new(&p, 3, 201, native_chain(&[0u8; STATE_BYTES], 201), vec![], vec![], vec![]).encode();
        assert_eq!(verify(&mut None, &p, &e, None).stage, "schedule");
        // Another verifier's parameters.
        let e = Raw::new(&p, 1, 100, native_chain(&[0u8; STATE_BYTES], 100), vec![], vec![], vec![]).encode();
        assert_eq!(verify(&mut None, &params(100, 1, 0), &e, None).stage, "params");
    }

    /// At 2^20 hashes, a release every 100, there are 10,486 releases. Name order puts pfx-10000.bin right
    /// after pfx-1000.bin, so a verifier that lists releases by name checks release 10,000 before release 1,001.
    /// The names are those main.rs writes, pfx-{t:04}.bin.
    #[test]
    fn release_order_is_numeric_past_release_9999() {
        let releases = crate::publications(1 << 20, 100).len();
        assert_eq!(releases, 10486);
        let names: Vec<String> = (1..=releases).map(|t| format!("pfx-{t:04}.bin")).collect();
        for (t, name) in [(999usize, "pfx-0999.bin"), (1000, "pfx-1000.bin"), (9999, "pfx-9999.bin"),
                          (10000, "pfx-10000.bin"), (10486, "pfx-10486.bin")] {
            assert_eq!(names[t - 1], name);
            assert_eq!(release_number(name), Some(t as u64));
        }
        // Name order, the order before the fix, is wrong from release 1,001 on.
        let mut by_name = names.clone();
        by_name.sort();
        assert_eq!(by_name.iter().zip(&names).position(|(x, y)| x != y), Some(1000));
        assert_eq!((by_name[999].as_str(), by_name[1000].as_str(), by_name[1001].as_str()),
                   ("pfx-1000.bin", "pfx-10000.bin", "pfx-10001.bin"));
        // Release order, from name order and from the reverse order.
        let mut sorted = by_name.clone();
        sorted.sort_by_cached_key(|x| release_order(x));
        assert_eq!(sorted, names);
        let mut sorted: Vec<String> = names.iter().rev().cloned().collect();
        sorted.sort_by_cached_key(|x| release_order(x));
        assert_eq!(sorted, names);
        // Names that are not a release number come after every release.
        for odd in ["pfx-.bin", "pfx-+12.bin", "pfx- 12.bin", "pfx-12a.bin", "pfx-1_000.bin", "pfx-\u{661}\u{662}.bin",
                    "pfx-99999999999999999999.bin", "pfx-0012.bin.part", "pfx0012.bin"] {
            assert_eq!(release_number(odd), None, "{odd}");
            assert!(release_order(odd) > release_order("pfx-10486.bin"), "{odd}");
        }
    }

    /// release_files, the listing verify-prefixes uses, on a directory: release files written in name order
    /// (some file systems list in creation order) and other files.
    #[test]
    fn release_files_lists_a_directory_in_release_order() {
        let dir = std::env::temp_dir().join(format!("flock-chain-release-files-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let ts = [1usize, 2, 998, 999, 1000, 1001, 1002, 9998, 9999, 10000, 10001, 10485, 10486];
        let mut want: Vec<String> = ts.iter().map(|&t| format!("pfx-{t:04}.bin")).collect();
        let mut by_name = want.clone();
        by_name.sort();
        for name in by_name.iter().map(String::as_str).chain(["pfx-notes.bin", "pfx-.bin", "other.bin", "pfx-0003.txt"]) {
            fs::write(dir.join(name), b"").unwrap();
        }
        let got: Vec<String> =
            release_files(&dir).iter().map(|p| p.file_name().unwrap().to_string_lossy().into_owned()).collect();
        fs::remove_dir_all(&dir).unwrap();
        want.extend(["pfx-.bin".to_string(), "pfx-notes.bin".to_string()]);
        assert_eq!(got, want);
    }
}
