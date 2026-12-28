//! SP1 baseline driver for the online iterated-SHA-256 benchmark.
//!
//! Statement: h_0 = 0^32, h_{i+1} = SHA-256(h_i); a publication after every `batch` hashes and one
//! at the end. Online: the work for publication t starts after publication t-1 is complete.
//!
//!   sp1_chain prove --mode every|final|once --n N --out DIR [--batch 100] [--exec-report first|all|none]
//!   sp1_chain verify --mode every|final|once --keys DIR --proof FILE --n N [--negative]
//!   sp1_chain verify-dir --mode every|final|once --keys DIR --proofs DIR --n N [--batch 100]
//!   sp1_chain probe --out DIR [--k 100]      (one batch: core vs compressed, for the cost split)
//!   sp1_chain native N                       (the reference digest)
//!
//! Mode every: publication t is a compressed proof of guest `chain-every`, which verifies
//! publication t-1 inside the zkVM (deferred proof) and applies the next batch.
//! Mode final: publication t is a compressed proof of guest `chain-step` (one batch transition,
//! no recursion); after the last batch, guest `chain-agg` verifies all batch proofs inside the
//! zkVM and its compressed proof is the final publication.
//! Mode once (one proof at the end, NOT online): one execution of guest `chain-step` over the
//! whole chain (n_in = 0, h_in = 0^32, k = N), proved to one compressed proof; nothing is proved
//! before the chain ends. A tracing layer times SP1's own spans (core shard proving,
//! normalization, the reduce tree) to split the prove time and count the shards.
//! JSON goes to DIR/run.json (prove) or stdout (verify, verify-dir, probe); progress to stderr.

use std::{
    fs,
    io::Write as _,
    panic::AssertUnwindSafe,
    path::{Path, PathBuf},
    time::Instant,
};

use anyhow::{anyhow, bail, ensure, Context, Result};
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use sp1_sdk::{
    include_elf, CpuProver, Elf, HashableKey, ProveRequest, Prover, ProverClient, ProvingKey,
    SP1Proof, SP1ProofWithPublicValues, SP1PublicValues, SP1Stdin, SP1VerifyingKey,
    SP1_CIRCUIT_VERSION,
};

const EVERY_ELF: Elf = include_elf!("chain-every");
const STEP_ELF: Elf = include_elf!("chain-step");
const AGG_ELF: Elf = include_elf!("chain-agg");
const SP1_SDK_VERSION: &str = "6.10.0";
const H0: [u8; 32] = [0u8; 32];

// ------------------------------------------------------------------------------- span timer

/// SP1 6.10.0 span names timed in mode once (debug level, `sp1-prover` worker code):
/// core shard proving, the normalize (lift) proof of each core shard, the whole reduce tree, the
/// recursion runtime of each recursion proof, and the minimal executor.
const TIMED_SPANS: &[&str] = &[
    "core setup and prove",
    "core prove with pk",
    "normalize prove shard",
    "reduce",
    "execute runtime",
    "minimal executor",
];

struct SpanStart(f64);

/// Records (name, start, end) in seconds since the UNIX epoch for the spans in TIMED_SPANS.
#[derive(Clone, Default)]
struct SpanTimer {
    done: std::sync::Arc<std::sync::Mutex<Vec<(&'static str, f64, f64)>>>,
}

fn unix_s() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

impl<S> tracing_subscriber::Layer<S> for SpanTimer
where
    S: tracing::Subscriber + for<'a> tracing_subscriber::registry::LookupSpan<'a>,
{
    fn on_new_span(
        &self,
        _attrs: &tracing::span::Attributes<'_>,
        id: &tracing::span::Id,
        ctx: tracing_subscriber::layer::Context<'_, S>,
    ) {
        if let Some(span) = ctx.span(id) {
            span.extensions_mut().insert(SpanStart(unix_s()));
        }
    }

    fn on_close(&self, id: tracing::span::Id, ctx: tracing_subscriber::layer::Context<'_, S>) {
        if let Some(span) = ctx.span(&id) {
            if let Some(SpanStart(t0)) = span.extensions().get::<SpanStart>() {
                self.done.lock().unwrap().push((span.metadata().name(), *t0, unix_s()));
            }
        }
    }
}

impl SpanTimer {
    /// Installs the timer as the global subscriber; only the spans in TIMED_SPANS are enabled.
    fn install() -> Self {
        use tracing_subscriber::{layer::SubscriberExt, util::SubscriberInitExt, Layer};
        let timer = SpanTimer::default();
        let filter = tracing_subscriber::filter::filter_fn(|m| m.is_span() && TIMED_SPANS.contains(&m.name()));
        if tracing_subscriber::registry().with(timer.clone().with_filter(filter)).try_init().is_err() {
            eprintln!("warning: a tracing subscriber is already installed; SP1 spans are not timed");
        }
        timer
    }

    /// Summary relative to the prove call [p0, p1] (UNIX seconds): per span name count, summed
    /// span time and first start / last end; the wall split at the end of the last core shard
    /// proof; and every interval, for mapping memory samples to phases.
    fn summary(&self, p0: f64, p1: f64) -> Value {
        let done = self.done.lock().unwrap().clone();
        let mut by = Map::new();
        for name in TIMED_SPANS {
            let v: Vec<&(&str, f64, f64)> = done.iter().filter(|x| x.0 == *name).collect();
            if v.is_empty() {
                continue;
            }
            let first = v.iter().map(|x| x.1).fold(f64::INFINITY, f64::min);
            let last = v.iter().map(|x| x.2).fold(f64::NEG_INFINITY, f64::max);
            by.insert(name.to_string(), json!({
                "count": v.len(),
                "sum_s": v.iter().map(|x| x.2 - x.1).sum::<f64>(),
                "first_start_s": first - p0,
                "last_end_s": last - p0,
            }));
        }
        let core: Vec<&(&str, f64, f64)> = done
            .iter()
            .filter(|x| x.0 == "core setup and prove" || x.0 == "core prove with pk")
            .collect();
        let core_end = core.iter().map(|x| x.2).fold(f64::NEG_INFINITY, f64::max);
        let split = if core.is_empty() {
            Value::Null
        } else {
            json!({
                "core_phase_s": core_end - p0,
                "compression_after_last_core_shard_s": p1 - core_end,
                "definition": "core phase = from the start of the prove call to the end of the last core shard proof (execution, core shard proofs, and the normalize proofs of earlier shards overlapping); compression = the rest (remaining normalize proofs and the reduce tree)",
            })
        };
        let intervals: Vec<Value> = done
            .iter()
            .filter(|x| x.0 != "minimal executor")
            .map(|x| json!([x.0, x.1, x.2]))
            .collect();
        json!({
            "prove_start_unix": p0, "prove_end_unix": p1,
            "core_shards": core.len(),
            "split": split,
            "spans": by,
            "intervals_unix": intervals,
        })
    }
}

// ------------------------------------------------------------------------------------ helpers

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}

fn hex32(h: &[u8]) -> String {
    hex::encode(h)
}

fn sha256_hex(b: &[u8]) -> String {
    hex::encode(Sha256::digest(b))
}

fn sha(h: &[u8; 32]) -> [u8; 32] {
    Sha256::digest(h).into()
}

fn native_chain(n: u64) -> [u8; 32] {
    let mut h = H0;
    for _ in 0..n {
        h = sha(&h);
    }
    h
}

/// Cumulative hash counts after each publication: batch, 2 batch, ..., and n.
fn schedule(n: u64, batch: u64) -> Vec<u64> {
    let mut v: Vec<u64> = (1..).map(|i| i * batch).take_while(|&x| x <= n).collect();
    if n % batch != 0 {
        v.push(n);
    }
    v
}

fn vk_words_le(vk: &[u32; 8]) -> [u8; 32] {
    let mut out = [0u8; 32];
    for (i, w) in vk.iter().enumerate() {
        out[4 * i..4 * i + 4].copy_from_slice(&w.to_le_bytes());
    }
    out
}

/// The statement committed by chain-every and chain-agg (104 bytes).
fn statement104(vk: &[u32; 8], h0: &[u8; 32], n: u64, h: &[u8; 32]) -> [u8; 104] {
    let mut out = [0u8; 104];
    out[0..32].copy_from_slice(&vk_words_le(vk));
    out[32..64].copy_from_slice(h0);
    out[64..72].copy_from_slice(&n.to_le_bytes());
    out[72..104].copy_from_slice(h);
    out
}

/// The statement committed by chain-step (80 bytes).
fn step_statement(n_in: u64, h_in: &[u8; 32], n_out: u64, h_out: &[u8; 32]) -> [u8; 80] {
    let mut out = [0u8; 80];
    out[0..8].copy_from_slice(&n_in.to_le_bytes());
    out[8..40].copy_from_slice(h_in);
    out[40..48].copy_from_slice(&n_out.to_le_bytes());
    out[48..80].copy_from_slice(h_out);
    out
}

fn status_kib(key: &str) -> Option<u64> {
    let s = fs::read_to_string("/proc/self/status").ok()?;
    s.lines()
        .find(|l| l.starts_with(key))
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|x| x.parse().ok())
}

fn peak_rss_mib() -> Option<f64> {
    status_kib("VmHWM:").map(|k| k as f64 / 1024.0)
}

fn rss_mib() -> Option<f64> {
    status_kib("VmRSS:").map(|k| k as f64 / 1024.0)
}

fn loadavg() -> Value {
    fs::read_to_string("/proc/loadavg")
        .map(|s| json!(s.split_whitespace().take(3).collect::<Vec<_>>().join(" ")))
        .unwrap_or(Value::Null)
}

fn sp1_env() -> Value {
    let mut m = Map::new();
    for (k, v) in std::env::vars() {
        if k.starts_with("SP1_") || k.starts_with("RAYON") || k.starts_with("TOKIO") || k == "RUST_LOG" {
            m.insert(k, json!(v));
        }
    }
    Value::Object(m)
}

fn workers_info() -> Value {
    json!({
        "rayon_threads": rayon::current_num_threads(),
        "available_parallelism": std::thread::available_parallelism().map(|x| x.get()).ok(),
        "tokio_worker_threads": tokio_threads(),
        "env": sp1_env(),
    })
}

fn tokio_threads() -> usize {
    std::env::var("SP1_CHAIN_TOKIO_THREADS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or_else(|| std::thread::available_parallelism().map(|x| x.get()).unwrap_or(4))
}

fn elf_info(elf: &Elf) -> Value {
    json!({"bytes": elf.len(), "sha256": sha256_hex(elf)})
}

fn vk_info(vk: &SP1VerifyingKey) -> Value {
    json!({"hash_u32": vk.hash_u32().to_vec(), "bytes32": vk.bytes32()})
}

fn compressed_inner(p: &SP1ProofWithPublicValues) -> Result<&SP1Proof> {
    match &p.proof {
        SP1Proof::Compressed(_) => Ok(&p.proof),
        other => bail!("expected a compressed proof, got {other}"),
    }
}

fn push_deferred(stdin: &mut SP1Stdin, p: &SP1ProofWithPublicValues, vk: &SP1VerifyingKey) -> Result<()> {
    match &p.proof {
        SP1Proof::Compressed(inner) => {
            stdin.write_proof((**inner).clone(), vk.vk.clone());
            Ok(())
        }
        other => bail!("a deferred proof must be compressed, got {other}"),
    }
}

/// Legacy bincode (as `SP1ProofWithPublicValues::save`) with a size limit, for untrusted bytes.
fn decode_limited<T: serde::de::DeserializeOwned>(bytes: &[u8]) -> Result<T> {
    use bincode::Options;
    let limit = (bytes.len() as u64).saturating_mul(4).max(1 << 20);
    bincode::DefaultOptions::new()
        .with_fixint_encoding()
        .allow_trailing_bytes()
        .with_limit(limit)
        .deserialize(bytes)
        .map_err(|e| anyhow!("decode: {e}"))
}

fn write_vk(dir: &Path, name: &str, vk: &SP1VerifyingKey) -> Result<Value> {
    let bytes = bincode::serialize(vk)?;
    let path = dir.join(format!("vk_{name}.bin"));
    fs::write(&path, &bytes)?;
    Ok(json!({"file": path.display().to_string(), "bytes": bytes.len(), "sha256": sha256_hex(&bytes)}))
}

fn read_vk(dir: &Path, name: &str) -> Result<SP1VerifyingKey> {
    let path = dir.join(format!("vk_{name}.bin"));
    let bytes = fs::read(&path).with_context(|| format!("reading {}", path.display()))?;
    decode_limited(&bytes)
}

async fn execute_report(client: &CpuProver, elf: Elf, stdin: SP1Stdin) -> Result<Value> {
    let t = Instant::now();
    let (_pv, report) = client.execute(elf, stdin).await.map_err(|e| anyhow!("execute: {e}"))?;
    let exec_ms = ms(t);
    let mut syscalls = Map::new();
    for (code, count) in report.syscall_counts.iter() {
        if *count > 0 {
            syscalls.insert(format!("{code:?}"), json!(*count));
        }
    }
    Ok(json!({
        "instructions": report.total_instruction_count(),
        "syscalls": Value::Object(syscalls),
        "gas": report.gas(),
        "touched_memory_addresses": report.touched_memory_addresses,
        "exit_code": report.exit_code,
        "execute_ms": exec_ms,
    }))
}

fn arg_value(args: &[String], key: &str) -> Option<String> {
    args.iter().position(|a| a == key).and_then(|i| args.get(i + 1).cloned())
}

fn arg_flag(args: &[String], key: &str) -> bool {
    args.iter().any(|a| a == key)
}

fn need(args: &[String], key: &str) -> Result<String> {
    arg_value(args, key).ok_or_else(|| anyhow!("missing {key}"))
}

// -------------------------------------------------------------------------------- the prover

struct Pub {
    record: Value,
    proof: SP1ProofWithPublicValues,
}

struct Ctx {
    out: PathBuf,
    progress: fs::File,
    trajectory: Sha256,
}

impl Ctx {
    fn new(out: &Path) -> Result<Self> {
        fs::create_dir_all(out.join("proofs"))?;
        fs::create_dir_all(out.join("keys"))?;
        let progress = fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(out.join("progress.jsonl"))?;
        Ok(Self { out: out.to_path_buf(), progress, trajectory: Sha256::new() })
    }

    /// Native reference for the next k hashes (outside every timer); updates the chain hash.
    fn advance(&mut self, h: &[u8; 32], k: u64) -> [u8; 32] {
        let mut x = *h;
        for _ in 0..k {
            x = sha(&x);
            self.trajectory.update(x);
        }
        x
    }

    /// Serializes, saves, decodes from the bytes and verifies (outside the prove timer).
    fn publish(
        &mut self,
        client: &CpuProver,
        vk: &SP1VerifyingKey,
        proof: SP1ProofWithPublicValues,
        file: &Path,
        mut record: Value,
    ) -> Result<Pub> {
        compressed_inner(&proof)?;
        let bytes = bincode::serialize(&proof)?;
        fs::write(file, &bytes)?;
        let t = Instant::now();
        let decoded: SP1ProofWithPublicValues = bincode::deserialize(&bytes)?;
        let decode_ms = ms(t);
        let t = Instant::now();
        client.verify(&decoded, vk, None).map_err(|e| anyhow!("in-process verification: {e}"))?;
        let verify_ms = ms(t);
        let proof_only = bincode::serialize(&decoded.proof)?.len();
        let r = record.as_object_mut().unwrap();
        r.insert("file".into(), json!(file.strip_prefix(&self.out).unwrap_or(file).display().to_string()));
        r.insert("proof_bytes".into(), json!(bytes.len()));
        r.insert("proof_only_bytes".into(), json!(proof_only));
        r.insert("public_values_bytes".into(), json!(decoded.public_values.as_slice().len()));
        r.insert("proof_sha256".into(), json!(sha256_hex(&bytes)));
        r.insert("decode_ms".into(), json!(decode_ms));
        r.insert("verify_ms".into(), json!(verify_ms));
        r.insert("sp1_version".into(), json!(decoded.sp1_version));
        r.insert("rss_mib".into(), json!(rss_mib()));
        r.insert("peak_rss_mib".into(), json!(peak_rss_mib()));
        writeln!(self.progress, "{record}")?;
        Ok(Pub { record, proof })
    }
}

fn want_exec(mode: &str, i: usize) -> bool {
    match mode {
        "all" => true,
        "none" => false,
        _ => i < 2,
    }
}

async fn prove_every(n: u64, batch: u64, out: &Path, exec_mode: &str) -> Result<Value> {
    let mut ctx = Ctx::new(out)?;
    let load_before = loadavg();
    let t = Instant::now();
    let client = ProverClient::builder().cpu().build().await;
    let client_init_ms = ms(t);
    let t = Instant::now();
    let pk = client.setup(EVERY_ELF).await.map_err(|e| anyhow!("setup: {e}"))?;
    let setup_ms = ms(t);
    let vk = pk.verifying_key().clone();
    let vk_digest = vk.hash_u32();
    let vk_file = write_vk(&out.join("keys"), "every", &vk)?;
    eprintln!(
        "SP1 {SP1_SDK_VERSION} (circuit {SP1_CIRCUIT_VERSION}) mode every, N={n}, batch={batch}: client {:.2}s, setup {:.2}s, vk {}",
        client_init_ms / 1e3,
        setup_ms / 1e3,
        vk.bytes32()
    );
    let targets = schedule(n, batch);
    let (mut cur_n, mut cur_h) = (0u64, H0);
    let mut prev: Option<SP1ProofWithPublicValues> = None;
    let mut pubs: Vec<Value> = vec![];
    for (i, &target) in targets.iter().enumerate() {
        let k = target - cur_n;
        let mut stdin = SP1Stdin::new();
        stdin.write(&vk_digest);
        stdin.write(&H0);
        stdin.write(&cur_n);
        stdin.write(&cur_h);
        stdin.write(&k);
        if let Some(p) = &prev {
            push_deferred(&mut stdin, p, &vk)?;
        }
        let exec = if want_exec(exec_mode, i) {
            Some(execute_report(&client, EVERY_ELF, stdin.clone()).await?)
        } else {
            None
        };
        let t = Instant::now();
        let proof = client
            .prove(&pk, stdin)
            .compressed()
            .await
            .map_err(|e| anyhow!("prove publication {}: {e}", i + 1))?;
        let prove_ms = ms(t);
        let h = ctx.advance(&cur_h, k);
        let expected = statement104(&vk_digest, &H0, target, &h);
        ensure!(
            proof.public_values.as_slice() == expected.as_slice(),
            "publication {}: public values differ from the native statement",
            i + 1
        );
        let record = json!({
            "publication": i + 1, "hashes": target, "batch_hashes": k,
            "deferred_proofs": usize::from(prev.is_some()),
            "prove_ms": prove_ms, "digest": hex32(&h), "execution": exec,
        });
        let file = out.join("proofs").join(format!("{target}.bin"));
        let p = ctx.publish(&client, &vk, proof, &file, record)?;
        eprintln!(
            "publication {:>3}: {:>5} hashes, prove {:.2}s, {} bytes, verified in {:.1} ms, {}",
            i + 1,
            target,
            prove_ms / 1e3,
            p.record["proof_bytes"],
            p.record["verify_ms"].as_f64().unwrap_or(0.0),
            hex32(&h)
        );
        pubs.push(p.record);
        prev = Some(p.proof);
        cur_n = target;
        cur_h = h;
    }
    ensure!(cur_n == n && cur_h == native_chain(n), "final digest mismatch");
    let last = prev.unwrap();
    let final_bytes = bincode::serialize(&last)?;
    fs::write(out.join("final.bin"), &final_bytes)?;
    let prove_total: f64 = pubs.iter().map(|p| p["prove_ms"].as_f64().unwrap()).sum();
    Ok(json!({
        "mode": "every",
        "keys": {"every": vk_file},
        "vk": {"every": vk_info(&vk)},
        "elf": {"every": elf_info(&EVERY_ELF)},
        "client_init_ms": client_init_ms,
        "setup_ms": {"every": setup_ms},
        "publications": pubs,
        "update_latency_ms": pubs.iter().map(|p| p["prove_ms"].clone()).collect::<Vec<_>>(),
        "prove_ms_total": prove_total,
        "final": {"file": "final.bin", "bytes": final_bytes.len(), "sha256": sha256_hex(&final_bytes),
                  "n": n, "digest": hex32(&cur_h), "program": "chain-every"},
        "digest": hex32(&cur_h),
        "chain_hash": hex::encode(ctx.trajectory.finalize()),
        "load_before": load_before,
    }))
}

async fn prove_final(n: u64, batch: u64, out: &Path, exec_mode: &str) -> Result<Value> {
    let mut ctx = Ctx::new(out)?;
    let load_before = loadavg();
    let t = Instant::now();
    let client = ProverClient::builder().cpu().build().await;
    let client_init_ms = ms(t);
    let t = Instant::now();
    let pk_step = client.setup(STEP_ELF).await.map_err(|e| anyhow!("setup step: {e}"))?;
    let setup_step_ms = ms(t);
    let t = Instant::now();
    let pk_agg = client.setup(AGG_ELF).await.map_err(|e| anyhow!("setup agg: {e}"))?;
    let setup_agg_ms = ms(t);
    let vk_step = pk_step.verifying_key().clone();
    let vk_agg = pk_agg.verifying_key().clone();
    let step_digest = vk_step.hash_u32();
    let keys = json!({"step": write_vk(&out.join("keys"), "step", &vk_step)?,
                      "agg": write_vk(&out.join("keys"), "agg", &vk_agg)?});
    eprintln!(
        "SP1 {SP1_SDK_VERSION} (circuit {SP1_CIRCUIT_VERSION}) mode final, N={n}, batch={batch}: client {:.2}s, setup {:.2}s + {:.2}s",
        client_init_ms / 1e3,
        setup_step_ms / 1e3,
        setup_agg_ms / 1e3
    );
    let targets = schedule(n, batch);
    let (mut cur_n, mut cur_h) = (0u64, H0);
    let mut batch_proofs: Vec<SP1ProofWithPublicValues> = vec![];
    let mut states: Vec<(u64, [u8; 32])> = vec![];
    let mut pubs: Vec<Value> = vec![];
    for (i, &target) in targets.iter().enumerate() {
        let k = target - cur_n;
        let mut stdin = SP1Stdin::new();
        stdin.write(&cur_n);
        stdin.write(&cur_h);
        stdin.write(&k);
        let exec = if want_exec(exec_mode, i) {
            Some(execute_report(&client, STEP_ELF, stdin.clone()).await?)
        } else {
            None
        };
        let t = Instant::now();
        let proof = client
            .prove(&pk_step, stdin)
            .compressed()
            .await
            .map_err(|e| anyhow!("prove batch {}: {e}", i + 1))?;
        let prove_ms = ms(t);
        let h = ctx.advance(&cur_h, k);
        ensure!(
            proof.public_values.as_slice() == step_statement(cur_n, &cur_h, target, &h).as_slice(),
            "batch {}: public values differ from the native transition",
            i + 1
        );
        let record = json!({
            "publication": i + 1, "hashes": target, "batch_hashes": k, "deferred_proofs": 0,
            "prove_ms": prove_ms, "digest": hex32(&h), "execution": exec,
            "carries": "compressed proof of chain-step for the transition (n_{t-1}, h_{n_{t-1}}) -> (n_t, h_{n_t}); checking h_{n_t} from h_0 needs every earlier batch proof",
        });
        let file = out.join("proofs").join(format!("{target}.bin"));
        let p = ctx.publish(&client, &vk_step, proof, &file, record)?;
        eprintln!(
            "batch {:>3}: {:>5} hashes, prove {:.2}s, {} bytes, verified in {:.1} ms, {}",
            i + 1,
            target,
            prove_ms / 1e3,
            p.record["proof_bytes"],
            p.record["verify_ms"].as_f64().unwrap_or(0.0),
            hex32(&h)
        );
        pubs.push(p.record);
        batch_proofs.push(p.proof);
        states.push((target, h));
        cur_n = target;
        cur_h = h;
    }
    ensure!(cur_n == n && cur_h == native_chain(n), "final digest mismatch");
    // Aggregation of all batch proofs (after the last batch).
    let mut stdin = SP1Stdin::new();
    stdin.write(&step_digest);
    stdin.write(&H0);
    stdin.write(&states);
    for p in &batch_proofs {
        push_deferred(&mut stdin, p, &vk_step)?;
    }
    let agg_exec = if exec_mode != "none" {
        Some(execute_report(&client, AGG_ELF, stdin.clone()).await?)
    } else {
        None
    };
    let t = Instant::now();
    let agg = client
        .prove(&pk_agg, stdin)
        .compressed()
        .await
        .map_err(|e| anyhow!("prove aggregation: {e}"))?;
    let agg_ms = ms(t);
    ensure!(
        agg.public_values.as_slice() == statement104(&step_digest, &H0, n, &cur_h).as_slice(),
        "aggregation: public values differ from the native statement"
    );
    let record = json!({"aggregation_of": batch_proofs.len(), "hashes": n, "prove_ms": agg_ms,
                        "deferred_proofs": batch_proofs.len(), "digest": hex32(&cur_h), "execution": agg_exec});
    let file = out.join("final.bin");
    let a = ctx.publish(&client, &vk_agg, agg, &file, record)?;
    eprintln!(
        "aggregation of {} batch proofs: prove {:.2}s, {} bytes, verified in {:.1} ms",
        batch_proofs.len(),
        agg_ms / 1e3,
        a.record["proof_bytes"],
        a.record["verify_ms"].as_f64().unwrap_or(0.0)
    );
    let mut lat: Vec<f64> = pubs.iter().map(|p| p["prove_ms"].as_f64().unwrap()).collect();
    *lat.last_mut().unwrap() += agg_ms;
    let prove_total: f64 = lat.iter().sum();
    Ok(json!({
        "mode": "final",
        "keys": keys,
        "vk": {"step": vk_info(&vk_step), "agg": vk_info(&vk_agg)},
        "elf": {"step": elf_info(&STEP_ELF), "agg": elf_info(&AGG_ELF)},
        "client_init_ms": client_init_ms,
        "setup_ms": {"step": setup_step_ms, "agg": setup_agg_ms},
        "publications": pubs,
        "aggregation": a.record,
        "update_latency_ms": lat,
        "prove_ms_total": prove_total,
        "final": {"file": "final.bin", "bytes": a.record["proof_bytes"], "sha256": a.record["proof_sha256"],
                  "n": n, "digest": hex32(&cur_h), "program": "chain-agg"},
        "digest": hex32(&cur_h),
        "chain_hash": hex::encode(ctx.trajectory.finalize()),
        "load_before": load_before,
        "publication_content": "publications 1..T: compressed chain-step proof of the batch transition (constant size; a fresh verifier needs all earlier ones to check h_{n_t} from h_0); final publication: compressed chain-agg proof of the whole chain, verifiable alone",
    }))
}

/// One proof at the end (not online): one execution of chain-step over the whole chain.
async fn prove_once(n: u64, out: &Path, exec_mode: &str) -> Result<Value> {
    let timer = SpanTimer::install();
    let mut ctx = Ctx::new(out)?;
    let load_before = loadavg();
    let t = Instant::now();
    let client = ProverClient::builder().cpu().build().await;
    let client_init_ms = ms(t);
    let t = Instant::now();
    let pk = client.setup(STEP_ELF).await.map_err(|e| anyhow!("setup: {e}"))?;
    let setup_ms = ms(t);
    let vk = pk.verifying_key().clone();
    let keys = json!({"step": write_vk(&out.join("keys"), "step", &vk)?});
    eprintln!(
        "SP1 {SP1_SDK_VERSION} (circuit {SP1_CIRCUIT_VERSION}) mode once (one proof at the end), N={n}: client {:.2}s, setup {:.2}s",
        client_init_ms / 1e3,
        setup_ms / 1e3
    );
    let mut stdin = SP1Stdin::new();
    stdin.write(&0u64);
    stdin.write(&H0);
    stdin.write(&n);
    let exec = if exec_mode != "none" {
        Some(execute_report(&client, STEP_ELF, stdin.clone()).await?)
    } else {
        None
    };
    let (p0, t) = (unix_s(), Instant::now());
    let proof = client
        .prove(&pk, stdin)
        .compressed()
        .await
        .map_err(|e| anyhow!("prove: {e}"))?;
    let prove_ms = ms(t);
    let p1 = unix_s();
    let spans = timer.summary(p0, p1);
    let h = ctx.advance(&H0, n);
    ensure!(
        proof.public_values.as_slice() == step_statement(0, &H0, n, &h).as_slice(),
        "public values differ from the native statement"
    );
    let record = json!({
        "publication": 1, "hashes": n, "batch_hashes": n, "deferred_proofs": 0,
        "prove_ms": prove_ms, "digest": hex32(&h), "execution": exec,
        "carries": "one compressed chain-step proof of (0, 0^32) -> (N, h_N), made after the whole chain",
    });
    let file = out.join("proofs").join(format!("{n}.bin"));
    let p = ctx.publish(&client, &vk, proof, &file, record)?;
    fs::copy(&file, out.join("final.bin"))?;
    eprintln!(
        "one proof of {} hashes: prove {:.2}s ({} core shards, core phase {:.2}s, compression after it {:.2}s), {} bytes, verified in {:.1} ms, {}",
        n,
        prove_ms / 1e3,
        spans["core_shards"],
        spans["split"]["core_phase_s"].as_f64().unwrap_or(f64::NAN),
        spans["split"]["compression_after_last_core_shard_s"].as_f64().unwrap_or(f64::NAN),
        p.record["proof_bytes"],
        p.record["verify_ms"].as_f64().unwrap_or(0.0),
        hex32(&h)
    );
    ensure!(h == native_chain(n), "final digest mismatch");
    Ok(json!({
        "mode": "once",
        "keys": keys,
        "vk": {"step": vk_info(&vk)},
        "elf": {"step": elf_info(&STEP_ELF)},
        "client_init_ms": client_init_ms,
        "setup_ms": {"step": setup_ms},
        "publications": [p.record.clone()],
        "update_latency_ms": [prove_ms],
        "prove_ms_total": prove_ms,
        "final": {"file": "final.bin", "bytes": p.record["proof_bytes"], "sha256": p.record["proof_sha256"],
                  "n": n, "digest": hex32(&h), "program": "chain-step"},
        "digest": hex32(&h),
        "chain_hash": hex::encode(ctx.trajectory.finalize()),
        "load_before": load_before,
        "once": spans,
        "online": false,
        "publication_content": "a single publication after the whole chain: one compressed chain-step proof of (0, 0^32) -> (N, h_N); nothing is proved before the chain ends, so this mode is not online",
    }))
}

async fn cmd_prove(args: &[String]) -> Result<()> {
    let mode = need(args, "--mode")?;
    let n: u64 = need(args, "--n")?.parse()?;
    let mut batch: u64 = arg_value(args, "--batch").map(|s| s.parse()).transpose()?.unwrap_or(100);
    if mode == "once" {
        batch = n; // one publication, after the whole chain
    }
    let out = PathBuf::from(need(args, "--out")?);
    let exec_mode = arg_value(args, "--exec-report").unwrap_or_else(|| "first".into());
    ensure!(n >= 1 && batch >= 1);
    fs::create_dir_all(&out)?;
    let t = Instant::now();
    let mut result = match mode.as_str() {
        "every" => prove_every(n, batch, &out, &exec_mode).await?,
        "final" => prove_final(n, batch, &out, &exec_mode).await?,
        "once" => prove_once(n, &out, &exec_mode).await?,
        _ => bail!("unknown mode {mode}"),
    };
    let r = result.as_object_mut().unwrap();
    r.insert("system".into(), json!("sp1_sha256_chain"));
    r.insert("sp1_sdk".into(), json!(SP1_SDK_VERSION));
    r.insert("sp1_circuit_version".into(), json!(SP1_CIRCUIT_VERSION));
    r.insert("n".into(), json!(n));
    r.insert("batch".into(), json!(batch));
    r.insert("updates".into(), json!(schedule(n, batch).len()));
    r.insert("workers".into(), workers_info());
    r.insert("wall_ms_in_process".into(), json!(ms(t)));
    r.insert("peak_rss_mib".into(), json!(peak_rss_mib()));
    r.insert("load_after".into(), loadavg());
    let path = out.join("run.json");
    fs::write(&path, serde_json::to_string_pretty(&result)?)?;
    eprintln!(
        "done: {} publications, proving {:.1}s, digest {}, peak RSS {:.0} MiB, {}",
        result["updates"],
        result["prove_ms_total"].as_f64().unwrap_or(0.0) / 1e3,
        result["digest"].as_str().unwrap_or(""),
        peak_rss_mib().unwrap_or(0.0),
        path.display()
    );
    Ok(())
}

// ------------------------------------------------------------------------------ the verifiers

/// What a fresh verifier needs for a final proof of `mode`: the proving program's verification
/// key and the verification-key digest that the statement must carry (chain-every's own digest in
/// mode every; chain-step's digest, committed by chain-agg, in mode final).
fn final_keys(mode: &str, keys: &Path) -> Result<(SP1VerifyingKey, [u32; 8])> {
    match mode {
        "every" => {
            let vk = read_vk(keys, "every")?;
            let d = vk.hash_u32();
            Ok((vk, d))
        }
        "final" => Ok((read_vk(keys, "agg")?, read_vk(keys, "step")?.hash_u32())),
        "once" => Ok((read_vk(keys, "step")?, [0u32; 8])),
        _ => bail!("unknown mode {mode}"),
    }
}

/// The statement a final proof of `mode` must carry for n hashes (h0 = 0^32).
fn final_statement(mode: &str, words: &[u32; 8], n: u64) -> Vec<u8> {
    let h = native_chain(n);
    if mode == "once" {
        step_statement(0, &H0, n, &h).to_vec()
    } else {
        statement104(words, &H0, n, &h).to_vec()
    }
}

/// Full check of one proof: SP1 verification against vk, then the statement bytes.
fn check(client: &impl Prover, p: &SP1ProofWithPublicValues, vk: &SP1VerifyingKey, st: &[u8]) -> Result<f64> {
    compressed_inner(p)?;
    let t = Instant::now();
    client.verify(p, vk, None).map_err(|e| anyhow!("SP1 verification failed: {e}"))?;
    let v = ms(t);
    ensure!(p.public_values.as_slice() == st, "statement mismatch");
    Ok(v)
}

/// Outcome of a tampering attempt: "rejected-*" is good, "ACCEPTED" is a failure.
fn attempt(client: &impl Prover, bytes: &[u8], vk: &SP1VerifyingKey, st: &[u8]) -> &'static str {
    let p: SP1ProofWithPublicValues = match decode_limited(bytes) {
        Ok(p) => p,
        Err(_) => return "rejected-decode",
    };
    match std::panic::catch_unwind(AssertUnwindSafe(|| check(client, &p, vk, st))) {
        Ok(Ok(_)) => "ACCEPTED",
        Ok(Err(_)) => "rejected-verify",
        Err(_) => "rejected-panic",
    }
}

async fn cmd_verify(args: &[String]) -> Result<()> {
    let mode = need(args, "--mode")?;
    let keys = PathBuf::from(need(args, "--keys")?);
    let file = PathBuf::from(need(args, "--proof")?);
    let n: u64 = need(args, "--n")?.parse()?;
    let t = Instant::now();
    let client = ProverClient::builder().light().build().await;
    let client_init_ms = ms(t);
    let (vk, words) = final_keys(&mode, &keys)?;
    let st = final_statement(&mode, &words, n);
    let raw = fs::read(&file).with_context(|| format!("reading {}", file.display()))?;
    let t = Instant::now();
    let proof: SP1ProofWithPublicValues = decode_limited(&raw)?;
    let decode_ms = ms(t);
    let verify_ms = check(&client, &proof, &vk, &st)?;
    let mut out = json!({
        "verified": true, "mode": mode, "n": n, "digest": hex32(&st[st.len() - 32..]), "bytes": raw.len(),
        "proof_sha256": sha256_hex(&raw), "verify_ms": verify_ms, "decode_ms": decode_ms,
        "client_init_ms": client_init_ms, "sp1_version": proof.sp1_version,
        "verifier": "sp1-sdk LightProver::verify (Prover::verify) + statement bytes",
    });
    if arg_flag(args, "--negative") {
        std::panic::set_hook(Box::new(|_| {}));
        let mut rows = Map::new();
        // 1. Statement: the proof for n must not pass as a proof for n + 1 (or another digest).
        let wrong = final_statement(&mode, &words, n + 1);
        rows.insert(
            "claim_n_plus_1".into(),
            json!(match check(&client, &proof, &vk, &wrong) { Ok(_) => "ACCEPTED", Err(_) => "rejected-verify" }),
        );
        // 2. Public values tampered (one bit of the digest), proof unchanged.
        let mut pv = proof.public_values.as_slice().to_vec();
        let pos = pv.len() - 4; // a byte of the final digest (byte 100 of 104, 76 of 80)
        pv[pos] ^= 1;
        let mut bad = proof.clone();
        bad.public_values = SP1PublicValues::from(pv.as_slice());
        let mut st2 = st.clone();
        st2[pos] ^= 1;
        rows.insert(
            "public_values_bit_flip".into(),
            json!(match std::panic::catch_unwind(AssertUnwindSafe(|| check(&client, &bad, &vk, &st2))) {
                Ok(Ok(_)) => "ACCEPTED",
                Ok(Err(_)) => "rejected-verify",
                Err(_) => "rejected-panic",
            }),
        );
        // 3. Wrong verification key (another program's).
        let other = if mode == "every" { STEP_ELF } else { EVERY_ELF };
        let other_vk = client.setup(other).await.map_err(|e| anyhow!("setup: {e}"))?.verifying_key().clone();
        rows.insert(
            "wrong_vk".into(),
            json!(match std::panic::catch_unwind(AssertUnwindSafe(|| check(&client, &proof, &other_vk, &st))) {
                Ok(Ok(_)) => "ACCEPTED",
                Ok(Err(_)) => "rejected-verify",
                Err(_) => "rejected-panic",
            }),
        );
        // 4. Bit flips spread over the proof bytes.
        let flips = 32usize;
        let mut flip_rows = vec![];
        for j in 0..flips {
            let pos = raw.len() * (2 * j + 1) / (2 * flips);
            let mut b = raw.clone();
            b[pos] ^= 1 << (j % 8);
            flip_rows.push(json!({"pos": pos, "bit": j % 8, "result": attempt(&client, &b, &vk, &st)}));
        }
        let _ = std::panic::take_hook();
        let accepted = rows.values().any(|v| v == "ACCEPTED")
            || flip_rows.iter().any(|r| r["result"] == "ACCEPTED");
        let count = |s: &str| flip_rows.iter().filter(|r| r["result"] == s).count();
        out["negative"] = json!({
            "statement_and_key": rows,
            "bit_flips": {"tried": flips, "rejected_decode": count("rejected-decode"),
                          "rejected_verify": count("rejected-verify"), "rejected_panic": count("rejected-panic"),
                          "accepted": count("ACCEPTED"), "rows": flip_rows},
            "all_rejected": !accepted,
        });
    }
    println!("{}", serde_json::to_string(&out)?);
    Ok(())
}

async fn cmd_verify_dir(args: &[String]) -> Result<()> {
    let mode = need(args, "--mode")?;
    let keys = PathBuf::from(need(args, "--keys")?);
    let dir = PathBuf::from(need(args, "--proofs")?);
    let n: u64 = need(args, "--n")?.parse()?;
    let batch: u64 = arg_value(args, "--batch").map(|s| s.parse()).transpose()?.unwrap_or(100);
    let t = Instant::now();
    let client = ProverClient::builder().light().build().await;
    let client_init_ms = ms(t);
    // Mode every: each publication alone, with chain-every's key. Mode final: each batch proof
    // with chain-step's key, against the transition from the previous (natively known) state.
    let vk = match mode.as_str() {
        "every" => read_vk(&keys, "every")?,
        "final" | "once" => read_vk(&keys, "step")?,
        _ => bail!("unknown mode {mode}"),
    };
    let files = fs::read_dir(&dir)?.count();
    let (mut cur_n, mut cur_h) = (0u64, H0);
    let mut rows = vec![];
    for (i, &target) in schedule(n, batch).iter().enumerate() {
        let mut h = cur_h;
        for _ in cur_n..target {
            h = sha(&h);
        }
        let st = if mode == "every" {
            statement104(&vk.hash_u32(), &H0, target, &h).to_vec()
        } else {
            step_statement(cur_n, &cur_h, target, &h).to_vec()
        };
        let path = dir.join(format!("{target}.bin"));
        let raw = fs::read(&path).with_context(|| format!("reading {}", path.display()))?;
        let p: SP1ProofWithPublicValues = decode_limited(&raw)?;
        let v = check(&client, &p, &vk, &st).with_context(|| format!("publication {}", i + 1))?;
        rows.push(json!({"publication": i + 1, "hashes": target, "bytes": raw.len(), "verify_ms": v,
                         "digest": hex32(&h), "ok": true}));
        cur_n = target;
        cur_h = h;
    }
    ensure!(rows.len() == files, "unexpected files in {}", dir.display());
    println!(
        "{}",
        serde_json::to_string(&json!({
            "mode": mode, "n": n, "batch": batch, "verified": rows, "all_ok": true,
            "client_init_ms": client_init_ms,
            "check": match mode.as_str() {
                "every" => "each publication alone: SP1 verification with vk_every and the statement (vk_every, h0, n_t, h_{n_t})",
                "once" => "the single proof: SP1 verification with vk_step and the statement (0, h0, N, h_N)",
                _ => "each batch proof: SP1 verification with vk_step and the transition from the previous (natively known) state",
            },
        }))?
    );
    Ok(())
}

/// One batch of k hashes, three ways, for the cost split: execute, core proof of chain-step,
/// compressed proof of chain-step, and compressed proof of chain-every with one deferred proof.
async fn cmd_probe(args: &[String]) -> Result<()> {
    let out = PathBuf::from(need(args, "--out")?);
    let k: u64 = arg_value(args, "--k").map(|s| s.parse()).transpose()?.unwrap_or(100);
    fs::create_dir_all(&out)?;
    let t = Instant::now();
    let client = ProverClient::builder().cpu().build().await;
    let client_init_ms = ms(t);
    let t = Instant::now();
    let pk_step = client.setup(STEP_ELF).await.map_err(|e| anyhow!("{e}"))?;
    let setup_step_ms = ms(t);
    let t = Instant::now();
    let pk_every = client.setup(EVERY_ELF).await.map_err(|e| anyhow!("{e}"))?;
    let setup_every_ms = ms(t);
    let mut stdin = SP1Stdin::new();
    stdin.write(&0u64);
    stdin.write(&H0);
    stdin.write(&k);
    let exec_step = execute_report(&client, STEP_ELF, stdin.clone()).await?;
    let t = Instant::now();
    let core = client.prove(&pk_step, stdin.clone()).core().await.map_err(|e| anyhow!("{e}"))?;
    let core_ms = ms(t);
    let core_bytes = bincode::serialize(&core)?.len();
    let t = Instant::now();
    client.verify(&core, pk_step.verifying_key(), None).map_err(|e| anyhow!("{e}"))?;
    let core_verify_ms = ms(t);
    let shards = match &core.proof {
        SP1Proof::Core(v) => v.len(),
        _ => 0,
    };
    let t = Instant::now();
    let comp = client.prove(&pk_step, stdin).compressed().await.map_err(|e| anyhow!("{e}"))?;
    let comp_ms = ms(t);
    let comp_bytes = bincode::serialize(&comp)?.len();
    // chain-every: base case (no deferred proof), then one step with one deferred proof.
    let vk = pk_every.verifying_key().clone();
    let d = vk.hash_u32();
    let mut s1 = SP1Stdin::new();
    s1.write(&d);
    s1.write(&H0);
    s1.write(&0u64);
    s1.write(&H0);
    s1.write(&k);
    let t = Instant::now();
    let e1 = client.prove(&pk_every, s1).compressed().await.map_err(|e| anyhow!("{e}"))?;
    let every_base_ms = ms(t);
    let h1 = native_chain(k);
    let mut s2 = SP1Stdin::new();
    s2.write(&d);
    s2.write(&H0);
    s2.write(&k);
    s2.write(&h1);
    s2.write(&k);
    push_deferred(&mut s2, &e1, &vk)?;
    let exec_every = execute_report(&client, EVERY_ELF, s2.clone()).await?;
    let t = Instant::now();
    let e2 = client.prove(&pk_every, s2).compressed().await.map_err(|e| anyhow!("{e}"))?;
    let every_rec_ms = ms(t);
    ensure!(e2.public_values.as_slice() == statement104(&d, &H0, 2 * k, &native_chain(2 * k)).as_slice());
    client.verify(&e2, &vk, None).map_err(|e| anyhow!("{e}"))?;
    let res = json!({
        "k": k, "client_init_ms": client_init_ms, "setup_step_ms": setup_step_ms, "setup_every_ms": setup_every_ms,
        "step": {"execution": exec_step, "core_ms": core_ms, "core_bytes": core_bytes, "core_shards": shards,
                 "core_verify_ms": core_verify_ms, "compressed_ms": comp_ms, "compressed_bytes": comp_bytes},
        "every": {"base_compressed_ms": every_base_ms, "recursive_compressed_ms": every_rec_ms,
                  "execution_recursive": exec_every, "compressed_bytes": bincode::serialize(&e2)?.len()},
        "workers": workers_info(), "peak_rss_mib": peak_rss_mib(),
    });
    fs::write(out.join("probe.json"), serde_json::to_string_pretty(&res)?)?;
    println!("{}", serde_json::to_string(&res)?);
    Ok(())
}

async fn async_main(args: Vec<String>) -> Result<()> {
    let cmd = args.get(1).map(String::as_str).unwrap_or("");
    let rest = &args[1..];
    match cmd {
        "prove" => cmd_prove(rest).await,
        "verify" => cmd_verify(rest).await,
        "verify-dir" => cmd_verify_dir(rest).await,
        "probe" => cmd_probe(rest).await,
        "native" => {
            let n: u64 = rest.get(1).ok_or_else(|| anyhow!("native N"))?.parse()?;
            println!("{}", hex32(&native_chain(n)));
            Ok(())
        }
        _ => bail!("usage: sp1_chain prove|verify|verify-dir|probe|native ... (see the source header)"),
    }
}

fn main() -> Result<()> {
    if std::env::var("SP1_CHAIN_LOG").is_ok() {
        sp1_sdk::utils::setup_logger();
    }
    let args: Vec<String> = std::env::args().collect();
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(tokio_threads())
        .enable_all()
        .build()?;
    rt.block_on(async_main(args))
}
