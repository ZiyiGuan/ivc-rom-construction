//! RISC Zero prover for the online iterated SHA-256 benchmark.
//!
//! Usage: r0_hashchain N BATCH MODE OUT.json [--guest std|lean] [--save-dir DIR] [--save-all]
//!        r0_hashchain N BATCH MODE OUT.json --execute-only [--guest std|lean]
//!        r0_hashchain N N single OUT.json [--guest std|lean] [--save-dir DIR]
//!
//! --guest selects the guest program (default std; see host/src/lib.rs). --execute-only runs the
//! executor only (no proof; the previous publication's claim is an unresolved assumption) and
//! reports the cycle counts and segment sizes of every publication.
//!
//! h_0 = 0^32, h_{i+1} = SHA-256(h_i). One publication after every BATCH hashes and one at the
//! end. Publication t is proved only after publication t-1 is complete; nothing is proved ahead.
//!
//! MODE every: publication t is a succinct receipt (ProverOpts::succinct()) of the guest that
//!   verifies publication t-1 by composition (env::verify in the guest; the host adds receipt t-1
//!   as an assumption, which the prover resolves while compressing), then applies the batch.
//!   Every receipt is unconditional and constant-size and verifies alone with the image ID.
//! MODE final: publication t is a composite receipt (ProverOpts::composite(): segment receipts
//!   of batch t, no recursion) whose single assumption is receipt t-1, included by value: the
//!   composite receipt of publication t verifies alone but grows linearly with t. Only the new
//!   segment receipts are new bytes. After the last batch the composite receipt is compressed
//!   once to a succinct receipt (lift, join, resolve of the whole chain).
//!
//! MODE single (one proof at the end; NOT online): one guest execution over the whole chain
//!   (BATCH = N, no previous publication), proven to one succinct receipt. This is what
//!   `prove_with_opts(env, elf, &ProverOpts::succinct())` does in risc0-zkvm 3.2.0
//!   (ProverImpl::prove_with_ctx = ExecutorImpl::run + prove_session; prove_session builds and
//!   verifies the composite receipt of all segments, then composite_to_succinct lifts every
//!   segment and joins them in order), done here as the same three calls so that each phase
//!   is timed and its peak memory (VmHWM) recorded: execution, segment proofs (prove_session
//!   with ProverOpts::composite()), lift/join (compress with ProverOpts::succinct()).
//!
//! Prints a JSON record to OUT.json (and stdout). Receipts are bincode-serialized `Receipt`s.
use std::path::PathBuf;
use std::time::Instant;

use anyhow::{bail, ensure, Context, Result};
use host::*;
use risc0_zkvm::{
    get_prover_server, sha::Digestible, Assumption, ExecutorEnv, ExecutorImpl, InnerReceipt,
    LocalProver, MaybePruned, Prover, ProverOpts, Receipt, ReceiptClaim, SessionStats,
    VerifierContext,
};
use serde_json::{json, Value};

fn kind(r: &Receipt) -> &'static str {
    match &r.inner {
        InnerReceipt::Composite(_) => "composite",
        InnerReceipt::Succinct(_) => "succinct",
        InnerReceipt::Groth16(_) => "groth16",
        InnerReceipt::Fake(_) => "fake",
        _ => "other",
    }
}

fn stats_json(s: &SessionStats) -> Value {
    json!({
        "segments": s.segments,
        "total_cycles": s.total_cycles,
        "user_cycles": s.user_cycles,
        "paging_cycles": s.paging_cycles,
        "reserved_cycles": s.reserved_cycles,
    })
}

fn main() -> Result<()> {
    let t_proc = Instant::now();
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 5 {
        bail!("usage: r0_hashchain N BATCH every|final OUT.json [--guest std|lean] [--save-dir DIR] [--save-all] [--execute-only]");
    }
    let n: u64 = a[1].parse().context("N")?;
    let batch: u64 = a[2].parse().context("BATCH")?;
    let mode = a[3].clone();
    let out = PathBuf::from(&a[4]);
    let mut save_dir: Option<PathBuf> = None;
    let mut save_all = false;
    let mut execute_only = false;
    let mut guest = Guest::Std;
    let mut i = 5;
    while i < a.len() {
        match a[i].as_str() {
            "--guest" => {
                guest = Guest::parse(a.get(i + 1).context("--guest std|lean")?)?;
                i += 2;
            }
            "--execute-only" => {
                execute_only = true;
                i += 1;
            }
            "--save-dir" => {
                save_dir = Some(PathBuf::from(a.get(i + 1).context("--save-dir DIR")?));
                i += 2;
            }
            "--save-all" => {
                save_all = true;
                i += 1;
            }
            x => bail!("unknown argument {x}"),
        }
    }
    ensure!(
        mode == "every" || mode == "final" || mode == "single",
        "MODE must be every, final or single"
    );
    ensure!(n > 0 && batch > 0 && batch <= u32::MAX as u64);
    if let Some(d) = &save_dir {
        std::fs::create_dir_all(d)?;
    }
    let (image_id, elf) = (guest.id(), guest.elf());
    if execute_only {
        return execute_only_run(n, batch, guest, &out);
    }
    if mode == "single" {
        ensure!(batch == n, "mode single proves one publication: BATCH must equal N");
        return single_run(n, guest, &out, save_dir.as_ref(), t_proc);
    }

    let prover = LocalProver::new("local");
    let opts = if mode == "every" { ProverOpts::succinct() } else { ProverOpts::composite() };
    let final_opts = ProverOpts::succinct();
    ensure!(!opts.dev_mode() && !final_opts.dev_mode(), "dev mode must be off");
    let sizes = schedule(n, batch);
    let h0 = [0u8; 32];
    // Nothing to set up: RISC Zero has no circuit-specific keys or parameters. Lazy one-time
    // initialization inside the prover falls into the first publication.
    let setup_ms = ms_since(t_proc);

    let mut native = h0;
    let mut done = 0u64;
    let mut prev: Option<(Receipt, Journal)> = None;
    let mut pubs: Vec<Value> = Vec::new();
    let mut prove_ms_total = 0.0;
    let mut final_info = Value::Null;
    let t_all = Instant::now();
    for (idx, &b) in sizes.iter().enumerate() {
        let t = idx + 1;
        let last = t == sizes.len();
        // --- the publication's proving work starts here (after publication t-1 is complete)
        let t0 = Instant::now();
        let mut builder = ExecutorEnv::builder();
        guest.write_input(&mut builder, h0, prev.as_ref().map(|(_, j)| j), b as u32)?;
        if let Some((r, _)) = &prev {
            builder.add_assumption(r.clone());
        }
        let env = builder.build()?;
        let info = prover
            .prove_with_opts(env, elf, &opts)
            .with_context(|| format!("proving publication {t}"))?;
        let batch_prove_ms = ms_since(t0);
        let mut receipt = info.receipt;
        let stats = info.stats;
        // Mode final: sizes of the per-batch composite receipt (not timed): the whole nested
        // receipt, and the new bytes (this batch's segment receipts and journal).
        let mut composite_bytes = None;
        let mut new_bytes = None;
        if let InnerReceipt::Composite(c) = &receipt.inner {
            composite_bytes = Some(bincode::serialize(&receipt)?.len());
            new_bytes = Some(bincode::serialize(&c.segments)?.len() + receipt.journal.bytes.len());
        }
        // Mode final, last publication: compress the whole chain once (timed).
        let mut compress_ms = None;
        if mode == "final" && last {
            let tc = Instant::now();
            receipt = prover.compress(&final_opts, &receipt).context("final compression")?;
            compress_ms = Some(ms_since(tc));
        }
        let prove_ms = batch_prove_ms + compress_ms.unwrap_or(0.0);
        // --- publication t is complete (the receipt exists); checks below are not timed as proving
        prove_ms_total += prove_ms;

        native = native_advance(native, b);
        done += b;
        let j = Journal::decode(&receipt.journal.bytes)?;
        let want = Journal { self_id: image_id, h0, h: native, n: done };
        ensure!(j == want, "publication {t}: journal {j:?} differs from the native chain {want:?}");
        let k = kind(&receipt);
        if mode == "every" || last {
            ensure!(k == "succinct", "publication {t}: expected a succinct receipt, got {k}");
        } else {
            ensure!(k == "composite", "publication {t}: expected a composite receipt, got {k}");
        }
        let tv = Instant::now();
        receipt.verify(image_id).with_context(|| format!("in-process verify {t}"))?;
        let verify_ms = ms_since(tv);
        let ts = Instant::now();
        let bytes = bincode::serialize(&receipt)?;
        let serialize_ms = ms_since(ts);
        let seal_bytes: usize = match &receipt.inner {
            InnerReceipt::Succinct(s) => s.seal.len() * 4,
            InnerReceipt::Composite(c) => c.segments.iter().map(|s| s.seal.len() * 4).sum(),
            _ => 0,
        };
        let file = match &save_dir {
            Some(d) if save_all || last => {
                let p = d.join(format!("pub{:04}_{}.bin", t, done));
                std::fs::write(&p, &bytes)?;
                Some(p.display().to_string())
            }
            _ => None,
        };
        let (hwm, rss) = rss_kib();
        eprintln!(
            "publication {t}/{}: {} hashes, {k}, prove {:.0} ms{}, {} B, cycles {} (user {}), rss {} MiB",
            sizes.len(),
            done,
            prove_ms,
            compress_ms.map(|c| format!(" (compress {c:.0} ms)")).unwrap_or_default(),
            bytes.len(),
            stats.total_cycles,
            stats.user_cycles,
            rss.unwrap_or(0) / 1024
        );
        let mut p = json!({
            "index": t,
            "hashes": done,
            "batch": b,
            "kind": k,
            "prove_ms": prove_ms,
            "batch_prove_ms": batch_prove_ms,
            "compress_ms": compress_ms,
            "verify_ms": verify_ms,
            "serialize_ms": serialize_ms,
            "receipt_bytes": bytes.len(),
            "seal_bytes": seal_bytes,
            "journal_bytes": receipt.journal.bytes.len(),
            "receipt_sha256": sha256_hex(&bytes),
            "digest": hex::encode(j.h),
            "stats": stats_json(&stats),
            "file": file,
            "rss_mib": rss.map(|x| x as f64 / 1024.0),
            "peak_rss_mib_so_far": hwm.map(|x| x as f64 / 1024.0),
        });
        if let Some(cb) = composite_bytes {
            p["composite_receipt_bytes"] = json!(cb);
            p["new_bytes"] = json!(new_bytes);
        }
        pubs.push(p);
        if last {
            final_info = json!({
                "hashes": done,
                "kind": k,
                "digest": hex::encode(j.h),
                "receipt_bytes": bytes.len(),
                "seal_bytes": seal_bytes,
                "receipt_sha256": sha256_hex(&bytes),
                "file": pubs.last().unwrap()["file"].clone(),
                "compress_ms": compress_ms,
                "verify_ms": verify_ms,
            });
        }
        prev = Some((receipt, j));
    }
    let loop_ms = ms_since(t_all);
    let (hwm, _) = rss_kib();
    let env_of = |k: &str| std::env::var(k).ok();
    let rec = json!({
        "system": "risc0",
        "risc0_zkvm_version": risc0_zkvm::VERSION,
        "mode": mode,
        "n": n,
        "batch": batch,
        "updates": sizes.len(),
        "guest": guest.name(),
        "image_id": guest.id_hex(),
        "prover": "risc0_zkvm::LocalProver (in-process CPU prover)",
        "receipt_kind_per_publication": if mode == "every" { "succinct" } else { "composite (nested), last one compressed to succinct" },
        "hashfn": opts.hashfn,
        "dev_mode": opts.dev_mode(),
        "rayon_threads": rayon::current_num_threads(),
        "env": {
            "RAYON_NUM_THREADS": env_of("RAYON_NUM_THREADS"),
            "RISC0_DEV_MODE": env_of("RISC0_DEV_MODE"),
            "RISC0_PROVER": env_of("RISC0_PROVER"),
            "RISC0_INFO": env_of("RISC0_INFO"),
        },
        "setup_ms": setup_ms,
        "prove_ms_total": prove_ms_total,
        "loop_ms": loop_ms,
        "wall_ms_total": ms_since(t_proc),
        "publications": pubs,
        "final": final_info,
        "native_digest": hex::encode(native),
        "peak_rss_mib": hwm.map(|x| x as f64 / 1024.0),
    });
    let s = serde_json::to_string_pretty(&rec)?;
    std::fs::write(&out, &s)?;
    println!("{s}");
    Ok(())
}

/// Executes every publication without proving (the previous claim is an unresolved assumption)
/// and records cycles and segment sizes.
fn execute_only_run(n: u64, batch: u64, guest: Guest, out: &PathBuf) -> Result<()> {
    let sizes = schedule(n, batch);
    let h0 = [0u8; 32];
    let mut native = h0;
    let mut done = 0u64;
    let mut prev: Option<Journal> = None;
    let mut rows = Vec::new();
    for (idx, &b) in sizes.iter().enumerate() {
        let t0 = Instant::now();
        let mut builder = ExecutorEnv::builder();
        guest.write_input(&mut builder, h0, prev.as_ref(), b as u32)?;
        if let Some(j) = &prev {
            let claim = ReceiptClaim::ok(guest.id(), MaybePruned::Pruned(j.encode()[..].digest()));
            builder.add_assumption(Assumption {
                claim: claim.digest(),
                control_root: risc0_zkvm::sha::Digest::ZERO,
            });
        }
        let env = builder.build()?;
        let session = ExecutorImpl::from_elf(env, guest.elf())?.run()?;
        let ms = ms_since(t0);
        let stats = session.stats();
        let po2: Vec<u32> = session
            .segments
            .iter()
            .map(|s| s.resolve().map(|x| x.po2() as u32).unwrap_or(0))
            .collect();
        let journal = session.journal.as_ref().context("no journal")?;
        let j = Journal::decode(&journal.bytes)?;
        native = native_advance(native, b);
        done += b;
        ensure!(j == Journal { self_id: guest.id(), h0, h: native, n: done }, "journal mismatch");
        eprintln!(
            "publication {}: {} hashes, segments {:?} (po2), total {} user {} paging {} reserved {}, {:.1} ms",
            idx + 1, done, po2, stats.total_cycles, stats.user_cycles, stats.paging_cycles,
            stats.reserved_cycles, ms
        );
        rows.push(json!({"index": idx + 1, "hashes": done, "batch": b, "segment_po2": po2,
                         "stats": stats_json(&stats), "execute_ms": ms}));
        prev = Some(j);
    }
    let rec = json!({"system": "risc0", "risc0_zkvm_version": risc0_zkvm::VERSION,
                     "execute_only": true, "guest": guest.name(), "image_id": guest.id_hex(),
                     "n": n, "batch": batch, "publications": rows,
                     "digest": hex::encode(native)});
    let s = serde_json::to_string_pretty(&rec)?;
    std::fs::write(out, &s)?;
    println!("{s}");
    Ok(())
}

/// Mode single: one execution of N hashes, proven to one succinct receipt, phase by phase.
fn single_run(
    n: u64,
    guest: Guest,
    out: &PathBuf,
    save_dir: Option<&PathBuf>,
    t_proc: Instant,
) -> Result<()> {
    let since = |t: Instant| t.duration_since(t_proc).as_secs_f64();
    let mib = |x: Option<u64>| x.map(|v| v as f64 / 1024.0);
    let opts_segments = ProverOpts::composite();
    let opts_final = ProverOpts::succinct();
    ensure!(!opts_segments.dev_mode() && !opts_final.dev_mode(), "dev mode must be off");
    let ctx = VerifierContext::default();
    let server_segments = get_prover_server(&opts_segments)?;
    let server_final = get_prover_server(&opts_final)?;
    let h0 = [0u8; 32];
    let (hwm_start, _) = rss_kib();
    let setup_ms = ms_since(t_proc);

    // --- proving starts: execution (segments written to a temporary directory, as run() does)
    let t0 = Instant::now();
    let mut builder = ExecutorEnv::builder();
    guest.write_input(&mut builder, h0, None, n as u32)?;
    let env = builder.build()?;
    let session = ExecutorImpl::from_elf(env, guest.elf())?.run()?;
    let t1 = Instant::now();
    let (hwm_exec, _) = rss_kib();
    eprintln!("[{:.1} s] executed: {} segments", since(t1), session.segments.len());
    // --- segment proofs (prove_session with the composite receipt kind; verifies the receipt)
    let info = server_segments.prove_session(&ctx, &session)?;
    let t2 = Instant::now();
    let (hwm_seg, _) = rss_kib();
    eprintln!("[{:.1} s] segment proofs done", since(t2));
    // --- lift every segment and join them in order (no assumptions to resolve)
    let receipt = server_final.compress(&opts_final, &info.receipt)?;
    let t3 = Instant::now();
    let (hwm_end, _) = rss_kib();
    eprintln!("[{:.1} s] lift/join done", since(t3));
    // --- proving ends; the rest is checks and bookkeeping
    let stats = info.stats;
    let mut seg_po2 = Vec::new();
    for s in session.segments.iter() {
        seg_po2.push(s.resolve()?.po2() as u32);
    }
    let seg_seal_bytes: Vec<usize> = match &info.receipt.inner {
        InnerReceipt::Composite(c) => c.segments.iter().map(|s| s.seal.len() * 4).collect(),
        _ => Vec::new(),
    };
    drop(session);
    ensure!(kind(&receipt) == "succinct", "expected a succinct receipt");
    let j = Journal::decode(&receipt.journal.bytes)?;
    let native = native_advance(h0, n);
    ensure!(
        j == Journal { self_id: guest.id(), h0, h: native, n },
        "journal {j:?} differs from the native chain"
    );
    let tv = Instant::now();
    receipt.verify(guest.id()).context("in-process verify")?;
    let verify_ms = ms_since(tv);
    let bytes = bincode::serialize(&receipt)?;
    let seal_bytes = match &receipt.inner {
        InnerReceipt::Succinct(s) => s.seal.len() * 4,
        _ => 0,
    };
    let file = match save_dir {
        Some(d) => {
            let p = d.join(format!("pub0001_{}.bin", n));
            std::fs::write(&p, &bytes)?;
            Some(p.display().to_string())
        }
        None => None,
    };
    let exec_ms = (t1 - t0).as_secs_f64() * 1e3;
    let seg_ms = (t2 - t1).as_secs_f64() * 1e3;
    let lj_ms = (t3 - t2).as_secs_f64() * 1e3;
    let prove_ms = (t3 - t0).as_secs_f64() * 1e3;
    eprintln!(
        "single N={n}: {} segments {:?}, execute {:.0} ms, segment proofs {:.0} ms, lift/join {:.0} ms, {} B",
        seg_po2.len(), seg_po2, exec_ms, seg_ms, lj_ms, bytes.len()
    );
    let (hwm, _) = rss_kib();
    let pubs = vec![json!({
        "index": 1,
        "hashes": n,
        "batch": n,
        "kind": "succinct",
        "prove_ms": prove_ms,
        "verify_ms": verify_ms,
        "receipt_bytes": bytes.len(),
        "seal_bytes": seal_bytes,
        "journal_bytes": receipt.journal.bytes.len(),
        "receipt_sha256": sha256_hex(&bytes),
        "digest": hex::encode(j.h),
        "stats": stats_json(&stats),
        "file": file.clone(),
    })];
    let rec = json!({
        "system": "risc0",
        "risc0_zkvm_version": risc0_zkvm::VERSION,
        "mode": "single",
        "n": n,
        "batch": n,
        "updates": 1,
        "guest": guest.name(),
        "image_id": guest.id_hex(),
        "prover": "risc0_zkvm::get_prover_server (in-process CPU prover; the steps of prove_with_opts(ProverOpts::succinct()))",
        "receipt_kind_per_publication": "succinct (one publication)",
        "hashfn": opts_final.hashfn,
        "dev_mode": opts_final.dev_mode(),
        "rayon_threads": rayon::current_num_threads(),
        "env": {
            "RAYON_NUM_THREADS": std::env::var("RAYON_NUM_THREADS").ok(),
            "RISC0_DEV_MODE": std::env::var("RISC0_DEV_MODE").ok(),
        },
        "setup_ms": setup_ms,
        "prove_ms_total": prove_ms,
        "loop_ms": prove_ms,
        "wall_ms_total": ms_since(t_proc),
        "publications": pubs,
        "final": {
            "hashes": n,
            "kind": "succinct",
            "digest": hex::encode(j.h),
            "receipt_bytes": bytes.len(),
            "seal_bytes": seal_bytes,
            "receipt_sha256": sha256_hex(&bytes),
            "file": file,
            "compress_ms": lj_ms,
            "verify_ms": verify_ms,
        },
        "single": {
            "segments": seg_po2.len(),
            "segment_po2": seg_po2,
            "segment_seal_bytes": seg_seal_bytes,
            "lifts": seg_po2.len(),
            "joins": seg_po2.len().saturating_sub(1),
            "execute_ms": exec_ms,
            "segment_proofs_ms": seg_ms,
            "lift_join_ms": lj_ms,
            "phase_end_s_since_start": {
                "setup": since(t0),
                "execute": since(t1),
                "segment_proofs": since(t2),
                "lift_join": since(t3),
            },
            "vmhwm_mib": {
                "before_proving": mib(hwm_start),
                "after_execute": mib(hwm_exec),
                "after_segment_proofs": mib(hwm_seg),
                "after_lift_join": mib(hwm_end),
            },
        },
        "native_digest": hex::encode(native),
        "peak_rss_mib": mib(hwm),
    });
    let s = serde_json::to_string_pretty(&rec)?;
    std::fs::write(out, &s)?;
    println!("{s}");
    Ok(())
}
