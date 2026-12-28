//! Online Plonky2 IVC prover for the iterated SHA-256 chain.
//!
//! plonky2_ivc <hashes> <batch> <std|c128> <out.json> [--k K] [--max-steps S] [--save-all DIR]
//!
//! Publishes after every `batch` hashes and at the end. Each publication's proof is the proof of
//! its last step; a step is proved only after the previous publication is complete (no
//! lookahead). Writes `<out.json>`, the final proof `<out>.proof`, its compressed form
//! `<out>.compressed` and the verifier data `<out>.vk` (stem = out.json without ".json").
//! `--max-steps S` stops after S steps (used to measure step costs for the choice of k).
use std::time::Instant;

use anyhow::{ensure, Context, Result};
use plonky2_sha256_ivc::*;
use serde_json::json;

fn main() -> Result<()> {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("off")).init();
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut pos = vec![];
    let mut k = 25usize;
    let mut max_steps = usize::MAX;
    let mut save_all: Option<String> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--k" => {
                k = args[i + 1].parse()?;
                i += 1;
            }
            "--max-steps" => {
                max_steps = args[i + 1].parse()?;
                i += 1;
            }
            "--save-all" => {
                save_all = Some(args[i + 1].clone());
                i += 1;
            }
            a => pos.push(a.to_string()),
        }
        i += 1;
    }
    ensure!(
        pos.len() == 4,
        "usage: plonky2_ivc <hashes> <batch> <std|c128> <out.json> [--k K] [--max-steps S] [--save-all DIR]"
    );
    let n: usize = pos[0].parse()?;
    let batch: usize = pos[1].parse()?;
    let profile = Profile::parse(&pos[2])?;
    let out = std::path::PathBuf::from(&pos[3]);
    ensure!(n > 0 && batch > 0 && k > 0);
    ensure!(!out.exists(), "{} exists; use a fresh path", out.display());
    let stem = out.with_extension("");
    let path_with = |ext: &str| std::path::PathBuf::from(format!("{}.{ext}", stem.display()));
    if let Some(dir) = &save_all {
        std::fs::create_dir_all(dir)?;
    }
    let load_before = machine_load();
    let workers = rayon::current_num_threads();
    eprintln!(
        "plonky2 IVC: n={n} batch={batch} config={} k={k} workers={workers}",
        profile.name()
    );

    // Circuit building (reported separately from proving).
    let t_total = Instant::now();
    let step = Step::build(k, profile)?;
    let circuit_ms = ms(t_total);
    let rss_after_build = peak_rss_bytes();
    let common = &step.data.common;
    let vd = step.verifier_data();
    let vk_bytes = vk_to_bytes(&vd)?;
    eprintln!(
        "circuit: 2^{} rows ({} gates before build), {} fixed-point iterations, probe {:.1}s, build {:.1}s, {} gate types",
        step.degree_bits(),
        step.gates_before_build,
        step.fixed_point_iterations,
        step.probe_ms / 1e3,
        step.build_ms / 1e3,
        common.gates.len()
    );

    let initial = [0u8; 32];
    let t = Instant::now();
    let base = step.base_proof(&initial);
    let base_ms = ms(t);
    eprintln!("base (dummy) proof {:.2}s", base_ms / 1e3);

    let pubs = publications(n, batch);
    let mut native = initial;
    let mut trajectory = sha2::Sha256::default();
    let mut done = 0usize;
    let mut steps_done = 0usize;
    let mut proof: Option<Proof> = None;
    let mut records = vec![];
    let mut all_steps_ms = vec![];
    let mut stopped = false;
    let mut hashes_done = 0usize;
    for (index, &target) in pubs.iter().enumerate() {
        let sizes = split(target - done, k);
        let mut step_ms = vec![];
        let mut covered = done;
        for &s in &sizes {
            if steps_done == max_steps {
                stopped = true;
                break;
            }
            let t = Instant::now();
            let next = step.prove(proof.as_ref().unwrap_or(&base), proof.is_none(), s)?;
            step_ms.push(ms(t));
            proof = Some(next);
            steps_done += 1;
            covered += s;
            // Reference digest, outside the timer.
            for _ in 0..s {
                native = sha256(&native);
                sha2::Digest::update(&mut trajectory, native);
            }
            let p = proof.as_ref().unwrap();
            ensure!(
                p.public_inputs[PI_COUNT].to_canonical_u64() == covered as u64,
                "count mismatch"
            );
            ensure!(digest_of_inputs(&p.public_inputs) == native, "digest mismatch at {covered}");
        }
        all_steps_ms.extend(step_ms.iter().copied());
        hashes_done = covered;
        if stopped {
            eprintln!("stopped after {steps_done} steps ({covered} hashes)");
            records.push(json!({"publication": index + 1, "hashes": covered, "partial": true,
                "steps": step_ms.len(), "step_ms": step_ms,
                "proof_bytes": proof.as_ref().map(|p| p.to_bytes().len())}));
            break;
        }
        done = target;
        let p = proof.as_ref().unwrap();
        let bytes = p.to_bytes();
        let prove_ms: f64 = step_ms.iter().sum::<f64>() + if index == 0 { base_ms } else { 0. };
        // Standard verification from bytes, outside the timer.
        let t = Instant::now();
        let decoded = decode_proof(&bytes, common)?;
        verify_statement(&vd, decoded, &initial, &native, done as u64)
            .with_context(|| format!("publication {} failed to verify", index + 1))?;
        let verify_ms = ms(t);
        if let Some(dir) = &save_all {
            std::fs::write(format!("{dir}/{done}.proof"), &bytes)?;
        }
        eprintln!(
            "publication {:>3}: {:>5} hashes, {} steps, {:.2}s, {} bytes, verified in {:.1}ms, {}",
            index + 1,
            done,
            step_ms.len(),
            prove_ms / 1e3,
            bytes.len(),
            verify_ms,
            hex(&native)
        );
        let record = json!({
            "publication": index + 1, "hashes": done, "steps": step_ms.len(), "step_sizes": sizes,
            "step_ms": step_ms, "prove_ms": prove_ms, "proof_bytes": bytes.len(),
            "verify_ms": verify_ms, "digest": hex(&native),
            "peak_rss_mib": peak_rss_bytes() as f64 / 1048576.,
        });
        // Progress log, so that a long run leaves its per-publication data even if interrupted.
        {
            use std::io::Write as _;
            let mut f = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(path_with("progress.jsonl"))?;
            writeln!(f, "{record}")?;
        }
        records.push(record);
    }
    let proving_ms = all_steps_ms.iter().sum::<f64>() + base_ms;
    let mut result = json!({
        "system": "plonky2_cyclic_sha256",
        "plonky2": "1.1.0",
        "sha256_gadget": "JumpCrypto plonky2-crypto via WisdomRoot fork d57970bd3e1ec8b7821b71b7b4fb4f8f4773b4dd, patched (vendor/plonky2-crypto.patch)",
        "n": n, "batch": batch, "config": profile.name(), "k": k, "workers": workers,
        "fri": {
            "rate_bits": common.config.fri_config.rate_bits,
            "num_query_rounds": common.config.fri_config.num_query_rounds,
            "proof_of_work_bits": common.config.fri_config.proof_of_work_bits,
            "cap_height": common.config.fri_config.cap_height,
            "reduction_arity_bits": common.fri_params.reduction_arity_bits,
            "num_challenges": common.config.num_challenges,
            "conjectured_bits": common.config.fri_config.num_query_rounds * common.config.fri_config.rate_bits
                + common.config.fri_config.proof_of_work_bits as usize,
        },
        "degree_bits": step.degree_bits(), "gates_before_build": step.gates_before_build,
        "gate_types": common.gates.iter().map(|g| g.0.id()).collect::<Vec<_>>(),
        "num_public_inputs": common.num_public_inputs,
        "fixed_point_iterations": step.fixed_point_iterations,
        "probe_ms": step.probe_ms, "real_build_ms": step.build_ms, "circuit_build_ms": circuit_ms,
        "vk_bytes": vk_bytes.len(), "base_proof_ms": base_ms,
        "steps_total": steps_done, "step_ms": all_steps_ms, "prove_ms_total": proving_ms,
        "hashes_done": hashes_done,
        "complete": !stopped,
        "publications": records,
        "rss_after_build_mib": rss_after_build as f64 / 1048576.,
        "chain_hash": hex(&sha2::Digest::finalize(trajectory)),
        "load_before": load_before,
    });
    if !stopped {
        let p = proof.take().unwrap();
        ensure!(native == native_chain(n));
        let raw = p.to_bytes();
        std::fs::write(path_with("proof"), &raw)?;
        std::fs::write(path_with("vk"), &vk_bytes)?;
        let t = Instant::now();
        let compressed = p
            .clone()
            .compress(&step.data.verifier_only.circuit_digest, common)?;
        let compress_ms = ms(t);
        let craw = compressed.to_bytes();
        step.data.verify_compressed(compressed)?;
        std::fs::write(path_with("compressed"), &craw)?;
        result["final"] = json!({
            "proof_bytes": raw.len(), "compressed_bytes": craw.len(), "compress_ms": compress_ms,
            "proof_sha256": hex(&sha2::Sha256::digest(&raw)),
            "digest": hex(&native),
        });
        eprintln!(
            "final: {} bytes, compressed {} bytes, digest {}",
            raw.len(),
            craw.len(),
            hex(&native)
        );
    }
    result["peak_rss_mib"] = json!(peak_rss_bytes() as f64 / 1048576.);
    result["load_after"] = machine_load();
    std::fs::write(&out, serde_json::to_string_pretty(&result)?)?;
    eprintln!(
        "proving {:.1}s over {} steps; peak RSS {:.0} MiB",
        proving_ms / 1e3,
        steps_done,
        peak_rss_bytes() as f64 / 1048576.
    );
    Ok(())
}

use plonky2::field::types::PrimeField64 as _;
use sha2::Digest as _;
