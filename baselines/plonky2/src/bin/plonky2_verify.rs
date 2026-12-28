//! Fresh-process verifier for a saved Plonky2 IVC proof.
//!
//! plonky2_verify <vk> <proof> <hashes> [--compressed] [--negative]
//!
//! Loads the verifier data (setup, untimed) and computes the expected digest with RustCrypto
//! (untimed). The timer covers decoding the proof bytes, Plonky2's standard verifier, the cyclic
//! verifier-data check and the comparison of the public inputs with (32 zero bytes, expected
//! digest, hash count). `--negative` then checks that tampered inputs are rejected.
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::time::Instant;

use anyhow::{anyhow, ensure, Result};
use plonky2::field::types::Field;
use plonky2_sha256_ivc::*;
use serde_json::json;

fn check(vd: &VerifierData, bytes: &[u8], compressed: bool, digest: &Digest, count: u64) -> Result<()> {
    let initial = [0u8; 32];
    if compressed {
        let p = decode_compressed(bytes, &vd.common)?;
        verify_compressed_statement(vd, p, &initial, digest, count)
    } else {
        let p = decode_proof(bytes, &vd.common)?;
        verify_statement(vd, p, &initial, digest, count)
    }
}

type VerifierData = plonky2::plonk::circuit_data::VerifierCircuitData<F, C, D>;

/// Ok(()) when the check rejects; Err if it accepted.
fn expect_reject(vd: &VerifierData, bytes: &[u8], compressed: bool, digest: &Digest, count: u64) -> Result<String> {
    match catch_unwind(AssertUnwindSafe(|| check(vd, bytes, compressed, digest, count))) {
        Ok(Ok(())) => Err(anyhow!("accepted")),
        Ok(Err(e)) => Ok(format!("error: {}", e.to_string().lines().next().unwrap_or(""))),
        Err(_) => Ok("panic".to_string()),
    }
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let compressed = args.iter().any(|a| a == "--compressed");
    let negative = args.iter().any(|a| a == "--negative");
    let pos: Vec<&String> = args.iter().filter(|a| !a.starts_with("--")).collect();
    ensure!(pos.len() == 3, "usage: plonky2_verify <vk> <proof> <hashes> [--compressed] [--negative]");
    let count: u64 = pos[2].parse()?;

    let t = Instant::now();
    let vd = vk_from_bytes(std::fs::read(pos[0])?)?;
    let vk_load_ms = ms(t);
    let digest = native_chain(count as usize);
    let bytes = std::fs::read(pos[1])?;

    let t = Instant::now();
    let verdict = check(&vd, &bytes, compressed, &digest, count);
    let verify_ms = ms(t);
    let mut result = json!({
        "proof": pos[1], "compressed": compressed, "hashes": count, "proof_bytes": bytes.len(),
        "digest": hex(&digest), "verified": verdict.is_ok(), "verify_ms": verify_ms,
        "vk_load_ms": vk_load_ms, "degree_bits": vd.common.degree_bits(),
        "queries": vd.common.config.fri_config.num_query_rounds,
        "circuit_digest": format!("{:?}", vd.verifier_only.circuit_digest.elements),
    });
    if let Err(e) = &verdict {
        result["error"] = json!(e.to_string());
    }

    if negative {
        std::panic::set_hook(Box::new(|_| {}));
        let mut cases = vec![];
        let mut push = |name: String, r: Result<String>| {
            cases.push(json!({"case": name, "rejected": r.is_ok(),
                "how": r.unwrap_or_else(|_| "ACCEPTED".into())}));
        };
        // Statement changes with the proof bytes left intact.
        let mut other = digest;
        other[31] ^= 1;
        push("claimed digest differs".into(), expect_reject(&vd, &bytes, compressed, &other, count));
        push("claimed count + 1".into(), expect_reject(&vd, &bytes, compressed, &digest, count + 1));
        if !compressed {
            // Public inputs edited inside the proof, with the matching claim.
            let p = decode_proof(&bytes, &vd.common)?;
            for (name, idx) in [("digest word 0", PI_CURRENT), ("digest word 7", PI_CURRENT + 7),
                                ("count", PI_COUNT), ("initial word 0", PI_INITIAL)] {
                let mut q = p.clone();
                q.public_inputs[idx] += F::ONE;
                let claim = digest_of_inputs(&q.public_inputs);
                let claim_count = if idx == PI_COUNT { count + 1 } else { count };
                let r = if idx == PI_INITIAL {
                    // The claim keeps the real initial digest; also try the edited one directly.
                    let r1 = expect_reject(&vd, &q.to_bytes(), false, &claim, claim_count);
                    let r2 = catch_unwind(AssertUnwindSafe(|| vd.verify(q.clone())));
                    match (r1, r2) {
                        (Ok(a), Ok(Err(_))) | (Ok(a), Err(_)) => Ok(a),
                        _ => Err(anyhow!("accepted")),
                    }
                } else {
                    expect_reject(&vd, &q.to_bytes(), false, &claim, claim_count)
                };
                push(format!("public input edited: {name}"), r);
            }
        }
        // Byte-level tampering.
        let n = bytes.len();
        let mut positions: Vec<usize> = (0..48).map(|i| i * (n - 1) / 47).collect();
        // Also: the public-input length prefix (n - 688), current-digest word 0 (n - 616),
        // the hash count (n - 552), the verifier data (last 68 words) and the proof start.
        positions.extend([n - 1, n - 8, n - 8 * 17, n - 8 * 86, n - 8 * 77, n - 8 * 69, 0, 8, 100]);
        positions.sort();
        positions.dedup();
        let mut flips_rejected = 0;
        let mut accepted_at = vec![];
        for &p in &positions {
            let mut b = bytes.clone();
            b[p] ^= 0x01;
            match expect_reject(&vd, &b, compressed, &digest, count) {
                Ok(_) => flips_rejected += 1,
                Err(_) => accepted_at.push(p),
            }
        }
        push(format!("{} single-bit flips, rejected {}", positions.len(), flips_rejected),
            if accepted_at.is_empty() { Ok("all rejected".into()) } else { Err(anyhow!("{accepted_at:?}")) });
        let mut b = bytes.clone();
        b.push(0);
        push("trailing byte".into(), expect_reject(&vd, &b, compressed, &digest, count));
        push("truncated by one byte".into(), expect_reject(&vd, &bytes[..n - 1], compressed, &digest, count));
        let _ = std::panic::take_hook();
        let all = cases.iter().all(|c| c["rejected"].as_bool().unwrap());
        result["negative"] = json!({"all_rejected": all, "cases": cases});
    }
    println!("{result}");
    if verdict.is_err() {
        std::process::exit(1);
    }
    if negative && !result["negative"]["all_rejected"].as_bool().unwrap() {
        std::process::exit(2);
    }
    Ok(())
}
