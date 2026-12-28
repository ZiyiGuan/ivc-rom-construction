//! Fresh-process verifier for a list of direct chunk proofs (see plonky2_chunks).
//!
//! plonky2_verify_chunks <vk> <dir> <hashes> <batch> <k> [--digest HEX] [--negative]
//!
//! The verifier derives the chunk schedule from (hashes, batch, k) as the provers do and reads
//! <dir>/<a>-<b>.proof for each chunk. The claim is that `hashes` iterations of SHA-256 from 32
//! zero bytes reach the digest given by `--digest` (by default computed with RustCrypto,
//! untimed). The timer covers `verify_chunk_list`: decoding and verifying every proof under the
//! loaded verifier data, the scheduled count of each, each start equal to the previous end (32
//! zero bytes for the first) and the last end equal to the claimed digest. Loading the verifier
//! data and reading the files are timed separately. `--negative` then checks that wrong claims,
//! missing, repeated, reordered or extra chunks, edited public inputs and damaged bytes are
//! rejected.
use std::borrow::Cow;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::time::Instant;

use anyhow::{anyhow, ensure, Context, Result};
use plonky2::field::types::Field;
use plonky2::plonk::circuit_data::VerifierCircuitData;
use plonky2_sha256_ivc::*;
use serde_json::json;

type Vd = VerifierCircuitData<F, C, D>;

/// Ok(how) when the list check rejects (an error or a panic); Err if it accepts.
fn expect_reject(vd: &Vd, proofs: &[Cow<[u8]>], sizes: &[usize], digest: &Digest) -> Result<String> {
    match catch_unwind(AssertUnwindSafe(|| verify_chunk_list(vd, proofs, sizes, digest))) {
        Ok(Ok(_)) => Err(anyhow!("accepted")),
        Ok(Err(e)) => Ok(format!("error: {}", e.to_string().lines().next().unwrap_or(""))),
        Err(_) => Ok("panic".to_string()),
    }
}

fn parse_digest(s: &str) -> Result<Digest> {
    ensure!(s.len() == 64, "digest must be 64 hex characters");
    let mut d = [0u8; 32];
    for (i, b) in d.iter_mut().enumerate() {
        *b = u8::from_str_radix(&s[2 * i..2 * i + 2], 16)?;
    }
    Ok(d)
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let negative = args.iter().any(|a| a == "--negative");
    let mut digest_arg = None;
    let mut pos = vec![];
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--digest" => {
                digest_arg = Some(args.get(i + 1).context("missing digest")?.clone());
                i += 1;
            }
            "--negative" => {}
            a => pos.push(a.to_string()),
        }
        i += 1;
    }
    ensure!(
        pos.len() == 5,
        "usage: plonky2_verify_chunks <vk> <dir> <hashes> <batch> <k> [--digest HEX] [--negative]"
    );
    let n: usize = pos[2].parse()?;
    let batch: usize = pos[3].parse()?;
    let k: usize = pos[4].parse()?;
    ensure!(n > 0 && batch > 0 && k > 0);

    let t = Instant::now();
    let vd = vk_from_bytes(std::fs::read(&pos[0])?)?;
    let vk_load_ms = ms(t);
    ensure!(vd.common.num_public_inputs == PI_APP, "not the direct circuit's verifier data");
    let (digest, digest_source) = match &digest_arg {
        Some(h) => (parse_digest(h)?, "argument"),
        None => (native_chain(n), "RustCrypto"),
    };
    let sizes = chunk_sizes(n, batch, k);
    let t = Instant::now();
    let mut proofs: Vec<Cow<[u8]>> = Vec::with_capacity(sizes.len());
    let mut from = 0;
    for &s in &sizes {
        let path = format!("{}/{}-{}.proof", pos[1], from, from + s);
        proofs.push(Cow::Owned(std::fs::read(&path).with_context(|| format!("reading {path}"))?));
        from += s;
    }
    let read_ms = ms(t);
    let total_bytes: usize = proofs.iter().map(|p| p.len()).sum();

    let t = Instant::now();
    let verdict = verify_chunk_list(&vd, &proofs, &sizes, &digest);
    let verify_ms = ms(t);
    let mut result = json!({
        "dir": pos[1], "hashes": n, "batch": batch, "k": k, "chunks": sizes.len(),
        "proof_bytes_total": total_bytes, "digest": hex(&digest), "digest_source": digest_source,
        "verified": verdict.is_ok(), "verify_ms": verify_ms, "read_ms": read_ms,
        "vk_load_ms": vk_load_ms, "degree_bits": vd.common.degree_bits(),
        "queries": vd.common.config.fri_config.num_query_rounds,
        "circuit_digest": format!("{:?}", vd.verifier_only.circuit_digest.elements),
    });
    match &verdict {
        Ok(times) => result["per_chunk_ms"] = summary(times),
        Err(e) => result["error"] = json!(format!("{e:#}")),
    }

    if negative && verdict.is_ok() {
        std::panic::set_hook(Box::new(|_| {}));
        let m = proofs.len();
        let mid = m / 2;
        let mut cases = vec![];
        let mut push = |name: String, r: Result<String>| {
            cases.push(json!({"case": name, "rejected": r.is_ok(),
                "how": r.unwrap_or_else(|_| "ACCEPTED".into())}));
        };
        let with = |f: &dyn Fn(&mut Vec<Cow<[u8]>>)| {
            let mut v = proofs.clone();
            f(&mut v);
            v
        };
        // Claims that differ from what the list proves.
        let mut other = digest;
        other[31] ^= 1;
        push("claimed digest differs".into(), expect_reject(&vd, &proofs, &sizes, &other));
        for (name, count) in [("claimed count + 1", n + 1), ("claimed count - 1", n - 1)] {
            if count > 0 {
                push(name.into(), expect_reject(&vd, &proofs, &chunk_sizes(count, batch, k), &digest));
            }
        }
        // The list itself.
        if m >= 2 {
            push("missing chunk".into(), expect_reject(&vd, &with(&|v| { v.remove(mid); }), &sizes, &digest));
            push("missing last chunk".into(),
                expect_reject(&vd, &with(&|v| { v.pop(); }), &sizes, &digest));
            push("repeated chunk".into(),
                expect_reject(&vd, &with(&|v| v[mid] = v[mid - 1].clone()), &sizes, &digest));
            push("reordered chunks".into(),
                expect_reject(&vd, &with(&|v| v.swap(mid - 1, mid)), &sizes, &digest));
        }
        push("extra chunk".into(),
            expect_reject(&vd, &with(&|v| v.push(v[m - 1].clone())), &sizes, &digest));
        // Public inputs edited inside one proof (the schedule follows an edited count). Each
        // edited proof must also fail Plonky2's verifier on its own.
        let p = decode_proof(&proofs[mid], &vd.common)?;
        for (name, idx) in [("start word 0", PI_INITIAL), ("end word 7", PI_CURRENT + 7),
                            ("count", PI_COUNT)] {
            let mut q = p.clone();
            q.public_inputs[idx] += F::ONE;
            let bytes = q.to_bytes();
            let mut s = sizes.clone();
            if idx == PI_COUNT {
                s[mid] += 1;
            }
            let in_list =
                expect_reject(&vd, &with(&|v| v[mid] = Cow::Owned(bytes.clone())), &s, &digest);
            let alone = catch_unwind(AssertUnwindSafe(|| vd.verify(q.clone())));
            let r = match (in_list, alone) {
                (Ok(how), Ok(Err(_)) | Err(_)) => Ok(format!("{how}; the proof alone is rejected")),
                (Ok(_), Ok(Ok(()))) => Err(anyhow!("the edited proof verifies on its own")),
                (Err(e), _) => Err(e),
            };
            push(format!("public input edited: {name}"), r);
        }
        // Damaged bytes.
        let len = proofs[mid].len();
        push("truncated by one byte".into(), expect_reject(&vd,
            &with(&|v| v[mid] = Cow::Owned(v[mid][..len - 1].to_vec())), &sizes, &digest));
        push("trailing byte".into(), expect_reject(&vd,
            &with(&|v| { let mut b = v[mid].to_vec(); b.push(0); v[mid] = Cow::Owned(b); }),
            &sizes, &digest));
        let len0 = proofs[0].len();
        let mut positions: Vec<usize> = (0..32).map(|i| i * (len0 - 1) / 31).collect();
        // The public inputs are the last 8 * 17 bytes after a length prefix.
        positions.extend([len0 - 8, len0 - 8 * 9, len0 - 8 * 17, len0 - 8 * 18, 0, 8, 100]);
        positions.sort();
        positions.dedup();
        let mut accepted_at = vec![];
        for &pos in &positions {
            let mut b = proofs[0].to_vec();
            b[pos] ^= 1;
            if expect_reject(&vd, &with(&|v| v[0] = Cow::Owned(b.clone())), &sizes, &digest).is_err() {
                accepted_at.push(pos);
            }
        }
        push(format!("{} single-bit flips in the first proof", positions.len()),
            if accepted_at.is_empty() { Ok("all rejected".into()) } else { Err(anyhow!("{accepted_at:?}")) });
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
