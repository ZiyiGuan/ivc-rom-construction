//! Fresh-process verifier for the RISC Zero hash-chain receipts.
//!
//! Usage: r0_verify RECEIPT.bin [--guest std|lean] [--n N] [--require-succinct] [--negative]
//!        r0_verify --info   (image IDs, risc0-zkvm version, guest ELF sizes and SHA-256)
//!
//! Loads a bincode-serialized `Receipt`, verifies it against the chosen guest's image ID (compiled in;
//! --guest, default std)
//! with the default verifier context (production parameters; dev mode is disabled at build time),
//! and checks the journal: self_id equals the image ID, h_0 = 0^32 and, with --n, N_t = N.
//! Prints one JSON line. With --negative it also runs tampering checks on the loaded receipt
//! (seal words, journal bytes, claimed N, image ID, file bytes) and reports whether every
//! tampered variant is rejected. Exit status 0 iff everything requested passed.
use std::time::Instant;

use anyhow::{bail, Context, Result};
use host::*;
use risc0_zkvm::{InnerReceipt, Receipt};
use serde_json::json;

fn kind(r: &Receipt) -> &'static str {
    match &r.inner {
        InnerReceipt::Composite(_) => "composite",
        InnerReceipt::Succinct(_) => "succinct",
        InnerReceipt::Groth16(_) => "groth16",
        InnerReceipt::Fake(_) => "fake",
        _ => "other",
    }
}

/// Full acceptance test of a publication: cryptographic verification against the image ID and
/// the journal checks. Returns the decoded journal.
fn accept(r: &Receipt, image_id: [u32; 8], n: Option<u64>) -> Result<Journal> {
    r.verify(image_id).map_err(|e| anyhow::anyhow!("verify: {e}"))?;
    let j = Journal::decode(&r.journal.bytes)?;
    if j.self_id != image_id {
        bail!("journal self_id differs from the image ID");
    }
    if j.h0 != [0u8; 32] {
        bail!("journal h_0 is not 0^32");
    }
    if let Some(n) = n {
        if j.n != n {
            bail!("journal N = {} but expected {}", j.n, n);
        }
    }
    Ok(j)
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    if a.len() == 2 && a[1] == "--info" {
        let g = |g: Guest| {
            json!({
                "image_id": g.id_hex(),
                "elf_bytes": g.elf().len(),
                "elf_sha256": sha256_hex(g.elf()),
            })
        };
        println!(
            "{}",
            json!({
                "risc0_zkvm_version": risc0_zkvm::VERSION,
                "std": g(Guest::Std),
                "lean": g(Guest::Lean),
            })
        );
        return Ok(());
    }
    if a.len() < 2 {
        bail!("usage: r0_verify RECEIPT.bin [--n N] [--require-succinct] [--negative]");
    }
    let path = &a[1];
    let mut n = None;
    let mut require_succinct = false;
    let mut negative = false;
    let mut guest = Guest::Std;
    let mut i = 2;
    while i < a.len() {
        match a[i].as_str() {
            "--guest" => {
                guest = Guest::parse(a.get(i + 1).context("--guest std|lean")?)?;
                i += 2;
            }
            "--n" => {
                n = Some(a.get(i + 1).context("--n N")?.parse::<u64>()?);
                i += 2;
            }
            "--require-succinct" => {
                require_succinct = true;
                i += 1;
            }
            "--negative" => {
                negative = true;
                i += 1;
            }
            x => bail!("unknown argument {x}"),
        }
    }
    let t_load = Instant::now();
    let bytes = std::fs::read(path).with_context(|| format!("reading {path}"))?;
    let receipt: Receipt = bincode::deserialize(&bytes).context("decoding receipt")?;
    let load_ms = ms_since(t_load);
    let k = kind(&receipt);
    let t_v = Instant::now();
    let image_id = guest.id();
    let res = accept(&receipt, image_id, n);
    let verify_ms = ms_since(t_v);
    let mut ok = res.is_ok() && (!require_succinct || k == "succinct");
    let mut out = json!({
        "file": path,
        "guest": guest.name(),
        "image_id": guest.id_hex(),
        "kind": k,
        "receipt_bytes": bytes.len(),
        "receipt_sha256": sha256_hex(&bytes),
        "load_ms": load_ms,
        "verify_ms": verify_ms,
        "verified": res.is_ok(),
        "error": res.as_ref().err().map(|e| format!("{e:#}")),
        "n": res.as_ref().ok().map(|j| j.n),
        "digest": res.as_ref().ok().map(|j| hex::encode(j.h)),
        "h0": res.as_ref().ok().map(|j| hex::encode(j.h0)),
        "require_succinct": require_succinct,
    });

    if negative {
        let mut cases = Vec::new();
        let mut case = |name: &str, r: Result<Journal>| {
            cases.push(json!({
                "case": name,
                "rejected": r.is_err(),
                "error": r.err().map(|e| format!("{e:#}")),
            }));
        };
        // 1. Seal tampering: flip one bit of the seal at the start, middle and end.
        let seal_len = match &receipt.inner {
            InnerReceipt::Succinct(s) => s.seal.len(),
            InnerReceipt::Composite(c) => c.segments.last().map(|s| s.seal.len()).unwrap_or(0),
            _ => 0,
        };
        for pos in [0, seal_len / 2, seal_len.saturating_sub(1)] {
            let mut r = receipt.clone();
            match &mut r.inner {
                InnerReceipt::Succinct(s) => s.seal[pos] ^= 1,
                InnerReceipt::Composite(c) => c.segments.last_mut().unwrap().seal[pos] ^= 1,
                _ => {}
            }
            case(&format!("seal word {pos} of {seal_len} flipped"), accept(&r, image_id, n));
        }
        // 2. Journal tampering: another digest, another N, another h_0 (the receipt is unchanged).
        let j = Journal::decode(&receipt.journal.bytes).ok();
        if let Some(j) = j {
            let mut jj = j.clone();
            jj.h[0] ^= 1;
            let mut r = receipt.clone();
            r.journal.bytes = jj.encode().to_vec();
            case("journal digest h_N changed", accept(&r, image_id, None));

            let mut jj = j.clone();
            jj.h = native_advance(j.h, 1);
            jj.n = j.n + 1;
            let mut r = receipt.clone();
            r.journal.bytes = jj.encode().to_vec();
            case("journal claims one more hash (h_{N+1}, N+1)", accept(&r, image_id, None));

            let mut jj = j.clone();
            jj.h0[31] ^= 1;
            let mut r = receipt.clone();
            r.journal.bytes = jj.encode().to_vec();
            case("journal h_0 changed", accept(&r, image_id, None));
        }
        // 3. Wrong image ID: a different program's ID.
        let mut other = image_id;
        other[0] ^= 1;
        case("verified against another image ID", accept(&receipt, other, n));
        // 4. Wrong expected length.
        if let Some(n) = n {
            case("verifier expects N+1", accept(&receipt, image_id, Some(n + 1)));
        }
        // 5. File-level tampering: flip one byte at several offsets of the serialized receipt.
        for frac in [0.1f64, 0.5, 0.9, 0.999] {
            let off = ((bytes.len() as f64) * frac) as usize;
            let mut b = bytes.clone();
            b[off] ^= 0x20;
            let r: Result<Journal> = bincode::deserialize::<Receipt>(&b)
                .map_err(|e| anyhow::anyhow!("decode: {e}"))
                .and_then(|r| accept(&r, image_id, n));
            case(&format!("file byte {off} of {} flipped", bytes.len()), r);
        }
        // Sanity: the untampered receipt is still accepted (the tests above used copies).
        let ok_again = accept(&receipt, image_id, n).is_ok();
        let all_rejected = cases.iter().all(|c| c["rejected"] == json!(true));
        out["negative"] = json!({
            "cases": cases,
            "all_rejected": all_rejected,
            "original_still_accepted": ok_again,
        });
        ok = ok && all_rejected && ok_again;
    }
    out["ok"] = json!(ok);
    println!("{}", serde_json::to_string(&out)?);
    if !ok {
        std::process::exit(1);
    }
    Ok(())
}
