//! Prove the IVC driver's chunks with the direct (non-recursive) or the cyclic circuit, timing
//! witness generation and proving separately.
//!
//! plonky2_chunks <hashes> <batch> <std|c128> <out.json> --circuit direct|cyclic|both [--k K]
//!     [--save DIR] [--max-chunks S]
//!
//! The chunks are plonky2_ivc's steps: every publication (after each `batch` hashes and at the
//! end) is split into steps of at most `k` hashes as evenly as possible, so both circuits prove
//! the same chunk sizes in the same order. The cyclic circuit proves each chunk on top of the
//! previous proof (the base case first), as plonky2_ivc does. The direct circuit proves each chunk
//! separately from the previous chunk's end digest, which it reads from that chunk's public
//! inputs. Each chunk is timed in three parts: setting the prover's inputs, Plonky2's witness
//! generation (`generate_partial_witness`) and proving from the witness
//! (`prove_with_partition_witness`); together they are `Step::prove` or `Direct::prove`.
//!
//! Outside the timers, every chunk proof is serialized, decoded and verified against the
//! RustCrypto chain: the direct statement (start, end, count) with the start equal to the
//! previous chunk's end, or the cyclic statement (32 zero bytes, current digest, hashes so far)
//! with the verifier-data check. A complete direct run ends with the list check from 32 zero
//! bytes to the final digest. `--save DIR` writes the direct chunk proofs as DIR/<a>-<b>.proof
//! (hashes a+1..=b), or the cyclic publication proofs as DIR/<b>.proof, and the verifier data
//! to <out>.vk. `--max-chunks S` stops after S chunks.
//!
//! `--circuit both` builds both circuits in one process and proves every chunk with each,
//! alternating which goes first, so that both see the same machine state. It reports each
//! circuit as above under `runs`, the per-chunk ratios under `paired`, and saves to DIR/direct
//! and DIR/cyclic with verifier data <out>.direct.vk and <out>.cyclic.vk. Its peak RSS covers
//! both circuits; use separate processes for memory and for the main timing comparison.
use std::time::Instant;

use anyhow::{bail, ensure, Context, Result};
use plonky2::field::types::PrimeField64 as _;
use plonky2::plonk::circuit_data::{CircuitData, VerifierCircuitData};
use plonky2_sha256_ivc::*;
use serde_json::{json, Value};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Circuit {
    Direct,
    Cyclic,
}

impl Circuit {
    fn name(self) -> &'static str {
        match self {
            Circuit::Direct => "direct",
            Circuit::Cyclic => "cyclic",
        }
    }
}

enum Prover {
    Direct(Direct),
    Cyclic { step: Step, base: Proof },
}

/// One circuit's prover, its verifier data and what it has recorded.
struct Lane {
    circuit: Circuit,
    prover: Prover,
    vd: VerifierCircuitData<F, C, D>,
    vk_bytes: Vec<u8>,
    info: Value,
    save: Option<String>,
    previous: Option<Proof>,
    chain: ChainCheck,
    inputs_ms: Vec<f64>,
    witness_ms: Vec<f64>,
    prove_ms: Vec<f64>,
    total_ms: Vec<f64>,
    verify_ms: Vec<f64>,
    bytes_all: usize,
    chunks: Vec<Value>,
    publications: Vec<Value>,
    publication_ms: f64,
    publication_chunks: usize,
    base_ms: f64,
}

impl Lane {
    fn build(circuit: Circuit, k: usize, profile: Profile, save: Option<String>) -> Result<Lane> {
        build_log::take();
        let t = Instant::now();
        let (prover, rows_before_padding, mut setup, gates_before_build, base_ms) = match circuit {
            Circuit::Direct => {
                let d = Direct::build(k, profile)?;
                let rows = build_log::rows_before_padding(&build_log::take());
                let setup = json!({"build_ms": d.build_ms});
                let gates = d.gates_before_build;
                (Prover::Direct(d), rows, setup, gates, 0.)
            }
            Circuit::Cyclic => {
                let step = Step::build(k, profile)?;
                // The real circuit's row count, before the base proof builds its dummy circuit.
                let rows = build_log::rows_before_padding(&build_log::take());
                let tb = Instant::now();
                let base = step.base_proof(&[0u8; 32]);
                let base_ms = ms(tb);
                let setup = json!({"fixed_point_probe_ms": step.probe_ms,
                    "real_build_ms": step.build_ms,
                    "fixed_point_iterations": step.fixed_point_iterations,
                    "base_proof_ms": base_ms});
                let gates = step.gates_before_build;
                (Prover::Cyclic { step, base }, rows, setup, gates, base_ms)
            }
        };
        let setup_ms = ms(t);
        setup["total_ms"] = json!(setup_ms);
        let data = match &prover {
            Prover::Direct(d) => &d.data,
            Prover::Cyclic { step, .. } => &step.data,
        };
        let common = &data.common;
        let vd = data.verifier_data();
        let vk_bytes = vk_to_bytes(&vd)?;
        let info = json!({
            "fri": {
                "rate_bits": common.config.fri_config.rate_bits,
                "num_query_rounds": common.config.fri_config.num_query_rounds,
                "proof_of_work_bits": common.config.fri_config.proof_of_work_bits,
                "cap_height": common.config.fri_config.cap_height,
                "reduction_arity_bits": common.fri_params.reduction_arity_bits,
                "num_challenges": common.config.num_challenges,
            },
            "degree_bits": common.degree_bits(), "padded_rows": 1usize << common.degree_bits(),
            "gates_before_build": gates_before_build, "rows_before_padding": rows_before_padding,
            "num_public_inputs": common.num_public_inputs, "gate_types": common.gates.len(),
            "num_constants": common.num_constants,
            "vk_bytes": vk_bytes.len(), "vk_sha256": sha256_hex(&vk_bytes),
            "setup": setup,
        });
        eprintln!(
            "{} circuit: 2^{} rows ({gates_before_build} gates before build, {} before padding), \
             {} public inputs, setup {:.1}s",
            circuit.name(),
            common.degree_bits(),
            rows_before_padding.map_or("?".into(), |r| r.to_string()),
            common.num_public_inputs,
            setup_ms / 1e3
        );
        if let Some(dir) = &save {
            std::fs::create_dir_all(dir)?;
        }
        Ok(Lane {
            circuit,
            prover,
            vd,
            vk_bytes,
            info,
            save,
            previous: None,
            chain: ChainCheck::default(),
            inputs_ms: vec![],
            witness_ms: vec![],
            prove_ms: vec![],
            total_ms: vec![],
            verify_ms: vec![],
            bytes_all: 0,
            chunks: vec![],
            publications: vec![],
            publication_ms: 0.,
            publication_chunks: 0,
            base_ms,
        })
    }

    fn data(&self) -> &CircuitData<F, C, D> {
        match &self.prover {
            Prover::Direct(d) => &d.data,
            Prover::Cyclic { step, .. } => &step.data,
        }
    }

    /// Prove the chunk of hashes `from + 1..=from + s`, which the reference chain takes from
    /// `start` to `end`. Returns the timed milliseconds.
    #[allow(clippy::too_many_arguments)]
    fn prove_chunk(
        &mut self,
        index: usize,
        publication: usize,
        from: usize,
        s: usize,
        start: &Digest,
        end: &Digest,
        publishes: bool,
    ) -> Result<f64> {
        // Timed: the prover's inputs, witness generation, proving.
        let t = Instant::now();
        let pw = match &self.prover {
            Prover::Direct(d) => {
                let start = match &self.previous {
                    Some(p) => digest_of_inputs(&p.public_inputs),
                    None => [0u8; 32],
                };
                d.witness(&start, s)?
            }
            Prover::Cyclic { step, base } => {
                step.witness(self.previous.as_ref().unwrap_or(base), self.previous.is_none(), s)?
            }
        };
        let t_inputs = ms(t);
        let timed = prove_timed(self.data(), pw)?;
        let t_total = ms(t);

        // Untimed: serialization and verification against the reference chain.
        let covered = from + s;
        let proof = timed.proof;
        let count = if self.circuit == Circuit::Direct { s } else { covered };
        ensure!(
            proof.public_inputs[PI_COUNT].to_canonical_u64() == count as u64,
            "count mismatch at chunk {index}"
        );
        ensure!(digest_of_inputs(&proof.public_inputs) == *end, "digest mismatch at {covered}");
        let bytes = proof.to_bytes();
        let tv = Instant::now();
        match self.circuit {
            Circuit::Direct => {
                // Decode, check (previous end, end, s) and verify; the previous end was checked
                // against the reference chain at the previous chunk.
                let e = self
                    .chain
                    .push(&self.vd, &bytes, s)
                    .with_context(|| format!("chunk {index} failed to verify"))?;
                ensure!(
                    e == *end && initial_of_inputs(&proof.public_inputs) == *start,
                    "chunk {index} endpoints differ from the reference chain"
                );
            }
            Circuit::Cyclic => {
                let decoded = decode_proof(&bytes, &self.data().common)?;
                verify_statement(&self.vd, decoded, &[0u8; 32], end, covered as u64)
                    .with_context(|| format!("chunk {index} failed to verify"))?;
            }
        }
        let t_verify = ms(tv);
        if let Some(dir) = &self.save {
            if self.circuit == Circuit::Direct {
                std::fs::write(format!("{dir}/{from}-{covered}.proof"), &bytes)?;
            } else if publishes {
                std::fs::write(format!("{dir}/{covered}.proof"), &bytes)?;
            }
        }
        self.bytes_all += bytes.len();
        self.inputs_ms.push(t_inputs);
        self.witness_ms.push(timed.witness_ms);
        self.prove_ms.push(timed.prove_ms);
        self.total_ms.push(t_total);
        self.verify_ms.push(t_verify);
        self.publication_ms += t_total;
        self.publication_chunks += 1;
        self.chunks.push(json!({
            "chunk": index, "publication": publication, "from": from, "hashes": s,
            "to": covered, "inputs_ms": t_inputs, "witness_ms": timed.witness_ms,
            "prove_ms": timed.prove_ms, "total_ms": t_total, "verify_ms": t_verify,
            "proof_bytes": bytes.len(), "digest": hex(end),
            "peak_rss_mib": peak_rss_bytes() as f64 / 1048576.,
        }));
        self.previous = Some(proof);
        Ok(t_total)
    }

    fn end_publication(&mut self, publication: usize, done: usize, sizes: &[usize], digest: &Digest) {
        let bytes = self.previous.as_ref().map_or(0, |p| p.to_bytes().len());
        // What a fresh verifier needs for this publication: all chunk proofs so far (direct) or
        // the last proof (cyclic).
        let prefix_bytes = if self.circuit == Circuit::Direct { self.bytes_all } else { bytes };
        eprintln!(
            "{} publication {:>3}: {:>5} hashes, {} chunks, {:.2}s, {} proof bytes for the prefix, {}",
            self.circuit.name(),
            publication,
            done,
            self.publication_chunks,
            self.publication_ms / 1e3,
            prefix_bytes,
            hex(digest)
        );
        self.publications.push(json!({"publication": publication, "hashes": done,
            "chunks": self.publication_chunks, "chunk_sizes": sizes,
            "prove_ms": self.publication_ms, "prefix_proof_bytes": prefix_bytes,
            "digest": hex(digest)}));
        self.publication_ms = 0.;
        self.publication_chunks = 0;
    }

    /// The circuit's part of the output. A complete direct run ends with the list check.
    fn report(&self, complete: bool, n: usize, batch: usize, k: usize, digest: &Digest) -> Result<Value> {
        let mut list_check = json!(null);
        if complete && self.circuit == Circuit::Direct {
            self.chain.finish(chunk_sizes(n, batch, k).len(), digest)?;
            list_check = json!({"chunks": self.chunks.len(), "from_zero_to_digest": true});
        }
        let publication_ms: Vec<f64> =
            self.publications.iter().map(|p| p["prove_ms"].as_f64().unwrap()).collect();
        let sizes: Vec<u64> = self.chunks.iter().map(|c| c["proof_bytes"].as_u64().unwrap()).collect();
        let hashes: u64 = self.chunks.iter().map(|c| c["hashes"].as_u64().unwrap()).sum();
        let mut r = self.info.clone();
        let extra = json!({
            "circuit": self.circuit.name(),
            "complete": complete, "chunks_done": self.chunks.len(), "hashes_done": hashes,
            "summary": {
                "inputs_ms": summary(&self.inputs_ms), "witness_ms": summary(&self.witness_ms),
                "prove_ms": summary(&self.prove_ms), "chunk_ms": summary(&self.total_ms),
                "verify_ms": summary(&self.verify_ms), "publication_ms": summary(&publication_ms),
                "proof_bytes_all_chunks": self.bytes_all,
                "proof_bytes_per_chunk_min_max": [sizes.iter().min(), sizes.iter().max()],
                // For the cyclic circuit, the base proof precedes the first chunk.
                "prove_total_ms_with_base": self.total_ms.iter().sum::<f64>() + self.base_ms,
            },
            "list_check": list_check,
            "final_digest": hex(digest),
            "publications": self.publications,
            "chunks": self.chunks,
        });
        for (key, value) in extra.as_object().unwrap() {
            r[key] = value.clone();
        }
        Ok(r)
    }
}

fn load() -> Value {
    let mut v = machine_load();
    if let Ok(s) = std::fs::read_to_string("/proc/loadavg") {
        v["proc_loadavg"] = json!(s.trim());
    }
    v
}

fn main() -> Result<()> {
    build_log::install();
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut pos = vec![];
    let mut k = 17usize;
    let mut circuits = vec![];
    let mut save: Option<String> = None;
    let mut max_chunks = usize::MAX;
    let mut i = 0;
    while i < args.len() {
        let value = || args.get(i + 1).context("missing option value");
        match args[i].as_str() {
            "--k" => k = value()?.parse()?,
            "--max-chunks" => max_chunks = value()?.parse()?,
            "--save" => save = Some(value()?.clone()),
            "--circuit" => {
                circuits = match value()?.as_str() {
                    "direct" => vec![Circuit::Direct],
                    "cyclic" => vec![Circuit::Cyclic],
                    "both" => vec![Circuit::Direct, Circuit::Cyclic],
                    c => bail!("unknown circuit {c:?}; use direct, cyclic or both"),
                }
            }
            a if a.starts_with("--") => bail!("unknown option {a}"),
            a => {
                pos.push(a.to_string());
                i += 1;
                continue;
            }
        }
        i += 2;
    }
    ensure!(
        pos.len() == 4 && !circuits.is_empty(),
        "usage: plonky2_chunks <hashes> <batch> <std|c128> <out.json> --circuit direct|cyclic|both \
         [--k K] [--save DIR] [--max-chunks S]"
    );
    let n: usize = pos[0].parse()?;
    let batch: usize = pos[1].parse()?;
    let profile = Profile::parse(&pos[2])?;
    let out = std::path::PathBuf::from(&pos[3]);
    ensure!(n > 0 && batch > 0 && k > 0 && max_chunks > 0);
    ensure!(!out.exists(), "{} exists; use a fresh path", out.display());
    let stem = out.with_extension("");
    let path_with = |ext: &str| std::path::PathBuf::from(format!("{}.{ext}", stem.display()));
    let both = circuits.len() == 2;
    let name = if both { "both" } else { circuits[0].name() };
    let load_before = load();
    let workers = rayon::current_num_threads();
    eprintln!(
        "plonky2 chunks: circuit={name} n={n} batch={batch} config={} k={k} workers={workers}",
        profile.name()
    );

    // Setup: circuit build (and, for the cyclic circuit, the base proof).
    let mut lanes = vec![];
    for &c in &circuits {
        let dir = save.as_ref().map(|d| if both { format!("{d}/{}", c.name()) } else { d.clone() });
        lanes.push(Lane::build(c, k, profile, dir)?);
    }
    build_log::quiet();
    let rss_after_build = peak_rss_bytes();
    for lane in &lanes {
        let ext = if both { format!("{}.vk", lane.circuit.name()) } else { "vk".into() };
        std::fs::write(path_with(&ext), &lane.vk_bytes)?;
    }

    let pubs = publications(n, batch);
    let mut native = [0u8; 32];
    let mut covered = 0usize;
    let mut chunk_index = 0usize;
    let mut stopped = false;
    let mut done = 0usize;
    let mut paired = vec![];
    for (index, &target) in pubs.iter().enumerate() {
        let sizes = split(target - done, k);
        for (j, &s) in sizes.iter().enumerate() {
            if chunk_index == max_chunks {
                stopped = true;
                break;
            }
            // The reference chain, untimed.
            let start = native;
            for _ in 0..s {
                native = sha256(&native);
            }
            let from = covered;
            covered += s;
            let order: Vec<usize> = if both && chunk_index % 2 == 1 { vec![1, 0] } else { (0..lanes.len()).collect() };
            let publishes = j + 1 == sizes.len();
            for &l in &order {
                lanes[l].prove_chunk(chunk_index, index + 1, from, s, &start, &native, publishes)?;
            }
            if both {
                let (d, c) = (lanes[0].chunks.last().unwrap(), lanes[1].chunks.last().unwrap());
                let r = |key: &str| c[key].as_f64().unwrap() / d[key].as_f64().unwrap();
                paired.push(json!({"chunk": chunk_index, "first": lanes[order[0]].circuit.name(),
                    "chunk_ms": r("total_ms"), "witness_ms": r("witness_ms"), "prove_ms": r("prove_ms")}));
            }
            chunk_index += 1;
        }
        if stopped {
            break;
        }
        done = target;
        for lane in &mut lanes {
            lane.end_publication(index + 1, done, &sizes, &native);
        }
    }

    let complete = !stopped;
    if complete {
        ensure!(covered == n && native == native_chain(n), "the chain does not reach the digest");
    }
    let mut result = json!({
        "system": "plonky2_sha256_chunks", "circuit": name, "plonky2": "1.1.0",
        "sha256_gadget": "JumpCrypto plonky2-crypto via WisdomRoot fork d57970bd3e1ec8b7821b71b7b4fb4f8f4773b4dd, patched (vendor/plonky2-crypto.patch)",
        "n": n, "batch": batch, "config": profile.name(), "k": k, "workers": workers,
    });
    if both {
        let mut runs = serde_json::Map::new();
        for lane in &lanes {
            let mut r = lane.report(complete, n, batch, k, &native)?;
            for key in ["n", "batch", "config", "k"] {
                r[key] = result[key].clone();
            }
            runs.insert(lane.circuit.name().into(), r);
        }
        result["runs"] = Value::Object(runs);
        let ratios = |key: &str| -> Vec<f64> { paired.iter().map(|p| p[key].as_f64().unwrap()).collect() };
        result["paired"] = json!({
            "cyclic_over_direct_chunk_ms": summary(&ratios("chunk_ms")),
            "cyclic_over_direct_witness_ms": summary(&ratios("witness_ms")),
            "cyclic_over_direct_prove_ms": summary(&ratios("prove_ms")),
            "chunks": paired,
        });
    } else {
        let r = lanes[0].report(complete, n, batch, k, &native)?;
        for (key, value) in r.as_object().unwrap() {
            result[key] = value.clone();
        }
    }
    result["rss_after_build_mib"] = json!(rss_after_build as f64 / 1048576.);
    result["peak_rss_mib"] = json!(peak_rss_bytes() as f64 / 1048576.);
    result["load_before"] = load_before;
    result["load_after"] = load();
    std::fs::write(&out, serde_json::to_string_pretty(&result)?)?;
    for lane in &lanes {
        eprintln!(
            "{}: {} chunks, median witness {:.0} ms + proving {:.0} ms, total {:.1}s; {} proof \
             bytes in all",
            lane.circuit.name(),
            lane.chunks.len(),
            summary(&lane.witness_ms)["median"].as_f64().unwrap_or(0.),
            summary(&lane.prove_ms)["median"].as_f64().unwrap_or(0.),
            lane.total_ms.iter().sum::<f64>() / 1e3,
            lane.bytes_all
        );
    }
    if both {
        eprintln!(
            "paired cyclic/direct chunk time: median {:.3}",
            result["paired"]["cyclic_over_direct_chunk_ms"]["median"].as_f64().unwrap_or(0.)
        );
    }
    eprintln!("peak RSS {:.0} MiB", peak_rss_bytes() as f64 / 1048576.);
    Ok(())
}
