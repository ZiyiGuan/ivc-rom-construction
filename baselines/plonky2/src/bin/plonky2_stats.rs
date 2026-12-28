//! Circuit sizes without proving: rows per SHA-256 hash, and the fixed-point step circuit for
//! each k.
//!
//! plonky2_stats <std|c128> <k...>                one JSON line per k for the cyclic circuit
//! plonky2_stats <std|c128> <k...> --compare      build the cyclic and the direct circuit
//! plonky2_stats <std|c128> --capacity <bits...>  largest k of each circuit within 2^bits rows
//!
//! `--compare` builds both circuits explicitly (the cyclic one as the IVC driver does: fixed
//! point, then the real circuit with its commitment) and reports, for each, the gates placed by
//! the circuit code, the rows before padding (after Plonky2 adds public-input hashing and constant
//! gates), the padded rows, degree bits, public inputs, setup time, verifier data and instances
//! per gate type, then the differences. `--capacity` searches k with size-only builds.
use std::collections::BTreeMap;
use std::time::Instant;

use anyhow::{anyhow, ensure, Result};
use plonky2::plonk::circuit_builder::CircuitBuilder;
use plonky2_crypto::u32::arithmetic_u32::{CircuitBuilderU32, U32Target};
use plonky2_sha256_ivc::*;
use serde_json::json;

fn sha_rows(hashes: usize, profile: Profile) -> usize {
    let mut builder = CircuitBuilder::<F, D>::new(profile.config());
    let mut s: [U32Target; 8] = core::array::from_fn(|_| builder.add_virtual_u32_target());
    for _ in 0..hashes {
        s = sha256_gadget(&mut builder, &s);
    }
    builder.num_gates()
}

/// What `print_gate_counts` and the build reported for one circuit.
struct Report {
    gate_counts: Vec<(String, usize)>,
    context_tree: Vec<String>,
    rows_before_padding: usize,
}

/// Run `build` with `print_gate_counts` called on the final builder, and collect the log lines.
fn with_report<T>(
    build: impl FnOnce(&mut dyn FnMut(&CircuitBuilder<F, D>)) -> Result<T>,
) -> Result<(T, Report)> {
    let mut inspected = vec![];
    let built = build(&mut |b: &CircuitBuilder<F, D>| {
        build_log::take();
        b.print_gate_counts(0);
        inspected = build_log::take();
    })?;
    let after = build_log::take();
    let rows_before_padding = build_log::rows_before_padding(&after)
        .ok_or_else(|| anyhow!("Plonky2 did not report the rows before padding"))?;
    Ok((
        built,
        Report {
            gate_counts: build_log::gate_counts(&inspected),
            context_tree: build_log::context_tree(&inspected),
            rows_before_padding,
        },
    ))
}

fn circuit_json(
    common: &plonky2::plonk::circuit_data::CommonCircuitData<F, D>,
    gates_before_build: usize,
    report: &Report,
    vk: &[u8],
) -> serde_json::Value {
    let rows = 1usize << common.degree_bits();
    json!({
        "degree_bits": common.degree_bits(), "padded_rows": rows,
        "gates_before_build": gates_before_build,
        "rows_before_padding": report.rows_before_padding,
        "build_time_rows": report.rows_before_padding - gates_before_build,
        "padding_rows": rows - report.rows_before_padding,
        "fill": report.rows_before_padding as f64 / rows as f64,
        "num_public_inputs": common.num_public_inputs,
        "gate_types": common.gates.len(), "num_constants": common.num_constants,
        "num_gate_constraints": common.num_gate_constraints,
        "quotient_degree_factor": common.quotient_degree_factor,
        "fri_reduction_arity_bits": common.fri_params.reduction_arity_bits,
        "gate_counts": report.gate_counts.iter().map(|(g, n)| json!([g, n])).collect::<Vec<_>>(),
        "vk_bytes": vk.len(), "vk_sha256": sha256_hex(vk),
    })
}

fn compare(profile: Profile, k: usize, per_hash: f64) -> Result<serde_json::Value> {
    // Setup times come from the builds' own timers, which exclude `print_gate_counts`.
    let (step, cyclic) = with_report(|f| Step::build_with(k, profile, f))?;
    let cyclic_setup_ms = step.probe_ms + step.build_ms;
    let t = Instant::now();
    let base = step.base_proof(&[0u8; 32]);
    let base_proof_ms = ms(t);
    drop(base);
    let (direct, direct_report) = with_report(|f| Direct::build_with(k, profile, f))?;
    let direct_setup_ms = direct.build_ms;

    let vk_c = vk_to_bytes(&step.verifier_data())?;
    let vk_d = vk_to_bytes(&direct.verifier_data())?;
    let cc = &step.data.common;
    let dc = &direct.data.common;
    let mut c = circuit_json(cc, step.gates_before_build, &cyclic, &vk_c);
    c["setup_ms"] = json!({"total": cyclic_setup_ms, "fixed_point_probe": step.probe_ms,
        "real_build": step.build_ms, "fixed_point_iterations": step.fixed_point_iterations,
        "base_proof": base_proof_ms});
    c["context_tree"] = json!(cyclic.context_tree);
    let mut d = circuit_json(dc, direct.gates_before_build, &direct_report, &vk_d);
    d["setup_ms"] = json!({"total": direct_setup_ms, "build": direct.build_ms});
    d["context_tree"] = json!(direct_report.context_tree);

    // Instances per gate type, cyclic minus direct (a row holds several operations of some
    // types, so recursive-verifier operations can share rows with the application's).
    let mut by_type: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    for (g, n) in &cyclic.gate_counts {
        by_type.entry(g.clone()).or_default().0 += n;
    }
    for (g, n) in &direct_report.gate_counts {
        by_type.entry(g.clone()).or_default().1 += n;
    }
    let per_type: Vec<_> = by_type
        .iter()
        .map(|(g, (a, b))| json!({"gate": g, "cyclic": a, "direct": b, "difference": *a as i64 - *b as i64}))
        .collect();
    let (rc, rd) = (cyclic.rows_before_padding, direct_report.rows_before_padding);
    let (pc, pd) = (1usize << cc.degree_bits(), 1usize << dc.degree_bits());
    Ok(json!({
        "config": profile.name(), "k": k,
        "cyclic": c, "direct": d,
        "difference": {
            "gates_before_build": step.gates_before_build as i64 - direct.gates_before_build as i64,
            "rows_before_padding": rc as i64 - rd as i64,
            "rows_before_padding_ratio": rc as f64 / rd as f64,
            "padded_rows": pc as i64 - pd as i64,
            "padded_rows_ratio": pc as f64 / pd as f64,
            "degree_bits": cc.degree_bits() as i64 - dc.degree_bits() as i64,
            "num_public_inputs": cc.num_public_inputs as i64 - dc.num_public_inputs as i64,
            "setup_ms": cyclic_setup_ms - direct_setup_ms,
            "per_gate_type": per_type,
            // For comparison, the default output's non_sha_rows: cyclic gates before build minus k
            // times the marginal rows of one hash.
            "non_sha_rows_estimate": step.gates_before_build as f64 - per_hash * k as f64,
        },
        "rows_per_hash": per_hash,
    }))
}

/// Degree bits of the direct circuit, without committing, and its rows before padding.
fn direct_size(profile: Profile, k: usize) -> Result<(usize, serde_json::Value)> {
    let mut builder = CircuitBuilder::<F, D>::new(profile.config());
    direct_circuit(&mut builder, k);
    build_log::take();
    let (data, _) = builder.try_build_with_options::<C>(false);
    let rows = build_log::rows_before_padding(&build_log::take())
        .ok_or_else(|| anyhow!("no row count"))?;
    let bits = data.common.degree_bits();
    Ok((bits, json!({"k": k, "degree_bits": bits, "rows_before_padding": rows})))
}

/// Degree bits of the cyclic circuit's fixed point, and its gates before build.
fn cyclic_size(profile: Profile, k: usize) -> Result<(usize, serde_json::Value)> {
    let fp = fixed_point(k, &profile.config())?;
    build_log::take();
    let bits = fp.common.degree_bits();
    Ok((bits, json!({"k": k, "degree_bits": bits, "gates_before_build": fp.gates_before_build})))
}

/// Largest k with `size(k).0 <= bits`, starting from a guess and stepping by one.
fn largest_k(
    bits: usize,
    guess: usize,
    mut size: impl FnMut(usize) -> Result<(usize, serde_json::Value)>,
) -> Result<(usize, Vec<serde_json::Value>)> {
    let mut probes = vec![];
    let mut k = guess.max(1);
    let mut probe = |k: usize, probes: &mut Vec<serde_json::Value>| -> Result<usize> {
        let (b, record) = size(k)?;
        probes.push(record);
        Ok(b)
    };
    if probe(k, &mut probes)? <= bits {
        while probe(k + 1, &mut probes)? <= bits {
            k += 1;
        }
        Ok((k, probes))
    } else {
        loop {
            ensure!(k > 1, "even k = 1 exceeds 2^{bits} rows");
            k -= 1;
            if probe(k, &mut probes)? <= bits {
                return Ok((k, probes));
            }
        }
    }
}

fn capacity(profile: Profile, bits: &[usize], per_hash: f64) -> Result<()> {
    // Rows before padding are close to linear in k; use two sizes for the initial guesses.
    let rows_at = |k: usize| -> Result<f64> {
        let (_, r) = direct_size(profile, k)?;
        r["rows_before_padding"].as_f64().ok_or_else(|| anyhow!("no row count"))
    };
    let d1 = rows_at(1)?;
    let slope = (rows_at(9)? - d1) / 8.;
    for &b in bits {
        let rows = (1usize << b) as f64;
        let t = Instant::now();
        let guess = ((rows - d1) / slope).floor() as usize + 1;
        let (kd, dprobes) = largest_k(b, guess, |k| direct_size(profile, k))?;
        let direct_ms = ms(t);
        let t = Instant::now();
        // The recursive verifier takes 6-11 thousand rows at these sizes.
        let guess = ((rows - 9000.) / per_hash).floor().max(1.) as usize;
        let (kc, cprobes) = largest_k(b, guess, |k| cyclic_size(profile, k))?;
        let cyclic_ms = ms(t);
        println!(
            "{}",
            json!({"config": profile.name(), "degree_bits": b, "rows": 1usize << b,
                   "direct_max_k": kd, "cyclic_max_k": kc,
                   "hashes_lost_to_recursion": kd as i64 - kc as i64,
                   "cyclic_over_direct_capacity": kc as f64 / kd as f64,
                   "direct_probes": dprobes, "cyclic_probes": cprobes,
                   "direct_search_ms": direct_ms, "cyclic_search_ms": cyclic_ms})
        );
    }
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let flags: Vec<&String> = args.iter().filter(|a| a.starts_with("--")).collect();
    let pos: Vec<&String> = args.iter().filter(|a| !a.starts_with("--")).collect();
    ensure!(
        !pos.is_empty() && flags.iter().all(|f| *f == "--compare" || *f == "--capacity"),
        "usage: plonky2_stats <std|c128> <k...> [--compare] | <std|c128> --capacity <bits...>"
    );
    let compare_mode = flags.iter().any(|f| *f == "--compare");
    let capacity_mode = flags.iter().any(|f| *f == "--capacity");
    ensure!(!(compare_mode && capacity_mode), "use --compare or --capacity, not both");
    let profile = Profile::parse(pos[0])?;
    if compare_mode || capacity_mode {
        build_log::install();
    }
    let one = sha_rows(1, profile);
    let ten = sha_rows(10, profile);
    let per_hash = (ten - one) as f64 / 9.;
    println!(
        "{}",
        json!({"config": profile.name(), "sha_rows_1": one, "sha_rows_10": ten, "rows_per_hash": per_hash})
    );
    let numbers = pos[1..]
        .iter()
        .map(|s| s.parse::<usize>())
        .collect::<Result<Vec<_>, _>>()?;
    if capacity_mode {
        return capacity(profile, &numbers, per_hash);
    }
    for k in numbers {
        if compare_mode {
            println!("{}", compare(profile, k, per_hash)?);
            continue;
        }
        let t = Instant::now();
        let fp = fixed_point(k, &profile.config())?;
        let rows = 1usize << fp.common.degree_bits();
        println!(
            "{}",
            json!({"k": k, "degree_bits": fp.common.degree_bits(), "gates_before_build": fp.gates_before_build,
                   "rows": rows, "fill": fp.gates_before_build as f64 / rows as f64,
                   "non_sha_rows": fp.gates_before_build as f64 - per_hash * k as f64,
                   "gate_types": fp.common.gates.len(), "num_constants": fp.common.num_constants,
                   "quotient_degree_factor": fp.common.quotient_degree_factor,
                   "num_gate_constraints": fp.common.num_gate_constraints,
                   "iterations": fp.iterations, "probe_ms": ms(t),
                   "rows_per_counted_hash_at_100": rows as f64 * (100usize.div_ceil(k)) as f64 / 100.})
        );
    }
    Ok(())
}
