#!/usr/bin/env python3
"""Prove identical chunks with Plonky2's direct and cyclic circuits and compare them.

Runs target/release/plonky2_chunks once per circuit, each in a fresh process and in the order
given by --circuits. Both prove the IVC driver's steps: every publication (each --batch hashes and
at the end) split into at most --k hashes per proof. The wrapper checks the schedule and every
chunk's end digest against an independent hashlib trace, verifies the direct proof list (with
negative cases) and every cyclic publication proof in fresh processes, and writes record.json
with paired summaries and cyclic/direct ratios. With --interleaved, a single process proves
every chunk with both circuits in alternating order instead, which guards the time ratio
against drift in machine load but not memory. Run it under `taskset -c 0-3` as in
../README.md; it sets RAYON_NUM_THREADS.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
BIN = HERE / "target" / "release"
# Verifier data (sha256 of the .vk file) and proof size of the archived cyclic circuits.
ARCHIVED = {("std", 17): ("24dc0746164e3fe8b32b805a8df473df9d4aef4a5c71c5b0c9adf030f366cf1f", 153852),
            ("c128", 17): ("9ed027a48840f0c2e6024ed9a72fef8f326744b4df291f41e703f7b53c8f8384", 205922),
            ("std", 100): ("b2aae68cde725b42611863225b4f178207ba8c09c323dd255b6467d94f68c5b9", 181208),
            ("c128", 100): ("06a4c4dc41a867cd78a4dfcbd3d4c72f9f69d7584d8893865e37cbe8393bcee5", 242888)}


def schedule(n, batch, k):
    """Publication points and chunk intervals (a, b], independently of lib.rs: publications
    every `batch` hashes and at the end; each publication split into ceil(len / k) chunks as
    evenly as possible, longer chunks first."""
    pubs = list(range(batch, n + 1, batch))
    if n % batch:
        pubs.append(n)
    chunks, done = [], 0
    for target in pubs:
        length = target - done
        steps = -(-length // k)
        for i in range(steps):
            size = length // steps + (1 if i < length % steps else 0)
            chunks.append((done, done + size))
            done += size
        if done != target:
            raise AssertionError("schedule does not reach the publication")
    return pubs, chunks


def trace(n):
    digests = [bytes(32)]
    for _ in range(n):
        digests.append(hashlib.sha256(digests[-1]).digest())
    return digests


def run(cmd, out, name, env, log=None):
    """Run a binary with stdout and stderr in files; return (wall seconds, stdout text)."""
    with (out / f"{name}.stdout").open("w") as so, (out / f"{name}.stderr").open("w") as se:
        start = time.monotonic()
        rc = subprocess.run([str(c) for c in cmd], cwd=out, env=env, stdout=so, stderr=se).returncode
        wall = time.monotonic() - start
    text = (out / f"{name}.stdout").read_text()
    if log is not None:
        log.write(text)
    if rc != 0:
        raise RuntimeError(f"{name} exited with {rc}; see {out / (name + '.stderr')}")
    return wall, text


def check_run(res, circuit, a, pubs, chunks, digests):
    """The prover's own report must match the hashlib trace and the schedule."""
    expect = {"circuit": circuit, "n": a.n, "batch": a.batch, "k": a.k, "config": a.config}
    for key, value in expect.items():
        if res[key] != value:
            raise ValueError(f"{circuit}: {key} is {res[key]!r}, expected {value!r}")
    got = res["chunks"]
    want = chunks[:len(got)]
    if [(c["from"], c["to"]) for c in got] != want:
        raise ValueError(f"{circuit}: chunk intervals differ from the schedule")
    for c in got:
        if c["hashes"] != c["to"] - c["from"] or c["digest"] != digests[c["to"]].hex():
            raise ValueError(f"{circuit}: chunk {c['chunk']} does not match hashlib")
    rows = res["publications"]
    if [p["hashes"] for p in rows] != pubs[:len(rows)]:
        raise ValueError(f"{circuit}: publications differ from the schedule")
    for p in rows:
        if p["digest"] != digests[p["hashes"]].hex():
            raise ValueError(f"{circuit}: publication at {p['hashes']} does not match hashlib")
    if res["complete"]:
        if len(got) != len(chunks) or res["final_digest"] != digests[a.n].hex():
            raise ValueError(f"{circuit}: complete run does not reach the hashlib digest")
        if circuit == "direct" and not (res["list_check"] or {}).get("from_zero_to_digest"):
            raise ValueError("direct: the in-process list check is missing")
    return len(got)


def brief(res, wall):
    s = res["summary"]
    keep = ("median", "p95", "max", "total")
    return {
        "process_wall_s": wall, "complete": res["complete"], "chunks": res["chunks_done"],
        "hashes": res["hashes_done"], "degree_bits": res["degree_bits"],
        "padded_rows": res["padded_rows"], "rows_before_padding": res["rows_before_padding"],
        "gates_before_build": res["gates_before_build"],
        "num_public_inputs": res["num_public_inputs"], "gate_types": res["gate_types"],
        "vk_sha256": res["vk_sha256"], "setup": res["setup"],
        "inputs_ms": {q: s["inputs_ms"].get(q) for q in keep},
        "witness_ms": {q: s["witness_ms"].get(q) for q in keep},
        "prove_ms": {q: s["prove_ms"].get(q) for q in keep},
        "chunk_ms": {q: s["chunk_ms"].get(q) for q in keep},
        "publication_ms": {q: s["publication_ms"].get(q) for q in keep},
        "in_process_verify_ms": {q: s["verify_ms"].get(q) for q in keep},
        "prove_total_ms_with_base": s["prove_total_ms_with_base"],
        "proof_bytes_all_chunks": s["proof_bytes_all_chunks"],
        "proof_bytes_per_chunk_min_max": s["proof_bytes_per_chunk_min_max"],
        "final_prefix_proof_bytes": (res["publications"][-1]["prefix_proof_bytes"]
                                     if res["publications"] else None),
        # Process-level; absent for an interleaved run, whose process holds both circuits.
        "rss_after_build_mib": res.get("rss_after_build_mib"),
        "peak_rss_mib": res.get("peak_rss_mib"),
    }


def finish(circuit, res, wall, vk, proofs, a, binaries, pubs, digests, out, env, log):
    """Summarize one circuit's run and verify its saved proofs in fresh processes."""
    summary = brief(res, wall)
    fresh = {}
    if res["complete"] and circuit == "direct":
        base = [binaries["plonky2_verify_chunks"], vk, proofs, a.n, a.batch, a.k,
                "--digest", digests[a.n].hex()]
        runs = [json.loads(run(base, out, f"verify-direct-{i}", env, log)[1])
                for i in range(1, a.verify_reps + 1)]
        neg = json.loads(run(base + ["--negative"], out, "verify-direct-negative", env, log)[1])
        fresh = {"verified": all(r["verified"] for r in runs),
                 "verify_ms": [r["verify_ms"] for r in runs],
                 "read_ms": [r["read_ms"] for r in runs],
                 "vk_load_ms": [r["vk_load_ms"] for r in runs],
                 "per_chunk_ms_median": runs[0]["per_chunk_ms"]["median"],
                 "proof_bytes_total": runs[0]["proof_bytes_total"],
                 "negative_all_rejected": neg["negative"]["all_rejected"],
                 "negative_cases": len(neg["negative"]["cases"])}
    elif res["complete"]:
        final = [binaries["plonky2_verify"], vk, f"{proofs}/{a.n}.proof", a.n]
        runs = [json.loads(run(final, out, f"verify-cyclic-{i}", env, log)[1])
                for i in range(1, a.verify_reps + 1)]
        neg = json.loads(run(final + ["--negative"], out, "verify-cyclic-negative", env, log)[1])
        for count in pubs:
            one = [binaries["plonky2_verify"], vk, f"{proofs}/{count}.proof", count]
            run(one, out, "verify-cyclic-publication", env, log)
        fresh = {"verified": all(r["verified"] for r in runs),
                 "verify_ms": [r["verify_ms"] for r in runs],
                 "vk_load_ms": [r["vk_load_ms"] for r in runs],
                 "proof_bytes": runs[0]["proof_bytes"],
                 "negative_all_rejected": neg["negative"]["all_rejected"],
                 "publications_verified": len(pubs)}
    summary["fresh_verification"] = fresh
    if circuit == "cyclic" and (a.config, a.k) in ARCHIVED:
        vk_hash, size = ARCHIVED[(a.config, a.k)]
        summary["matches_archive"] = {
            "vk_sha256": res["vk_sha256"] == vk_hash,
            "proof_bytes": summary["proof_bytes_per_chunk_min_max"] == [size, size]}
    return summary


def ratio(x, y):
    return x / y if x is not None and y else None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path, help="new directory")
    p.add_argument("--n", type=int, default=16384)
    p.add_argument("--batch", type=int, default=100)
    p.add_argument("--k", type=int, default=17, help="hashes per proof")
    p.add_argument("--config", choices=["std", "c128"], default="std")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--circuits", default="direct,cyclic",
                   help="comma-separated order of the runs (rotate it across repetitions)")
    p.add_argument("--interleaved", action="store_true",
                   help="one process proving every chunk with both circuits, alternating which "
                        "goes first (a check against drift; its memory covers both circuits)")
    p.add_argument("--max-chunks", type=int, help="stop each prover after this many chunks")
    p.add_argument("--verify-reps", type=int, default=3,
                   help="fresh verifications of the direct list and the final cyclic proof")
    a = p.parse_args()
    circuits = ["direct", "cyclic"] if a.interleaved else a.circuits.split(",")
    if (min(a.batch, a.threads, a.k, a.verify_reps) < 1 or a.n < 1
            or not circuits or any(c not in ("direct", "cyclic") for c in circuits)
            or len(set(circuits)) != len(circuits)):
        p.error("need positive --n, --batch, --k, --threads, --verify-reps and circuits "
                "from direct,cyclic")
    binaries = {b: BIN / b for b in ("plonky2_chunks", "plonky2_verify_chunks", "plonky2_verify")}
    for path in binaries.values():
        if not path.is_file():
            p.error(f"Build {path} first, as described in ../README.md")
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, RAYON_NUM_THREADS=str(a.threads))
    pubs, chunks = schedule(a.n, a.batch, a.k)
    digests = trace(a.n)

    record = {"n": a.n, "batch": a.batch, "k": a.k, "config": a.config, "threads": a.threads,
              "order": "interleaved" if a.interleaved else circuits,
              "scheduled_chunks": len(chunks),
              "scheduled_publications": len(pubs), "digest": digests[a.n].hex(),
              "python": sys.version.split()[0], "max_chunks": a.max_chunks}
    results = {}
    extra = ["--max-chunks", a.max_chunks] if a.max_chunks else []
    with (out / "verify.log").open("w") as log:
        if a.interleaved:
            cmd = [binaries["plonky2_chunks"], a.n, a.batch, a.config, "both.json",
                   "--circuit", "both", "--k", a.k, "--save", "proofs", *extra]
            wall, _ = run(cmd, out, "prove-both", env)
            both = json.loads((out / "both.json").read_text())
            for circuit in circuits:
                res = both["runs"][circuit]
                check_run(res, circuit, a, pubs, chunks, digests)
                results[circuit] = res
                record[circuit] = finish(circuit, res, wall, f"both.{circuit}.vk",
                                         f"proofs/{circuit}", a, binaries, pubs, digests, out,
                                         env, log)
            record["paired_cyclic_over_direct"] = {
                key: both["paired"][key] for key in ("cyclic_over_direct_chunk_ms",
                                                     "cyclic_over_direct_witness_ms",
                                                     "cyclic_over_direct_prove_ms")}
            record["interleaved_process"] = {"wall_s": wall, "peak_rss_mib": both["peak_rss_mib"],
                                             "rss_after_build_mib": both["rss_after_build_mib"]}
        for circuit in ([] if a.interleaved else circuits):
            cmd = [binaries["plonky2_chunks"], a.n, a.batch, a.config, f"{circuit}.json",
                   "--circuit", circuit, "--k", a.k, "--save", f"proofs-{circuit}", *extra]
            wall, _ = run(cmd, out, f"prove-{circuit}", env)
            res = json.loads((out / f"{circuit}.json").read_text())
            check_run(res, circuit, a, pubs, chunks, digests)
            results[circuit] = res
            record[circuit] = finish(circuit, res, wall, f"{circuit}.vk", f"proofs-{circuit}",
                                     a, binaries, pubs, digests, out, env, log)

    if "direct" in record and "cyclic" in record:
        d, c = record["direct"], record["cyclic"]
        record["cyclic_over_direct"] = {
            f"{part}_{q}": ratio(c[part][q], d[part][q])
            for part in ("witness_ms", "prove_ms", "chunk_ms", "publication_ms")
            for q in ("median", "total")
        }
        record["cyclic_over_direct"].update({
            "rows_before_padding": ratio(c["rows_before_padding"], d["rows_before_padding"]),
            "padded_rows": ratio(c["padded_rows"], d["padded_rows"]),
            "setup_total": ratio(c["setup"]["total_ms"], d["setup"]["total_ms"]),
            "peak_rss": ratio(c["peak_rss_mib"], d["peak_rss_mib"]),
            "fresh_verify_ms": ratio(min(c["fresh_verification"].get("verify_ms") or [None]),
                                     min(d["fresh_verification"].get("verify_ms") or [None])),
            # Bytes a new verifier downloads for the last prefix: one proof against the list.
            "final_prefix_proof_bytes": ratio(c["final_prefix_proof_bytes"],
                                              d["final_prefix_proof_bytes"]),
        })
        same = [(x["from"], x["to"]) for x in results["direct"]["chunks"]] == \
               [(x["from"], x["to"]) for x in results["cyclic"]["chunks"]]
        record["identical_chunks"] = same
        if not same:
            raise ValueError("the two runs proved different chunks")
    report = json.dumps(record, indent=2)
    (out / "record.json").write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
