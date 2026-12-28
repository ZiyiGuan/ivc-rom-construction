#!/usr/bin/env python3
"""SHA-256 chain leaves under the tower's leaf settings, proved and verified
outside the tower (matched/src/bin/sha_leaf.rs). Nothing here aggregates.

    python3 -I run_sha_leaf.py --out DIR --work SCRATCH [--procs 3] [--reps 5] [--threads 4]

Configurations (hashes, slot height nu, dense floor):
    512,  9, -    the compiler driver's statement at a registered size (m24)
    100,  7, -    the 100-hash leaf at its natural height (m22)
    100,  9, -    a taller slot alone (the committed size follows the count)
    100,  9, 24   the 100-hash leaf with the committed size raised to m24
      1,  9, 24   a one-hash tail with the same geometry
    1024, 10, -   (m25)
A configuration the leaf profile does not accept is refused before any
proving; it is run once. Registered ones run in --procs processes of --reps
in-process repetitions each; the first repetition of each process is reported
separately from the steady state. Every registered configuration's h_end is
checked against hashlib's iterated SHA-256 from 32 zero bytes.

A contemporaneous BLAKE3 baseline (the tower's own leaf: flock-tower-matched
leaves-prove/leaves-verify, 4 leaves of 1,024 compressions) runs in each
process round, so the SHA-256 and BLAKE3 leaf timings share machine conditions.
"""
import argparse
import hashlib
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run as R  # noqa: E402  (process runner, time parsing, provenance helpers)

SHA_LEAF = os.path.join(R.TARGET, "release", "sha_leaf")
CONFIGS = [
    (512, 9, None),
    (100, 7, None),
    (100, 9, None),
    (100, 9, 24),
    (1, 9, 24),
    (1024, 10, None),
]


def name(n, nu, floor):
    return f"sha{n}-nu{nu}" + (f"-floor{floor}" if floor else "")


def hashlib_chain(n):
    h = bytes(32)
    for _ in range(n):
        h = hashlib.sha256(h).digest()
    return h.hex()


def med(v):
    return statistics.median(v) if v else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--procs", type=int, default=3)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    out, work = os.path.abspath(a.out), os.path.abspath(a.work)
    os.makedirs(out, exist_ok=True)
    os.makedirs(work, exist_ok=True)
    for b in (SHA_LEAF, R.MATCHED):
        if not os.path.exists(b):
            sys.exit(f"missing {b}: build with python3 -I run.py --build ... first")
    manifest = {
        "args": vars(a), "started_utc": R.utc_now(), "upstream": R.upstream_state(),
        "binaries": {os.path.relpath(b, R.HERE): R.sha256_file(b) for b in (SHA_LEAF, R.MATCHED)},
        "sources": {p: R.sha256_file(os.path.join(R.HERE, p)) for p in
                    ["run_sha_leaf.py", "run.py", "matched/src/bin/sha_leaf.rs", "matched/src/main.rs",
                     "matched/Cargo.toml", "matched/Cargo.lock"]},
        "machine": R.machine(),
        "note": R.NOTE,
    }

    rows = []
    records = {}
    registered = {}
    for rnd in range(a.procs):
        for (n, nu, floor) in CONFIGS:
            key = name(n, nu, floor)
            if rnd > 0 and not registered.get(key, True):
                continue  # a refusal does no work; once is enough
            d = os.path.join(out, "sha-leaf", f"{key}-p{rnd + 1}")
            cmd = [SHA_LEAF, "--hashes", str(n), "--nu", str(nu), "--reps", str(a.reps)]
            if floor:
                cmd += ["--floor", str(floor)]
            rec = R.run_process(cmd, d, a.threads)
            j = R.last_json(os.path.join(d, "stdout.txt")) if rec["exit"] == 0 else {}
            registered[key] = j.get("registered", False)
            runs = j.get("runs", [])
            rec.update(step="sha-leaf", config=key, hashes=n, nu=nu, floor=floor, proc=rnd + 1,
                       registered=j.get("registered"), refusal=j.get("refusal"),
                       dense_m=j.get("dense_m"), dense_m_unfloored=j.get("dense_m_unfloored"),
                       num_lanes=j.get("num_lanes"), log_batch_size=j.get("log_batch_size"),
                       profile=j.get("profile"), zerocheck=j.get("zerocheck"),
                       circuit_digest=j.get("circuit_digest"), proof_bytes=j.get("proof_bytes"),
                       setup_ms=sum(j.get("setup_ms", {}).values()) if j else None,
                       prove_ms=[x["prove_ms"] for x in runs], verify_ms=[x["verify_ms"] for x in runs],
                       witgen_ms=[x["witgen_ms"] for x in runs],
                       tamper_all_rejected=j.get("tamper_all_rejected"),
                       h_end_ok=(j.get("h_end_be") == hashlib_chain(n)) if j.get("registered") else None,
                       rusage_maxrss_bytes=j.get("maxrss_bytes"))
            rows.append(rec)
            records.setdefault(key, []).append(j)
            print(f"{key} p{rnd + 1}: exit {rec['exit']} registered {rec['registered']} "
                  f"prove_ms {[round(x, 1) for x in rec['prove_ms']]} h_end_ok {rec['h_end_ok']}", flush=True)
        # The tower's BLAKE3 leaf under the same conditions.
        wdir = os.path.join(work, f"blake3-leaves-p{rnd + 1}")
        d = os.path.join(out, "blake3-leaf", f"leaves-prove-4x1024-p{rnd + 1}")
        rec = R.run_process([R.MATCHED, "leaves-prove", "--leaves", "4", "--blocks", "1024", "--out", wdir],
                            d, a.threads)
        j = R.last_json(os.path.join(d, "stdout.txt")) if rec["exit"] == 0 else {}
        per = j.get("per_leaf", [])
        rec.update(step="blake3-leaves-prove", config="blake3-1024", proc=rnd + 1,
                   prove_ms=[x["prove_ms"] for x in per], witgen_ms=[x["witgen_ms"] for x in per],
                   proof_bytes=per[0]["proof_bytes"] if per else None,
                   dense_m=j.get("leaf", {}).get("dense_m"), num_lanes=j.get("leaf", {}).get("num_lanes"),
                   circuit_digest=j.get("leaf", {}).get("circuit_digest"),
                   setup_ms=sum(j.get("leaf", {}).get("setup_ms", {}).values()) if j else None,
                   rusage_maxrss_bytes=j.get("maxrss_bytes"))
        rows.append(rec)
        d = os.path.join(out, "blake3-leaf", f"leaves-verify-4x1024-p{rnd + 1}")
        rec = R.run_process([R.MATCHED, "leaves-verify", "--file", os.path.join(wdir, "leaves.bin"),
                             "--blocks", "1024", "--reps", str(a.reps)], d, a.threads)
        j = R.last_json(os.path.join(d, "stdout.txt")) if rec["exit"] == 0 else {}
        rec.update(step="blake3-leaves-verify", config="blake3-1024", proc=rnd + 1,
                   verify_ms=[1e3 * s / 4 for s in j.get("verify_s", [])],  # per leaf
                   rusage_maxrss_bytes=j.get("maxrss_bytes"))
        rows.append(rec)
        print(f"blake3-1024 p{rnd + 1}: prove_ms {[round(x, 1) for x in rows[-2]['prove_ms']]}", flush=True)

    # Summary per configuration: first in-process repetition vs the rest.
    summary = []
    for key in [name(*c) for c in CONFIGS] + ["blake3-1024"]:
        rs = [r for r in rows if r.get("config") == key]
        if not rs:
            continue
        prov = [r for r in rs if r["step"] in ("sha-leaf", "blake3-leaves-prove")]
        ver = [r for r in rs if r["step"] in ("sha-leaf", "blake3-leaves-verify")]
        first = [r["prove_ms"][0] for r in prov if r.get("prove_ms")]
        steady = [x for r in prov for x in r.get("prove_ms", [])[1:]]
        vfirst = [r["verify_ms"][0] for r in ver if r.get("verify_ms")]
        vsteady = [x for r in ver for x in r.get("verify_ms", [])[1:]]
        p0 = prov[0]
        s = {
            "config": key, "registered": p0.get("registered", True), "refusal": p0.get("refusal"),
            "dense_m": p0.get("dense_m"), "dense_m_unfloored": p0.get("dense_m_unfloored"),
            "num_lanes": p0.get("num_lanes"), "zerocheck": p0.get("zerocheck"),
            "proof_bytes": p0.get("proof_bytes"), "circuit_digest": p0.get("circuit_digest"),
            "n_processes": len(prov),
            "setup_ms_median": med([r["setup_ms"] for r in prov if r.get("setup_ms") is not None]),
            "prove_ms_first_median": med(first), "prove_ms_steady_median": med(steady),
            "prove_ms_steady_min": min(steady) if steady else None,
            "prove_ms_steady_max": max(steady) if steady else None, "prove_ms_steady_n": len(steady),
            "verify_ms_first_median": med(vfirst), "verify_ms_steady_median": med(vsteady),
            "verify_ms_steady_min": min(vsteady) if vsteady else None,
            "verify_ms_steady_max": max(vsteady) if vsteady else None,
            "maxrss_bytes_median": med([r["maxrss_bytes"] for r in prov if r.get("maxrss_bytes")]),
            "all_exit_0": all(r["exit"] == 0 for r in rs),
        }
        if key != "blake3-1024":
            s["h_end_ok"] = all(r["h_end_ok"] for r in prov) if s["registered"] else None
            s["tamper_all_rejected"] = all(r["tamper_all_rejected"] for r in prov) if s["registered"] else None
        summary.append(s)
    manifest["finished_utc"] = R.utc_now()
    manifest["upstream_after"] = R.upstream_state()
    with open(os.path.join(out, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump({"note": manifest["note"], "configs": summary}, f, indent=1)
    R.write_csv(os.path.join(out, "summary.csv"), summary)
    R.write_csv(os.path.join(out, "runs.csv"), rows)
    for s in summary:
        print(json.dumps(s))


if __name__ == "__main__":
    main()
