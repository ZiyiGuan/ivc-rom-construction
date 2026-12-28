#!/usr/bin/env python3
"""The Flock compiler with complete prefix proofs.

For every configuration (N, cutoff) and repetition this runs, each in its own process:
  prover   flock-chain incremental: releases prefixes/pfx-TTTT.bin after every --every hashes and at the end
  steady   flock-chain verify-prefixes: every prefix in one process that keeps its setup
  follow   flock-chain verify-prefixes --follow: a verifier that saw every release and skips checked components
  fresh    flock-chain verify-prefix: sampled prefixes, a new process each, setup included
  replay   flock-chain replay: native recomputation of every prefix with the verifier's own chain hash
  tamper   flock-chain prefix-tamper on the final prefix (first repetition unless --tamper-all)
  check    check_flock_prefix.py: an independent parser, schedule and hashlib trace, plus the logs above
Outputs: OUT/manifest.json, OUT/runs.csv, OUT/updates.csv (all runs), and per run
OUT/<run>/{record.json, updates.csv, checks.json, check-python.json, *.stdout, *.stderr, *.time.txt}.

Cutoffs: 'quarter' = min(floor(N/4), 4096) hashes (the supplement's b0), 'zero', or a number of hashes.
Configurations rotate across repetitions. Exit status 0 when every run passed every check.

Linux benchmark host (harness on CPUs 4-7, measured processes pinned to 0-3, 4 Rayon workers):
  taskset -c 4-7 python3 -I results/followup/flock_prefix.py --n 1024 4096 16384 \\
      --cutoff quarter zero --reps 3 --out results/followup/runs/flock-prefix-YYYYMMDD
"""
import argparse
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import check_flock_prefix as K  # noqa: E402
import common as C  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ART = os.path.dirname(os.path.dirname(HERE))
FLOCK = os.path.join(ART, "baselines", "flock")
# The chain hash is a build option of the driver (main.rs): build.sh builds the SHA-256 chain; the BLAKE3 chain of
# Flock's tower is built with --features blake3-chain into its own target directory.
BINARIES = {"sha256": os.path.join(FLOCK, "compiler", "target-native", "release", "flock-chain"),
            "blake3": os.path.join(FLOCK, "compiler", "target-native-blake3", "release", "flock-chain")}
SYSTEMS = {"sha256": ("flock-compiler", "flock-inc"), "blake3": ("flock-compiler-blake3", "flock-b3-inc")}
BINARY = BINARIES["sha256"]
SYSTEM, RUN_PREFIX = SYSTEMS["sha256"]
SOURCES = ["compiler/chain/src/main.rs", "compiler/chain/src/prefix.rs", "compiler/chain/src/sha.rs",
           "compiler/chain/src/blake.rs", "compiler/chain/Cargo.toml", "compiler/chain/Cargo.lock", "build.sh"]

# Regression case (every = 100, no maximum).
REGRESSION = {
    (16384, 4096): {"intervals": [[0, 64], [64, 128]], "replay_hashes": 3584, "first_release_with_a_proof": 96},
    (16384, 0): {"intervals": [[0, 64], [64, 128], [128, 144], [144, 152], [152, 160], [160, 162]], "replay_hashes": 184},
}

UPDATE_COLUMNS = [
    "run_id", "system", "n", "every", "min_hashes", "max_hashes", "rep", "t", "hashes", "update_hashes",
    "n_proofs", "proved_hashes", "replay_hashes", "cover", "chain_ms", "new_jobs", "wait_ms", "assemble_ms",
    "encode_ms", "release_latency_ms", "since_prev_release_ms", "write_ms", "prefix_bytes", "proof_bytes",
    "state_bytes", "meta_bytes", "new_proof_bytes", "cum_prefix_bytes", "cum_follower_bytes", "store_bytes",
    "store_proofs", "pending_jobs", "prefix_sha256", "digest",
    "verify_steady_ms", "verify_steady_check_ms", "verify_steady_replay_ms", "verify_steady_parse_ms",
    "verify_steady_cover_ms", "verify_steady_setup_ms", "verify_follow_ms", "follow_cached_components",
    "verify_fresh_wall_ms", "verify_fresh_internal_ms", "verify_fresh_setup_ms", "replay_prefix_ms", "replay_new_ms",
    "verify_over_replay", "accepted_steady", "accepted_follow", "accepted_fresh", "python_ok", "file_kept",
]

RUN_COLUMNS = [
    "run_id", "system", "mode", "kind", "n", "every", "cutoff", "min_hashes", "max_hashes", "rep", "order", "status",
    "checks_ok", "prover_wall_s", "prover_cpu_s", "prover_maxrss_mib", "prover_rss_sampled_max_mib",
    "prover_instructions", "prover_cycles", "setup_ms", "released_last_ms", "released_last_minus_setup_ms",
    "exit_after_release_ms", "publications", "intervals_done", "hashes_proved", "abandoned_pending",
    "abandoned_running", "final_prefix_bytes", "final_proof_bytes", "final_state_bytes", "final_meta_bytes",
    "final_n_proofs", "final_replay_hashes", "releases_with_proof", "first_release_with_proof", "outcome", "max_prefix_bytes", "cum_prefix_bytes", "cum_follower_bytes",
    "proof_store_peak_bytes", "disk_prefix_bytes", "disk_interval_bytes",
    "wait_median_ms", "wait_p95_ms", "wait_p99_ms", "wait_max_ms",
    "release_median_ms", "release_p95_ms", "release_p99_ms", "release_max_ms",
    "between_median_ms", "between_p95_ms", "between_p99_ms", "between_max_ms",
    "verify_steady_final_ms", "verify_steady_final_check_ms", "verify_steady_final_replay_ms",
    "verify_steady_max_ms", "verify_steady_sum_ms", "verify_steady_setup_ms", "verify_steady_wall_s",
    "verify_steady_maxrss_mib", "verify_follow_sum_ms", "verify_follow_max_ms", "verify_follow_wall_s",
    "verify_follow_maxrss_mib", "verify_fresh_final_wall_s", "verify_fresh_final_internal_ms",
    "verify_fresh_final_setup_ms", "verify_fresh_maxrss_mib", "replay_full_ms", "replay_ns_per_hash",
    "verify_final_over_replay", "tamper_cases", "tamper_ok", "python_ok",
]


def cutoff_hashes(c, n):
    if c == "quarter":
        return min(n // 4, 4096)
    if c == "zero":
        return 0
    return int(c)


def run_name(n, m, x, every, rep):
    return "%s-n%d-cut%d%s%s-r%d" % (RUN_PREFIX, n, m, "-max%d" % x if x else "", "-every%d" % every if every != 100 else "", rep)


def sample_releases(T, pubs):
    s = {1, 2, 3, max(1, T // 4), max(1, T // 2), max(1, 3 * T // 4), T - 1, T}
    first = next((p["publication"] for p in pubs if p["n_proofs"]), None)
    if first:
        s.add(first)
    s.add(max(pubs, key=lambda p: p["prefix_bytes"])["publication"])
    return sorted(x for x in s if 1 <= x <= T)


def load_stdout(rd, role):
    try:
        return json.loads(C.read(os.path.join(rd, role + ".stdout")) or "null")
    except ValueError:
        return None


def run_one(a, n, cutoff, rep, order, out):
    m = cutoff_hashes(cutoff, n)
    rid = run_name(n, m, a.max_hashes, a.every, rep)
    rd = os.path.join(out, rid)
    os.makedirs(rd)
    rec = {"run_id": rid, "system": SYSTEM, "mode": "incremental-prefix", "kind": "measured", "n": n,
           "every": a.every, "cutoff": cutoff, "min_hashes": m, "max_hashes": a.max_hashes, "rep": rep, "order": order,
           "threads": a.threads, "cpus": a.cpus, "start_utc": C.utc_now(), "status": "running",
           "env": C.machine_env(a.cpus)}
    dump = lambda: C.dump_json(os.path.join(rd, "record.json"), rec)  # noqa: E731
    pargs = ["--every", a.every, "--min-hashes", m, "--max-hashes", a.max_hashes]
    venv = {"RAYON_NUM_THREADS": a.threads}
    pdir = os.path.join(rd, "prover")
    xdir = os.path.join(pdir, "prefixes")
    checks = {}
    try:
        # FLOCK_CHAIN_HWM_RESET=0: the kernel's peak RSS stays the whole process's peak.
        rec["prover"] = C.timed(rd, "prover", [BINARY, "incremental", "--n", n, *pargs, "--out", pdir],
                                {"RAYON_NUM_THREADS": a.threads, "FLOCK_CHAIN_HWM_RESET": 0}, a.cpus,
                                timeout_s=a.timeout_s)
        dump()
        if rec["prover"]["exit_code"] != 0:
            raise RuntimeError("prover exit %s %s" % (rec["prover"]["exit_code"], rec["prover"]["killed"] or ""))
        summ = json.load(open(os.path.join(pdir, "incremental-summary.json")))
        pubs = C.jsonl(os.path.join(pdir, "publications.jsonl"))
        ints = C.jsonl(os.path.join(pdir, "incremental.jsonl"))
        T = len(pubs)
        bounds = K.publications(n, a.every)
        checks["all_releases_logged"] = T == len(bounds) and [p["publication"] for p in pubs] == list(range(1, T + 1))
        rec["prover_summary"] = summ

        rec["verify_steady"] = C.timed(rd, "verify-steady", [BINARY, "verify-prefixes", "--dir", xdir, *pargs, "--reps",
                                                             a.verify_reps, "--out", os.path.join(rd, "verify-steady.jsonl")],
                                       venv, a.cpus)
        rec["verify_follow"] = C.timed(rd, "verify-follow", [BINARY, "verify-prefixes", "--dir", xdir, *pargs, "--follow",
                                                             "--out", os.path.join(rd, "verify-follow.jsonl")], venv, a.cpus)
        steady = {r["report"]["t"]: r for r in C.jsonl(os.path.join(rd, "verify-steady.jsonl"))}
        follow = {r["report"]["t"]: r for r in C.jsonl(os.path.join(rd, "verify-follow.jsonl"))}
        rec["verify_steady_summary"] = load_stdout(rd, "verify-steady")
        rec["verify_follow_summary"] = load_stdout(rd, "verify-follow")
        checks["steady_verifier_accepted_every_release"] = (rec["verify_steady"]["exit_code"] == 0 and len(steady) == T
                                                            and all(r["accepted"] for r in steady.values()))
        checks["follow_verifier_accepted_every_release"] = (rec["verify_follow"]["exit_code"] == 0 and len(follow) == T
                                                            and all(r["accepted"] for r in follow.values()))
        dump()

        samp = sample_releases(T, pubs) if a.fresh == "sample" else (list(range(1, T + 1)) if a.fresh == "all" else [])
        fresh = []
        for t in samp:
            for j in range(a.fresh_reps):
                role = "verify-fresh-%04d-r%d" % (t, j + 1)
                tm = C.timed(rd, role, [BINARY, "verify-prefix", "--file", os.path.join(xdir, "pfx-%04d.bin" % t), *pargs],
                             venv, a.cpus)
                o = load_stdout(rd, role) or {}
                run0 = (o.get("runs") or [{}])[0]
                fresh.append({"t": t, "rep": j + 1, "exit_code": tm["exit_code"], "wall_s": tm["wall_s"],
                              "cpu_s": tm["cpu_s"], "maxrss_mib": tm["maxrss_mib"], "instructions": tm["instructions"],
                              "accepted": o.get("accepted"), "read_ms": o.get("read_ms"),
                              "process_ms_to_here": o.get("process_ms_to_here"), "total_ms": run0.get("total_ms"),
                              "setup_ms": run0.get("setup_ms"), "check_ms": run0.get("check_ms"),
                              "replay_ms": run0.get("replay_ms"), "digest": run0.get("digest"), "hashes": run0.get("hashes")})
        rec["verify_fresh"] = fresh
        checks["fresh_verifier_accepted_sample"] = all(f["exit_code"] == 0 and f["accepted"] is True for f in fresh)
        dump()

        rec["replay_process"] = C.timed(rd, "replay", [BINARY, "replay", "--n", n, "--every", a.every, "--reps", a.replay_reps],
                                        {}, a.cpus)
        replay = load_stdout(rd, "replay") or {}
        rrows = {r["t"]: r for r in replay.get("releases", [])}

        if rep == 1 or a.tamper_all:
            rec["tamper_process"] = C.timed(rd, "tamper", [BINARY, "prefix-tamper", "--file",
                                                           os.path.join(xdir, "pfx-%04d.bin" % T), *pargs], venv, a.cpus,
                                            perf=False)
            tam = load_stdout(rd, "tamper") or {}
            rec["tamper"] = {"all_as_expected": tam.get("all_as_expected"), "n_intervals": tam.get("n_intervals"),
                             "skipped_not_applicable": tam.get("skipped_not_applicable"),
                             "cases": {k: {"accepted": v["accepted"], "stage": v["stage"], "as_expected": v["as_expected"]}
                                       for k, v in (tam.get("cases") or {}).items()}}
            checks["tamper_all_as_expected"] = rec["tamper_process"]["exit_code"] == 0 and tam.get("all_as_expected") is True

        ind = K.check(argparse.Namespace(dir=xdir, n=n, every=a.every, min_hashes=m, max_hashes=a.max_hashes, opt=False,
                                         hash=a.hash, h0=None, prover_log=os.path.join(pdir, "publications.jsonl"),
                                         verifier_log=[os.path.join(rd, "verify-steady.jsonl"),
                                                       os.path.join(rd, "verify-follow.jsonl")]))
        C.dump_json(os.path.join(rd, "check-python.json"), ind)
        checks["python_independent_checks"] = ind["ok"]
        prow = {r["t"]: r for r in ind["per_release"]}
        def same_cover(p):
            iv = prow.get(p["publication"], {}).get("intervals")
            return iv is not None and [c[:2] for c in p["cover"] if c[2]] == [list(x) for x in iv]
        checks["prover_cover_equals_python_schedule"] = all(same_cover(p) for p in pubs)
        checks["fresh_claims_equal_hashlib"] = all(
            f["hashes"] == bounds[f["t"] - 1] and f["digest"] == pubs[f["t"] - 1]["digest"] for f in fresh)
        checks["replay_digest_equals_hashlib"] = replay.get("digest") == ind["hashlib_final"]
        reg = REGRESSION.get((n, m)) if a.every == 100 and a.max_hashes == 0 else None
        if reg:
            got = {"intervals": [c[:2] for c in pubs[-1]["cover"] if c[2]], "replay_hashes": pubs[-1]["replay_hashes"]}
            if "first_release_with_a_proof" in reg:
                got["first_release_with_a_proof"] = next((p["publication"] for p in pubs if p["n_proofs"]), None)
            rec["regression"] = {"expected": reg, "got": got}
            checks["plan_regression_case"] = got == reg

        # Per-release table.
        rows, cum, cumf = [], 0, 0
        fr = {}
        for f in fresh:
            fr.setdefault(f["t"], []).append(f)
        for p in pubs:
            t = p["publication"]
            s, fo, rr = steady.get(t, {}), follow.get(t, {}), rrows.get(t, {})
            sr, fsr = s.get("report", {}), fo.get("report", {})
            cum += p["prefix_bytes"]
            cumf += p["prefix_bytes"] - (p["proof_bytes"] - p["new_proof_bytes"])
            vs = C.median(s.get("steady_ms_reps", []))
            cover = ",".join(("%d-%d" if c[2] else "r%d-%d") % (c[0], c[1]) for c in p["cover"])
            rows.append({
                "run_id": rid, "system": SYSTEM, "n": n, "every": a.every, "min_hashes": m,
                "max_hashes": a.max_hashes, "rep": rep, "t": t, "hashes": p["hashes"],
                "update_hashes": p["hashes"] - (bounds[t - 2] if t > 1 else 0), "n_proofs": p["n_proofs"],
                "proved_hashes": p["proved_hashes"], "replay_hashes": p["replay_hashes"], "cover": cover,
                **{k: p.get(k) for k in ["chain_ms", "new_jobs", "wait_ms", "assemble_ms", "encode_ms", "release_latency_ms",
                                         "since_prev_release_ms", "write_ms", "prefix_bytes", "proof_bytes", "state_bytes",
                                         "meta_bytes", "new_proof_bytes", "store_bytes", "store_proofs", "pending_jobs",
                                         "prefix_sha256", "digest"]},
                "cum_prefix_bytes": cum, "cum_follower_bytes": cumf,
                "verify_steady_ms": vs, "verify_steady_check_ms": C.median(s.get("check_ms_reps", [])),
                "verify_steady_replay_ms": C.median(s.get("replay_ms_reps", [])), "verify_steady_parse_ms": sr.get("parse_ms"),
                "verify_steady_cover_ms": sr.get("cover_ms"), "verify_steady_setup_ms": sr.get("setup_ms"),
                "verify_follow_ms": fsr.get("steady_ms"), "follow_cached_components": fsr.get("cached_components"),
                "verify_fresh_wall_ms": C.median([1e3 * f["wall_s"] for f in fr.get(t, [])]),
                "verify_fresh_internal_ms": C.median([f["total_ms"] for f in fr.get(t, [])]),
                "verify_fresh_setup_ms": C.median([f["setup_ms"] for f in fr.get(t, [])]),
                "replay_prefix_ms": rr.get("prefix_ms"), "replay_new_ms": rr.get("new_ms"),
                "verify_over_replay": (vs / rr["prefix_ms"]) if vs is not None and rr.get("prefix_ms") else None,
                "accepted_steady": s.get("accepted"), "accepted_follow": fo.get("accepted"),
                "accepted_fresh": all(f["accepted"] for f in fr[t]) if t in fr else None,
                "python_ok": prow.get(t, {}).get("ok"),
            })

        # Retention: every prefix was checked above; keep a reproducible sample (the prover is deterministic).
        rec["disk_prefix_bytes"] = C.dir_bytes(xdir)
        rec["disk_interval_bytes"] = C.dir_bytes(os.path.join(pdir, "proofs"))
        keep = set(range(1, T + 1)) if a.keep == "all" else (set(sample_releases(T, pubs)) if a.keep == "sample" else set())
        removed = 0
        for t in range(1, T + 1):
            f = os.path.join(xdir, "pfx-%04d.bin" % t)
            if t not in keep and os.path.exists(f):
                os.remove(f)
                removed += 1
        if a.keep != "all":
            for f in os.listdir(os.path.join(pdir, "proofs")):
                if f.endswith(".bin"):
                    os.remove(os.path.join(pdir, "proofs", f))
        for r in rows:
            r["file_kept"] = r["t"] in keep
        rec["retention"] = {"keep": a.keep, "prefixes_kept": sorted(keep), "prefixes_removed": removed,
                            "interval_proofs_removed": a.keep != "all"}
        C.write_csv(os.path.join(rd, "updates.csv"), rows, UPDATE_COLUMNS)

        # One row for runs.csv.
        px = summ["prefix"]
        fin = px["final"]
        setup_ms = summ["block_r1cs_ms"] + sum(i.get("registry_ms", 0) for i in ints)
        ff = [f for f in fresh if f["t"] == T]
        vsum = rec["verify_steady_summary"] or {}
        stf = steady.get(T, {})
        vfinal = C.median(stf.get("steady_ms_reps", []))
        rv = {"wait": px["wait_ms"], "release": px["release_latency_ms"], "between": px["between_releases_ms"] or {}}
        row = {"run_id": rid, "system": SYSTEM, "mode": "incremental-prefix", "kind": "measured", "n": n,
               "every": a.every, "cutoff": cutoff, "min_hashes": m, "max_hashes": a.max_hashes, "rep": rep, "order": order,
               "prover_wall_s": rec["prover"]["wall_s"], "prover_cpu_s": rec["prover"]["cpu_s"],
               "prover_maxrss_mib": rec["prover"]["maxrss_mib"],
               "prover_rss_sampled_max_mib": rec["prover"]["rss_sampled_max_mib"],
               "prover_instructions": rec["prover"]["instructions"], "prover_cycles": rec["prover"]["cycles"],
               "setup_ms": setup_ms, "released_last_ms": summ["released_last_ms"],
               "released_last_minus_setup_ms": summ["released_last_ms"] - setup_ms,
               "exit_after_release_ms": 1e3 * rec["prover"]["wall_s"] - summ["released_last_ms"],
               "publications": T, "intervals_done": summ["intervals_done"],
               "hashes_proved": sum(i["hashes"] for i in ints),
               "abandoned_pending": len(summ["abandoned_pending"]), "abandoned_running": 1 if summ["abandoned_running"] else 0,
               "final_prefix_bytes": fin["prefix_bytes"], "final_proof_bytes": fin["proof_bytes"],
               "final_state_bytes": fin["state_bytes"], "final_meta_bytes": fin["prefix_bytes"] - fin["proof_bytes"] - fin["state_bytes"],
               "final_n_proofs": fin["n_proofs"], "final_replay_hashes": fin["replay_hashes"],
               "releases_with_proof": sum(1 for p in pubs if p["n_proofs"]),
               "first_release_with_proof": next((p["publication"] for p in pubs if p["n_proofs"]), None),
               "outcome": ("all releases verified by replay alone: no interval proof was ever due"
                           if not any(p["n_proofs"] for p in pubs) else "prefix proofs released"),
               "max_prefix_bytes": px["max_prefix_bytes"], "cum_prefix_bytes": px["cumulative_prefix_bytes"],
               "cum_follower_bytes": px["cumulative_follower_bytes"], "proof_store_peak_bytes": px["proof_store_peak_bytes"],
               "disk_prefix_bytes": rec["disk_prefix_bytes"], "disk_interval_bytes": rec["disk_interval_bytes"],
               "verify_steady_final_ms": vfinal, "verify_steady_final_check_ms": C.median(stf.get("check_ms_reps", [])),
               "verify_steady_final_replay_ms": C.median(stf.get("replay_ms_reps", [])),
               "verify_steady_max_ms": max((r["verify_steady_ms"] or 0) for r in rows),
               "verify_steady_sum_ms": sum((r["verify_steady_ms"] or 0) for r in rows),
               "verify_steady_setup_ms": vsum.get("setup_ms_total"), "verify_steady_wall_s": rec["verify_steady"]["wall_s"],
               "verify_steady_maxrss_mib": rec["verify_steady"]["maxrss_mib"],
               "verify_follow_sum_ms": sum((r["verify_follow_ms"] or 0) for r in rows),
               "verify_follow_max_ms": max((r["verify_follow_ms"] or 0) for r in rows),
               "verify_follow_wall_s": rec["verify_follow"]["wall_s"], "verify_follow_maxrss_mib": rec["verify_follow"]["maxrss_mib"],
               "verify_fresh_final_wall_s": C.median([f["wall_s"] for f in ff]),
               "verify_fresh_final_internal_ms": C.median([f["total_ms"] for f in ff]),
               "verify_fresh_final_setup_ms": C.median([f["setup_ms"] for f in ff]),
               "verify_fresh_maxrss_mib": max([f["maxrss_mib"] or 0 for f in fresh] or [None]) if fresh else None,
               "replay_full_ms": replay.get("full_ms_median"), "replay_ns_per_hash": replay.get("ns_per_hash"),
               "verify_final_over_replay": vfinal / replay["full_ms_median"] if vfinal and replay.get("full_ms_median") else None,
               "tamper_cases": len(rec.get("tamper", {}).get("cases", {})) or None,
               "tamper_ok": rec.get("tamper", {}).get("all_as_expected"), "python_ok": ind["ok"]}
        for k in ["wait", "release", "between"]:
            for s in ["median", "p95", "p99", "max"]:
                row["%s_%s_ms" % (k, s)] = rv[k].get(s)
        rec["status"] = "done"
    except Exception as e:  # noqa: BLE001  (an unsuccessful run is kept with its reason)
        rec["status"] = "error: %s" % e
        rows = []
        row = {"run_id": rid, "system": SYSTEM, "mode": "incremental-prefix", "kind": "incomplete", "n": n,
               "every": a.every, "cutoff": cutoff, "min_hashes": m, "max_hashes": a.max_hashes, "rep": rep, "order": order}
    rec["checks"] = checks
    rec["checks_failed"] = [k for k, v in checks.items() if v is not True]
    ok = rec["status"] == "done" and not rec["checks_failed"]
    row["status"] = rec["status"]
    row["checks_ok"] = ok
    rec["end_utc"] = C.utc_now()
    C.dump_json(os.path.join(rd, "checks.json"), {"run_id": rid, "ok": ok, "status": rec["status"], "checks": checks,
                                                  "failed": rec["checks_failed"], "regression": rec.get("regression"),
                                                  "tamper": rec.get("tamper"),
                                                  "abandoned": {"pending": rec.get("prover_summary", {}).get("abandoned_pending"),
                                                                "running": rec.get("prover_summary", {}).get("abandoned_running")}})
    dump()
    return row, rows, ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, nargs="+", required=True)
    ap.add_argument("--cutoff", nargs="+", default=["quarter", "zero"])
    ap.add_argument("--every", type=int, default=100)
    ap.add_argument("--max-hashes", type=int, default=0, help="longest proved interval in hashes; 0 = none")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--cpus", default="0-3", help="CPUs for every measured process (Linux)")
    ap.add_argument("--verify-reps", type=int, default=3, help="in-process repetitions per prefix, steady state")
    ap.add_argument("--fresh", choices=["sample", "all", "none"], default="sample")
    ap.add_argument("--fresh-reps", type=int, default=3)
    ap.add_argument("--replay-reps", type=int, default=7)
    ap.add_argument("--tamper-all", action="store_true")
    ap.add_argument("--keep", choices=["sample", "all", "none"], default="sample")
    ap.add_argument("--timeout-s", type=float, default=None)
    ap.add_argument("--hash", choices=sorted(BINARIES), default="sha256",
                    help="chain hash: sha256 (the paper's workload) or blake3 (the BLAKE3 compression chain of Flock's tower)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    global BINARY, SYSTEM, RUN_PREFIX
    BINARY = BINARIES[a.hash]
    SYSTEM, RUN_PREFIX = SYSTEMS[a.hash]
    if not os.path.isfile(BINARY):
        ap.error("build the Flock drivers first: baselines/flock/build.sh" if a.hash == "sha256" else
                 "build the BLAKE3 driver first (see results/followup/README.md): %s" % os.path.relpath(BINARY, ART))
    os.makedirs(a.out, exist_ok=False)
    configs = [(n, c) for n in a.n for c in a.cutoff]
    plan = []
    for rep in range(1, a.reps + 1):
        k = (rep - 1) % len(configs)
        plan += [(n, c, rep) for (n, c) in configs[k:] + configs[:k]]
    build = json.loads(C.sh("'%s' replay --n 1 --reps 1" % BINARY) or "{}").get("build")
    manifest = {
        "experiment": ("E1: Flock compiler with complete prefix proofs" if a.hash == "sha256" else
                       "E1 on the BLAKE3 compression chain of Flock's tower"),
        "chain": a.hash,
        "start_utc": C.utc_now(), "args": vars(a), "plan": [{"n": n, "cutoff": c, "rep": r} for (n, c, r) in plan],
        "binary": {"path": os.path.relpath(BINARY, ART), "sha256": C.sha256_file(BINARY), "build_info": build,
                   "rustflags": "-C target-cpu=native (build.sh)", "toolchain": "1.100.1 (build.sh)"},
        "sources_sha256": {s: C.sha256_file(os.path.join(FLOCK, s)) for s in SOURCES},
        "harness_sha256": {f: C.sha256_file(os.path.join(HERE, f)) for f in ["flock_prefix.py", "check_flock_prefix.py", "common.py"]},
        "flock_upstream": C.git_state(os.path.join(FLOCK, "upstream")), "repo": C.git_state(ART),
        "toolchain": C.toolchain(), "machine": C.machine_env(a.cpus),
        "notes": ["Prefix files are verified in full before retention keeps a sample; their sizes and SHA-256 digests "
                  "for every release are in updates.csv.",
                  "kind=measured: every value comes from these processes; derived ratios are computed before rounding "
                  "(verify_over_replay, verify_final_over_replay).",
                  "latency_ms in publications.jsonl is the wait alone (its earlier meaning); release_latency_ms ends after "
                  "the encoding."]}
    C.dump_json(os.path.join(a.out, "manifest.json"), manifest)
    runs, updates, all_ok = [], [], True
    for i, (n, c, rep) in enumerate(plan):
        print("[%d/%d] n=%d cutoff=%s rep=%d" % (i + 1, len(plan), n, c, rep), flush=True)
        row, rows, ok = run_one(a, n, c, rep, i + 1, a.out)
        runs.append(row)
        updates += rows
        all_ok &= ok
        print("   %s checks_ok=%s prover %.2fs final %s B" % (row["status"], ok, row.get("prover_wall_s") or 0,
                                                             row.get("final_prefix_bytes")), flush=True)
        C.write_csv(os.path.join(a.out, "runs.csv"), runs, RUN_COLUMNS)
    C.write_csv(os.path.join(a.out, "updates.csv"), updates, UPDATE_COLUMNS)
    manifest["end_utc"] = C.utc_now()
    manifest["runs"] = [{"run_id": r["run_id"], "status": r["status"], "checks_ok": r["checks_ok"]} for r in runs]
    manifest["all_ok"] = all_ok
    C.dump_json(os.path.join(a.out, "manifest.json"), manifest)
    print(json.dumps({"out": a.out, "runs": len(runs), "all_ok": all_ok}))
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
