#!/usr/bin/env python3
"""Our IVC prover at the paper's cadence on a benchmark host, cached and low-memory, measured like
the Flock prefix runs.

    taskset -c 4-7 python3 -I results/followup/ours_ivc.py --n 16384 65536 --reps 3 \\
        --out results/followup/runs/ours-ivc-YYYYMMDD

For each length, prover (cached, low-memory) and repetition, in rotated order:

1. Prover. background_sha256 N --profile P [--low-memory], with a publication after every 100 hashes
   and at the end, in its own process under common.timed (pinned to --cpus with four Rayon workers,
   perf stat, /usr/bin/time -v and sampled VmRSS: the same wrapper as the Flock prefix runs).
   IVC17_SAVE_CERTIFICATE keeps the final proof.
2. Checks. scripts/run.py's check_run, unchanged: the state, spans, replay and size of every
   publication against an independent hashlib trace and the schedule; the final proof, the digest
   of all publications and the other fields of checks/expected.json.
3. Fresh verification. The final proof, --verify-reps times, each in a new process.

Across runs it checks that every repetition and both provers released the same bytes: equal
publications_sha256 (SHA-256 of all publications in order, computed by the prover) and equal
final proofs. prover_s is the prover process's wall time minus its in-process verification, as
in scripts/run.py. Results: manifest.json, runs.csv, checks.json and per run the raw stdout,
stderr, time and perf output, prover.json and final.bin.

--no-reference also runs lengths that have no stored values in checks/expected.json (2^20 for the
capped profiles). For such a length the first run supplies the stored fields, in memory only
(expected.json is not changed). check_run's independent checks still run in full: the state, spans,
replay and size of every publication against hashlib and the schedule, and the final proof's length,
endpoint and digest against the file. Every later run at that length is compared with the first.
manifest.json and checks.json record the provisional values, so runs on other hosts can be compared.
"""
import argparse
import importlib.util
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ART = os.path.dirname(os.path.dirname(HERE))
BINARY = os.path.join(ART, "prover", "hashchain", "target", "release", "background_sha256")
DEFAULT_PROFILE = "native-paired-bcgm-g20-cap8192"

_spec = importlib.util.spec_from_file_location("ivc_run", os.path.join(ART, "scripts", "run.py"))
RUN = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(RUN)

RUN_COLUMNS = [
    "run_id", "system", "prover", "profile", "n", "rep", "order", "status", "checks_ok", "check_error",
    "wall_s", "self_verify_s", "prover_s", "cpu_s", "user_s", "sys_s", "maxrss_mib", "rss_sampled_max_mib",
    "instructions", "cycles", "setup_ms", "native_ms", "prove_ms", "longest_update_ms", "updates",
    "final_bytes", "publication_bytes_sum", "publication_bytes_max", "peak_heap_bytes", "setup_heap_bytes",
    "verify_ms_median", "verify_ms_min", "verify_ms_max", "verify_wall_s_median", "verify_maxrss_mib",
    "presentation_sha256", "publications_sha256", "final_sha256", "workers", "start_utc", "end_utc",
]


# The fields of a checks/expected.json entry; with --no-reference the first run of a length without one supplies them.
REFERENCE_FIELDS = ("public_bytes", "negative_checks", "updates", "presentation_sha256", "publications_sha256")
PROVISIONAL = {}


def short(profile):
    return profile.replace("native-paired-bcgm-g20", "g20").replace("native-", "")


def run_one(a, n, low_memory, rep, order):
    prover = "low-memory" if low_memory else "cached"
    rid = "ours-%s-%s-n%d-r%d" % ("lowmem" if low_memory else "cached", short(a.profile), n, rep)
    rd = os.path.join(a.out, rid)
    os.makedirs(rd)
    final = os.path.join(rd, "final.bin")
    cmd = [a.binary, str(n), "--profile", a.profile] + (["--low-memory"] if low_memory else [])
    env = {"IVC17_SAVE_CERTIFICATE": final, "RAYON_NUM_THREADS": str(a.threads)}
    row = {"run_id": rid, "system": "ours", "prover": prover, "profile": a.profile, "n": n, "rep": rep,
           "order": order, "status": "failed", "checks_ok": False}
    m = C.timed(rd, "prove", cmd, env_add=env, cpus=a.cpus)
    rec = {"run_id": rid, "prove_process": m}
    row.update({k: m.get(k) for k in ["wall_s", "cpu_s", "user_s", "sys_s", "maxrss_mib", "rss_sampled_max_mib",
                                      "instructions", "cycles", "start_utc", "end_utc"]})
    if m["exit_code"] != 0 or m.get("killed"):
        row["check_error"] = "prover exit %s %s: %s" % (m["exit_code"], m.get("killed") or "",
                                                       C.read(os.path.join(rd, "prove.stderr"))[-600:])
        C.dump_json(os.path.join(rd, "record.json"), rec)
        return row
    data = json.loads(C.read(os.path.join(rd, "prove.stdout")))
    C.dump_json(os.path.join(rd, "prover.json"), data)
    steps = data["steps"]
    self_verify_s = sum(s["verify_ms"] for s in steps) / 1000
    sizes = [s["public_bytes"] for s in steps]
    row.update({
        "self_verify_s": round(self_verify_s, 4), "prover_s": round(m["wall_s"] - self_verify_s, 4),
        "setup_ms": data.get("setup_ms"), "native_ms": data.get("native_ms"), "prove_ms": data.get("prove_ms"),
        "longest_update_ms": max(s["prove_ms"] for s in steps), "updates": data.get("updates"),
        "final_bytes": data.get("public_bytes"), "publication_bytes_sum": sum(sizes),
        "publication_bytes_max": max(sizes), "peak_heap_bytes": data.get("peak_heap_bytes"),
        "setup_heap_bytes": data.get("setup_heap_bytes"), "presentation_sha256": data.get("presentation_sha256"),
        "publications_sha256": data.get("publications_sha256"), "workers": data.get("workers"),
        "final_sha256": C.sha256_file(final) if os.path.exists(final) else None,
    })
    stored = RUN.EXPECTED[a.profile]
    if a.no_reference and str(n) not in stored:
        # No stored values for this length (--no-reference): this first run supplies them, in memory only.
        stored[str(n)] = dict({k: data.get(k) for k in REFERENCE_FIELDS}, publication_bytes_sum=sum(sizes))
        PROVISIONAL[str(n)] = dict(stored[str(n)], from_run=rid)
        rec["provisional_reference"] = PROVISIONAL[str(n)]
    try:
        RUN.check_run(data, RUN.Path(final), a.profile, n, low_memory, False, None, RUN.BATCH)
        checks_ok, err = True, None
    except Exception as e:  # noqa: BLE001 (recorded, and the run is marked failed)
        checks_ok, err = False, "%s: %s" % (type(e).__name__, e)
    times, walls, rss, vrecs = [], [], [], []
    for i in range(a.verify_reps):
        v = C.timed(rd, "verify-%d" % (i + 1), [a.binary, str(n), "--profile", a.profile, final],
                    env_add={"RAYON_NUM_THREADS": str(a.threads)}, cpus=a.cpus)
        vrecs.append(v)
        out = C.read(os.path.join(rd, "verify-%d.stdout" % (i + 1))).strip()
        if v["exit_code"] != 0 or "Verified" not in out:
            checks_ok, err = False, (err or "") + " verifier %d exit %s" % (i + 1, v["exit_code"])
            continue
        times.append(float(out.split(" in ")[-1].split()[0]))
        walls.append(v["wall_s"])
        rss.append(v.get("maxrss_mib") or 0)
    rec["verify_processes"] = vrecs
    rec["verify_ms"] = times
    if times:
        row.update({"verify_ms_median": statistics.median(times), "verify_ms_min": min(times),
                    "verify_ms_max": max(times), "verify_wall_s_median": statistics.median(walls),
                    "verify_maxrss_mib": max(rss)})
    row.update({"status": "done", "checks_ok": checks_ok, "check_error": err})
    rec["row"] = row
    C.dump_json(os.path.join(rd, "record.json"), rec)
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, nargs="+", default=[16384])
    ap.add_argument("--profile", default=DEFAULT_PROFILE, choices=list(RUN.EXPECTED))
    ap.add_argument("--provers", nargs="+", choices=["cached", "low-memory"], default=["cached", "low-memory"])
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--verify-reps", type=int, default=3)
    ap.add_argument("--cpus", default="0-3")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--binary", default=BINARY)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-reference", action="store_true",
                    help="also run lengths without stored values in checks/expected.json (see above)")
    a = ap.parse_args()
    unreferenced = sorted({n for n in a.n if str(n) not in RUN.EXPECTED[a.profile]})
    if unreferenced and not a.no_reference:
        ap.error("%s supports %s (--no-reference runs other lengths)" % (a.profile, ", ".join(RUN.EXPECTED[a.profile])))
    if not os.path.isfile(a.binary):
        ap.error("build background_sha256 first (cargo build --release --features hw-sha,heap in prover/hashchain)")
    a.binary = os.path.abspath(a.binary)
    a.out = os.path.abspath(a.out)
    # The prover reads IVC17_* settings from its environment; only the ones set here may reach it.
    for k in [k for k in os.environ if k.startswith("IVC17_")]:
        del os.environ[k]
    os.makedirs(a.out, exist_ok=False)
    configs = [(n, p == "low-memory") for n in a.n for p in a.provers]
    plan = []
    for rep in range(1, a.reps + 1):
        k = (rep - 1) % len(configs)
        plan += [(n, lm, rep) for (n, lm) in configs[k:] + configs[:k]]
    manifest = {
        "experiment": "Our IVC prover, publication every 100 hashes",
        "start_utc": C.utc_now(), "args": vars(a),
        "plan": [{"n": n, "prover": "low-memory" if lm else "cached", "rep": r} for (n, lm, r) in plan],
        "binary": {"path": os.path.relpath(a.binary, ART), "sha256": C.sha256_file(a.binary),
                   "features": "hw-sha,heap (the x86 build of the archived runs)"},
        "harness_sha256": {f: C.sha256_file(os.path.join(HERE, f)) for f in ["ours_ivc.py", "common.py"]},
        "checks_sha256": {f: C.sha256_file(os.path.join(ART, f)) for f in ["scripts/run.py", "checks/expected.json"]},
        "toolchain": C.toolchain(), "machine": C.machine_env(a.cpus),
        "notes": ["prover_s = prover process wall time minus its in-process verification of every publication "
                  "(scripts/run.py's definition); wall_s includes it.",
                  "maxrss_mib is GNU time's maximum resident set of the prover process; rss_sampled_max_mib samples "
                  "VmRSS once a second.",
                  "verify_ms_* is the verifier's own timing of the final proof in fresh processes, setup excluded; "
                  "verify_wall_s_median is the whole process."],
        "reference": {str(n): ("provisional: the first run here (no stored value in checks/expected.json)"
                               if n in unreferenced else "checks/expected.json") for n in a.n}}
    C.dump_json(os.path.join(a.out, "manifest.json"), manifest)
    rows = []
    for i, (n, lm, rep) in enumerate(plan):
        print("[%d/%d] n=%d %s rep=%d" % (i + 1, len(plan), n, "low-memory" if lm else "cached", rep), flush=True)
        row = run_one(a, n, lm, rep, i + 1)
        rows.append(row)
        print("   %s checks_ok=%s prover_s %s maxrss %s MiB verify %s ms %s" % (
            row["status"], row["checks_ok"], row.get("prover_s"), row.get("maxrss_mib"), row.get("verify_ms_median"),
            row.get("check_error") or ""), flush=True)
        C.write_csv(os.path.join(a.out, "runs.csv"), rows, RUN_COLUMNS)
    # Same bytes in every repetition and from both provers.
    same = {}
    for n in a.n:
        sel = [r for r in rows if r["n"] == n and r["status"] == "done"]
        keys = {(r["publications_sha256"], r["presentation_sha256"], r["final_sha256"]) for r in sel}
        same[str(n)] = {"runs": len(sel), "distinct": len(keys), "ok": len(keys) == 1 and len(sel) > 0,
                        "provers": sorted({r["prover"] for r in sel})}
    all_ok = all(r["checks_ok"] for r in rows) and all(v["ok"] for v in same.values())
    C.dump_json(os.path.join(a.out, "checks.json"), {"same_bytes": same, "runs": {
        r["run_id"]: {"checks_ok": r["checks_ok"], "error": r.get("check_error")} for r in rows}, "all_ok": all_ok,
        "provisional_reference": PROVISIONAL})
    manifest.update(end_utc=C.utc_now(), all_ok=all_ok, same_bytes=same, provisional_reference=PROVISIONAL)
    C.dump_json(os.path.join(a.out, "manifest.json"), manifest)
    for n in a.n:
        for p in a.provers:
            sel = [r for r in rows if r["n"] == n and r["prover"] == p and r["checks_ok"]]
            if sel:
                print("n=%d %-10s runs=%d prover_s median %.2f maxrss median %.1f MiB verify median %.2f ms" % (
                    n, p, len(sel), statistics.median(r["prover_s"] for r in sel),
                    statistics.median(r["maxrss_mib"] or 0 for r in sel),
                    statistics.median(r["verify_ms_median"] for r in sel)), flush=True)
    print(json.dumps({"out": a.out, "runs": len(rows), "all_ok": all_ok, "same_bytes": same}))
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
