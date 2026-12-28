#!/usr/bin/env python3
"""Assemble the JSON record of one SP1 run directory written by run.sh; prints it to stdout.

The JSON fields used by the analysis are
prover.{wall_s,cpu_s,instructions,cycles,maxrss_mib}, reported.{prove_s,setup_s,
update_latency_ms,publication_bytes,final_proof_bytes,in_process_verify_ms}, verify[].
Everything here is measured; nothing is projected.
"""
import hashlib
import json
import os
import re
import statistics
import sys


def load(p, default=None):
    try:
        with open(p) as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def read(p):
    try:
        with open(p, errors="replace") as f:
            return f.read()
    except OSError:
        return ""


def schedule(n, batch):
    return list(range(batch, n + 1, batch)) + ([n] if n % batch else [])


def chain(n):
    x, traj = bytes(32), hashlib.sha256()
    for _ in range(n):
        x = hashlib.sha256(x).digest()
        traj.update(x)
    return x.hex(), traj.hexdigest()


GNU_KEYS = {
    "Maximum resident set size (kbytes)": ("gnu_maxrss_kib", int),
    "User time (seconds)": ("gnu_user_s", float),
    "System time (seconds)": ("gnu_sys_s", float),
    "Percent of CPU this job got": ("gnu_cpu_percent", lambda s: int(s.rstrip("%"))),
    "Major (requiring I/O) page faults": ("gnu_major_faults", int),
    "Minor (reclaiming a frame) page faults": ("gnu_minor_faults", int),
    "Voluntary context switches": ("gnu_ctx_voluntary", int),
    "Involuntary context switches": ("gnu_ctx_involuntary", int),
    "Exit status": ("gnu_exit_status", int),
}


def gnu_time(path):
    out = {}
    for line in read(path).splitlines():
        line = line.strip()
        if ":" not in line:
            continue
        if line.startswith("Elapsed (wall clock) time"):
            v = line.rsplit(" ", 1)[-1]
            parts = [float(x) for x in v.split(":")]
            s = 0.0
            for p in parts:
                s = s * 60 + p
            out["gnu_wall_s"] = s
            continue
        k, _, v = line.rpartition(":")
        if k.strip() in GNU_KEYS:
            name, conv = GNU_KEYS[k.strip()]
            try:
                out[name] = conv(v.strip())
            except ValueError:
                pass
    if "gnu_maxrss_kib" in out:
        out["gnu_maxrss_mib"] = round(out["gnu_maxrss_kib"] / 1024, 1)
    return out


def proc_summary(rundir, role):
    t = load(os.path.join(rundir, role + ".timer.json"))
    if not t:
        return None
    keys = ("wall_s", "user_s", "sys_s", "cpu_s", "maxrss_mib", "footprint_mib", "instructions",
            "cycles", "exit_code", "start_utc", "end_utc", "nice")
    s = {k: t.get(k) for k in keys}
    c = t.get("counters") or {}
    s["counters_source"] = c.get("source")
    s["perf_multiplexed"] = c.get("multiplexed")
    samples = t.get("samples") or []
    loads = [x["loadavg"][0] for x in samples if x.get("loadavg")]
    s["load_before"] = (t.get("before") or {}).get("loadavg")
    s["load_after"] = (t.get("after") or {}).get("loadavg")
    s["load1_during_median"] = statistics.median(loads) if loads else None
    s["load1_during_max"] = max(loads) if loads else None
    rss = [x.get("tree_rss_mib") for x in samples if x.get("tree_rss_mib") is not None]
    s["tree_rss_mib_sampled_max"] = max(rss) if rss else None
    s["mem_available_mib_before"] = (t.get("before") or {}).get("mem_available_mib")
    s["swap_used_mib_during_max"] = max([x.get("swap_used_mib") or 0 for x in samples] or [0])
    mhz = [x.get("cpu_mhz_avg") for x in samples if x.get("cpu_mhz_avg")]
    s["cpu_mhz_avg_during_median"] = statistics.median(mhz) if mhz else None
    s["samples"] = len(samples)
    s.update(gnu_time(os.path.join(rundir, role + ".time.txt")))
    return s


def stdout_json(rundir, role):
    txt = read(os.path.join(rundir, role + ".stdout")).strip()
    for line in reversed(txt.splitlines()):
        try:
            return json.loads(line)
        except ValueError:
            continue
    return None


CORE_SPANS = ("core setup and prove", "core prove with pk")


def rss_analysis(rundir, out):
    """Peaks of rss.csv (tools/rss_sampler.py, every 2 s) and, in mode once, the phase of the
    peak, mapped through the SP1 span intervals that the prover recorded (out/run.json)."""
    rows = []
    for line in read(os.path.join(rundir, "rss.csv")).splitlines()[1:]:
        f = line.split(",")
        try:
            rows.append({"t_s": float(f[0]), "unix_s": float(f[1]), "main": float(f[2]),
                         "hwm": float(f[3]), "tree": float(f[4]), "procs": int(f[5])})
        except (ValueError, IndexError):
            continue
    if not rows:
        return None
    once = (out or {}).get("once") or {}
    p0, p1 = once.get("prove_start_unix"), once.get("prove_end_unix")
    ivs = once.get("intervals_unix") or []
    core_end = max([b for n, a, b in ivs if n in CORE_SPANS] or [None]) if ivs else None

    def phase(u):
        if p0 is None:
            return None
        if u < p0:
            return "before the prove call (client initialisation, setup, execution report)"
        if u > p1:
            return "after the prove call (serialization, in-process verification)"
        if core_end is not None and u <= core_end:
            return "core proving (execution and core shard proofs; normalize proofs of finished shards may overlap)"
        return "compression (after the last core shard proof: remaining normalize proofs and the reduce tree)"

    def active(u):
        c = {}
        for n, a, b in ivs:
            if a <= u <= b and n != "reduce":
                c[n] = c.get(n, 0) + 1
        return c

    pk = max(rows, key=lambda r: r["tree"])
    pm = max(rows, key=lambda r: r["main"])
    # The true peak of the prover process (VmHWM, as /usr/bin/time reports it) falls between the
    # last sample before VmHWM reached its final value and the first sample at that value.
    hwm_final = max(r["hwm"] for r in rows)
    i = next(k for k, r in enumerate(rows) if r["hwm"] >= hwm_final)
    lo, hi = (rows[i - 1] if i > 0 else rows[i]), rows[i]
    hwm_window = {"vmhwm_mib": hwm_final, "reached_between_t_s": [lo["t_s"], hi["t_s"]],
                  "phase_at_window_start": phase(lo["unix_s"]), "phase_at_window_end": phase(hi["unix_s"]),
                  "active_spans_window_start": active(lo["unix_s"]) if ivs else None,
                  "active_spans_window_end": active(hi["unix_s"]) if ivs else None}
    by_phase = {}
    for r in rows:
        ph = phase(r["unix_s"])
        if ph is not None:
            by_phase[ph] = max(by_phase.get(ph, 0.0), r["tree"])
    return {
        "csv": "rss.csv", "interval_s": 2, "samples": len(rows),
        "peak_tree_rss_mib": pk["tree"], "peak_tree_t_s": pk["t_s"],
        "peak_main_rss_mib": pm["main"], "main_vmhwm_last_mib": rows[-1]["hwm"],
        "peak_phase": phase(pk["unix_s"]), "active_spans_at_peak": active(pk["unix_s"]) if ivs else None,
        "max_tree_rss_by_phase_mib": by_phase or None,
        "true_peak_window": hwm_window,
        "memguard": load(os.path.join(rundir, "memguard.json")),
    }


def machine():
    def r(p):
        return read(p).strip() or None
    lscpu = read("/proc/cpuinfo")
    m = re.search(r"model name\s*:\s*(.+)", lscpu)
    mem = re.search(r"MemTotal:\s*(\d+)", read("/proc/meminfo"))
    return {
        "cpu_model": m.group(1) if m else None,
        "logical_cpus": os.cpu_count(),
        "mem_total_gib": round(int(mem.group(1)) / 2 ** 20, 1) if mem else None,
        "kernel": os.uname().release,
        "dmi_product": r("/sys/devices/virtual/dmi/id/product_name"),
        "dmi_vendor": r("/sys/devices/virtual/dmi/id/sys_vendor"),
        "governor": r("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"),
        "smt": r("/sys/devices/system/cpu/smt/active"),
        "perf_event_paranoid": r("/proc/sys/kernel/perf_event_paranoid"),
        "thp": r("/sys/kernel/mm/transparent_hugepage/enabled"),
    }


def main():
    rundir = os.path.abspath(sys.argv[1])
    kitdir = os.path.dirname(os.path.dirname(rundir))
    args = load(os.path.join(rundir, "run-args.json"), {})
    out = load(os.path.join(rundir, "out", "run.json"))
    build = load(os.path.join(kitdir, "build-info-%s.json" % args.get("build", "default")), {})
    mode, n, batch = args.get("mode"), int(args.get("n", 0)), int(args.get("batch", 100))
    rec = {
        "run_id": os.path.basename(rundir), "system": "sp1",
        "config": "sp1-%s" % mode + ("" if args.get("build", "default") == "default" else "-" + args["build"]),
        "build": args.get("build", "default"), "rustflags": build.get("rustflags"),
        "variant": mode, "n": n, "batch": batch, "threads": args.get("threads"),
        "taskset": args.get("taskset"), "label": args.get("label"), "platform": "linux-x86_64",
        "lock_asked_utc": args.get("lock_asked_utc"), "lock_acquired_utc": args.get("lock_acquired_utc"),
        "checks": {}, "status": "failed",
    }
    rec["sp1"] = {
        "sdk": (out or {}).get("sp1_sdk"), "circuit_version": (out or {}).get("sp1_circuit_version"),
        "cargo_prove": build.get("cargo_prove"), "guest_toolchain": build.get("guest_rustc"),
        "host_rustc": build.get("host_rustc"),
        "proof_mode": "compressed (SP1ProofMode::Compressed) for every publication",
        "prover": "sp1-sdk CpuProver (ProverClient::builder().cpu()), default features, CPU only",
        "security_settings": "SP1 defaults (no SP1_* override); core and recursion: log_blowup 2, "
                             "124 queries, 16 PoW bits (SP1_TARGET_BITS_OF_SECURITY = 100)",
        "sha2": "guest sha2 0.10.9 patched: sp1-patches/RustCrypto-hashes tag patch-sha2-0.10.9-sp1-6.10.0",
    }
    rec["binaries"] = [build.get("binary")] if build.get("binary") else []
    rec["elfs"] = build.get("elfs")
    rec["machine"] = machine()
    rec["prover"] = proc_summary(rundir, "prover")
    rec["memory"] = rss_analysis(rundir, out)
    exp_digest, exp_chain = chain(n)
    if out:
        pubs = out["publications"]
        r = {
            "prove_s": out["prove_ms_total"] / 1000.0,
            "setup_s": (out["client_init_ms"] + sum(out["setup_ms"].values())) / 1000.0,
            "client_init_s": out["client_init_ms"] / 1000.0,
            "program_setup_ms": out["setup_ms"],
            "updates": len(pubs),
            "update_latency_ms": out["update_latency_ms"],
            "batch_prove_ms": [p["prove_ms"] for p in pubs],
            "publication_bytes": [p["proof_bytes"] for p in pubs],
            "publication_proof_only_bytes": [p["proof_only_bytes"] for p in pubs],
            "in_process_verify_ms": [p["verify_ms"] for p in pubs],
            "rss_mib_after_publication": [p.get("rss_mib") for p in pubs],
            "final_proof_bytes": out["final"]["bytes"],
            "final_proof_sha256": out["final"]["sha256"],
            "final_program": out["final"]["program"],
            "digest": out["digest"],
            "chain_hash": out["chain_hash"],
            "workers": out["workers"],
            "self_reported_peak_rss_mib": out.get("peak_rss_mib"),
            "wall_ms_in_process": out.get("wall_ms_in_process"),
            "vk": out.get("vk"), "elf": out.get("elf"),
            "executions": [{"publication": p["publication"], **p["execution"]}
                           for p in pubs if p.get("execution")],
        }
        if mode == "once":
            o = out.get("once") or {}
            r["once"] = {"core_shards": o.get("core_shards"), "split": o.get("split"),
                         "spans": o.get("spans"), "online": False,
                         "publication_content": out.get("publication_content")}
        if mode == "final":
            a = out["aggregation"]
            r["aggregation"] = {k: a.get(k) for k in ("aggregation_of", "prove_ms", "proof_bytes",
                                                     "proof_only_bytes", "verify_ms", "execution")}
            r["publication_content"] = out.get("publication_content")
            # The final publication is the aggregation proof; earlier ones are batch proofs.
            r["publication_bytes"] = r["publication_bytes"][:-1] + [a["proof_bytes"]]
        rec["reported"] = r
        rec["checks"]["digest"] = "ok" if out["digest"] == exp_digest else "FAILED: " + out["digest"]
        rec["checks"]["chain_hash"] = "ok" if out["chain_hash"] == exp_chain else "FAILED"
        rec["checks"]["updates"] = "ok" if [p["hashes"] for p in pubs] == schedule(n, batch) else "FAILED"
        sizes = sorted(set(r["publication_proof_only_bytes"]))
        rec["checks"]["publication_sizes_recorded"] = "ok"
        r["publication_proof_only_bytes_range"] = [sizes[0], sizes[-1]] if sizes else None
    else:
        rec["checks"]["prover"] = "FAILED: no out/run.json (prover exit %s)" % (
            (rec["prover"] or {}).get("exit_code"))
    vs = []
    for i in (1, 2, 3):
        d = stdout_json(rundir, "verify%d" % i) or {}
        p = proc_summary(rundir, "verify%d" % i)
        ok = bool(p) and p.get("exit_code") == 0 and d.get("verified") is True and \
            d.get("digest") == exp_digest and d.get("n") == n
        vs.append({"kind": "fresh process, final proof", "ok": ok, "reported_ms": d.get("verify_ms"),
                   "decode_ms": d.get("decode_ms"), "client_init_ms": d.get("client_init_ms"),
                   "bytes": d.get("bytes"), "process": p})
    rec["verify"] = vs
    rec["checks"]["fresh_verify"] = "ok" if vs and all(v["ok"] for v in vs) else "FAILED"
    d = stdout_json(rundir, "verifydir") or {}
    p = proc_summary(rundir, "verifydir")
    rows = d.get("verified") or []
    ok = bool(p) and p.get("exit_code") == 0 and d.get("all_ok") is True and \
        [x["hashes"] for x in rows] == schedule(n, batch)
    rec["verify_all_publications"] = {
        "ok": ok, "count": len(rows), "check": d.get("check"),
        "verify_ms_median": statistics.median([x["verify_ms"] for x in rows]) if rows else None,
        "verify_ms_max": max([x["verify_ms"] for x in rows]) if rows else None,
        "process": p}
    rec["checks"]["fresh_verify_every_publication"] = "ok" if ok else "FAILED"
    d = stdout_json(rundir, "negative") or {}
    neg = d.get("negative")
    rec["negative"] = neg
    rec["negative_process"] = proc_summary(rundir, "negative")
    rec["checks"]["tampering_rejected"] = "ok" if neg and neg.get("all_rejected") is True else "FAILED"
    rec["checks_failed"] = [k for k, v in rec["checks"].items() if v != "ok"]
    rec["status"] = "ok" if out and not rec["checks_failed"] else "failed"
    pr = rec["prover"] or {}
    rec["start_utc"], rec["end_utc"] = pr.get("start_utc"), pr.get("end_utc")
    json.dump(rec, sys.stdout, indent=1)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
