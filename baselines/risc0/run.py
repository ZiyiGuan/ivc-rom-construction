#!/usr/bin/env python3
"""One measured run of the RISC Zero hash-chain baseline; writes OUT/record.json.

Usage (on the benchmark machine, always through run.sh, which holds the proving lock):
  ./run.sh --n 1284 --mode every --out results/every-1284
  ./run.sh --n 1284 --mode final --out results/final-1284 --save-all --verify-publications

The prover runs pinned with `taskset -c CPUS`, with
RAYON_NUM_THREADS=THREADS (RISC Zero's CPU prover parallelizes with rayon), inside
`perf stat -x, -e instructions:u,cycles:u` and `/usr/bin/time -v`. The final receipt is then
verified in VERIFY_REPEATS fresh processes (same wrappers), a tampered copy must be rejected
(`r0_verify --negative`), and optionally every saved publication is verified in its own fresh
process. The record's fields include `prover`, `reported`, `verify` and `checks`.
"""
import argparse
import datetime
import hashlib
import json
import os
import platform
import re
import statistics
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
BIN = os.path.join(HERE, "hashchain", "target", "release")
EVENTS = "instructions:u,cycles:u"


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def read(path, default=""):
    try:
        with open(path) as f:
            return f.read()
    except OSError:
        return default


def native_digests(n, batch):
    """Digest after every publication of the schedule (hashlib)."""
    x, out, done = bytes(32), {}, 0
    marks = set(publications(n, batch))
    for i in range(1, n + 1):
        x = hashlib.sha256(x).digest()
        if i in marks:
            out[i] = x.hex()
    return out


def publications(n, batch):
    v = list(range(batch, n + 1, batch))
    if not v or v[-1] != n:
        v.append(n)
    return v


def meminfo():
    m = {}
    for line in read("/proc/meminfo").splitlines():
        k, _, v = line.partition(":")
        try:
            m[k] = int(v.split()[0])
        except (ValueError, IndexError):
            pass
    return m


def snapshot():
    m = meminfo()
    try:
        load = list(os.getloadavg())
    except OSError:
        load = None
    swap = (m.get("SwapTotal", 0) - m.get("SwapFree", 0)) / 1024 if m else None
    return {"utc": utc_now(), "loadavg": load,
            "mem_available_mib": round(m.get("MemAvailable", 0) / 1024, 1) if m else None,
            "swap_used_mib": round(swap, 1) if swap is not None else None}


def tree_rss_kib(root):
    """Resident set of `root` and all its descendants (KiB), from /proc."""
    children, rss = {}, {}
    for d in os.listdir("/proc"):
        if not d.isdigit():
            continue
        st = read("/proc/%s/stat" % d)
        if not st:
            continue
        try:
            ppid = int(st.rsplit(")", 1)[1].split()[1])
        except (IndexError, ValueError):
            continue
        children.setdefault(ppid, []).append(int(d))
        for line in read("/proc/%s/status" % d).splitlines():
            if line.startswith("VmRSS:"):
                rss[int(d)] = int(line.split()[1])
    tot, stack = 0, [root]
    while stack:
        p = stack.pop()
        tot += rss.get(p, 0)
        stack.extend(children.get(p, []))
    return tot


def parse_time_v(text):
    out = {}
    keys = {"User time (seconds)": ("user_s", float), "System time (seconds)": ("sys_s", float),
            "Maximum resident set size (kbytes)": ("maxrss_kib", int),
            "Major (requiring I/O) page faults": ("major_faults", int),
            "Minor (reclaiming a frame) page faults": ("minor_faults", int),
            "Voluntary context switches": ("ctx_voluntary", int),
            "Involuntary context switches": ("ctx_involuntary", int),
            "Exit status": ("exit_status", int),
            "Percent of CPU this job got": ("cpu_percent", lambda s: int(s.rstrip("%")) if s.rstrip("%").isdigit() else None)}
    for line in text.splitlines():
        k, _, v = line.strip().rpartition(": ")
        if k in keys:
            name, conv = keys[k]
            try:
                out[name] = conv(v.strip())
            except ValueError:
                pass
        if "Elapsed (wall clock) time" in line:
            t = line.rsplit(": ", 1)[1].strip().split(":")
            sec = 0.0
            for part in t:
                sec = sec * 60 + float(part)
            out["elapsed_s"] = sec
    if "maxrss_kib" in out:
        out["maxrss_mib"] = round(out["maxrss_kib"] / 1024, 1)
    return out


def parse_perf(text):
    ev, pct = {}, {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        f = line.split(",")
        if len(f) < 3:
            continue
        name = f[2]
        if "/" in name:  # hybrid PMU names such as cpu_core/instructions:u/
            parts = [x for x in name.split("/") if x]
            name = parts[1] if len(parts) > 1 else parts[0]
        if f[0].startswith("<"):
            ev.setdefault(name, None)
            continue
        try:
            ev[name] = (ev.get(name) or 0) + int(float(f[0]))
        except ValueError:
            continue
        if len(f) > 4 and f[4]:
            try:
                pct[name] = min(float(f[4]), pct.get(name, 100.0))
            except ValueError:
                pass
    return {"instructions": ev.get("instructions:u"), "cycles": ev.get("cycles:u"),
            "pct_counted": pct, "multiplexed": any(v < 99.99 for v in pct.values()),
            "source": "perf stat -x, -e " + EVENTS}


def descendants(root):
    """PIDs of root's descendants (not root itself), with their command names, from /proc."""
    children, comm = {}, {}
    for d in os.listdir("/proc"):
        if not d.isdigit():
            continue
        st = read("/proc/%s/stat" % d)
        if not st:
            continue
        try:
            head, tail = st.rsplit(")", 1)
            ppid = int(tail.split()[1])
        except (IndexError, ValueError):
            continue
        children.setdefault(ppid, []).append(int(d))
        comm[int(d)] = head.split("(", 1)[-1]
    out, stack = [], [root]
    while stack:
        q = stack.pop()
        for c in children.get(q, []):
            out.append((c, comm.get(c)))
            stack.append(c)
    return out


def vmrss_kib(pid):
    for line in read("/proc/%d/status" % pid).splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1])
    return None


def timed(rundir, role, cmd, env_add, cpus, sample_s=30.0, counters=True, rss_csv=None,
          rss_interval=2.0, prover_comm="r0_hashchain"):
    """Run cmd pinned to cpus inside perf stat and /usr/bin/time -v; return a process summary.
    With rss_csv, the resident set of the process named prover_comm (and of the whole process
    tree) is written to that CSV every rss_interval seconds."""
    perf_f = os.path.join(rundir, role + ".perf.csv")
    time_f = os.path.join(rundir, role + ".time.txt")
    full = ["taskset", "-c", cpus]
    if counters:
        full += ["perf", "stat", "-x", ",", "-e", EVENTS, "-o", perf_f, "--"]
    full += ["/usr/bin/time", "-v", "-o", time_f] + [str(c) for c in cmd]
    env = dict(os.environ)
    env.update({k: str(v) for k, v in env_add.items()})
    before = snapshot()
    samples, stop = [], threading.Event()
    t0 = time.monotonic()
    start = utc_now()
    with open(os.path.join(rundir, role + ".stdout"), "wb") as so, \
            open(os.path.join(rundir, role + ".stderr"), "wb") as se:
        p = subprocess.Popen(full, env=env, stdin=subprocess.DEVNULL, stdout=so, stderr=se)

        def sampler():
            while not stop.wait(sample_s):
                s = snapshot()
                s["elapsed_s"] = round(time.monotonic() - t0, 1)
                s["tree_rss_mib"] = round(tree_rss_kib(p.pid) / 1024, 1)
                samples.append(s)

        def rss_sampler():
            with open(rss_csv, "w") as f:
                f.write("elapsed_s,prover_rss_mib,tree_rss_mib\n")
                while not stop.wait(rss_interval):
                    el = time.monotonic() - t0
                    pr = None
                    for pid, name in descendants(p.pid):
                        if name == prover_comm:
                            pr = vmrss_kib(pid)
                    tr = tree_rss_kib(p.pid)
                    f.write("%.2f,%s,%.1f\n" % (el, "%.1f" % (pr / 1024) if pr is not None
                                                 else "", tr / 1024))
                    f.flush()
        th = threading.Thread(target=sampler, daemon=True)
        if sample_s > 0:
            th.start()
        th2 = threading.Thread(target=rss_sampler, daemon=True)
        if rss_csv:
            th2.start()
        rc = p.wait()
        wall = time.monotonic() - t0
        stop.set()
        if rss_csv:
            th2.join(timeout=10)
    after = snapshot()
    tv = parse_time_v(read(time_f))
    pf = parse_perf(read(perf_f)) if counters else {}
    loads = [s["loadavg"][0] for s in samples if s.get("loadavg")]
    rss = [s["tree_rss_mib"] for s in samples if s.get("tree_rss_mib") is not None]
    swaps = [s["swap_used_mib"] for s in samples if s.get("swap_used_mib") is not None]
    return {
        "cmd": full, "env_added": {k: str(v) for k, v in env_add.items()},
        "exit_code": rc, "wall_s": round(wall, 4), "time_v_elapsed_s": tv.get("elapsed_s"),
        "user_s": tv.get("user_s"), "sys_s": tv.get("sys_s"),
        "cpu_s": round(tv["user_s"] + tv["sys_s"], 4) if "user_s" in tv and "sys_s" in tv else None,
        "cpu_percent": tv.get("cpu_percent"), "maxrss_mib": tv.get("maxrss_mib"),
        "major_faults": tv.get("major_faults"), "minor_faults": tv.get("minor_faults"),
        "ctx_voluntary": tv.get("ctx_voluntary"), "ctx_involuntary": tv.get("ctx_involuntary"),
        "instructions": pf.get("instructions"), "cycles": pf.get("cycles"),
        "counters_source": pf.get("source"), "counters_multiplexed": pf.get("multiplexed"),
        "counters_pct": pf.get("pct_counted"),
        "start_utc": start, "end_utc": utc_now(),
        "load_before": before["loadavg"], "load_after": after["loadavg"],
        "mem_available_mib_before": before["mem_available_mib"],
        "swap_used_mib_before": before["swap_used_mib"], "swap_used_mib_after": after["swap_used_mib"],
        "load1_during_max": max(loads) if loads else None,
        "load1_during_median": statistics.median(loads) if loads else None,
        "tree_rss_mib_sampled_max": max(rss) if rss else None,
        "swap_used_mib_during_max": max(swaps) if swaps else None,
        "samples": samples,
    }


def machine_env(cpus):
    def sh(c):
        try:
            return subprocess.run(c, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True).stdout.strip()
        except OSError as e:
            return "unavailable: %s" % e
    return {
        "uname": " ".join(platform.uname()),
        "cpu_model": sh("lscpu | sed -n 's/^Model name: *//p'"),
        "nproc": os.cpu_count(),
        "lscpu_e": sh("lscpu -e=CPU,CORE,SOCKET,NODE,ONLINE"),
        "pinned_cpus": cpus,
        "governor": sh("cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || echo n/a"),
        "thp": sh("cat /sys/kernel/mm/transparent_hugepage/enabled 2>/dev/null"),
        "perf_event_paranoid": sh("cat /proc/sys/kernel/perf_event_paranoid"),
        "mem_total_mib": round(meminfo().get("MemTotal", 0) / 1024),
        "dmi": sh("cat /sys/class/dmi/id/sys_vendor /sys/class/dmi/id/product_name 2>/dev/null | tr '\\n' ' '"),
        "perf_version": sh("perf --version"),
        "other_load": sh("ps -eo pid,pcpu,rss,comm --sort=-pcpu | head -6"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--mode", choices=["every", "final", "single"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=100)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--cpus", default="0-3")
    ap.add_argument("--verify-repeats", type=int, default=3)
    ap.add_argument("--save-all", action="store_true", help="save every publication's receipt")
    ap.add_argument("--verify-publications", action="store_true",
                    help="verify every saved publication in its own fresh process")
    ap.add_argument("--label", default="")
    ap.add_argument("--rss-interval", type=float, default=2.0,
                    help="seconds between samples of the prover's resident set (prover.rss.csv)")
    ap.add_argument("--guest", choices=["std", "lean"], default="std",
                    help="guest program (host/src/lib.rs: std = methods/guest, lean = methods/lean)")
    a = ap.parse_args()
    if os.environ.get("RISC0_DEV_MODE"):
        sys.exit("RISC0_DEV_MODE is set; refusing to run")
    if a.verify_publications and not a.save_all:
        sys.exit("--verify-publications needs --save-all")
    if a.mode == "single":
        # One publication of all N hashes (b = N), proven once at the end: not online.
        a.batch = a.n
        a.save_all = False
        a.verify_publications = False
    rundir = os.path.abspath(a.out)
    os.makedirs(rundir, exist_ok=False)
    rec = {"run_id": os.path.basename(rundir), "config": "risc0-%s-%s" % (a.mode, a.guest),
           "system": "risc0", "variant": a.mode, "guest": a.guest, "n": a.n, "batch": a.batch, "threads": a.threads, "cpus": a.cpus,
           "label": a.label, "checks": {}, "status": "running", "start_utc": utc_now(),
           "lock": "run.sh holds the benchmark lock"}
    try:
        rec["build"] = json.loads(read(os.path.join(HERE, "build-info.json"), "{}"))
    except ValueError:
        rec["build"] = {}
    rec["env"] = machine_env(a.cpus)

    def check(name, ok, detail=""):
        rec["checks"][name] = "ok" if ok else ("MISMATCH " + str(detail)).strip()
        return ok

    def dump():
        rec["checks_failed"] = [k for k, v in rec["checks"].items() if v != "ok"]
        tmp = os.path.join(rundir, "record.json.tmp")
        with open(tmp, "w") as f:
            json.dump(rec, f, indent=1)
            f.write("\n")
        os.replace(tmp, os.path.join(rundir, "record.json"))

    rdir = os.path.join(rundir, "receipts")
    env = {"RAYON_NUM_THREADS": a.threads}
    try:
        cmd = [os.path.join(BIN, "r0_hashchain"), a.n, a.batch, a.mode,
               os.path.join(rundir, "run.json"), "--guest", a.guest, "--save-dir", rdir]
        if a.save_all:
            cmd.append("--save-all")
        t = timed(rundir, "prover", cmd, env, a.cpus,
                  rss_csv=os.path.join(rundir, "prover.rss.csv"), rss_interval=a.rss_interval)
        rec["prover"] = t
        if t["exit_code"] != 0:
            raise RuntimeError("prover exit %d (see prover.stderr)" % t["exit_code"])
        out = json.loads(read(os.path.join(rundir, "run.json")))
        pubs, fin = out["publications"], out["final"]
        want = native_digests(a.n, a.batch)
        rep = {
            "risc0_zkvm_version": out["risc0_zkvm_version"], "image_id": out["image_id"],
            "guest": out.get("guest"),
            "mode": out["mode"], "hashfn": out["hashfn"], "dev_mode": out["dev_mode"],
            "receipt_kind_per_publication": out["receipt_kind_per_publication"],
            "rayon_threads": out["rayon_threads"],
            "prove_s": out["prove_ms_total"] / 1000.0, "setup_s": out["setup_ms"] / 1000.0,
            "updates": len(pubs),
            "update_latency_ms": [p["prove_ms"] for p in pubs],
            "publication_bytes": [p["receipt_bytes"] for p in pubs],
            "publication_kinds": [p["kind"] for p in pubs],
            "in_process_verify_ms": [p["verify_ms"] for p in pubs],
            "cycles_total": [p["stats"]["total_cycles"] for p in pubs],
            "cycles_user": [p["stats"]["user_cycles"] for p in pubs],
            "cycles_paging": [p["stats"]["paging_cycles"] for p in pubs],
            "segments": [p["stats"]["segments"] for p in pubs],
            "final_proof_bytes": fin["receipt_bytes"], "final_seal_bytes": fin["seal_bytes"],
            "final_proof_sha256": fin["receipt_sha256"], "final_kind": fin["kind"],
            "digest": fin["digest"], "self_reported_peak_rss_mib": out["peak_rss_mib"],
            "wall_ms_reported": out["wall_ms_total"],
        }
        if a.mode == "single":
            sg = out["single"]
            rep["single"] = sg
            # Sampled resident set per phase (prover process, every rss_interval seconds).
            rows = []
            for line in read(os.path.join(rundir, "prover.rss.csv")).splitlines()[1:]:
                f = line.split(",")
                try:
                    rows.append((float(f[0]), float(f[1]) if f[1] else None, float(f[2])))
                except (ValueError, IndexError):
                    pass
            ends = sg["phase_end_s_since_start"]
            bounds = [("setup", 0.0, ends["setup"]), ("execute", ends["setup"], ends["execute"]),
                      ("segment_proofs", ends["execute"], ends["segment_proofs"]),
                      ("lift_join", ends["segment_proofs"], ends["lift_join"]),
                      ("after_proving", ends["lift_join"], 1e18)]
            ph = {}
            for name, lo, hi in bounds:
                v = [r[1] for r in rows if r[1] is not None and lo <= r[0] < hi]
                ph[name] = {"samples": len(v), "max_rss_mib": max(v) if v else None}
            rep["rss_sampled_by_phase"] = ph
            allv = [r for r in rows if r[1] is not None]
            if allv:
                top = max(allv, key=lambda r: r[1])
                rep["rss_sampled_peak"] = {"elapsed_s": top[0], "rss_mib": top[1],
                                           "phase": next((n for n, lo, hi in bounds
                                                          if lo <= top[0] < hi), None)}
            rep["rss_samples"] = len(rows)
        if a.mode == "final":
            rep["final_compress_s"] = (fin["compress_ms"] or 0) / 1000.0
            rep["batch_prove_ms"] = [p["batch_prove_ms"] for p in pubs]
            rep["composite_receipt_bytes"] = [p.get("composite_receipt_bytes") for p in pubs]
            rep["new_bytes"] = [p.get("new_bytes") for p in pubs]
        lat = rep["update_latency_ms"]
        rep["update_latency_median_ms"] = statistics.median(lat)
        rep["update_latency_max_ms"] = max(lat)
        rec["reported"] = rep
        check("digest", fin["digest"] == want[a.n], fin["digest"])
        check("updates", [p["hashes"] for p in pubs] == publications(a.n, a.batch))
        check("every_publication_digest",
              all(p["digest"] == want[p["hashes"]] for p in pubs))
        check("final_kind_succinct", fin["kind"] == "succinct", fin["kind"])
        if a.mode in ("every", "single"):
            check("every_publication_succinct", all(p["kind"] == "succinct" for p in pubs))
            sizes = sorted(set(p["receipt_bytes"] for p in pubs))
            rep["publication_bytes_distinct"] = sizes
        else:
            check("intermediate_publications_composite",
                  all(p["kind"] == "composite" for p in pubs[:-1]))
        check("dev_mode_off", out["dev_mode"] is False)
        check("rayon_threads", out["rayon_threads"] == a.threads, out["rayon_threads"])
        dump()

        # Fresh-process verification of the final receipt.
        final = fin["file"]
        vs = []
        for i in range(1, a.verify_repeats + 1):
            role = "verify%d" % i
            vt = timed(rundir, role, [os.path.join(BIN, "r0_verify"), final, "--guest", a.guest,
                                      "--n", a.n, "--require-succinct"], env, a.cpus, sample_s=0)
            try:
                d = json.loads(read(os.path.join(rundir, role + ".stdout")))
            except ValueError:
                d = {}
            vs.append({"kind": "fresh process, final succinct receipt",
                       "ok": vt["exit_code"] == 0 and d.get("ok") is True
                       and d.get("digest") == want[a.n] and d.get("n") == a.n,
                       "reported_ms": d.get("verify_ms"), "load_ms": d.get("load_ms"),
                       "process": {k: vt[k] for k in ("wall_s", "cpu_s", "maxrss_mib",
                                                      "instructions", "cycles", "exit_code")}})
        rec["verify"] = vs
        check("fresh_verify", len(vs) > 0 and all(v["ok"] for v in vs))
        # Tampered copies of the final receipt must be rejected.
        vt = timed(rundir, "negative", [os.path.join(BIN, "r0_verify"), final, "--guest", a.guest,
                                        "--n", a.n, "--require-succinct", "--negative"], env, a.cpus,
                   sample_s=0, counters=False)
        try:
            d = json.loads(read(os.path.join(rundir, "negative.stdout")))
            neg = d["negative"]
        except (ValueError, KeyError):
            neg = {}
        rec["negative"] = neg
        check("tampering_rejected", vt["exit_code"] == 0 and neg.get("all_rejected") is True
              and neg.get("original_still_accepted") is True,
              "%d cases" % len(neg.get("cases", [])))
        dump()

        # Every saved publication, each in its own fresh process.
        if a.verify_publications:
            rows = []
            for p in pubs:
                f = p["file"]
                args = [os.path.join(BIN, "r0_verify"), f, "--guest", a.guest, "--n", p["hashes"]]
                if p["kind"] == "succinct":
                    args.append("--require-succinct")
                r = subprocess.run(["taskset", "-c", a.cpus] + [str(x) for x in args],
                                   env=dict(os.environ, RAYON_NUM_THREADS=str(a.threads)),
                                   stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                try:
                    d = json.loads(r.stdout)
                except ValueError:
                    d = {}
                rows.append({"index": p["index"], "hashes": p["hashes"], "kind": d.get("kind"),
                             "ok": r.returncode == 0 and d.get("ok") is True
                             and d.get("digest") == want[p["hashes"]],
                             "verify_ms": d.get("verify_ms"), "receipt_bytes": d.get("receipt_bytes")})
            rec["publications_verified"] = {
                "count": len(rows), "ok": sum(1 for x in rows if x["ok"]),
                "median_verify_ms": statistics.median([x["verify_ms"] for x in rows
                                                       if x["verify_ms"] is not None] or [0]),
                "rows": rows}
            check("fresh_verify_every_publication",
                  len(rows) == len(pubs) and all(x["ok"] for x in rows),
                  "%d of %d ok" % (sum(1 for x in rows if x["ok"]), len(rows)))
        rec["status"] = "ok"
    except Exception as e:  # keep the record
        rec["status"] = "failed"
        rec["error"] = "%s: %s" % (type(e).__name__, e)
    rec["end_utc"] = utc_now()
    dump()
    p = rec.get("prover") or {}
    r = rec.get("reported") or {}
    print(json.dumps({"status": rec["status"], "checks_failed": rec["checks_failed"],
                      "error": rec.get("error"), "wall_s": p.get("wall_s"),
                      "cpu_s": p.get("cpu_s"), "maxrss_mib": p.get("maxrss_mib"),
                      "instructions": p.get("instructions"), "cycles": p.get("cycles"),
                      "prove_s": r.get("prove_s"),
                      "latency_median_ms": r.get("update_latency_median_ms"),
                      "latency_max_ms": r.get("update_latency_max_ms"),
                      "final_bytes": r.get("final_proof_bytes"), "digest": r.get("digest"),
                      "fresh_verify_ms": [v.get("reported_ms") for v in rec.get("verify", [])]},
                     indent=1))
    sys.exit(0 if rec["status"] == "ok" and not rec["checks_failed"] else 1)


if __name__ == "__main__":
    main()
