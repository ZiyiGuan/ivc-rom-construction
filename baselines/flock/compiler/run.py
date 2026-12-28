#!/usr/bin/env python3
"""Measured runs of the Flock SHA-256 hash-chain baseline (writes OUT/record.json).

For the paper we used
  taskset -c 4-7 python3 -I run.py MODE --n N --out DIR [...]
to keep the sampling threads off the measured cores. Run one benchmark at a time.

MODE:
  single  one proof of the whole chain h_N = SHA-256^N(0^32), then fresh-process
          verification (--verify-procs times), optionally the tamper tests
  naive   a proof of the whole prefix after every publication (every --every hashes)
  binary  the paper's binary schedule: every aligned interval of 2^k publications (k>=1)
          proved once from its stored boundary state, sequentially (--min-hashes M: skip intervals
          of fewer than M hashes, which the verifier recomputes)
  incremental  the same schedule run as IVC: a background worker proves the intervals earliest
          deadline first while the chain advances; publication t is released once every interval
          due by t (end + L/2 publications) is proved; measured latency per publication

The prover runs as
  taskset -c CPUS perf stat -x, -e instructions:u,cycles:u -o F -- /usr/bin/time -v -o F
      env RAYON_NUM_THREADS=THREADS PCS_TRACE=1 flock-chain ...
and its VmRSS (/proc/PID/status) is sampled every --rss-interval seconds.
"""
import argparse
import datetime
import glob
import hashlib
import json
import os
import platform
import re
import signal
import statistics
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
EVENTS = "instructions:u,cycles:u"
RSS_KILL_MIB = None   # --rss-kill-gib: SIGKILL the prover if its VmRSS exceeds this
TIMEOUT_S = None      # --timeout-s: SIGKILL the prover after this many seconds


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def read(path, default=""):
    try:
        with open(path) as f:
            return f.read()
    except OSError:
        return default


def hashlib_chain(h_start_hex, n):
    h = bytes.fromhex(h_start_hex)
    for _ in range(n):
        h = hashlib.sha256(h).digest()
    return h.hex()


def meminfo():
    m = {}
    for line in read("/proc/meminfo").splitlines():
        k, _, v = line.partition(":")
        try:
            m[k] = int(v.split()[0])
        except (ValueError, IndexError):
            pass
    return m


def parse_time_v(text):
    out = {}
    keys = {"User time (seconds)": ("user_s", float), "System time (seconds)": ("sys_s", float),
            "Maximum resident set size (kbytes)": ("maxrss_kib", int),
            "Major (requiring I/O) page faults": ("major_faults", int),
            "Minor (reclaiming a frame) page faults": ("minor_faults", int),
            "Voluntary context switches": ("ctx_voluntary", int),
            "Involuntary context switches": ("ctx_involuntary", int),
            "Exit status": ("exit_status", int)}
    for line in text.splitlines():
        k, _, v = line.strip().rpartition(": ")
        if k in keys:
            name, conv = keys[k]
            try:
                out[name] = conv(v.strip())
            except ValueError:
                pass
        if "Percent of CPU this job got" in line:
            v = line.rsplit(": ", 1)[1].strip().rstrip("%")
            out["cpu_percent"] = int(v) if v.isdigit() else None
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
    ev = {}
    pct = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        f = line.split(",")
        if len(f) < 3:
            continue
        name = f[2]
        if f[0].startswith("<"):
            ev.setdefault(name, None)
            continue
        try:
            ev[name] = int(float(f[0]))
        except ValueError:
            continue
        if len(f) > 4 and f[4]:
            try:
                pct[name] = float(f[4])
            except ValueError:
                pass
    return {"instructions": ev.get("instructions:u"), "cycles": ev.get("cycles:u"), "pct_counted": pct,
            "source": "perf stat -x, -e " + EVENTS}


def descendants(root):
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


def timed(rundir, role, cmd, env_add, cpus, rss_interval=2.0, counters=True):
    """Run cmd (pinned to cpus unless cpus is None) inside perf stat and /usr/bin/time -v."""
    perf_f = os.path.join(rundir, role + ".perf.csv")
    time_f = os.path.join(rundir, role + ".time.txt")
    rss_f = os.path.join(rundir, role + ".rss.csv")
    # The runner itself is pinned to 4-7 and children inherit that affinity, so
    # "no taskset" (cpus=None) must explicitly widen the mask to every CPU.
    full = ["taskset", "-c", cpus if cpus else "0-%d" % (os.cpu_count() - 1)]
    if counters:
        full += ["perf", "stat", "-x", ",", "-e", EVENTS, "-o", perf_f, "--"]
    full += ["/usr/bin/time", "-v", "-o", time_f, "env"]
    full += ["%s=%s" % (k, v) for k, v in env_add.items()]
    full += [str(c) for c in cmd]
    stop = threading.Event()
    t0 = time.monotonic()
    start = utc_now()
    mem_before = meminfo().get("MemAvailable", 0) / 1024
    load_before = os.getloadavg()
    peak = {"rss": 0.0, "n": 0, "killed": None}
    with open(os.path.join(rundir, role + ".stdout"), "wb") as so, \
            open(os.path.join(rundir, role + ".stderr"), "wb") as se:
        p = subprocess.Popen(full, stdin=subprocess.DEVNULL, stdout=so, stderr=se)

        def rss_sampler():
            with open(rss_f, "w") as f:
                f.write("elapsed_s,prover_vmrss_mib\n")
                while not stop.wait(rss_interval):
                    pr, prid = None, None
                    for pid, name in descendants(p.pid):
                        if name and name.startswith("flock-chain"):
                            pr, prid = vmrss_kib(pid), pid
                    if pr is not None:
                        mib = pr / 1024
                        peak["rss"] = max(peak["rss"], mib)
                        peak["n"] += 1
                        f.write("%.2f,%.1f\n" % (time.monotonic() - t0, mib))
                        f.flush()
                        why = None
                        if RSS_KILL_MIB and mib > RSS_KILL_MIB:
                            why = "rss %.0f MiB > limit %.0f MiB" % (mib, RSS_KILL_MIB)
                        elif TIMEOUT_S and time.monotonic() - t0 > TIMEOUT_S:
                            why = "wall %.0f s > timeout %.0f s" % (time.monotonic() - t0, TIMEOUT_S)
                        if why and prid:
                            peak["killed"] = why
                            try:
                                os.kill(prid, signal.SIGKILL)
                            except OSError:
                                pass
        th = threading.Thread(target=rss_sampler, daemon=True)
        th.start()
        rc = p.wait()
        wall = time.monotonic() - t0
        stop.set()
        th.join(timeout=10)
    tv = parse_time_v(read(time_f))
    pf = parse_perf(read(perf_f)) if counters else {}
    return {
        "cmd": full, "exit_code": rc, "wall_s": round(wall, 4), "time_v_elapsed_s": tv.get("elapsed_s"),
        "user_s": tv.get("user_s"), "sys_s": tv.get("sys_s"),
        "cpu_s": round(tv["user_s"] + tv["sys_s"], 3) if "user_s" in tv and "sys_s" in tv else None,
        "cpu_percent": tv.get("cpu_percent"), "maxrss_mib": tv.get("maxrss_mib"),
        "major_faults": tv.get("major_faults"), "minor_faults": tv.get("minor_faults"),
        "instructions": pf.get("instructions"), "cycles": pf.get("cycles"),
        "counters_pct": pf.get("pct_counted"),
        "rss_csv": os.path.basename(rss_f), "rss_interval_s": rss_interval,
        "rss_samples": peak["n"], "rss_sampled_max_mib": round(peak["rss"], 1) if peak["n"] else None,
        "killed": peak["killed"],
        "start_utc": start, "end_utc": utc_now(), "load1_before": load_before[0],
        "mem_available_mib_before": round(mem_before),
    }


def trace_phases(stderr_text):
    """Per-proof phase lines printed by Flock's union prover under PCS_TRACE=1."""
    proofs, cur = [], None
    for line in stderr_text.splitlines():
        m = re.search(r"\[prove_union\] (.*?):\s+([0-9.]+) ms", line)
        if not m:
            continue
        name = m.group(1).strip()
        if name.startswith("witgen"):
            cur = {}
            proofs.append(cur)
        if cur is not None:
            key = re.sub(r"\s*\(.*$", "", name)
            cur[key] = cur.get(key, 0.0) + float(m.group(2))
    return proofs


def machine_env(cpus):
    def sh(c):
        return subprocess.run(c, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True).stdout.strip()
    return {
        "uname": " ".join(platform.uname()), "cpu_model": sh("lscpu | sed -n 's/^Model name: *//p'"),
        "nproc": os.cpu_count(), "pinned_cpus": cpus,
        "thp": sh("cat /sys/kernel/mm/transparent_hugepage/enabled 2>/dev/null"),
        "mem_total_mib": round(meminfo().get("MemTotal", 0) / 1024),
        "perf_version": sh("perf --version"),
        "other_load": sh("ps -eo pid,pcpu,rss,comm --sort=-pcpu | head -5"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["single", "naive", "binary", "incremental", "setup"])
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--cpus", default="0-3", help="'none' = no taskset")
    ap.add_argument("--every", type=int, default=100)
    ap.add_argument("--min-hashes", type=int, default=0, help="cutoff for binary/incremental: never prove shorter intervals")
    ap.add_argument("--opt", action="store_true")
    ap.add_argument("--verify-procs", type=int, default=3)
    ap.add_argument("--tamper", action="store_true")
    ap.add_argument("--rss-interval", type=float, default=2.0)
    ap.add_argument("--label", default="")
    ap.add_argument("--rss-kill-gib", type=float, default=None, help="kill the prover above this VmRSS")
    ap.add_argument("--timeout-s", type=float, default=None, help="kill the prover after this wall time")
    ap.add_argument("--hwm-reset", default="1", choices=["0", "1"],
                    help="0: never reset VmHWM, so /usr/bin/time's max RSS is the untouched process peak")
    a = ap.parse_args()
    cpus = None if a.cpus == "none" else a.cpus
    global RSS_KILL_MIB, TIMEOUT_S
    RSS_KILL_MIB = a.rss_kill_gib * 1024 if a.rss_kill_gib else None
    TIMEOUT_S = a.timeout_s
    rundir = os.path.abspath(a.out)
    if min(a.n, a.every, a.threads, a.verify_procs) <= 0:
        ap.error("the length, publication interval, thread and verifier counts must be positive")
    binary = os.path.join(HERE, "target-native", "release", "flock-chain")
    if not os.path.isfile(binary):
        ap.error("Build the Flock drivers with flock/build.sh first")
    os.makedirs(rundir, exist_ok=False)
    rec = {"run_id": os.path.basename(rundir), "system": "flock", "mode": a.mode, "n": a.n, "every": a.every,
           "min_hashes": a.min_hashes,
           "build": "native", "threads": a.threads, "cpus": a.cpus, "opt": a.opt, "label": a.label,
           "start_utc": utc_now(), "checks": {}, "status": "running",
           "binary_sha256": hashlib.sha256(open(binary, "rb").read()).hexdigest(),
           "lock": "run one benchmark at a time, including checks",
           "env": machine_env(a.cpus)}

    def dump():
        rec["checks_failed"] = [k for k, v in rec["checks"].items() if v != "ok"]
        tmp = os.path.join(rundir, "record.json.tmp")
        with open(tmp, "w") as f:
            json.dump(rec, f, indent=1)
        os.replace(tmp, os.path.join(rundir, "record.json"))

    def check(name, ok, detail=""):
        rec["checks"][name] = "ok" if ok else ("FAIL " + str(detail)).strip()

    env = {"RAYON_NUM_THREADS": a.threads, "PCS_TRACE": 1, "FLOCK_CHAIN_HWM_RESET": a.hwm_reset}
    try:
        if a.mode == "setup":
            cmd = [binary, "setup", "--n", a.n]
        elif a.mode == "single":
            cmd = [binary, "prove", "--n", a.n, "--out", os.path.join(rundir, "proof")]
        elif a.mode == "naive":
            cmd = [binary, "naive", "--n", a.n, "--every", a.every, "--out", os.path.join(rundir, "naive")]
        else:
            cmd = [binary, a.mode, "--n", a.n, "--every", a.every, "--min-hashes", a.min_hashes,
                   "--out", os.path.join(rundir, a.mode)]
        if a.opt:
            cmd.append("--opt")
        t = timed(rundir, "prover", cmd, env, cpus, rss_interval=a.rss_interval)
        rec["prover"] = t
        dump()
        if t.get("killed"):
            raise RuntimeError("prover killed: %s" % t["killed"])
        if t["exit_code"] != 0:
            raise RuntimeError("prover exit %d" % t["exit_code"])
        rec["trace_phases_ms"] = trace_phases(read(os.path.join(rundir, "prover.stderr")))

        to_verify = []  # (dir, stem, expected h_start, h_end, number of hashes)
        schedule = list(range(a.every, a.n, a.every)) + [a.n]
        tamper_target = (os.path.join(rundir, "proof"), "proof")
        if a.mode == "setup":
            rec["setup_report"] = json.loads(read(os.path.join(rundir, "prover.stdout")))
        elif a.mode == "single":
            out = json.loads(read(os.path.join(rundir, "proof", "prove.json")))
            rec["prover_report"] = out
            want = hashlib_chain("00" * 32, a.n)
            check("h_end_equals_hashlib", out["proof"]["h_end"] == want, out["proof"]["h_end"] + " vs " + want)
            to_verify = [(os.path.join(rundir, "proof"), "proof", "00" * 32, want, a.n)] * a.verify_procs
        else:
            sub = os.path.join(rundir, a.mode)
            log = []
            for l in read(os.path.join(sub, a.mode + ".jsonl")).splitlines():
                if l.strip():
                    try:
                        log.append(json.loads(l))
                    except ValueError:
                        rec.setdefault("unparsed_log_lines", 0)
                        rec["unparsed_log_lines"] += 1   # an abandoned interval cut off at exit
            rec["log_entries"] = len(log)
            if a.mode == "incremental":
                rec["incremental_summary"] = json.loads(read(os.path.join(sub, "incremental-summary.json")))
                pubs = [json.loads(l) for l in read(os.path.join(sub, "publications.jsonl")).splitlines() if l.strip()]
                lat = sorted(x["latency_ms"] for x in pubs)
                rec["publications_logged"] = len(pubs)
                rec["latency_ms"] = {"max": lat[-1], "p99": lat[round(0.99 * (len(lat) - 1))],
                                     "median": lat[len(lat) // 2], "within_1ms": sum(1 for x in lat if x < 1.0)}
                check("all_publications_released", len(pubs) == len(json.loads(read(os.path.join(sub, "states.json")))["bounds"]))
            pdir = os.path.join(sub, "proofs")
            if a.mode == "naive":
                bad = [r["publication"] for r in log
                       if r["proof"]["h_end"] != hashlib_chain("00" * 32, r["hashes"])]
                check("every_publication_digest_equals_hashlib", not bad, bad[:5])
                check("publication_schedule", [r["hashes"] for r in log] == schedule)
                last = len(log)
                spots = sorted(set([1, min(2, last), max(1, last // 4), max(1, last // 2), max(1, 3 * last // 4), last]))
                for s in spots:
                    to_verify.append((pdir, "pub-%04d" % s, "00" * 32, log[s - 1]["proof"]["h_end"], schedule[s - 1]))
                to_verify += [(pdir, "pub-%04d" % last, "00" * 32, log[-1]["proof"]["h_end"], a.n)] * (a.verify_procs - 1)
                tamper_target = (pdir, "pub-%04d" % last)
            else:
                st = json.loads(read(os.path.join(sub, "states.json")))
                bounds, states = st["bounds"], st["states"]
                h = bytes(32)
                check("publication_schedule", bounds == schedule and len(states) == len(bounds) + 1)
                okb, prev = states[0] == h.hex(), 0
                for b, s in zip(bounds, states[1:]):
                    for _ in range(b - prev):
                        h = hashlib.sha256(h).digest()
                    prev = b
                    okb &= (h.hex() == s)
                check("boundary_states_equal_hashlib", okb)
                # final partition at the last publication under the paper's readiness rule
                T = len(bounds)
                have = {(r["pub_start"], r["pub_end"]): r for r in log}
                part, u = [], 0
                while u < T:
                    pick = None
                    k = 0
                    while u % (1 << (k + 1)) == 0 and u + (1 << (k + 1)) <= T:
                        k += 1
                    while k >= 1:
                        L = 1 << k
                        if u + L <= T and (u + L) + L // 2 <= T and (u, u + L) in have:
                            pick = (u, u + L)
                            break
                        k -= 1
                    if pick is None:
                        pick = (u, u + 1)
                    part.append(pick)
                    u = pick[1]
                rec["final_partition_paper_rule"] = part
                for (s, e) in part:
                    if e - s >= 2:
                        length = bounds[e - 1] - (bounds[s - 1] if s else 0)
                        to_verify += [(pdir, "int-%04d-%04d" % (s, e), states[s], states[e], length)] * a.verify_procs
                tamper_target = next(((pdir, "int-%04d-%04d" % (s, e)) for (s, e) in part if e - s >= 2), None)
        vres = []
        for i, (d, stem, start, want, length) in enumerate(to_verify):
            role = "verify-%02d-%s" % (i, stem)
            vt = timed(rundir, role, [binary, "verify", "--dir", d, "--stem", stem, "--reps", 1], {"RAYON_NUM_THREADS": a.threads},
                       cpus or "0-3", rss_interval=a.rss_interval)
            try:
                vo = json.loads(read(os.path.join(rundir, role + ".stdout")))
            except ValueError:
                vo = {}
            statement = vo.get("statement", {})
            ok = (vt["exit_code"] == 0 and vo.get("accepted") is True and
                  statement.get("n") == length and statement.get("h_start") == start and
                  statement.get("h_end") == want)
            vres.append({"stem": stem, "accepted": vo.get("accepted"), "h_end": vo.get("statement", {}).get("h_end"),
                         "verify_ms": [r["verify_ms"] for r in vo.get("runs", [])],
                         "verifier_setup_ms": vo.get("verifier_setup_ms"), "read_ms": vo.get("read_ms"),
                         "proof_bytes": vo.get("proof_bytes"), "process_wall_s": vt["wall_s"],
                         "maxrss_mib": vt["maxrss_mib"], "instructions": vt["instructions"], "ok": ok})
            check("fresh_verify_%02d_%s" % (i, stem), ok)
            dump()
        rec["verify"] = vres
        if a.tamper and a.mode != "setup" and tamper_target:
            rec["tamper_target"] = list(tamper_target)
            tt = timed(rundir, "tamper", [binary, "tamper", "--dir", tamper_target[0], "--stem", tamper_target[1]], {"RAYON_NUM_THREADS": a.threads},
                       cpus or "0-3", rss_interval=a.rss_interval, counters=False)
            try:
                to = json.loads(read(os.path.join(rundir, "tamper.stdout")))
            except ValueError:
                to = {}
            rec["tamper"] = to
            check("tamper_all_as_expected", tt["exit_code"] == 0 and to.get("all_as_expected") is True)
        rec["status"] = "done"
    except Exception as e:  # noqa: BLE001
        rec["status"] = "error: %s" % e
    rec["end_utc"] = utc_now()
    dump()
    print(json.dumps({"run": rec["run_id"], "status": rec["status"], "checks_failed": rec.get("checks_failed"),
                      "prover_wall_s": rec.get("prover", {}).get("wall_s"),
                      "maxrss_mib": rec.get("prover", {}).get("maxrss_mib")}))
    sys.exit(0 if rec["status"] == "done" and not rec["checks_failed"] else 1)


if __name__ == "__main__":
    main()
