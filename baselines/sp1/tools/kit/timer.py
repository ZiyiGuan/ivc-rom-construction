#!/usr/bin/env python3
"""Run one command and measure it; the innermost wrapper of every timed process.

Usage:
  python3 -I tools/kit/timer.py --out FILE.json [--stdout F] [--stderr F] [--counters auto|none]
                                [--perf-events LIST] [--sample SECONDS] [--env NAME=VALUE ...]
                                [--cwd DIR] -- COMMAND [ARGS...]

Writes FILE.json with
  wall_s            wall-clock time of the command (monotonic clock, measured here)
  before, after     machine snapshots taken immediately before and after (load, memory, swap)
  samples           a snapshot every SECONDS (default 30) during the run, with the resident
                    memory of the command and its descendants
  rusage            from wait4 on the direct child: user and system CPU seconds and the peak
                    resident set (on Linux this includes the waited-for descendants)
  counters          macOS: /usr/bin/time -l (instructions retired, cycles elapsed, peak RSS,
                    peak memory footprint, page faults, context switches)
                    Linux: perf stat (instructions, cycles, task-clock, ...) when perf works;
                    otherwise null
  exit_code         the command's exit status (negative: killed by that signal)
and exits with the command's exit status. Waiting for a lock in an outer wrapper is therefore
never counted.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kitenv  # noqa: E402

MAC_TIME_KEYS = {
    "maximum resident set size": "maxrss_bytes",
    "page reclaims": "minor_faults",
    "page faults": "major_faults",
    "voluntary context switches": "ctx_voluntary",
    "involuntary context switches": "ctx_involuntary",
    "instructions retired": "instructions",
    "cycles elapsed": "cycles",
    "peak memory footprint": "footprint_bytes",
}


def niceness():
    try:
        return os.getpriority(os.PRIO_PROCESS, 0)
    except (AttributeError, OSError):
        return None


def parse_mac_time(text):
    out = {"source": "macos /usr/bin/time -l"}
    m = re.search(r"([\d.]+) real\s+([\d.]+) user\s+([\d.]+) sys", text)
    if m:
        out["wall_s"], out["user_s"], out["sys_s"] = map(float, m.groups())
    for line in text.splitlines():
        m = re.match(r"\s*(\d+)\s+(.+?)\s*$", line)
        if m and m.group(2) in MAC_TIME_KEYS:
            out[MAC_TIME_KEYS[m.group(2)]] = int(m.group(1))
    if "maxrss_bytes" in out:
        out["maxrss_mib"] = round(out["maxrss_bytes"] / 2 ** 20, 1)
    if "footprint_bytes" in out:
        out["footprint_mib"] = round(out["footprint_bytes"] / 2 ** 20, 1)
    return out


def parse_perf_csv(text):
    """perf stat -x, lines: value,unit,event,run-time,percent[,metric...]"""
    out = {"source": "perf stat", "events": {}}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        f = line.split(",")
        if len(f) < 3:
            continue
        val, unit, ev = f[0], f[1], f[2]
        # PMU-qualified names (hybrid CPUs: cpu_core/instructions:u/, cpu_atom/...) are summed
        # under the plain event name.
        if "/" in ev:
            parts = [x for x in ev.split("/") if x]
            ev = parts[1] if len(parts) > 1 else parts[0]
        if val.startswith("<"):
            out["events"].setdefault(ev, None)
            continue
        try:
            v = float(val)
        except ValueError:
            continue
        out["events"][ev] = (out["events"].get(ev) or 0) + v
        if unit:
            out["events"][ev + ".unit"] = unit
        # Field 5 is the percentage of the run during which the event was counted; below 100
        # the kernel multiplexed counters and perf scaled the count (an estimate, not a count).
        if len(f) > 4 and f[4]:
            try:
                pct = float(f[4])
            except ValueError:
                pct = None
            if pct is not None:
                key = ev + ".pct_counted"
                out["events"][key] = min(pct, out["events"].get(key, 100.0))
    out["multiplexed"] = any(v < 99.99 for k, v in out["events"].items()
                             if k.endswith(".pct_counted") and v is not None)
    ev = out["events"]

    def pick(*names):
        for n in names:
            if ev.get(n) is not None:
                return int(ev[n])
        return None
    out["instructions"] = pick("instructions:u", "instructions")
    out["cycles"] = pick("cycles:u", "cycles")
    out["instructions_all_modes"] = pick("instructions")
    out["cycles_all_modes"] = pick("cycles")
    out["instructions_user"] = pick("instructions:u")
    out["cycles_user"] = pick("cycles:u")
    if ev.get("task-clock") is not None:
        out["task_clock_ms"] = ev["task-clock"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--stdout")
    ap.add_argument("--stderr")
    ap.add_argument("--counters", default="auto", choices=["auto", "none"])
    ap.add_argument("--perf-events", default=None,
                    help="comma-separated perf events (default: those that work here)")
    ap.add_argument("--sample", type=float, default=30.0)
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("--cwd")
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd
    if not cmd:
        ap.error("no command")
    env = dict(os.environ)
    added = {}
    for kv in a.env:
        k, _, v = kv.partition("=")
        env[k] = v
        added[k] = v
    counters_file = a.out + (".time.txt" if kitenv.IS_MAC else ".perf.csv")
    full = list(cmd)
    counter_kind = None
    if a.counters == "auto":
        if kitenv.IS_MAC and os.path.exists("/usr/bin/time"):
            full = ["/usr/bin/time", "-l", "-o", counters_file] + full
            counter_kind = "mac"
        elif kitenv.IS_LINUX:
            events = a.perf_events
            if events is None:
                info = kitenv.perf_info()
                events = ",".join(info["events"]) if info and info.get("events") else ""
            perf = shutil.which("perf")
            if perf and events:
                full = [perf, "stat", "-x", ",", "-o", counters_file, "-e", events, "--"] + full
                counter_kind = "perf"
    rec = {"cmd": cmd, "wrapped_cmd": full, "env_added": added,
           "cwd": os.path.abspath(a.cwd or os.getcwd()), "platform": kitenv.kit_platform(),
           "nice": niceness(), "sample_interval_s": a.sample}
    rec["before"] = kitenv.snapshot()
    out_f = open(a.stdout, "wb") if a.stdout else subprocess.DEVNULL
    err_f = open(a.stderr, "wb") if a.stderr else subprocess.DEVNULL
    samples, stop = [], threading.Event()
    t0 = time.monotonic()
    rec["start_utc"] = kitenv.utc_now()
    p = subprocess.Popen(full, env=env, cwd=a.cwd, stdin=subprocess.DEVNULL, stdout=out_f,
                         stderr=err_f)

    def sampler():
        while not stop.wait(a.sample):
            s = kitenv.snapshot()
            s["elapsed_s"] = round(time.monotonic() - t0, 1)
            rss = kitenv.tree_rss_kib(p.pid)
            s["tree_rss_mib"] = round(rss / 1024, 1) if rss is not None else None
            samples.append(s)
    th = threading.Thread(target=sampler, daemon=True)
    if a.sample > 0:
        th.start()
    _, status, ru = os.wait4(p.pid, 0)
    wall = time.monotonic() - t0
    p.returncode = status
    stop.set()
    rec["end_utc"] = kitenv.utc_now()
    rec["after"] = kitenv.snapshot()
    if os.WIFEXITED(status):
        code = os.WEXITSTATUS(status)
    elif os.WIFSIGNALED(status):
        code = -os.WTERMSIG(status)
    else:
        code = 1
    rec["exit_code"] = code
    rec["wall_s"] = round(wall, 4)
    scale = 2 ** 20 if kitenv.IS_MAC else 1024  # ru_maxrss: bytes on macOS, KiB on Linux
    rec["rusage"] = {"user_s": round(ru.ru_utime, 4), "sys_s": round(ru.ru_stime, 4),
                     "maxrss_mib": round(ru.ru_maxrss / scale, 1),
                     "minor_faults": ru.ru_minflt, "major_faults": ru.ru_majflt,
                     "ctx_voluntary": ru.ru_nvcsw, "ctx_involuntary": ru.ru_nivcsw}
    rec["samples"] = samples
    counters = None
    try:
        text = open(counters_file).read() if counter_kind else ""
        if counter_kind == "mac":
            counters = parse_mac_time(text)
        elif counter_kind == "perf":
            counters = parse_perf_csv(text)
    except OSError:
        counters = None
    rec["counters"] = counters
    # One normalized view: CPU time and peak memory of the measured command.
    c = counters or {}
    rec["user_s"] = c.get("user_s", rec["rusage"]["user_s"])
    rec["sys_s"] = c.get("sys_s", rec["rusage"]["sys_s"])
    rec["cpu_s"] = round(rec["user_s"] + rec["sys_s"], 4)
    rec["maxrss_mib"] = c.get("maxrss_mib", rec["rusage"]["maxrss_mib"])
    rec["footprint_mib"] = c.get("footprint_mib")
    rec["instructions"] = c.get("instructions")
    rec["cycles"] = c.get("cycles")
    tmp = a.out + ".tmp"
    with open(tmp, "w") as f:
        json.dump(rec, f, indent=1)
        f.write("\n")
    os.replace(tmp, a.out)
    sys.exit(code if code >= 0 else 128 - code)


if __name__ == "__main__":
    main()
