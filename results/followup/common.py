"""Shared helpers for the follow-up harnesses: machine description and
timed child processes.

On Linux, the benchmark hosts, each measured process runs as
    taskset -c CPUS [perf stat -x, -e instructions:u,cycles:u -o F --] /usr/bin/time -v -o F env K=V... CMD
and its VmRSS is sampled from /proc. On macOS, for development only, it runs under /usr/bin/time -l:
CPU pinning, counters and RSS sampling are unavailable there, and the record says so.
"""
import csv
import datetime
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import threading
import time

LINUX = sys.platform.startswith("linux")
EVENTS = "instructions:u,cycles:u"


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def read(path, default=""):
    try:
        with open(path) as f:
            return f.read()
    except OSError:
        return default


def sh(cmd):
    return subprocess.run(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True).stdout.strip()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def jsonl(path):
    out = []
    for line in read(path).splitlines():
        if line.strip():
            try:
                out.append(json.loads(line))
            except ValueError:
                pass  # a line cut off when the process exited
    return out


def dump_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, sort_keys=False)
    os.replace(tmp, path)


def write_csv(path, rows, columns):
    """Missing fields stay blank."""
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in columns})


def median(v):
    v = sorted(x for x in v if x is not None)
    if not v:
        return None
    m = len(v) // 2
    return v[m] if len(v) % 2 else (v[m - 1] + v[m]) / 2


def pct(v, p):
    """Nearest-rank on the sorted values, the convention of the Rust drivers."""
    v = sorted(x for x in v if x is not None)
    if not v:
        return None
    return v[int(round((len(v) - 1) * p))]


def dir_bytes(path):
    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return total


def machine_env(cpus):
    env = {"platform": sys.platform, "uname": " ".join(platform.uname()), "python": sys.version.split()[0],
           "nproc": os.cpu_count(), "load_before": list(os.getloadavg()), "utc": utc_now()}
    if LINUX:
        tok = sh("curl -s -m 1 -X PUT http://169.254.169.254/latest/api/token "
                 "-H 'X-aws-ec2-metadata-token-ttl-seconds: 60'")
        md = (lambda k: sh("curl -s -m 1 -H 'X-aws-ec2-metadata-token: %s' "
                           "http://169.254.169.254/latest/meta-data/%s" % (tok, k))) if tok else (lambda k: "")
        mem = {}
        for line in read("/proc/meminfo").splitlines():
            k, _, v = line.partition(":")
            if v.split():
                mem[k] = v.split()[0]
        env.update({
            "pinned_cpus": cpus, "cpu_model": sh("lscpu | sed -n 's/^Model name: *//p'"), "lscpu": sh("lscpu"),
            "mem_total_mib": round(int(mem.get("MemTotal", 0)) / 1024),
            "kernel": platform.release(), "os_release": sh("grep -E '^(PRETTY_NAME|VERSION_ID)=' /etc/os-release"),
            "thp": sh("cat /sys/kernel/mm/transparent_hugepage/enabled"),
            "governor": sh("cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"),
            "perf_version": sh("perf --version"), "instance_type": md("instance-type"),
            "availability_zone": md("placement/availability-zone"), "ami_id": md("ami-id"),
            "other_load": sh("ps -eo pid,pcpu,rss,comm --sort=-pcpu | head -6"),
        })
    else:
        env.update({
            "pinned_cpus": None, "pinning": "unavailable on this OS",
            "cpu_model": sh("sysctl -n machdep.cpu.brand_string"),
            "mem_total_mib": round(int(sh("sysctl -n hw.memsize") or 0) / 2**20),
            "perf_cores": sh("sysctl -n hw.perflevel0.physicalcpu"), "efficiency_cores": sh("sysctl -n hw.perflevel1.physicalcpu"),
            "os_release": sh("sw_vers | tr '\\n' ' '"), "kernel": platform.release(),
            "other_load": sh("ps -Aceo pid,pcpu,rss,comm -r | head -6"),
        })
    return env


def toolchain():
    return {"rustc_1_100_1": sh("rustc +1.100.1 --version 2>/dev/null || ~/.cargo/bin/rustc +1.100.1 --version"),
            "cargo": sh("cargo --version 2>/dev/null || ~/.cargo/bin/cargo --version")}


def git_state(path):
    return {"commit": sh("git -C '%s' rev-parse HEAD" % path),
            "dirty_files": [l for l in sh("git -C '%s' status --porcelain" % path).splitlines() if l]}


def _parse_gnu_time(text):
    out = {}
    keys = {"User time (seconds)": ("user_s", float), "System time (seconds)": ("sys_s", float),
            "Maximum resident set size (kbytes)": ("maxrss_kib", int),
            "Major (requiring I/O) page faults": ("major_faults", int),
            "Minor (reclaiming a frame) page faults": ("minor_faults", int),
            "Voluntary context switches": ("ctx_voluntary", int),
            "Involuntary context switches": ("ctx_involuntary", int), "Exit status": ("exit_status", int)}
    for line in text.splitlines():
        k, _, v = line.strip().rpartition(": ")
        if k in keys:
            name, conv = keys[k]
            try:
                out[name] = conv(v.strip())
            except ValueError:
                pass
        if "Elapsed (wall clock) time" in line:
            sec = 0.0
            for part in line.rsplit(": ", 1)[1].strip().split(":"):
                sec = sec * 60 + float(part)
            out["elapsed_s"] = sec
    if "maxrss_kib" in out:
        out["maxrss_mib"] = round(out["maxrss_kib"] / 1024, 1)
    return out


def _parse_bsd_time(text):
    out = {}
    for line in text.splitlines():
        f = line.split()
        if len(f) >= 6 and f[1] == "real" and f[3] == "user" and f[5] == "sys":
            out.update(elapsed_s=float(f[0]), user_s=float(f[2]), sys_s=float(f[4]))
        elif line.strip().endswith("maximum resident set size") and f:
            out["maxrss_mib"] = round(int(f[0]) / 2**20, 1)  # bytes on macOS
        elif line.strip().endswith("page reclaims") and f:
            out["minor_faults"] = int(f[0])
        elif line.strip().endswith("page faults") and f:
            out["major_faults"] = int(f[0])
        elif line.strip().endswith("involuntary context switches") and f:
            out["ctx_involuntary"] = int(f[0])
        elif line.strip().endswith("voluntary context switches") and f:
            out["ctx_voluntary"] = int(f[0])
    return out


def _parse_perf(text):
    ev = {}
    for line in text.splitlines():
        f = line.split(",")
        if len(f) < 3 or line.startswith("#"):
            continue
        try:
            ev[f[2]] = int(float(f[0]))
        except ValueError:
            ev.setdefault(f[2], None)
    return {"instructions": ev.get("instructions:u"), "cycles": ev.get("cycles:u")}


def _descendants(root):
    children, comm = {}, {}
    for d in os.listdir("/proc"):
        if not d.isdigit():
            continue
        st = read("/proc/%s/stat" % d)
        try:
            head, tail = st.rsplit(")", 1)
            children.setdefault(int(tail.split()[1]), []).append(int(d))
            comm[int(d)] = head.split("(", 1)[-1]
        except (IndexError, ValueError):
            continue
    out, stack = [], [root]
    while stack:
        for c in children.get(stack.pop(), []):
            out.append((c, comm.get(c)))
            stack.append(c)
    return out


def timed(rundir, role, cmd, env_add=None, cpus=None, perf=True, rss_interval=1.0, rss_name=None, timeout_s=None):
    """Run cmd; stdout/stderr go to rundir/role.stdout and .stderr. Returns the measurements."""
    env_add = env_add or {}
    time_f = os.path.join(rundir, role + ".time.txt")
    perf_f = os.path.join(rundir, role + ".perf.csv")
    full = []
    use_perf = LINUX and perf and shutil.which("perf") is not None
    if LINUX:
        # The harness itself may be pinned elsewhere; children inherit that mask, so always set one.
        full += ["taskset", "-c", cpus if cpus else "0-%d" % (os.cpu_count() - 1)]
        if use_perf:
            full += ["perf", "stat", "-x", ",", "-e", EVENTS, "-o", perf_f, "--"]
        full += ["/usr/bin/time", "-v", "-o", time_f]
    else:
        full += ["/usr/bin/time", "-l", "-o", time_f]
    full += ["env"] + ["%s=%s" % (k, v) for k, v in env_add.items()] + [str(c) for c in cmd]
    stop = threading.Event()
    peak = {"mib": 0.0, "n": 0, "killed": None}
    start = utc_now()
    t0 = time.monotonic()
    with open(os.path.join(rundir, role + ".stdout"), "wb") as so, open(os.path.join(rundir, role + ".stderr"), "wb") as se:
        p = subprocess.Popen(full, stdin=subprocess.DEVNULL, stdout=so, stderr=se)

        def sampler():
            name = rss_name or os.path.basename(str(cmd[0]))[:15]
            while not stop.wait(rss_interval):
                for pid, comm in _descendants(p.pid):
                    if comm and comm.startswith(name):
                        for line in read("/proc/%d/status" % pid).splitlines():
                            if line.startswith("VmRSS:"):
                                peak["mib"] = max(peak["mib"], int(line.split()[1]) / 1024)
                                peak["n"] += 1
                if timeout_s and time.monotonic() - t0 > timeout_s and not peak["killed"]:
                    peak["killed"] = "wall > %.0f s" % timeout_s
                    p.kill()

        th = None
        if LINUX:
            th = threading.Thread(target=sampler, daemon=True)
            th.start()
        try:
            rc = p.wait(timeout=None if LINUX else timeout_s)
        except subprocess.TimeoutExpired:
            p.kill()
            peak["killed"] = "wall > %.0f s" % timeout_s
            rc = p.wait()
        wall = time.monotonic() - t0
        stop.set()
        if th:
            th.join(timeout=10)
    tv = _parse_gnu_time(read(time_f)) if LINUX else _parse_bsd_time(read(time_f))
    pf = _parse_perf(read(perf_f)) if use_perf else {}
    return {"role": role, "cmd": full, "exit_code": rc, "wall_s": round(wall, 4), "time_elapsed_s": tv.get("elapsed_s"),
            "user_s": tv.get("user_s"), "sys_s": tv.get("sys_s"),
            "cpu_s": round(tv["user_s"] + tv["sys_s"], 3) if "user_s" in tv and "sys_s" in tv else None,
            "maxrss_mib": tv.get("maxrss_mib"), "minor_faults": tv.get("minor_faults"), "major_faults": tv.get("major_faults"),
            "ctx_voluntary": tv.get("ctx_voluntary"), "ctx_involuntary": tv.get("ctx_involuntary"),
            "instructions": pf.get("instructions"), "cycles": pf.get("cycles"),
            "rss_sampled_max_mib": round(peak["mib"], 1) if peak["n"] else None, "rss_samples": peak["n"],
            "killed": peak["killed"], "pinned": bool(LINUX), "counters": use_perf, "start_utc": start, "end_utc": utc_now()}
