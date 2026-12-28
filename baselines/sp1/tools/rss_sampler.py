#!/usr/bin/env python3
"""Resident-memory sampler and guard for one SP1 prover process (started by run.sh).

Usage: python3 -I tools/rss_sampler.py RUN_DIR [--interval 2] [--guard-mib 55296]

Waits for the prover of RUN_DIR (a process named sp1_chain whose command line contains
"--out RUN_DIR/out"), then every INTERVAL seconds appends a row to RUN_DIR/rss.csv:
  t_s           seconds since the prover was found
  unix_s        UNIX time of the sample
  main_rss_mib  VmRSS of the sp1_chain process (/proc/PID/status)
  main_hwm_mib  VmHWM of the sp1_chain process
  tree_rss_mib  VmRSS summed over the process and all its descendants (SP1 runs its executor in a
                child process)
  procs         number of processes in that tree
until the prover exits. If tree_rss_mib reaches GUARD_MIB (default 54 GiB), it stops the prover
(SIGTERM, then SIGKILL after 10 s, the whole tree) and writes RUN_DIR/memguard.json.
"""
import json
import os
import signal
import sys
import time


def status_kib(pid, key):
    try:
        with open("/proc/%d/status" % pid) as f:
            for line in f:
                if line.startswith(key):
                    return int(line.split()[1])
    except (OSError, ValueError, IndexError):
        return None
    return None


def cmdline(pid):
    try:
        with open("/proc/%d/cmdline" % pid, "rb") as f:
            return f.read().replace(b"\0", b" ").decode(errors="replace")
    except OSError:
        return ""


def comm(pid):
    try:
        with open("/proc/%d/comm" % pid) as f:
            return f.read().strip()
    except OSError:
        return ""


def children_map():
    kids = {}
    for d in os.listdir("/proc"):
        if not d.isdigit():
            continue
        try:
            with open("/proc/%s/stat" % d) as f:
                st = f.read()
            ppid = int(st[st.rfind(")") + 2:].split()[1])
        except (OSError, ValueError, IndexError):
            continue
        kids.setdefault(ppid, []).append(int(d))
    return kids


def tree(pid):
    kids, out, stack = children_map(), [], [pid]
    while stack:
        p = stack.pop()
        if p in out:
            continue
        out.append(p)
        stack.extend(kids.get(p, []))
    return out


def find_prover(run_dir):
    needle = "--out %s/out" % run_dir
    for d in os.listdir("/proc"):
        if d.isdigit():
            pid = int(d)
            if comm(pid) == "sp1_chain" and needle in cmdline(pid) and " prove " in cmdline(pid):
                return pid
    return None


def main():
    run_dir = os.path.abspath(sys.argv[1])
    interval = float(sys.argv[sys.argv.index("--interval") + 1]) if "--interval" in sys.argv else 2.0
    guard = int(sys.argv[sys.argv.index("--guard-mib") + 1]) if "--guard-mib" in sys.argv else 55296
    pid = None
    deadline = time.time() + 600
    while pid is None and time.time() < deadline:
        pid = find_prover(run_dir)
        if pid is None:
            time.sleep(0.2)
    if pid is None:
        return
    t0 = time.time()
    path = os.path.join(run_dir, "rss.csv")
    with open(path, "w") as f:
        f.write("t_s,unix_s,main_rss_mib,main_hwm_mib,tree_rss_mib,procs\n")
        while os.path.exists("/proc/%d" % pid) and comm(pid) == "sp1_chain":
            now = time.time()
            pids = tree(pid)
            rss = [status_kib(p, "VmRSS:") or 0 for p in pids]
            main_rss = status_kib(pid, "VmRSS:")
            if main_rss is None:
                break
            hwm = status_kib(pid, "VmHWM:") or 0
            tree_mib = sum(rss) / 1024.0
            f.write("%.1f,%.3f,%.1f,%.1f,%.1f,%d\n" % (now - t0, now, main_rss / 1024.0, hwm / 1024.0,
                                                       tree_mib, len(pids)))
            f.flush()
            if tree_mib >= guard:
                with open(os.path.join(run_dir, "memguard.json"), "w") as g:
                    json.dump({"stopped": True, "tree_rss_mib": tree_mib, "guard_mib": guard,
                               "t_s": now - t0, "unix_s": now, "pids": pids}, g)
                for p in reversed(pids):
                    try:
                        os.kill(p, signal.SIGTERM)
                    except OSError:
                        pass
                time.sleep(10)
                for p in reversed(pids):
                    try:
                        os.kill(p, signal.SIGKILL)
                    except OSError:
                        pass
                break
            time.sleep(max(0.0, interval - (time.time() - now)))


if __name__ == "__main__":
    main()
