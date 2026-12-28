#!/usr/bin/env python3
"""Large leaves for Flock's SHA-256 recursion tower ("compile, then recurse once").

A copy of ../run_sha_tower.py (stage 1, 512-hash leaves) extended with
the leaf size: the same oracle (Python hashlib's iterated SHA-256 and the pure-Python BLAKE3
tag of ../run.py), the same driver crate (../sha_tower, which takes --hashes-per-leaf), the
same 25 tamper cases and the same measurement code (/usr/bin/time, wait4, the binary's own
getrusage and VmHWM, taskset).

    python3 -I big-leaf/run_big_leaf.py --out DIR --work SCRATCH \\
        --runs 4096:16 16384:4 [--reps 1] [--threads 4] [--taskset 0-3] \\
        [--tamper 4096:4 16384:4] [--identity] [--extra-env K=V ...] [--rss-limit-gb 15] \\
        [--label TEXT] [--offline] [--jobs 6] [--skip-build]

A run B:K is one tower over K leaves of B hashes each (K even, at least 4; B a power of two
with a registered leaf ladder: 512, 4096, 16384, 65536, 131072, 262144), so K * B hashes.

Steps:
  0. Preflight: ../../upstream must be a clean checkout of d5050a6; rustc must be 1.100.1;
     ../patches/sha256-tower.patch must be the stage 1 patch this patch was written against.
  1. Export the pinned revision with `git archive` into SCRATCH/upstream-big-leaf and apply
     ../patches/sha256-tower.patch, then patches/big-leaf.patch, with `patch -p1`. With
     --identity, also SCRATCH/upstream-stage1 with the stage 1 patch alone.
  2. Copy ../sha_tower to SCRATCH, point its path dependencies at the export, and
     `cargo build --release --locked` it (RUSTFLAGS="-C target-cpu=native") into
     SCRATCH/target-big (and SCRATCH/target-stage1 with --identity).
  3. Oracle: hashlib's h_end for every chain length; the binary's `native` must agree, and its
     tag must equal the pure-Python BLAKE3 tag.
  4. Measured runs: for each repetition, the runs in rotated order, one `prove` process (setup,
     online prove, root discharge; root.bin under SCRATCH; TOWER_PHASE_TIMES=1 so the tower
     prints its per-phase wall times to stderr), then one fresh `verify` process
     (verification-key generation, --verify-reps calls of verify_root_bytes, the claim check
     against hashlib's h_end, the count and the tag).
  5. Tamper check, not timed: for each --tamper B:K, a verify process with --tamper (25 cases)
     on a root over K leaves of B hashes (a measured run's root when there is one).
  6. --identity: the stage 1 binary and this binary each prove K = 8 leaves of 512 hashes;
     the two root bundles must be byte-identical (this patch leaves 512-hash leaves alone).

Results in DIR: manifest.json, oracle.json, runs.csv, summary.json, summary.csv, tamper.json,
identity.json, and every process's stdout.txt, stderr.txt and time.txt. Proof files stay in
SCRATCH. DIR must not exist. On macOS every number is labelled "Mac, development only" unless
--label says otherwise. Exit status non-zero if any check fails.
"""
import argparse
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

sys.dont_write_bytecode = True  # no __pycache__ next to ../run.py or in big-leaf/
BIG = os.path.dirname(os.path.abspath(__file__))
HERE = os.path.dirname(BIG)  # baselines/flock/recursive
sys.path.insert(0, HERE)
import run as R  # noqa: E402  (BLAKE3 reference, time parsing, helpers)

UPSTREAM = R.UPSTREAM
REV = R.REV
STAGE1_PATCH = os.path.join(HERE, "patches", "sha256-tower.patch")
STAGE1_PATCH_SHA256 = "1364a63108771352aff957c0be30028ba6e1c8b9e559ccbaa4956646b12ad1e7"
BIG_PATCH = os.path.join(BIG, "patches", "big-leaf.patch")
CRATE = os.path.join(HERE, "sha_tower")
MACOS = R.MACOS
SHA256_IV = [0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A, 0x510E527F, 0x9B05688C, 0x1F83D9AB, 0x5BE0CD19]
SHA256_PAD32 = [0x80000000, 0, 0, 0, 0, 0, 0, 256]
# Leaf sizes with a registered FastAffine leaf ladder once both patches are applied, and the
# ladder each uses: (m, log_n, initial_k). m = log2(hashes) + 15.
LADDERS = {512: (24, 17, 6), 4096: (27, 20, 6), 16384: (29, 22, 5), 65536: (31, 24, 6),
           131072: (32, 25, 6), 262144: (33, 26, 6)}


def log(msg):
    print(f"[{R.utc_now()}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Oracle (as in run_sha_tower.py)
# ---------------------------------------------------------------------------

def hashlib_chain(counts):
    """h_n for every n in counts: Python hashlib's SHA-256 iterated from 32 zero bytes."""
    want = sorted(set(counts))
    out, h, n = {}, bytes(32), 0
    for target in want:
        while n < target:
            h = hashlib.sha256(h).digest()
            n += 1
        out[target] = h.hex()
    return out


def tag_python(iv=SHA256_IV, pad=SHA256_PAD32):
    out = R.compress(R.IV, list(iv) + list(pad), 0, 64, R.CHUNK_START | R.CHUNK_END | R.ROOT)
    return R.state_hex(out[:8])


# ---------------------------------------------------------------------------
# Environment, build (as in run_sha_tower.py, with a patch list)
# ---------------------------------------------------------------------------

def cargo_env(a, target_dir):
    env = dict(os.environ)
    env["PATH"] = os.path.expanduser("~/.cargo/bin") + os.pathsep + env.get("PATH", "")
    if a.toolchain != "none":
        env["RUSTUP_TOOLCHAIN"] = a.toolchain
    env["RUSTFLAGS"] = "-C target-cpu=native"
    env["CARGO_TARGET_DIR"] = target_dir
    return env


def tool_version(cmd, env):
    try:
        return subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True).stdout.strip()
    except OSError as e:
        return f"unavailable: {e}"


def machine(a, env):
    info = {"platform": platform.platform(), "python": platform.python_version(), "utc": R.utc_now(),
            "label": a.label}
    if MACOS:
        for k in ["machdep.cpu.brand_string", "hw.model", "hw.ncpu", "hw.perflevel0.physicalcpu",
                  "hw.perflevel1.physicalcpu", "hw.memsize"]:
            info[k] = R.sh(f"sysctl -n {k}")
        info["sw_vers"] = R.sh("sw_vers")
        info["top_processes"] = R.sh("ps -Ao pid,pcpu,rss,etime,comm -r | head -12")
    else:
        info["lscpu"] = R.sh("lscpu")
        info["meminfo"] = R.sh("head -3 /proc/meminfo")
        info["os_release"] = R.sh("cat /etc/os-release 2>/dev/null | head -4")
        info["top_processes"] = R.sh("ps -eo pid,pcpu,rss,etime,comm --sort=-pcpu | head -12")
    info["rustc"] = tool_version(["rustc", "-vV"], env)
    info["cargo"] = tool_version(["cargo", "-V"], env)
    info["uptime"] = R.sh("uptime")
    info["nproc"] = os.cpu_count()
    return info


def run_build(cmd, env, cwd, log_path):
    log("+ " + " ".join(cmd))
    t0 = time.time()
    with open(log_path, "w") as f:
        p = subprocess.run(cmd, cwd=cwd, env=env, stdout=f, stderr=subprocess.STDOUT)
    wall = time.time() - t0
    if p.returncode != 0:
        sys.exit(f"build failed ({p.returncode}); see {log_path}")
    return wall


def export_and_patch(work, name, patches, marker_rel):
    src = os.path.join(work, name)
    if os.path.exists(src):
        shutil.rmtree(src)
    os.makedirs(src)
    subprocess.run(f"git -C '{UPSTREAM}' archive --format=tar {REV} | tar -x -C '{src}'", shell=True, check=True)
    for p in patches:
        if shutil.which("patch"):
            subprocess.run(["patch", "-p1", "-d", src, "-i", p], check=True, stdout=subprocess.DEVNULL)
        else:
            # As in run_sha_tower.py: git apply on an export with its own .git.
            if not os.path.exists(os.path.join(src, ".git")):
                subprocess.run(["git", "-C", src, "init", "-q"], check=True)
            subprocess.run(["git", "-C", src, "apply", p], check=True)
    if not os.path.exists(os.path.join(src, marker_rel)):
        sys.exit(f"the patches did not apply: {marker_rel} is missing in {src}")
    return src


def stage_crate(crate_dir, dst, src):
    """Copy a crate (Cargo.toml, Cargo.lock, src/) to dst with its upstream paths pointed at src."""
    if os.path.exists(dst):
        shutil.rmtree(dst)
    shutil.copytree(os.path.join(crate_dir, "src"), os.path.join(dst, "src"))
    shutil.copy(os.path.join(crate_dir, "Cargo.lock"), os.path.join(dst, "Cargo.lock"))
    toml = open(os.path.join(crate_dir, "Cargo.toml")).read()
    if "../../upstream/crates/" not in toml:
        sys.exit(f"{crate_dir}/Cargo.toml does not name ../../upstream/crates/")
    open(os.path.join(dst, "Cargo.toml"), "w").write(toml.replace("../../upstream/crates/", src + "/crates/"))


def du_bytes(path):
    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            try:
                total += os.lstat(os.path.join(root, f)).st_size
            except OSError:
                pass
    return total


# ---------------------------------------------------------------------------
# Measured processes (as in run_sha_tower.py, plus an optional RSS guard)
# ---------------------------------------------------------------------------

def tree_rss_kb(pid):
    """Summed RSS (KiB) of pid and its descendants, from one `ps` snapshot."""
    try:
        out = subprocess.run(["ps", "-A", "-o", "pid=,ppid=,rss="], stdout=subprocess.PIPE,
                             stderr=subprocess.DEVNULL, text=True).stdout
    except OSError:
        return 0
    kids, rss = {}, {}
    for line in out.splitlines():
        parts = line.split()
        if len(parts) != 3 or not all(p.isdigit() for p in parts):
            continue
        p, pp, r = map(int, parts)
        rss[p] = r
        kids.setdefault(pp, []).append(p)
    total, stack = 0, [pid]
    while stack:
        p = stack.pop()
        total += rss.get(p, 0)
        stack.extend(kids.get(p, []))
    return total


def run_proc(cmd, outdir, a, extra_env=None):
    """One measured process; keeps stdout, stderr and the time output. With --rss-limit-gb, a
    watcher kills the process tree if its summed RSS passes the limit (a development guard for
    shared machines; the kill is recorded)."""
    os.makedirs(outdir, exist_ok=True)
    env = dict(os.environ)
    env["RAYON_NUM_THREADS"] = str(a.threads)
    env.update(a.extra_env_dict)
    env.update(extra_env or {})
    tfile = os.path.join(outdir, "time.txt")
    timer = []
    if os.path.exists("/usr/bin/time"):
        timer = ["/usr/bin/time", "-l" if MACOS else "-v", "-o", tfile]
    pin = ["taskset", "-c", a.taskset] if a.taskset else []
    load0 = os.getloadavg()
    t0 = time.time()
    killed = {"rss_kb": None}
    with open(os.path.join(outdir, "stdout.txt"), "w") as so, open(os.path.join(outdir, "stderr.txt"), "w") as se:
        p = subprocess.Popen(timer + pin + cmd, stdout=so, stderr=se, env=env)
        stop = threading.Event()

        def watch():
            limit_kb = a.rss_limit_gb * 1e9 / 1024
            while not stop.wait(0.25):
                r = tree_rss_kb(p.pid)
                if r > limit_kb:
                    killed["rss_kb"] = r
                    subprocess.run(["pkill", "-KILL", "-P", str(p.pid)], stderr=subprocess.DEVNULL)
                    p.kill()
                    return

        w = None
        if a.rss_limit_gb:
            w = threading.Thread(target=watch, daemon=True)
            w.start()
        _, status, ru = os.wait4(p.pid, 0)
        stop.set()
        if w:
            w.join()
        p.returncode = os.waitstatus_to_exitcode(status)
    shown = [os.path.basename(c) if os.path.isabs(c) and os.path.dirname(c).endswith("release") else c for c in cmd]
    all_env = {"RAYON_NUM_THREADS": str(a.threads), **a.extra_env_dict, **(extra_env or {})}
    rec = {"cmd": " ".join(shown), "exit": p.returncode,
           "started_utc": datetime.datetime.fromtimestamp(t0, datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "host_wall_s": time.time() - t0, "loadavg_before": load0[0], "loadavg_after": os.getloadavg()[0],
           "wait4_maxrss_bytes": ru.ru_maxrss * (1 if MACOS else 1024),
           "env": " ".join(f"{k}={v}" for k, v in all_env.items()),
           "taskset": a.taskset, "killed_rss_limit_kb": killed["rss_kb"]}
    rec.update(R.parse_time(tfile))
    return rec


def binary_json(outdir):
    try:
        return R.last_json(os.path.join(outdir, "stdout.txt"))
    except (ValueError, OSError):
        return None


def phase_times(outdir):
    """The tower's TOWER_PHASE_TIMES lines on stderr: (setup tower, online tower). The setup's
    six-leaf reference tower runs with SelfCheck::Full, the online prove with Skip."""
    setup, online = None, None
    try:
        for line in open(os.path.join(outdir, "stderr.txt")):
            if line.startswith("TOWER_PHASE_TIMES "):
                j = json.loads(line[len("TOWER_PHASE_TIMES "):])
                if j.get("self_checks") == "Full" and setup is None:
                    setup = j
                else:
                    online = j
    except (OSError, ValueError):
        pass
    return setup, online


def phase_summary(pt):
    if not pt:
        return {}
    leaf, fl, spine = pt["leaf_ms"], pt["fl_ms"], pt["spine_ms"]
    nodes = fl + [pt["base_ms"]] + spine
    med = lambda v: R.stats(v)["median"] if v else None  # noqa: E731
    return {
        "phase_total_s": pt["total_ms"] / 1e3,
        "n_leaf_proofs": len(leaf), "n_fl": len(fl), "n_spine": len(spine), "n_nodes": len(nodes),
        "leaf_s_sum": sum(leaf) / 1e3, "leaf_ms_median": med(leaf), "leaf_ms_first": leaf[0] if leaf else None,
        "fl_s_sum": sum(fl) / 1e3, "fl_ms_median": med(fl),
        "base_ms": pt["base_ms"], "spine_s_sum": sum(spine) / 1e3, "spine_ms_median": med(spine),
        "nodes_s_sum": sum(nodes) / 1e3, "node_ms_mean": sum(nodes) / len(nodes) if nodes else None,
        "walk_wait_s_sum": sum(pt["walk_wait_ms"]) / 1e3,
    }


def median(v):
    s = R.stats(v)
    return s["median"] if s else None


def parse_pair(s):
    b, _, k = s.partition(":")
    return int(b), int(k)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="results directory (must not exist)")
    ap.add_argument("--work", required=True, help="scratch: exports, builds, proof files")
    ap.add_argument("--runs", nargs="*", default=[], help="B:K pairs (hashes per leaf : leaves)")
    ap.add_argument("--reps", type=int, default=1, help="processes per run (rotated order)")
    ap.add_argument("--verify-reps", type=int, default=5, help="verify_root_bytes calls per verify process")
    ap.add_argument("--threads", type=int, default=4, help="RAYON_NUM_THREADS")
    ap.add_argument("--taskset", default=None, help="CPU list for `taskset -c` (Linux), e.g. 0-3")
    ap.add_argument("--tamper", nargs="*", default=[], help="B:K pairs for the (untimed) tamper check")
    ap.add_argument("--identity", action="store_true",
                    help="build the stage 1 binary too; 512-hash leaves at K = 8 must give the same root bytes")
    ap.add_argument("--identity-k", type=int, default=8)
    ap.add_argument("--extra-env", nargs="*", default=[], help="K=V for every measured process "
                    "(e.g. TOWER_LEAF_ZC=rs TOWER_OUTER_ZC=rs)")
    ap.add_argument("--rss-limit-gb", type=float, default=0, help="kill a process above this RSS (0: no limit)")
    ap.add_argument("--label", default=None, help="machine label (default on macOS: 'Mac, development only')")
    ap.add_argument("--toolchain", default=R.TOOLCHAIN, help="rustup toolchain, or 'none'")
    ap.add_argument("--allow-other-rustc", action="store_true")
    ap.add_argument("--offline", action="store_true", help="cargo --offline (crates already cached)")
    ap.add_argument("--jobs", default=os.environ.get("JOBS", "6"))
    ap.add_argument("--skip-build", action="store_true", help="reuse SCRATCH's exports and binaries")
    a = ap.parse_args()
    if a.label is None:
        a.label = "Mac, development only" if MACOS else "unlabelled Linux run"
    a.extra_env_dict = dict(kv.split("=", 1) for kv in a.extra_env)
    runs = [parse_pair(s) for s in a.runs]
    tampers = [parse_pair(s) for s in a.tamper]
    for b, k in runs + tampers:
        if k < 4 or k % 2:
            sys.exit(f"{b}:{k}: the tower needs an even number of leaves, at least 4")
        if b not in LADDERS:
            sys.exit(f"{b}:{k}: no registered leaf ladder at {b} hashes per leaf (have {sorted(LADDERS)})")
    if not runs and not tampers and not a.identity:
        sys.exit("nothing to do: give --runs, --tamper or --identity")
    if a.taskset and not shutil.which("taskset"):
        sys.exit("--taskset given but taskset is not installed")
    out, work = os.path.abspath(a.out), os.path.abspath(a.work)
    if os.path.exists(out):
        sys.exit(f"{out} exists")
    os.makedirs(out)
    os.makedirs(work, exist_ok=True)
    t_start = time.time()

    # ---- 0. preflight ----
    missing = [t for t in ["git", "tar", "cargo", "rustc"]
               if not shutil.which(t, path=os.path.expanduser("~/.cargo/bin") + os.pathsep + os.environ.get("PATH", ""))]
    if missing:
        sys.exit(f"missing tools: {missing} (Ubuntu: apt install git tar; Rust via rustup)")
    if not os.path.exists("/usr/bin/time"):
        log("note: /usr/bin/time is absent (Ubuntu: apt install time); peak RSS comes from wait4 and the binary")
    st0 = R.upstream_state()
    if st0["head"] != REV or not st0["clean"]:
        sys.exit(f"expected a clean checkout of {REV} in {UPSTREAM}: {st0}")
    if R.sha256_file(STAGE1_PATCH) != STAGE1_PATCH_SHA256:
        sys.exit(f"{STAGE1_PATCH} is not the stage 1 patch big-leaf.patch was written against "
                 f"({STAGE1_PATCH_SHA256[:8]}...)")
    target_big = os.path.join(work, "target-big")
    target_s1 = os.path.join(work, "target-stage1")
    env = cargo_env(a, target_big)
    rustc = tool_version(["rustc", "-V"], env)
    if "1.100.1" not in rustc and not a.allow_other_rustc:
        sys.exit(f"rustc is {rustc!r}, not 1.100.1 (pass --toolchain or --allow-other-rustc)")
    a_dump = {k: v for k, v in vars(a).items()}
    manifest = {"started_utc": R.utc_now(), "label": a.label, "args": a_dump, "rev": REV,
                "upstream_before": st0, "machine": machine(a, env),
                "patches": [{"path": os.path.relpath(p, HERE), "sha256": R.sha256_file(p)}
                            for p in [STAGE1_PATCH, BIG_PATCH]],
                "crate_main_rs_sha256": R.sha256_file(os.path.join(CRATE, "src", "main.rs")),
                "crate_cargo_lock_sha256": R.sha256_file(os.path.join(CRATE, "Cargo.lock")),
                "crate_cargo_toml_sha256": R.sha256_file(os.path.join(CRATE, "Cargo.toml")),
                "runner_sha256": R.sha256_file(os.path.abspath(__file__)),
                "run_py_sha256": R.sha256_file(os.path.join(HERE, "run.py")),
                "patch_tool": R.sh("patch --version | head -1") if shutil.which("patch") else "git apply",
                "usr_bin_time": os.path.exists("/usr/bin/time"),
                "chain": "h_0 = 32 zero bytes, h_{i+1} = SHA-256(h_i)",
                "ladders_m_logn_initialk": {str(b): LADDERS[b] for b in sorted(LADDERS)}}
    json.dump(manifest, open(os.path.join(out, "manifest.json"), "w"), indent=1)

    # ---- 1-2. export, patch, build ----
    binary = os.path.join(target_big, "release", "flock-sha-tower")
    binary_s1 = os.path.join(target_s1, "release", "flock-sha-tower")
    src = os.path.join(work, "upstream-big-leaf")
    builds = {}
    marker = os.path.join("crates", "flock-prover", "src", "tower", "sha256_leaf.rs")
    offline = ["--offline"] if a.offline else []
    if a.skip_build and os.path.exists(binary) and os.path.exists(src) and \
            (not a.identity or os.path.exists(binary_s1)):
        log("reusing the existing exports and builds")
    else:
        log("exporting d5050a6 and applying sha256-tower.patch + big-leaf.patch")
        src = export_and_patch(work, "upstream-big-leaf", [STAGE1_PATCH, BIG_PATCH], marker)
        stage_crate(CRATE, os.path.join(work, "crate-big"), src)
        builds["big_leaf_build_wall_s"] = run_build(
            ["cargo", "build", "--release", "--locked", "--manifest-path",
             os.path.join(work, "crate-big", "Cargo.toml"), "-j", str(a.jobs)] + offline,
            env, work, os.path.join(out, "build-big-leaf.log"))
        if a.identity:
            log("exporting d5050a6 with the stage 1 patch alone (identity check)")
            src1 = export_and_patch(work, "upstream-stage1", [STAGE1_PATCH], marker)
            stage_crate(CRATE, os.path.join(work, "crate-stage1"), src1)
            builds["stage1_build_wall_s"] = run_build(
                ["cargo", "build", "--release", "--locked", "--manifest-path",
                 os.path.join(work, "crate-stage1", "Cargo.toml"), "-j", str(a.jobs)] + offline,
                cargo_env(a, target_s1), work, os.path.join(out, "build-stage1.log"))
    if not R.upstream_state()["clean"]:
        sys.exit("the upstream checkout changed")
    manifest["binary_sha256"] = R.sha256_file(binary)
    if a.identity:
        manifest["binary_stage1_sha256"] = R.sha256_file(binary_s1)
    manifest["builds"] = builds
    json.dump(manifest, open(os.path.join(out, "manifest.json"), "w"), indent=1)

    # ---- 3. oracle ----
    log("oracle: hashlib chain and the binding tag")
    R.blake3_selftest()
    counts = sorted(set(b * k for b, k in runs + tampers) | ({512 * a.identity_k} if a.identity else set()))
    h_end = hashlib_chain(counts + [1])
    tag = tag_python()
    nat = {}
    for n in counts:
        d = os.path.join(out, "native", f"n{n}")
        rec = run_proc([binary, "native", "--hashes", str(n)], d, a)
        j = binary_json(d) or {}
        nat[n] = {"exit": rec["exit"], "h_end": j.get("h_end"), "tag": j.get("tag"),
                  "tag_blake3_crate": j.get("tag_blake3_crate"), "agrees_with_hashlib": j.get("h_end") == h_end[n],
                  "tag_agrees_with_python": j.get("tag") == tag and j.get("tag_blake3_crate") == tag}
    oracle = {"hashlib_h_end": {str(n): h_end[n] for n in counts}, "hashlib_h_1": h_end[1],
              "tag_python_blake3": tag, "native": {str(n): v for n, v in nat.items()},
              "all_agree": all(v["agrees_with_hashlib"] and v["tag_agrees_with_python"] for v in nat.values())}
    json.dump(oracle, open(os.path.join(out, "oracle.json"), "w"), indent=1)
    if not oracle["all_agree"]:
        sys.exit("the binary's native chain or tag disagrees with the Python oracle; see oracle.json")

    # ---- 4. measured runs ----
    rows = []

    def prove(b, k, tag_dir, outdir, binary_path=binary):
        proof_dir = os.path.join(work, "proofs", tag_dir)
        if os.path.exists(proof_dir):
            shutil.rmtree(proof_dir)
        rec = run_proc([binary_path, "prove", "--leaves", str(k), "--hashes-per-leaf", str(b), "--out", proof_dir],
                       outdir, a, {"TOWER_PHASE_TIMES": "1"})
        j = binary_json(outdir) or {}
        root = os.path.join(proof_dir, "root.bin")
        n = b * k
        setup_pt, online_pt = phase_times(outdir)
        rec.update(kind="prove", hashes_per_leaf=b, leaves=k, n_hashes=n,
                   leaf_m=LADDERS[b][0], leaf_log_n=LADDERS[b][1], leaf_initial_k=LADDERS[b][2],
                   setup_s=j.get("setup_s"), online_prove_s=j.get("online_prove_s"),
                   root_discharge_s=j.get("root_discharge_s"), root_proof_kib=j.get("root_proof_kib"),
                   bundle_bytes=os.path.getsize(root) if os.path.exists(root) else None,
                   bundle_sha256=R.sha256_file(root) if os.path.exists(root) else None,
                   self_maxrss_bytes=j.get("maxrss_bytes"), self_vmhwm_bytes=j.get("vmhwm_bytes"),
                   maxrss_after_setup_bytes=j.get("maxrss_bytes_after_setup"),
                   h_end=(j.get("statement") or {}).get("h_end"),
                   h_end_matches_hashlib=(j.get("statement") or {}).get("h_end") == h_end.get(n),
                   zerocheck=(j.get("build") or {}).get("zerocheck"),
                   phase_times_online=json.dumps(online_pt) if online_pt else None,
                   phase_times_setup=json.dumps(setup_pt) if setup_pt else None)
        rec.update({f"online_{key}": v for key, v in phase_summary(online_pt).items()})
        return rec, root

    def verify(b, k, root, outdir, extra=None):
        n = b * k
        vrec = run_proc([binary, "verify", "--file", root, "--hashes-per-leaf", str(b), "--claim-h-end", h_end[n],
                         "--claim-n", str(n)] + (extra or ["--reps", str(a.verify_reps)]), outdir, a)
        vj = binary_json(outdir) or {}
        vs = [x * 1e3 for x in (vj.get("verify_s") or [])]
        vrec.update(kind="verify", hashes_per_leaf=b, leaves=k, n_hashes=n, accepted=vj.get("accepted") is True,
                    vk_generate_s=vj.get("vk_generate_s"), verify_ms_median=median(vs),
                    verify_ms_min=min(vs) if vs else None, verify_ms_all=json.dumps([round(x, 3) for x in vs]),
                    bundle_bytes=vj.get("bytes"), bundle_sha256=vj.get("bundle_sha256"),
                    self_maxrss_bytes=vj.get("maxrss_bytes"), self_vmhwm_bytes=vj.get("vmhwm_bytes"),
                    maxrss_after_vk_bytes=vj.get("maxrss_bytes_after_vk"),
                    h_end=(vj.get("statement") or {}).get("h_end"),
                    h_end_matches_hashlib=(vj.get("statement") or {}).get("h_end") == h_end[n],
                    vk_fingerprint=json.dumps(vj.get("vk_fingerprint")))
        return vrec, vj

    proofs, failed = {}, set()
    for rep in range(a.reps):
        r = rep % len(runs) if runs else 0
        order = runs[r:] + runs[:r]
        for b, k in order:
            n = b * k
            tag_dir = f"B{b}-K{k}-rep{rep + 1}"
            log(f"prove {k} leaves x {b} hashes ({n} hashes), repetition {rep + 1}/{a.reps}")
            rec, root = prove(b, k, tag_dir, os.path.join(out, "runs", tag_dir + "-prove"))
            rec["rep"] = rep + 1
            rows.append(rec)
            R.write_csv(os.path.join(out, "runs.csv"), rows)
            if rec["exit"] != 0:
                log(f"  prove FAILED (exit {rec['exit']}, killed at {rec['killed_rss_limit_kb']} KiB)"
                    if rec["killed_rss_limit_kb"] else f"  prove FAILED (exit {rec['exit']})")
                failed.add((b, k))
                continue
            log(f"  online {rec['online_prove_s']:.2f} s, setup {rec['setup_s']:.2f} s, "
                f"{rec.get('online_n_nodes')} nodes, peak {(rec.get('wait4_maxrss_bytes') or 0) / 1e9:.2f} GB")
            proofs.setdefault((b, k), root)
            log(f"verify {k} x {b} in a fresh process")
            vrec, _ = verify(b, k, root, os.path.join(out, "runs", tag_dir + "-verify"))
            vrec["rep"] = rep + 1
            rows.append(vrec)
            R.write_csv(os.path.join(out, "runs.csv"), rows)

    # ---- 5. tamper checks (not timed) ----
    tamper = []
    for b, k in tampers:
        root = proofs.get((b, k))
        if root is None and (b, k) in failed:
            # The measured prove of this shape already failed: do not pay for it twice.
            log(f"tamper check at {k} x {b} skipped: its measured prove failed")
            tamper.append({"hashes_per_leaf": b, "leaves": k, "prove_exit": "measured prove failed",
                           "all_rejected": None, "honest_accepted": False})
            continue
        if root is None:
            log(f"prove {k} x {b} for the tamper check")
            rec, root = prove(b, k, f"B{b}-K{k}-tamper", os.path.join(out, "tamper", f"B{b}-K{k}-prove"))
            rec["rep"] = 0
            rec["kind"] = "prove-tamper"
            rows.append(rec)
            if rec["exit"] != 0:
                tamper.append({"hashes_per_leaf": b, "leaves": k, "prove_exit": rec["exit"], "all_rejected": None,
                               "honest_accepted": False})
                continue
        log(f"tamper check at {k} x {b}")
        trec, tj = verify(b, k, root, os.path.join(out, "tamper", f"B{b}-K{k}-verify"),
                          ["--reps", "1", "--tamper"])
        tamper.append({"hashes_per_leaf": b, "leaves": k, "n_hashes": b * k, "exit": trec["exit"],
                       "honest_accepted": tj.get("accepted") is True,
                       "all_rejected": (tj.get("tamper") or {}).get("all_rejected"),
                       "n_cases": (tj.get("tamper") or {}).get("n_cases"),
                       "cases": (tj.get("tamper") or {}).get("cases")})
    if tampers:
        json.dump(tamper, open(os.path.join(out, "tamper.json"), "w"), indent=1)
    R.write_csv(os.path.join(out, "runs.csv"), rows)

    # ---- 6. identity with stage 1 at 512-hash leaves ----
    identity = None
    if a.identity:
        k = a.identity_k
        res = {}
        for name, bp in [("stage1", binary_s1), ("big_leaf", binary)]:
            log(f"identity: {name} binary proves {k} x 512")
            rec, root = prove(512, k, f"identity-{name}", os.path.join(out, "identity", f"prove-{name}"), bp)
            res[name] = {"exit": rec["exit"], "bundle_sha256": rec.get("bundle_sha256"),
                         "bundle_bytes": rec.get("bundle_bytes"), "h_end_matches_hashlib": rec.get("h_end_matches_hashlib"),
                         "binary_sha256": R.sha256_file(bp)}
        res["identical"] = res["stage1"]["bundle_sha256"] is not None and \
            res["stage1"]["bundle_sha256"] == res["big_leaf"]["bundle_sha256"]
        res["leaves"], res["hashes_per_leaf"] = k, 512
        identity = res
        json.dump(identity, open(os.path.join(out, "identity.json"), "w"), indent=1)

    # ---- summary ----
    summ = {"label": a.label, "per_run": {},
            "tamper": None, "identity": identity}
    for b, k in runs:
        pr = [r for r in rows if r.get("kind") == "prove" and r["hashes_per_leaf"] == b and r["leaves"] == k]
        vr = [r for r in rows if r.get("kind") == "verify" and r["hashes_per_leaf"] == b and r["leaves"] == k]
        ok = [r for r in pr if r["exit"] == 0]
        s = {
            "hashes_per_leaf": b, "leaves": k, "n_hashes": b * k, "leaf_m": LADDERS[b][0],
            "nodes": k - 1, "first_level_nodes": k // 2, "spine_nodes_incl_base": k // 2 - 1,
            "prove_processes": len(pr), "prove_ok": len(ok),
            "killed_rss_limit": [r["killed_rss_limit_kb"] for r in pr if r.get("killed_rss_limit_kb")],
            "verify_processes": len(vr), "verify_accepted": sum(1 for r in vr if r["exit"] == 0 and r["accepted"]),
            "h_end_matches_hashlib": all(r["h_end_matches_hashlib"] for r in pr + vr) and bool(ok),
            "bundle_bytes": sorted(set(r["bundle_bytes"] for r in ok if r.get("bundle_bytes"))),
            "bundles_identical_across_reps": len(set(r["bundle_sha256"] for r in ok)) == 1 if ok else None,
            "setup_s": R.stats([r["setup_s"] for r in ok]),
            "online_prove_s": R.stats([r["online_prove_s"] for r in ok]),
            "root_discharge_s": R.stats([r["root_discharge_s"] for r in ok]),
            "prove_wall_s": R.stats([r.get("wall_s") or r["host_wall_s"] for r in ok]),
            "prove_peak_rss_bytes_time": R.stats([r.get("maxrss_bytes") for r in ok]),
            "prove_peak_rss_bytes_wait4": R.stats([r.get("wait4_maxrss_bytes") for r in ok]),
            "prove_peak_rss_bytes_self": R.stats([r.get("self_maxrss_bytes") for r in ok]),
            "prove_peak_rss_bytes_vmhwm": R.stats([r.get("self_vmhwm_bytes") for r in ok]),
            "vk_generate_s": R.stats([r["vk_generate_s"] for r in vr]),
            "verify_ms": R.stats([r["verify_ms_median"] for r in vr]),
            "verify_wall_s": R.stats([r.get("wall_s") or r["host_wall_s"] for r in vr]),
            "verify_peak_rss_bytes_wait4": R.stats([r.get("wait4_maxrss_bytes") for r in vr]),
            "verify_peak_rss_bytes_self": R.stats([r.get("self_maxrss_bytes") for r in vr]),
            "loadavg_range": [min((r["loadavg_before"] for r in pr + vr), default=None),
                              max((r["loadavg_after"] for r in pr + vr), default=None)],
        }
        for key in ["online_n_nodes", "online_leaf_s_sum", "online_leaf_ms_median", "online_fl_s_sum",
                    "online_fl_ms_median", "online_base_ms", "online_spine_s_sum", "online_spine_ms_median",
                    "online_nodes_s_sum", "online_node_ms_mean", "online_walk_wait_s_sum"]:
            s[key] = R.stats([r.get(key) for r in ok])
        summ["per_run"][f"{b}:{k}"] = s
    if tamper:
        summ["tamper"] = [{key: t.get(key) for key in ["hashes_per_leaf", "leaves", "honest_accepted",
                                                         "all_rejected", "n_cases"]} for t in tamper]
    summ["builds"] = builds
    summ["work_disk_bytes"] = du_bytes(work)
    summ["total_wall_s"] = time.time() - t_start
    json.dump(summ, open(os.path.join(out, "summary.json"), "w"), indent=1)
    flat = []
    for key, s in summ["per_run"].items():
        row = {"label": a.label, "hashes_per_leaf": s["hashes_per_leaf"], "leaves": s["leaves"],
               "n_hashes": s["n_hashes"], "leaf_m": s["leaf_m"], "nodes": s["nodes"],
               "bundle_bytes": s["bundle_bytes"][0] if s["bundle_bytes"] else None}
        for k2 in ["setup_s", "online_prove_s", "root_discharge_s", "prove_wall_s", "prove_peak_rss_bytes_wait4",
                   "prove_peak_rss_bytes_time", "vk_generate_s", "verify_ms", "verify_wall_s",
                   "verify_peak_rss_bytes_wait4", "online_leaf_s_sum", "online_leaf_ms_median", "online_fl_ms_median",
                   "online_base_ms", "online_spine_ms_median", "online_nodes_s_sum", "online_node_ms_mean"]:
            v = s.get(k2)
            row[k2 + "_median"] = v["median"] if v else None
        row["n"] = s["prove_ok"]
        flat.append(row)
    R.write_csv(os.path.join(out, "summary.csv"), flat)
    manifest["upstream_after"] = R.upstream_state()
    manifest["finished_utc"] = R.utc_now()
    manifest["builds"] = builds
    json.dump(manifest, open(os.path.join(out, "manifest.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in summ.items()}, indent=1))
    bad = [k for k, s in summ["per_run"].items()
           if s["prove_ok"] != a.reps or s["verify_accepted"] != a.reps or not s["h_end_matches_hashlib"]]
    bad_t = [t for t in tamper if not (t.get("honest_accepted") and t.get("all_rejected"))]
    bad_i = identity is not None and not identity["identical"]
    if not manifest["upstream_after"]["clean"]:
        sys.exit("the upstream checkout changed")
    if bad or bad_t or bad_i:
        sys.exit(f"FAILED checks: runs {bad}, tamper {[(t['hashes_per_leaf'], t['leaves']) for t in bad_t]}, "
                 f"identity {identity and identity['identical']}")
    log(f"all checks passed ({summ['total_wall_s']:.0f} s)")


if __name__ == "__main__":
    main()
