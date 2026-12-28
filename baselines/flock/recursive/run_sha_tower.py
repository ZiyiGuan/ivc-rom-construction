#!/usr/bin/env python3
"""Stage 1: Flock's recursion tower over the paper's SHA-256 chain, with 512-hash leaves.

    python3 -I run_sha_tower.py --out DIR --work SCRATCH [--leaves 8 32] [--reps 3]
        [--threads 4] [--taskset 0-3] [--tamper-at 8] [--verify-reps 5]
        [--blake3-leaves 16] [--blake3-control] [--label TEXT] [--offline] [--jobs 8]

The chain: h_0 = 32 zero bytes, h_{i+1} = SHA-256(h_i), one compression of the 32 raw
bytes with standard padding per hash. A tower over K leaves of 512 hashes proves
K * 512 hashes (K even, at least 4).

Steps:
  0. Preflight: ../upstream must be a clean checkout of d5050a6, and rustc must be 1.100.1
     (--toolchain names the rustup toolchain; --toolchain none uses the PATH's rustc).
  1. Export the pinned revision with `git archive` into SCRATCH/upstream-sha256 and apply
     patches/sha256-tower.patch with `patch -p1`. The checkout is read, never written.
  2. Copy the sha_tower crate to SCRATCH/sha-tower-crate, point its path dependencies at the
     export, and `cargo build --release --locked` it into
     SCRATCH/target-sha, with RUSTFLAGS="-C target-cpu=native".
  3. Oracle: Python hashlib's iterated SHA-256 gives h_end for every K, and the pure-Python
     BLAKE3 compression in run.py gives the binding tag. The binary's `native` subcommand
     must agree (Flock's sha256_compress, and the blake3 crate for the tag).
  4. Measured runs: for each repetition, K in rotated order, one `prove` process (setup,
     online prove, root discharge; writes root.bin under SCRATCH), then one `verify` process
     (verification-key generation, `verify_root_bytes` --verify-reps times, and the claim
     check against hashlib's h_end, the count and the tag). Every measured process runs
     under /usr/bin/time (-v on Linux, -l on macOS) when it exists, with RAYON_NUM_THREADS
     = --threads and, with --taskset CPUS, under `taskset -c CPUS`. Peak RSS is recorded
     three ways: /usr/bin/time, wait4's ru_maxrss of the child, and the binary's own
     getrusage (plus VmHWM from /proc/self/status on Linux).
  5. Tamper check, not timed: one more verify process with --tamper at K = --tamper-at.
  6. Optional (--blake3-leaves N): the UNMODIFIED upstream example
     `tower N 1024 chain128 verify`, built from the clean checkout into SCRATCH/target-clean.
  7. Optional (--blake3-control): flock-tower-matched (../matched) built against the clean
     checkout and against the patched export proves the same 4-leaf BLAKE3 tower; the two
     root bundles must be byte-identical, i.e. the patch leaves the BLAKE3 tower unchanged.

Results in DIR: manifest.json, oracle.json, runs.csv (one row per process), summary.json,
summary.csv, tamper.json, and every process's stdout.txt, stderr.txt and time.txt. Proof
files stay in SCRATCH; only their sizes and SHA-256 are recorded. DIR must not exist.
On macOS every number is labelled "Mac, development only" unless --label says otherwise.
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
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run as R  # noqa: E402  (BLAKE3 reference, time parsing, helpers)

HERE = R.HERE
UPSTREAM = R.UPSTREAM
REV = R.REV
PATCH = os.path.join(HERE, "patches", "sha256-tower.patch")
CRATE = os.path.join(HERE, "sha_tower")
MATCHED = os.path.join(HERE, "matched")
MACOS = R.MACOS
PER_LEAF = 512
SHA256_IV = [0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A, 0x510E527F, 0x9B05688C, 0x1F83D9AB, 0x5BE0CD19]
SHA256_PAD32 = [0x80000000, 0, 0, 0, 0, 0, 0, 256]


def log(msg):
    print(f"[{R.utc_now()}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Oracle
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
    """The binding tag: the pure-Python BLAKE3 compression of IV || PAD (16 words), counter 0,
    64-byte block, CHUNK_START | CHUNK_END | ROOT, first eight words as little-endian hex."""
    out = R.compress(R.IV, list(iv) + list(pad), 0, 64, R.CHUNK_START | R.CHUNK_END | R.ROOT)
    return R.state_hex(out[:8])


# ---------------------------------------------------------------------------
# Environment, build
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


def export_and_patch(work):
    src = os.path.join(work, "upstream-sha256")
    if os.path.exists(src):
        shutil.rmtree(src)
    os.makedirs(src)
    subprocess.run(f"git -C '{UPSTREAM}' archive --format=tar {REV} | tar -x -C '{src}'", shell=True, check=True)
    if shutil.which("patch"):
        subprocess.run(["patch", "-p1", "-d", src, "-i", PATCH], check=True, stdout=subprocess.DEVNULL)
    else:
        # git apply gives the same tree (checked on macOS); the export gets its own .git first so
        # that an enclosing repository cannot change how the paths are read.
        subprocess.run(["git", "-C", src, "init", "-q"], check=True)
        subprocess.run(["git", "-C", src, "apply", PATCH], check=True)
    marker = os.path.join(src, "crates", "flock-prover", "src", "tower", "sha256_leaf.rs")
    if not os.path.exists(marker):
        sys.exit("the patch did not apply: sha256_leaf.rs is missing")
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
# Measured processes
# ---------------------------------------------------------------------------

def run_proc(cmd, outdir, a, extra_env=None):
    """One measured process; keeps stdout, stderr and the time output."""
    os.makedirs(outdir, exist_ok=True)
    env = dict(os.environ)
    env["RAYON_NUM_THREADS"] = str(a.threads)
    env.update(extra_env or {})
    tfile = os.path.join(outdir, "time.txt")
    timer = []
    if os.path.exists("/usr/bin/time"):
        timer = ["/usr/bin/time", "-l" if MACOS else "-v", "-o", tfile]
    pin = ["taskset", "-c", a.taskset] if a.taskset else []
    load0 = os.getloadavg()
    t0 = time.time()
    with open(os.path.join(outdir, "stdout.txt"), "w") as so, open(os.path.join(outdir, "stderr.txt"), "w") as se:
        p = subprocess.Popen(timer + pin + cmd, stdout=so, stderr=se, env=env)
        _, status, ru = os.wait4(p.pid, 0)
        p.returncode = os.waitstatus_to_exitcode(status)
    shown = [os.path.basename(c) if os.path.isabs(c) and os.path.dirname(c).endswith("release") else c for c in cmd]
    rec = {"cmd": " ".join(shown), "exit": p.returncode,
           "started_utc": datetime.datetime.fromtimestamp(t0, datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "host_wall_s": time.time() - t0, "loadavg_before": load0[0], "loadavg_after": os.getloadavg()[0],
           "wait4_maxrss_bytes": ru.ru_maxrss * (1 if MACOS else 1024),
           "env": " ".join(f"{k}={v}" for k, v in {"RAYON_NUM_THREADS": str(a.threads), **(extra_env or {})}.items()),
           "taskset": a.taskset}
    rec.update(R.parse_time(tfile))
    return rec


def binary_json(outdir):
    try:
        return R.last_json(os.path.join(outdir, "stdout.txt"))
    except (ValueError, OSError):
        return None


def median(v):
    s = R.stats(v)
    return s["median"] if s else None


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="results directory (must not exist)")
    ap.add_argument("--work", required=True, help="scratch: export, build, proof files")
    ap.add_argument("--leaves", type=int, nargs="+", default=[8, 32], help="K values (even, >= 4)")
    ap.add_argument("--reps", type=int, default=3, help="processes per K (rotated order)")
    ap.add_argument("--verify-reps", type=int, default=5, help="verify_root_bytes calls per verify process")
    ap.add_argument("--threads", type=int, default=4, help="RAYON_NUM_THREADS")
    ap.add_argument("--taskset", default=None, help="CPU list for `taskset -c` (Linux), e.g. 0-3")
    ap.add_argument("--tamper-at", type=int, default=8, help="K of the (untimed) tamper check; 0 skips it")
    ap.add_argument("--blake3-leaves", type=int, nargs="*", default=[],
                    help="also run the unmodified upstream example at these leaf counts")
    ap.add_argument("--blake3-reps", type=int, default=1)
    ap.add_argument("--blake3-control", action="store_true",
                    help="check that the patch leaves the BLAKE3 tower's root bytes unchanged")
    ap.add_argument("--label", default=None, help="machine label for every number (default on macOS: "
                    "'Mac, development only')")
    ap.add_argument("--toolchain", default=R.TOOLCHAIN, help="rustup toolchain, or 'none'")
    ap.add_argument("--allow-other-rustc", action="store_true")
    ap.add_argument("--offline", action="store_true", help="cargo --offline (crates already cached)")
    ap.add_argument("--jobs", default=os.environ.get("JOBS", "8"))
    ap.add_argument("--skip-build", action="store_true", help="reuse SCRATCH's build (export and binary)")
    a = ap.parse_args()
    if a.label is None:
        a.label = "Mac, development only" if MACOS else "unlabelled Linux run"
    for k in a.leaves + ([a.tamper_at] if a.tamper_at else []):
        if k < 4 or k % 2:
            sys.exit(f"K = {k}: the tower needs an even number of leaves, at least 4")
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
    target = os.path.join(work, "target-sha")
    env = cargo_env(a, target)
    rustc = tool_version(["rustc", "-V"], env)
    if "1.100.1" not in rustc and not a.allow_other_rustc:
        sys.exit(f"rustc is {rustc!r}, not 1.100.1 (pass --toolchain or --allow-other-rustc)")
    manifest = {"started_utc": R.utc_now(), "label": a.label, "args": vars(a), "rev": REV,
                "upstream_before": st0, "machine": machine(a, env),
                "patch": {"path": os.path.relpath(PATCH, HERE), "sha256": R.sha256_file(PATCH)},
                "crate_main_rs_sha256": R.sha256_file(os.path.join(CRATE, "src", "main.rs")),
                "crate_cargo_lock_sha256": R.sha256_file(os.path.join(CRATE, "Cargo.lock")),
                "runner_sha256": R.sha256_file(os.path.abspath(__file__)),
                "run_py_sha256": R.sha256_file(os.path.join(HERE, "run.py")),
                "patch_tool": R.sh("patch --version | head -1") if shutil.which("patch") else "git apply",
                "usr_bin_time": os.path.exists("/usr/bin/time"),
                "chain": "h_0 = 32 zero bytes, h_{i+1} = SHA-256(h_i)", "hashes_per_leaf": PER_LEAF}
    json.dump(manifest, open(os.path.join(out, "manifest.json"), "w"), indent=1)

    # ---- 1-2. export, patch, build ----
    binary = os.path.join(target, "release", "flock-sha-tower")
    src = os.path.join(work, "upstream-sha256")
    builds = {}
    if a.skip_build and os.path.exists(binary) and os.path.exists(src):
        log("reusing the existing export and build")
    else:
        log("exporting d5050a6 and applying the patch")
        src = export_and_patch(work)
        stage_crate(CRATE, os.path.join(work, "sha-tower-crate"), src)
        cmd = ["cargo", "build", "--release", "--locked", "--manifest-path",
               os.path.join(work, "sha-tower-crate", "Cargo.toml"), "-j", str(a.jobs)]
        if a.offline:
            cmd.append("--offline")
        builds["sha_tower_build_wall_s"] = run_build(cmd, env, work, os.path.join(out, "build-sha-tower.log"))
    if not R.upstream_state()["clean"]:
        sys.exit("the upstream checkout changed")
    manifest["binary_sha256"] = R.sha256_file(binary)
    manifest["builds"] = builds
    json.dump(manifest, open(os.path.join(out, "manifest.json"), "w"), indent=1)

    # ---- 3. oracle ----
    log("oracle: hashlib chain and the binding tag")
    R.blake3_selftest()
    counts = sorted(set(k * PER_LEAF for k in a.leaves + ([a.tamper_at] if a.tamper_at else [])))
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
    for rep in range(a.reps):
        r = rep % len(a.leaves)
        order = a.leaves[r:] + a.leaves[:r]
        for k in order:
            n = k * PER_LEAF
            tag_dir = f"K{k}-rep{rep + 1}"
            proof_dir = os.path.join(work, "proofs", tag_dir)
            if os.path.exists(proof_dir):
                shutil.rmtree(proof_dir)
            log(f"prove K={k} ({n} hashes), repetition {rep + 1}/{a.reps}")
            d = os.path.join(out, "runs", tag_dir + "-prove")
            rec = run_proc([binary, "prove", "--leaves", str(k), "--hashes-per-leaf", str(PER_LEAF),
                            "--out", proof_dir], d, a)
            j = binary_json(d) or {}
            root = os.path.join(proof_dir, "root.bin")
            rec.update(kind="prove", leaves=k, n_hashes=n, rep=rep + 1,
                       setup_s=j.get("setup_s"), online_prove_s=j.get("online_prove_s"),
                       root_discharge_s=j.get("root_discharge_s"), root_proof_kib=j.get("root_proof_kib"),
                       bundle_bytes=os.path.getsize(root) if os.path.exists(root) else None,
                       bundle_sha256=R.sha256_file(root) if os.path.exists(root) else None,
                       self_maxrss_bytes=j.get("maxrss_bytes"), self_vmhwm_bytes=j.get("vmhwm_bytes"),
                       maxrss_after_setup_bytes=j.get("maxrss_bytes_after_setup"),
                       h_end=(j.get("statement") or {}).get("h_end"),
                       h_end_matches_hashlib=(j.get("statement") or {}).get("h_end") == h_end[n])
            rows.append(rec)
            if rec["exit"] != 0:
                log(f"  prove FAILED (exit {rec['exit']}); see {d}")
                continue
            log(f"verify K={k} in a fresh process")
            d = os.path.join(out, "runs", tag_dir + "-verify")
            vrec = run_proc([binary, "verify", "--file", root, "--hashes-per-leaf", str(PER_LEAF),
                             "--claim-h-end", h_end[n], "--claim-n", str(n), "--reps", str(a.verify_reps)], d, a)
            vj = binary_json(d) or {}
            vs = [x * 1e3 for x in (vj.get("verify_s") or [])]
            vrec.update(kind="verify", leaves=k, n_hashes=n, rep=rep + 1, accepted=vj.get("accepted") is True,
                        vk_generate_s=vj.get("vk_generate_s"), verify_ms_median=median(vs),
                        verify_ms_min=min(vs) if vs else None, verify_ms_all=json.dumps([round(x, 3) for x in vs]),
                        bundle_bytes=vj.get("bytes"), bundle_sha256=vj.get("bundle_sha256"),
                        self_maxrss_bytes=vj.get("maxrss_bytes"), self_vmhwm_bytes=vj.get("vmhwm_bytes"),
                        maxrss_after_vk_bytes=vj.get("maxrss_bytes_after_vk"),
                        h_end=(vj.get("statement") or {}).get("h_end"),
                        h_end_matches_hashlib=(vj.get("statement") or {}).get("h_end") == h_end[n],
                        vk_fingerprint=json.dumps(vj.get("vk_fingerprint")))
            rows.append(vrec)
            R.write_csv(os.path.join(out, "runs.csv"), rows)

    # ---- 5. tamper check (not timed) ----
    tamper = None
    if a.tamper_at:
        k = a.tamper_at
        n = k * PER_LEAF
        proof = os.path.join(work, "proofs", f"K{k}-rep1", "root.bin")
        if not os.path.exists(proof):
            proof_dir = os.path.join(work, "proofs", f"K{k}-tamper")
            log(f"prove K={k} for the tamper check")
            run_proc([binary, "prove", "--leaves", str(k), "--hashes-per-leaf", str(PER_LEAF), "--out", proof_dir],
                     os.path.join(out, "tamper", "prove"), a)
            proof = os.path.join(proof_dir, "root.bin")
        log(f"tamper check at K={k}")
        d = os.path.join(out, "tamper", "verify")
        trec = run_proc([binary, "verify", "--file", proof, "--hashes-per-leaf", str(PER_LEAF), "--claim-h-end",
                         h_end[n], "--claim-n", str(n), "--reps", "1", "--tamper"], d, a)
        tj = binary_json(d) or {}
        tamper = {"leaves": k, "n_hashes": n, "exit": trec["exit"], "honest_accepted": tj.get("accepted") is True,
                  "all_rejected": (tj.get("tamper") or {}).get("all_rejected"),
                  "n_cases": (tj.get("tamper") or {}).get("n_cases"),
                  "cases": (tj.get("tamper") or {}).get("cases")}
        json.dump(tamper, open(os.path.join(out, "tamper.json"), "w"), indent=1)

    # ---- 6-7. BLAKE3 context and control (optional) ----
    blake3 = {}
    if a.blake3_leaves or a.blake3_control:
        clean_target = os.path.join(work, "target-clean")
        cenv = cargo_env(a, clean_target)
        offline = ["--offline"] if a.offline else []
        if a.blake3_leaves:
            # The unmodified example, exactly as run.py builds it (from this directory, so no
            # cargo configuration inside the checkout applies).
            builds["blake3_example_build_wall_s"] = run_build(
                ["cargo", "build", "--release", "--locked", "--example", "tower", "--manifest-path",
                 os.path.join(UPSTREAM, "Cargo.toml"), "-p", "flock-prover", "-j", str(a.jobs)] + offline,
                cenv, HERE, os.path.join(out, "build-blake3-example.log"))
            ex = os.path.join(clean_target, "release", "examples", "tower")
            blake3["example_sha256"] = R.sha256_file(ex)
            blake3["example_runs"] = []
            for rep in range(a.blake3_reps):
                for nl in a.blake3_leaves:
                    log(f"unmodified BLAKE3 example, {nl} leaves x 1024, repetition {rep + 1}")
                    d = os.path.join(out, "blake3-example", f"L{nl}-rep{rep + 1}")
                    rec = run_proc([ex, str(nl), "1024", "chain128", "verify"], d, a)
                    rec.update(kind="blake3-example", leaves=nl, n_compressions=nl * 1024, rep=rep + 1)
                    rec.update(R.parse_example(os.path.join(d, "stdout.txt"), nl, True))
                    blake3["example_runs"].append(rec)
                    rows.append(rec)
        if a.blake3_control:
            log("BLAKE3 control: matched crate against the clean checkout and against the patched export")
            mclean = os.path.join(work, "matched-clean")
            stage_crate(MATCHED, mclean, UPSTREAM)
            builds["matched_clean_build_wall_s"] = run_build(
                ["cargo", "build", "--release", "--locked", "--bin", "flock-tower-matched", "--manifest-path",
                 os.path.join(mclean, "Cargo.toml"), "-j", str(a.jobs)] + offline,
                cenv, work, os.path.join(out, "build-matched-clean.log"))
            mpatch = os.path.join(work, "matched-patched")
            stage_crate(MATCHED, mpatch, src)
            builds["matched_patched_build_wall_s"] = run_build(
                ["cargo", "build", "--release", "--locked", "--bin", "flock-tower-matched", "--manifest-path",
                 os.path.join(mpatch, "Cargo.toml"), "-j", str(a.jobs)] + offline,
                env, work, os.path.join(out, "build-matched-patched.log"))
            # The proofs need not be byte-identical (a parallel grinding search may pick a
            # different nonce), so the control is: the same verification key fingerprint, the
            # same statement, and each build's verifier accepting the other build's proof.
            bins = {"clean": os.path.join(clean_target, "release", "flock-tower-matched"),
                    "patched": os.path.join(target, "release", "flock-tower-matched")}
            ctl, roots, fps, stmts = {}, {}, {}, {}
            for name, b in bins.items():
                pdir = os.path.join(work, "proofs", f"blake3-control-{name}")
                if os.path.exists(pdir):
                    shutil.rmtree(pdir)
                d = os.path.join(out, "blake3-control", f"prove-{name}")
                rec = run_proc([b, "tower-prove", "--leaves", "4", "--blocks", "1024", "--out", pdir], d, a)
                roots[name] = os.path.join(pdir, "root.bin")
                ctl[name] = {"prove_exit": rec["exit"], "binary_sha256": R.sha256_file(b),
                             "root_sha256": R.sha256_file(roots[name]) if os.path.exists(roots[name]) else None,
                             "root_bytes": os.path.getsize(roots[name]) if os.path.exists(roots[name]) else None}
            for v in bins:
                for p in bins:
                    d = os.path.join(out, "blake3-control", f"verify-{v}-on-{p}")
                    rec = run_proc([bins[v], "tower-verify", "--file", roots[p], "--blocks", "1024"], d, a)
                    j = binary_json(d) or {}
                    ctl[f"{v}_verifier_accepts_{p}_proof"] = rec["exit"] == 0
                    fps.setdefault(v, j.get("vk_fingerprint"))
                    stmts[(v, p)] = json.dumps(j.get("statement"), sort_keys=True)
            ctl["vk_fingerprint"] = fps
            ctl["vk_fingerprints_equal"] = fps.get("clean") is not None and fps.get("clean") == fps.get("patched")
            ctl["statements_equal"] = len(set(stmts.values())) == 1
            ctl["root_bytes_identical"] = ctl["clean"]["root_sha256"] is not None and \
                ctl["clean"]["root_sha256"] == ctl["patched"]["root_sha256"]
            ctl["ok"] = ctl["vk_fingerprints_equal"] and ctl["statements_equal"] and \
                all(ctl[f"{v}_verifier_accepts_{p}_proof"] for v in bins for p in bins)
            blake3["control"] = ctl
        if not R.upstream_state()["clean"]:
            sys.exit("the upstream checkout changed")

    # ---- summary ----
    R.write_csv(os.path.join(out, "runs.csv"), rows)
    summ = {"label": a.label, "per_K": {}, "tamper": None, "blake3": None}
    for k in a.leaves:
        pr = [r for r in rows if r.get("kind") == "prove" and r["leaves"] == k]
        vr = [r for r in rows if r.get("kind") == "verify" and r["leaves"] == k]
        ok = [r for r in pr if r["exit"] == 0]
        summ["per_K"][str(k)] = {
            "n_hashes": k * PER_LEAF, "prove_processes": len(pr), "prove_ok": len(ok),
            "verify_processes": len(vr), "verify_accepted": sum(1 for r in vr if r["exit"] == 0 and r["accepted"]),
            "h_end_matches_hashlib": all(r["h_end_matches_hashlib"] for r in pr + vr) and bool(pr),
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
            "verify_peak_rss_bytes_time": R.stats([r.get("maxrss_bytes") for r in vr]),
            "verify_peak_rss_bytes_wait4": R.stats([r.get("wait4_maxrss_bytes") for r in vr]),
            "verify_peak_rss_bytes_self": R.stats([r.get("self_maxrss_bytes") for r in vr]),
            "verify_peak_rss_bytes_vmhwm": R.stats([r.get("self_vmhwm_bytes") for r in vr]),
            "loadavg_range": [min((r["loadavg_before"] for r in pr + vr), default=None),
                              max((r["loadavg_after"] for r in pr + vr), default=None)],
        }
    if tamper:
        summ["tamper"] = {k: tamper[k] for k in ["leaves", "honest_accepted", "all_rejected", "n_cases"]}
    if blake3:
        summ["blake3"] = {"control": blake3.get("control"), "example": [
            {k: r.get(k) for k in ["leaves", "n_compressions", "rep", "exit", "setup_s", "online_prove_s",
                                   "root_discharge_s", "vk_generate_s", "verify_s", "bundle_kib", "maxrss_bytes",
                                   "wall_s"]} for r in blake3.get("example_runs", [])]}
    summ["builds"] = builds
    summ["work_disk_bytes"] = du_bytes(work)
    summ["work_disk_bytes_by_dir"] = {d: du_bytes(os.path.join(work, d)) for d in sorted(os.listdir(work))
                                      if os.path.isdir(os.path.join(work, d))}
    summ["total_wall_s"] = time.time() - t_start
    json.dump(summ, open(os.path.join(out, "summary.json"), "w"), indent=1)
    flat = []
    for k, s in summ["per_K"].items():
        row = {"label": a.label, "K": int(k), "n_hashes": s["n_hashes"], "bundle_bytes": s["bundle_bytes"][0]
               if s["bundle_bytes"] else None}
        for key in ["setup_s", "online_prove_s", "root_discharge_s", "prove_wall_s", "prove_peak_rss_bytes_wait4",
                    "prove_peak_rss_bytes_time", "vk_generate_s", "verify_ms", "verify_wall_s",
                    "verify_peak_rss_bytes_wait4", "verify_peak_rss_bytes_time"]:
            v = s.get(key)
            row[key + "_median"] = v["median"] if v else None
            row[key + "_min"] = v["min"] if v else None
            row[key + "_max"] = v["max"] if v else None
        row["n"] = s["prove_ok"]
        flat.append(row)
    R.write_csv(os.path.join(out, "summary.csv"), flat)
    manifest["upstream_after"] = R.upstream_state()
    manifest["finished_utc"] = R.utc_now()
    manifest["builds"] = builds
    json.dump(manifest, open(os.path.join(out, "manifest.json"), "w"), indent=1)
    print(json.dumps(summ, indent=1))
    bad = [k for k, s in summ["per_K"].items()
           if s["prove_ok"] != a.reps or s["verify_accepted"] != a.reps or not s["h_end_matches_hashlib"]]
    if bad or (tamper and not (tamper["honest_accepted"] and tamper["all_rejected"])) or \
            (blake3.get("control") and not blake3["control"]["ok"]):
        sys.exit(f"FAILED checks: K {bad}, tamper {summ['tamper']}, control {blake3.get('control')}")
    log(f"all checks passed ({summ['total_wall_s']:.0f} s)")


if __name__ == "__main__":
    main()
