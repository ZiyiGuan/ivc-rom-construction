#!/usr/bin/env python3
"""Flock's recursion tower and the matched-leaves control.

    python3 -I run.py --build --out DIR [--reps 3] [--leaves 4 6 8] [--work SCRATCH]

Steps, each measured process under /usr/bin/time (-l on macOS, -v on Linux):

  1. oracle   A pure-Python BLAKE3 compression chain (independent of Flock and
              of the Rust `blake3` crate) gives every boundary state; it is
              compared with `flock-tower-matched native` (Flock's compression
              and the `blake3` crate, which must agree with each other).
  2. ladders  Which leaf sizes the tower's FastAffine leaf profile accepts, for
              the BLAKE3 leaf and a compiler-style SHA-256 leaf.
  3. probes   The upstream example on shapes the driver must refuse.
  4. example  The UNMODIFIED upstream example
              `tower N 1024 chain128 verify` for N in --leaves, --reps times in
              rotated order, then `... verify checked` once per N.
  5. matched  `flock-tower-matched`: the same tower through the public API with
              the prover and the verifier in separate processes, and the same
              leaves proved independently and verified as a list. Rotated order;
              the tower and the leaves alternate which goes first.

Proof files go to --work (default: a scratch directory) and only their sizes
and SHA-256 are kept. Results: manifest.json, oracle.json, ladders.json,
runs.csv (one row per process), summary.json and summary.csv, and the raw
stdout, stderr and time output of every process.
"""
import argparse
import csv
import datetime
import hashlib
import json
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
FLOCK = os.path.dirname(HERE)
UPSTREAM = os.path.join(FLOCK, "upstream")
REV = "d5050a6baaccec3270c0609dd74c9f8d75dd5f24"
TARGET = os.path.join(HERE, "target-native")
EXAMPLE = os.path.join(TARGET, "release", "examples", "tower")
MATCHED = os.path.join(TARGET, "release", "flock-tower-matched")
MACOS = sys.platform == "darwin"
# The label of every output: runs on macOS are development checks only.
NOTE = "Mac, development only" if MACOS else "Linux run; the host is described under machine"
TOOLCHAIN = "1.100.1"


# ---------------------------------------------------------------------------
# An independent BLAKE3 compression (BLAKE3 spec, section 2.2)
# ---------------------------------------------------------------------------

IV = [0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A, 0x510E527F, 0x9B05688C, 0x1F83D9AB, 0x5BE0CD19]
PERM = [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8]
CHUNK_START, CHUNK_END, ROOT = 1, 2, 8
MASK = 0xFFFFFFFF


def _g(s, a, b, c, d, x, y):
    s[a] = (s[a] + s[b] + x) & MASK
    v = s[d] ^ s[a]
    s[d] = ((v >> 16) | (v << 16)) & MASK
    s[c] = (s[c] + s[d]) & MASK
    v = s[b] ^ s[c]
    s[b] = ((v >> 12) | (v << 20)) & MASK
    s[a] = (s[a] + s[b] + y) & MASK
    v = s[d] ^ s[a]
    s[d] = ((v >> 8) | (v << 24)) & MASK
    s[c] = (s[c] + s[d]) & MASK
    v = s[b] ^ s[c]
    s[b] = ((v >> 7) | (v << 25)) & MASK


def compress(cv, m, counter, block_len, flags):
    """The full 16-word output of the BLAKE3 compression function."""
    s = list(cv) + IV[:4] + [counter & MASK, (counter >> 32) & MASK, block_len, flags]
    m = list(m)
    for r in range(7):
        _g(s, 0, 4, 8, 12, m[0], m[1])
        _g(s, 1, 5, 9, 13, m[2], m[3])
        _g(s, 2, 6, 10, 14, m[4], m[5])
        _g(s, 3, 7, 11, 15, m[6], m[7])
        _g(s, 0, 5, 10, 15, m[8], m[9])
        _g(s, 1, 6, 11, 12, m[10], m[11])
        _g(s, 2, 7, 8, 13, m[12], m[13])
        _g(s, 3, 4, 9, 14, m[14], m[15])
        if r < 6:
            m = [m[i] for i in PERM]
    return [s[i] ^ s[i + 8] for i in range(8)] + [s[i + 8] ^ cv[i] for i in range(8)]


def state_hex(words):
    return b"".join(w.to_bytes(4, "little") for w in words).hex()


def blake3_selftest():
    """BLAKE3 of the empty input, the spec's first test vector."""
    out = compress(IV, [0] * 16, 0, 0, CHUNK_START | CHUNK_END | ROOT)
    got = state_hex(out[:8])
    want = "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262"
    assert got == want, f"BLAKE3('') = {got}, want {want}"
    return got


def oracle_boundaries(n_leaves, blocks):
    """h_0 .. h_n, with h_{i+1} = compress(IV, h_i, 0, 64, CHUNK_START|CHUNK_END|ROOT)."""
    h = [0] * 16
    out = [state_hex(h)]
    for _ in range(n_leaves):
        for _ in range(blocks):
            h = compress(IV, h, 0, 64, CHUNK_START | CHUNK_END | ROOT)
        out.append(state_hex(h))
    return out


# ---------------------------------------------------------------------------
# Processes
# ---------------------------------------------------------------------------

def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sh(cmd, cwd=None):
    r = subprocess.run(cmd, shell=True, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    return r.stdout.strip()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def cargo_env():
    env = dict(os.environ)
    env["PATH"] = os.path.expanduser("~/.cargo/bin") + os.pathsep + env.get("PATH", "")
    env["RUSTUP_TOOLCHAIN"] = TOOLCHAIN
    env["RUSTFLAGS"] = "-C target-cpu=native"
    env["CARGO_TARGET_DIR"] = TARGET
    return env


def upstream_state():
    head = sh(f"git -C '{UPSTREAM}' rev-parse HEAD")
    dirty = sh(f"git -C '{UPSTREAM}' status --porcelain")
    return {"head": head, "clean": dirty == "", "status": dirty}


def build():
    st = upstream_state()
    if st["head"] != REV or not st["clean"]:
        sys.exit(f"Expected a clean Flock checkout at {REV} in {UPSTREAM}: {st}")
    env = cargo_env()
    jobs = os.environ.get("JOBS", "8")
    # The upstream example exactly as `cargo run --release --example tower`
    # builds it, but into a target directory outside the checkout. Run from
    # this directory so no cargo config inside the checkout applies; RUSTFLAGS
    # carries the same `-C target-cpu=native` as upstream's .cargo/config.toml.
    cmds = [
        ["cargo", "build", "--release", "--locked", "--example", "tower",
         "--manifest-path", os.path.join(UPSTREAM, "Cargo.toml"), "-p", "flock-prover", "-j", jobs],
        ["cargo", "build", "--release", "--locked",
         "--manifest-path", os.path.join(HERE, "matched", "Cargo.toml"), "-j", jobs],
    ]
    for c in cmds:
        print("+", " ".join(c), flush=True)
        subprocess.run(c, cwd=HERE, env=env, check=True)
    st = upstream_state()
    if not st["clean"]:
        sys.exit(f"The build changed the upstream checkout: {st}")


TIME_KEYS_MAC = {
    "maximum resident set size": "maxrss_bytes",
    "peak memory footprint": "peak_footprint_bytes",
    "instructions retired": "instructions",
    "cycles elapsed": "cycles",
    "involuntary context switches": "invol_ctx",
}


def parse_time(path):
    out = {}
    txt = open(path).read() if os.path.exists(path) else ""
    if MACOS:
        m = re.search(r"([\d.]+) real\s+([\d.]+) user\s+([\d.]+) sys", txt)
        if m:
            out.update(wall_s=float(m.group(1)), user_s=float(m.group(2)), sys_s=float(m.group(3)))
        for line in txt.splitlines():
            parts = line.strip().split(None, 1)
            if len(parts) == 2 and parts[1] in TIME_KEYS_MAC and parts[0].isdigit():
                out[TIME_KEYS_MAC[parts[1]]] = int(parts[0])
    else:
        for line in txt.splitlines():
            k, _, v = line.strip().partition(": ")
            if k == "Maximum resident set size (kbytes)":
                out["maxrss_bytes"] = int(v) * 1024
            elif k == "Elapsed (wall clock) time (h:mm:ss or m:ss)":
                secs = 0.0
                for p in v.split(":"):
                    secs = secs * 60 + float(p)
                out["wall_s"] = secs
            elif k == "User time (seconds)":
                out["user_s"] = float(v)
            elif k == "System time (seconds)":
                out["sys_s"] = float(v)
    return out


def run_process(cmd, outdir, threads, extra_env=None):
    """Run one measured process; keep its stdout, stderr and time output."""
    os.makedirs(outdir, exist_ok=True)
    env = dict(os.environ)
    env["RAYON_NUM_THREADS"] = str(threads)
    env.update(extra_env or {})
    tfile = os.path.join(outdir, "time.txt")
    timer = ["/usr/bin/time", "-l", "-o", tfile] if MACOS else ["/usr/bin/time", "-v", "-o", tfile]
    load0 = os.getloadavg()
    t0 = time.time()
    with open(os.path.join(outdir, "stdout.txt"), "w") as so, open(os.path.join(outdir, "stderr.txt"), "w") as se:
        p = subprocess.run(timer + cmd, stdout=so, stderr=se, env=env)
    shown = [os.path.relpath(c, HERE) if os.path.isabs(c) and c.startswith(HERE) else c for c in cmd]
    rec = {"cmd": " ".join(shown), "exit": p.returncode, "started_utc": datetime.datetime.fromtimestamp(t0, datetime.timezone.utc)
           .strftime("%Y-%m-%dT%H:%M:%SZ"), "host_wall_s": time.time() - t0,
           "loadavg_before": load0[0], "loadavg_after": os.getloadavg()[0],
           "env": " ".join(f"{k}={v}" for k, v in {"RAYON_NUM_THREADS": str(threads), **(extra_env or {})}.items())}
    rec.update(parse_time(tfile))
    return rec


def last_json(path):
    """The last top-level JSON object on stdout (the tower prints census lines first)."""
    txt = open(path).read()
    i = txt.rfind("\n{")
    return json.loads(txt[i + 1:] if i >= 0 else txt)


# ---------------------------------------------------------------------------
# The upstream example's report
# ---------------------------------------------------------------------------

RE_TOWER = re.compile(r"TOWER (\w+) \((\w+) self-checks\): (\d+) leaves x (\d+) compressions = (\d+) total")
RE_HEND = re.compile(r"h_end = ([0-9a-f]{16})\.\. \(== H\^(\d+)\(h_start\)\)")
RE_ROOT = re.compile(r"ONE root proof: ([\d.]+) KiB \| setup ([\d.]+)s \(once\) \| ONLINE prove ([\d.]+)s = "
                     r"(\d+)k compressions/s \| root discharge ([\d.]+)s")
RE_VER = re.compile(r"VERIFIED STANDALONE .*: bundle ([\d.]+) KiB \| vk generate ([\d.]+)s \(one-time\) \| "
                    r"verify ([\d.]+)s \| statement certified")
RE_NODE = re.compile(r"PER PROOF \(online\): fold (\d+) \+ child tapes (\d+) \+ witgen/trace (\d+) \+ witness asm (\d+)"
                     r" \+ prove (\d+) = (\d+) ms \| verify (\d+) ms \(DEFERRED (\d+) ms\) \| proof ([\d.]+) KiB")


def parse_example(path, n_leaves, verify):
    txt = open(path).read()
    out = {}
    m = RE_TOWER.search(txt)
    if m:
        out.update(config=m.group(1), self_checks=m.group(2), n_blocks=int(m.group(5)))
    m = RE_HEND.search(txt)
    if m:
        out["h_end_words01"] = m.group(1)
    m = RE_ROOT.search(txt)
    if m:
        out.update(root_proof_kib=float(m.group(1)), setup_s=float(m.group(2)), online_prove_s=float(m.group(3)),
                   root_discharge_s=float(m.group(5)))
    m = RE_VER.search(txt)
    if m:
        out.update(bundle_kib=float(m.group(1)), vk_generate_s=float(m.group(2)), verify_s=float(m.group(3)))
    # Node builds print one line each: the six-leaf setup tower's two nodes,
    # then the online tower's k - 1 (k = n_leaves / 2 first-level nodes), then
    # the verification key's two.
    nodes = [dict(zip(["fold", "child_tapes", "witgen", "witness_asm", "prove", "total", "verify", "deferred"],
                      map(int, g[:8])), proof_kib=float(g[8])) for g in RE_NODE.findall(txt)]
    k = n_leaves // 2
    want = 2 + (k - 1) + (2 if verify else 0)
    if len(nodes) == want:
        online = nodes[2:2 + k - 1]
        out["online_node_ms"] = [x["total"] for x in online]
        out["online_nodes_total_ms"] = sum(x["total"] for x in online)
    out["node_lines"] = len(nodes)
    out["envelope_lines"] = txt.count("[envelope rows live/target]")
    return out


def words01(state_hex_str):
    """The example prints h_end[0] and h_end[1] as 8-digit hex words."""
    b = bytes.fromhex(state_hex_str)
    return "".join(f"{int.from_bytes(b[4 * i:4 * i + 4], 'little'):08x}" for i in range(2))


# ---------------------------------------------------------------------------
# Summaries
# ---------------------------------------------------------------------------

def stats(v):
    v = [x for x in v if x is not None]
    if not v:
        return None
    return {"median": statistics.median(v), "min": min(v), "max": max(v), "n": len(v)}


def write_csv(path, rows):
    cols = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in cols})


def machine():
    info = {"platform": platform.platform(), "python": platform.python_version(), "utc": utc_now()}
    if MACOS:
        for k in ["machdep.cpu.brand_string", "hw.model", "hw.ncpu", "hw.perflevel0.physicalcpu",
                  "hw.perflevel1.physicalcpu", "hw.memsize"]:
            info[k] = sh(f"sysctl -n {k}")
        info["sw_vers"] = sh("sw_vers")
    else:
        info["lscpu"] = sh("lscpu")
        info["meminfo"] = sh("head -3 /proc/meminfo")
    env = cargo_env()
    info["rustc"] = subprocess.run(["rustc", "-vV"], env=env, stdout=subprocess.PIPE, text=True).stdout
    info["cargo"] = subprocess.run(["cargo", "-V"], env=env, stdout=subprocess.PIPE, text=True).stdout.strip()
    info["uptime"] = sh("uptime")
    info["top_processes"] = sh("ps -Ao pid,pcpu,rss,etime,comm -r | head -12")
    return info


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", default=None, help="where proof files go (default: OUT-work in the scratch dir)")
    ap.add_argument("--leaves", type=int, nargs="+", default=[4, 6, 8])
    ap.add_argument("--blocks", type=int, default=1024)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--verify-reps", type=int, default=5, help="in-process verifications per verifier process")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--extra-env", nargs="*", default=[], metavar="KEY=VALUE",
                    help="set in every measured process, e.g. TOWER_LEAF_ZC=rs TOWER_OUTER_ZC=rs")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--skip", nargs="*", default=[], choices=["probes", "example", "checked", "matched", "ladders"])
    a = ap.parse_args()

    out = os.path.abspath(a.out)
    if os.path.exists(out):
        sys.exit(f"{out} exists; pick a new run directory")
    os.makedirs(out)
    work = os.path.abspath(a.work or os.path.join(os.environ.get("TMPDIR", "/tmp"), "flock-recursive-work",
                                                  os.path.basename(out)))
    os.makedirs(work, exist_ok=True)
    if a.build:
        build()
    for b in (EXAMPLE, MATCHED):
        if not os.path.exists(b):
            sys.exit(f"missing {b}: run with --build")

    manifest = {
        "args": vars(a), "started_utc": utc_now(), "upstream": upstream_state(), "upstream_rev_expected": REV,
        "binaries": {os.path.relpath(b, HERE): sha256_file(b) for b in (EXAMPLE, MATCHED)},
        "sources": {p: sha256_file(os.path.join(HERE, p)) for p in ["run.py", "matched/src/main.rs",
                                                                     "matched/Cargo.toml", "matched/Cargo.lock"]},
        "repo_head": sh(f"git -C '{HERE}' rev-parse HEAD"),
        "repo_status_recursive": sh(f"git -C '{HERE}' status --porcelain -- ."),
        "build": {"toolchain": TOOLCHAIN, "RUSTFLAGS": "-C target-cpu=native", "profile": "release (default)",
                  "example": "cargo build --release --locked --example tower --manifest-path upstream/Cargo.toml"
                             " -p flock-prover", "CARGO_TARGET_DIR": os.path.relpath(TARGET, HERE)},
        "machine": machine(),
        "note": NOTE,
    }
    json.dump(manifest, open(os.path.join(out, "manifest.json"), "w"), indent=1)

    extra = dict(kv.split("=", 1) for kv in a.extra_env)
    rows = []

    def run(cmd, outdir, threads):
        return run_process(cmd, outdir, threads, extra)

    def keep(rec):
        rows.append(rec)
        write_csv(os.path.join(out, "runs.csv"), rows)

    # 1. The oracle.
    t = time.time()
    selftest = blake3_selftest()
    nmax = max(a.leaves)
    bounds = oracle_boundaries(nmax, a.blocks)
    oracle_s = time.time() - t
    rec = run([MATCHED, "native", "--leaves", str(nmax), "--blocks", str(a.blocks)],
              os.path.join(out, "oracle", "rust-native"), a.threads)
    rust = last_json(os.path.join(out, "oracle", "rust-native", "stdout.txt"))
    oracle = {"python_blake3_empty": selftest, "python_s": oracle_s, "blocks_per_leaf": a.blocks,
              "boundaries": bounds, "rust_native_agrees": rust["boundaries"] == bounds}
    json.dump(oracle, open(os.path.join(out, "oracle.json"), "w"), indent=1)
    if not oracle["rust_native_agrees"]:
        sys.exit("the Python BLAKE3 chain and the Rust native chain disagree")
    expect = {n: {"h_end": bounds[n], "n_blocks": n * a.blocks} for n in a.leaves}

    # 2. Ladders.
    if "ladders" not in a.skip:
        d = os.path.join(out, "ladders")
        rec = run([MATCHED, "ladders"], d, a.threads)
        rec.update(step="ladders")
        keep(rec)
        shutil.copy(os.path.join(d, "stdout.txt"), os.path.join(out, "ladders.json"))

    # 3. Shapes the driver must refuse.
    if "probes" not in a.skip:
        probes = [(2, a.blocks, "n_leaves must be even and >= 4"), (3, a.blocks, "n_leaves must be even and >= 4"),
                  (5, a.blocks, "n_leaves must be even and >= 4"), (4, 512, "no FastAffine leaf"),
                  (4, 2048, "no FastAffine leaf"), (4, 4096, "no FastAffine leaf")]
        for n, b, want in probes:
            d = os.path.join(out, "probes", f"tower-{n}x{b}")
            rec = run([EXAMPLE, str(n), str(b), "chain128"], d, a.threads)
            err = open(os.path.join(d, "stderr.txt")).read()
            rec.update(step="probe", n_leaves=n, blocks=b, expected=want,
                       refused=rec["exit"] != 0 and want in err)
            keep(rec)

    # 4. The upstream example.
    if "example" not in a.skip:
        for r in range(a.reps):
            order = a.leaves[r % len(a.leaves):] + a.leaves[:r % len(a.leaves)]
            for n in order:
                d = os.path.join(out, "example", f"tower-{n}x{a.blocks}-verify-r{r + 1}")
                rec = run([EXAMPLE, str(n), str(a.blocks), "chain128", "verify"], d, a.threads)
                rec.update(step="example", n_leaves=n, blocks=a.blocks, flags="verify", rep=r + 1)
                rec.update(parse_example(os.path.join(d, "stdout.txt"), n, True))
                rec["h_end_ok"] = rec.get("h_end_words01") == words01(expect[n]["h_end"]) and \
                    rec.get("n_blocks") == expect[n]["n_blocks"]
                keep(rec)
    if "checked" not in a.skip:
        for n in a.leaves:
            d = os.path.join(out, "example", f"tower-{n}x{a.blocks}-verify-checked")
            rec = run([EXAMPLE, str(n), str(a.blocks), "chain128", "verify", "checked"], d, a.threads)
            rec.update(step="example-checked", n_leaves=n, blocks=a.blocks, flags="verify checked", rep=1)
            rec.update(parse_example(os.path.join(d, "stdout.txt"), n, True))
            rec["h_end_ok"] = rec.get("h_end_words01") == words01(expect[n]["h_end"]) and \
                rec.get("n_blocks") == expect[n]["n_blocks"]
            keep(rec)

    # 5. The matched comparison.
    if "matched" not in a.skip:
        for r in range(a.reps):
            order = a.leaves[r % len(a.leaves):] + a.leaves[:r % len(a.leaves)]
            for n in order:
                claim = ["--claim-h-end", expect[n]["h_end"], "--claim-n-blocks", str(expect[n]["n_blocks"])]
                tamper = ["--tamper"] if r == 0 else []
                kinds = ["tower", "leaves"] if r % 2 == 0 else ["leaves", "tower"]
                for kind in kinds:
                    wdir = os.path.join(work, f"{kind}-{n}-r{r + 1}")
                    d = os.path.join(out, "matched", f"{kind}-prove-{n}x{a.blocks}-r{r + 1}")
                    rec = run([MATCHED, f"{kind}-prove", "--leaves", str(n), "--blocks", str(a.blocks), "--out", wdir],
                              d, a.threads)
                    j = last_json(os.path.join(d, "stdout.txt")) if rec["exit"] == 0 else {}
                    fname = "root.bin" if kind == "tower" else "leaves.bin"
                    fpath = os.path.join(wdir, fname)
                    rec.update(step=f"{kind}-prove", n_leaves=n, blocks=a.blocks, rep=r + 1,
                               setup_s=j.get("setup_s"), online_prove_s=j.get("online_prove_s"),
                               root_discharge_s=j.get("root_discharge_s"), encode_s=j.get("encode_s"),
                               bytes=os.path.getsize(fpath) if os.path.exists(fpath) else None,
                               bytes_sha256=sha256_file(fpath) if os.path.exists(fpath) else None,
                               root_proof_kib=j.get("root_proof_kib"), proof_bytes=j.get("proof_bytes"),
                               state_bytes=j.get("state_bytes"), framing_bytes=j.get("framing_bytes"),
                               rusage_maxrss_bytes=j.get("maxrss_bytes"),
                               maxrss_after_setup_bytes=j.get("maxrss_bytes_after_setup"),
                               h_end_ok=(j.get("statement", {}).get("h_end") == expect[n]["h_end"] and
                                         j.get("statement", {}).get("n_blocks") == expect[n]["n_blocks"]))
                    if kind == "leaves" and j:
                        per = j["per_leaf"]
                        rec.update(leaf_prove_ms=[x["prove_ms"] for x in per],
                                   leaf_total_ms=[x["total_ms"] for x in per],
                                   leaf_proof_bytes=per[0]["proof_bytes"],
                                   leaf_circuit_digest=j["leaf"]["circuit_digest"],
                                   leaf_registry_digest=j["leaf"]["registry_digest"],
                                   leaf_dense_m=j["leaf"]["dense_m"], leaf_zerocheck=j["leaf"]["zerocheck"])
                    keep(rec)
                    d = os.path.join(out, "matched", f"{kind}-verify-{n}x{a.blocks}-r{r + 1}")
                    rec = run([MATCHED, f"{kind}-verify", "--file", fpath, "--blocks", str(a.blocks),
                               "--reps", str(a.verify_reps)] + claim + tamper, d, a.threads)
                    j = last_json(os.path.join(d, "stdout.txt")) if rec["exit"] == 0 else {}
                    vs = j.get("verify_s") or []
                    rec.update(step=f"{kind}-verify", n_leaves=n, blocks=a.blocks, rep=r + 1,
                               bytes=j.get("bytes"),
                               setup_s=j.get("vk_generate_s") if kind == "tower" else j.get("setup_s"),
                               verify_first_s=vs[0] if vs else None,
                               verify_median_s=statistics.median(vs) if vs else None,
                               verify_all_s=vs, rusage_maxrss_bytes=j.get("maxrss_bytes"),
                               tamper_all_rejected=(j.get("tamper") or {}).get("all_rejected"),
                               tamper_cases=len((j.get("tamper") or {}).get("cases", [])) or None)
                    if kind == "tower" and j:
                        fp = j["vk_fingerprint"]
                        rec.update(vk_chain_circuit=fp["chain_circuit"], vk_chain_registry=fp["chain_registry"],
                                   vk_publics_len=fp["publics_len"])
                    st = j.get("statement", {})
                    rec["h_end_ok"] = st.get("h_end") == expect[n]["h_end"] and \
                        st.get("n_blocks") == expect[n]["n_blocks"]
                    keep(rec)

    manifest["finished_utc"] = utc_now()
    manifest["upstream_after"] = upstream_state()
    json.dump(manifest, open(os.path.join(out, "manifest.json"), "w"), indent=1)
    summarize(out, rows, a)


def summarize(out, rows, a):
    summary = {"note": f"{NOTE}; RAYON_NUM_THREADS={a.threads}", "configs": {}}
    flat = []
    for n in a.leaves:
        cfg = {}
        ex = [r for r in rows if r.get("step") == "example" and r.get("n_leaves") == n]
        ck = [r for r in rows if r.get("step") == "example-checked" and r.get("n_leaves") == n]
        for name, sel in [("example", ex), ("example_checked", ck)]:
            if not sel:
                continue
            cfg[name] = {k: stats([r.get(k) for r in sel]) for k in
                         ["setup_s", "online_prove_s", "root_discharge_s", "vk_generate_s", "verify_s",
                          "root_proof_kib", "bundle_kib", "online_nodes_total_ms", "wall_s", "maxrss_bytes",
                          "peak_footprint_bytes"]}
            cfg[name]["all_ok"] = all(r["exit"] == 0 and r.get("h_end_ok") for r in sel)
        for step in ["tower-prove", "tower-verify", "leaves-prove", "leaves-verify"]:
            sel = [r for r in rows if r.get("step") == step and r.get("n_leaves") == n]
            if not sel:
                continue
            keys = ["setup_s", "online_prove_s", "root_discharge_s", "encode_s", "bytes", "verify_first_s",
                    "verify_median_s", "wall_s", "maxrss_bytes", "peak_footprint_bytes"]
            cfg[step] = {k: stats([r.get(k) for r in sel]) for k in keys}
            cfg[step]["all_ok"] = all(r["exit"] == 0 and r.get("h_end_ok") for r in sel)
            cfg[step]["bytes_sha256_distinct"] = len({r.get("bytes_sha256") for r in sel if r.get("bytes_sha256")})
            tam = [r.get("tamper_all_rejected") for r in sel if r.get("tamper_all_rejected") is not None]
            if tam:
                cfg[step]["tamper_all_rejected"] = all(tam)
            if step == "leaves-prove":
                cfg[step]["leaf_prove_ms_per_leaf"] = stats([x for r in sel for x in r.get("leaf_prove_ms", [])])
                cfg[step]["leaf_proof_bytes"] = sel[0].get("leaf_proof_bytes")
                cfg[step]["leaf_circuit_digest"] = sel[0].get("leaf_circuit_digest")
            if step == "tower-verify":
                cfg[step]["vk_chain_circuit"] = sel[0].get("vk_chain_circuit")
        tp, lp = cfg.get("tower-prove"), cfg.get("leaves-prove")
        tv, lv = cfg.get("tower-verify"), cfg.get("leaves-verify")
        if tp and lp and tv and lv:
            med = lambda s, k: (s.get(k) or {}).get("median")
            cfg["derived"] = {
                "aggregation_s_median_diff": med(tp, "online_prove_s") - med(lp, "online_prove_s"),
                "prover_ratio_tower_over_leaves": med(tp, "online_prove_s") / med(lp, "online_prove_s"),
                "bytes_ratio_tower_over_leaves": med(tp, "bytes") / med(lp, "bytes"),
                "verify_ratio_leaves_over_tower": med(lv, "verify_median_s") / med(tv, "verify_median_s"),
                "same_leaf_circuit": cfg["leaves-prove"].get("leaf_circuit_digest") ==
                cfg["tower-verify"].get("vk_chain_circuit"),
            }
        summary["configs"][str(n)] = cfg
        for name, block in cfg.items():
            if name == "derived":
                flat.append({"n_leaves": n, "what": name, **block})
                continue
            row = {"n_leaves": n, "what": name}
            for k, v in block.items():
                if isinstance(v, dict):
                    row[f"{k}_median"] = v["median"]
                    row[f"{k}_min"] = v["min"]
                    row[f"{k}_max"] = v["max"]
                    row[f"{k}_n"] = v["n"]
                else:
                    row[k] = v
            flat.append(row)
    probes = [r for r in rows if r.get("step") == "probe"]
    summary["probes"] = [{k: r.get(k) for k in ["n_leaves", "blocks", "expected", "refused", "exit", "wall_s"]}
                         for r in probes]
    json.dump(summary, open(os.path.join(out, "summary.json"), "w"), indent=1)
    write_csv(os.path.join(out, "summary.csv"), flat)


if __name__ == "__main__":
    main()
