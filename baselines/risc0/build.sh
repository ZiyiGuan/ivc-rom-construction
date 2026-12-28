#!/usr/bin/env bash
# Builds the RISC Zero baseline ON the benchmark machine and records build-info.json.
# Usage: ./build.sh [--locked]      (nice 10, CARGO_BUILD_JOBS=4 unless set; CPU only)
# Compilation is pinned to CPUs ${BUILD_CPUS:-4-7,12-15}, away from the measured CPUs 0-3.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
export PATH="$HOME/.cargo/bin:$HOME/.risc0/bin:$PATH"
export CARGO_BUILD_JOBS=${CARGO_BUILD_JOBS:-4}
unset RISC0_DEV_MODE RISC0_PROVER BONSAI_API_KEY BONSAI_API_URL || true
LOCKED=""
[ "${1:-}" = "--locked" ] && LOCKED="--locked"
cd "$HERE/hashchain"
t0=$(date +%s)
taskset -c "${BUILD_CPUS:-4-7,12-15}" nice -n 10 cargo build --release $LOCKED --bin r0_hashchain --bin r0_verify --bin r0_soundness
t1=$(date +%s)
BIN="$HERE/hashchain/target/release"
INFO=$("$BIN/r0_verify" --info)
python3 -I - "$HERE" "$INFO" "$((t1 - t0))" <<'PY'
import hashlib, json, os, platform, subprocess, sys
here, info, secs = sys.argv[1], json.loads(sys.argv[2]), int(sys.argv[3])
def run(*c):
    try:
        return subprocess.run(c, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True).stdout.strip()
    except OSError as e:
        return "unavailable: %s" % e
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()
lock = open(os.path.join(here, "hashchain", "Cargo.lock")).read()
pk = {}
for blk in lock.split("[[package]]")[1:]:
    name = ver = None
    for line in blk.splitlines():
        if line.startswith("name = "): name = line.split('"')[1]
        if line.startswith("version = "): ver = line.split('"')[1]
    if name and (name.startswith("risc0") or name in ("rayon", "bincode", "sha2")):
        pk[name] = ver
binp = os.path.join(here, "hashchain", "target", "release")
out = {
    "guest": info,
    "host_rustc": run(os.path.expanduser("~/.cargo/bin/rustc"), "--version"),
    "risc0_rustc": run(os.path.expanduser("~/.risc0/toolchains/v1.97.0-rust-x86_64-unknown-linux-gnu/bin/rustc"), "--version"),
    "rzup_show": run(os.path.expanduser("~/.risc0/bin/rzup"), "show"),
    "cargo_risczero": run(os.path.expanduser("~/.cargo/bin/cargo"), "risczero", "--version"),
    "lock_versions": pk,
    "features": "risc0-zkvm: default-features=false, features=[prove, std, disable-dev-mode] (no cuda, metal or bonsai)",
    "rustflags": os.environ.get("RUSTFLAGS", ""),
    "profile": "release (lto = true, debug = 1)",
    "binaries": {b: {"path": os.path.join(binp, b), "sha256": sha(os.path.join(binp, b))} for b in ("r0_hashchain", "r0_verify", "r0_soundness")},
    "build_seconds": secs,
    "machine": {"uname": " ".join(platform.uname()), "cpu": run("sh", "-c", "lscpu | grep 'Model name'")},
}
with open(os.path.join(here, "build-info.json"), "w") as f:
    json.dump(out, f, indent=1)
print(json.dumps(out, indent=1))
PY
