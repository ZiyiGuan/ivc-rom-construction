#!/bin/sh
# Builds the SP1 baseline on the benchmark machine: the three guest ELFs (succinct toolchain, from
# host/build.rs through sp1-build) and the host binary host/target/release/sp1_chain.
# Compilation needs no proving lock; it runs at nice 10 with at most 4 jobs (CARGO_BUILD_JOBS=4).
# Writes build-info-<variant>.json (versions, SHA-256 of the binary and the ELFs, rustflags).
# Usage: ./build.sh            default build, no target-cpu flag, into
#                              host/target; uses the committed lock files (--locked)
#        ./build.sh --avx512   SP1's recommended CPU build for AVX-512 machines (SP1 docs,
#                              "Hardware Acceleration"): RUSTFLAGS="-C target-cpu=native
#                              -C target-feature=+avx512f", into host/target-avx512
# The guest ELFs do not depend on the variant (sp1-build sets the guest's own rustflags).
set -eu
DIR=$(cd "$(dirname "$0")" && pwd)
export PATH="$HOME/.cargo/bin:$PATH:$HOME/.sp1/bin"
export RUSTUP_TOOLCHAIN=1.100.1
export CARGO_BUILD_JOBS=4
VARIANT=default
case "${1:-}" in
  "") ;;
  --avx512)
    VARIANT=avx512
    export RUSTFLAGS="-C target-cpu=native -C target-feature=+avx512f"
    export CARGO_TARGET_DIR="$DIR/host/target-avx512" ;;
  *) echo "Usage: ./build.sh [--avx512]" >&2; exit 2 ;;
esac
# The sha2 patch must be used (SP1 docs: no [[patch.unused]], git source with the tag).
if grep -q 'patch.unused' "$DIR/guest/Cargo.lock"; then echo "sha2 patch unused" >&2; exit 3; fi
grep -A2 '^name = "sha2"' "$DIR/guest/Cargo.lock" | grep -q 'patch-sha2-0.10.9-sp1-6.10.0' || {
  echo "guest sha2 does not resolve to the SP1 patch" >&2; exit 3; }
start=$(date +%s)
(cd "$DIR/host" && nice -n 10 cargo build --release --locked)
end=$(date +%s)
BIN="${CARGO_TARGET_DIR:-$DIR/host/target}/release/sp1_chain"
[ -x "$BIN" ] || { echo "build failed, see build.log" >&2; exit 1; }
ELFDIR="$DIR/guest/target/elf-compilation/riscv64im-succinct-zkvm-elf/release"
python3 -I - "$DIR" "$BIN" "$ELFDIR" "$((end - start))" "$VARIANT" <<'EOF'
import hashlib, json, os, subprocess, sys
d, binp, elfdir, secs, variant = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5]
def sh(cmd, env=None):
    e = dict(os.environ); e.update(env or {})
    r = subprocess.run(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True, env=e)
    return r.stdout.strip()
def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()
elfs = {}
for name in ("chain-every", "chain-step", "chain-agg"):
    p = os.path.join(elfdir, name)
    elfs[name] = {"path": p, "bytes": os.path.getsize(p), "sha256": sha(p)} if os.path.exists(p) else None
lock = open(os.path.join(d, "guest", "Cargo.lock")).read()
sha2 = [b for b in lock.split("[[package]]") if 'name = "sha2"' in b]
info = {
    "variant": variant,
    "build_seconds": secs,
    "host_rustc": sh("rustc --version"), "host_cargo": sh("cargo --version"),
    "guest_rustc": sh("rustc --version", {"RUSTUP_TOOLCHAIN": "succinct"}),
    "cargo_prove": sh("cargo prove --version"),
    "binary": {"path": binp, "bytes": os.path.getsize(binp), "sha256": sha(binp)},
    "elfs": elfs,
    "guest_sha2_lock_entries": [x.strip() for x in sha2],
    "host_lock_sha256": sha(os.path.join(d, "host", "Cargo.lock")),
    "guest_lock_sha256": sha(os.path.join(d, "guest", "Cargo.lock")),
    "rustflags": os.environ.get("RUSTFLAGS", ""),
    "cpu": sh("lscpu | grep -E 'Model name|^CPU\\(s\\)|Thread|Flags' | cut -c1-200"),
}
json.dump(info, open(os.path.join(d, "build-info-%s.json" % variant), "w"), indent=1)
print(json.dumps({k: info[k] for k in ("build_seconds", "host_rustc", "guest_rustc", "cargo_prove")}))
print(json.dumps(elfs))
EOF
