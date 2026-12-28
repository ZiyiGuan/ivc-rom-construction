#!/bin/sh
# Run from any directory. For an offline run, set CARGO_NET_OFFLINE=true.
set -eu
cd "$(dirname "$0")/.."
root=$PWD
export RAYON_NUM_THREADS="${RAYON_NUM_THREADS:-4}"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$root/prover/hashchain/target}"
case "$CARGO_TARGET_DIR" in
    /*) ;;
    *) CARGO_TARGET_DIR="$root/$CARGO_TARGET_DIR" ;;
esac
(
    cd prover
    cargo test --locked --release
    if [ "${PARITY:-0}" = 1 ]; then
        "${CXX:-c++}" -DIVC_SHORT17_PRODUCT -O3 -std=c++17 -pthread \
            ../checks/parity/short17/rust/reference.cpp -o "$CARGO_TARGET_DIR/reference"
        IVC17_REFERENCE="$CARGO_TARGET_DIR/reference" cargo test --locked --release --test parity -- --ignored
    fi
    cd hashchain
    cargo test --locked --release --features hw-sha,heap --lib --bin background_sha256 -- --test-threads=1
    cargo build --locked --release --features hw-sha,heap --bin background_sha256
)
binary="$CARGO_TARGET_DIR/release/background_sha256"
python3 -IB scripts/run.py --binary "$binary" --fixtures
python3 -IB scripts/run.py --binary "$binary" --n 1024
python3 -IB scripts/run.py --binary "$binary" --n 1024 --low-memory --bounded
(
    cd checks
    for script in limb.py limb_ext.py limb_rabin.py lengths.py losses.py; do
        python3 -IB "$script"
    done
)
python3 -IB results/followup/test_check_flock_prefix.py
python3 -IB results/paper_tables.py
python3 -B results/reproduce.py
