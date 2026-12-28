#!/bin/sh
# Build both measured drivers against a single clean copy of Flock.
set -eu
cd "$(dirname "$0")"
rev=d5050a6baaccec3270c0609dd74c9f8d75dd5f24
if [ ! -d upstream/.git ] || [ "$(git -C upstream rev-parse HEAD)" != "$rev" ] ||
   [ -n "$(git -C upstream status --porcelain)" ]; then
    echo "Expected a clean Flock checkout at $rev in flock/upstream. See baselines/README.md." >&2
    exit 1
fi
export RUSTFLAGS="-C target-cpu=native"
export RUSTUP_TOOLCHAIN=1.100.1
for driver in standalone compiler; do
    CARGO_TARGET_DIR="$PWD/$driver/target-native" cargo build --release --locked \
        --manifest-path "$driver/chain/Cargo.toml" -j "${JOBS:-8}"
done
