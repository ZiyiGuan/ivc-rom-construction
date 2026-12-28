SUM=8a586ade43183ef0ba42733afaa5c178cbdd04123ed163f91b079d1a43319b9e
T=$HOME/art3
mkdir -p "$OUT"
echo "$SUM  $HOME/art3.tar.gz" | sha256sum -c -
rm -rf "$T"; mkdir -p "$T"; tar xzf "$HOME/art3.tar.gz" -C "$T"
cd "$T/ivc-rom-artifact"
cp PUSH_INFO.json "$OUT/PUSH_INFO.json"
git clone -q "$HOME/art/ivc-rom-artifact/baselines/flock/upstream" baselines/flock/upstream
git -C baselines/flock/upstream checkout -q --detach d5050a6baaccec3270c0609dd74c9f8d75dd5f24
F=$PWD/baselines/flock
export RUSTFLAGS="-C target-cpu=native" RUSTUP_TOOLCHAIN=1.100.1
set -x
(cd baselines && JOBS=12 ./flock/build.sh)
(cd "$F" && env CARGO_TARGET_DIR="$F/compiler/target-native-blake3" cargo build --release --locked -j 12 --features blake3-chain --manifest-path compiler/chain/Cargo.toml)
(cd "$F" && env CARGO_TARGET_DIR="$F/compiler/target-native-blake3" cargo test --release --locked -j 12 --features blake3-chain --manifest-path compiler/chain/Cargo.toml) > "$OUT/cargo-test-blake3.log" 2>&1
(cd "$F" && env CARGO_TARGET_DIR="$F/compiler/target-native" cargo test --release --locked -j 12 --manifest-path compiler/chain/Cargo.toml) > "$OUT/cargo-test-sha256.log" 2>&1
(cd "$F" && env CARGO_TARGET_DIR="$F/compiler/target-native-blake3" taskset -c 0-3 cargo test --release --locked -j 12 --features blake3-chain \
  --manifest-path compiler/chain/Cargo.toml -- --ignored --nocapture native_step_cost) > "$OUT/native-step-cost.txt" 2>&1
test -z "$(git -C baselines/flock/upstream status --porcelain)"
set +x
unset RUSTFLAGS RUSTUP_TOOLCHAIN
H="taskset -c 4-7 python3 -I"
$H results/followup/flock_prefix.py --n 1024 4096 16384 --cutoff quarter zero --reps 1 --fresh none --out "$OUT/sha256-regression"
python3 - "$OUT/sha256-regression/updates.csv" "$R/e1-flock-main/updates.csv" > "$OUT/sha256-regression.txt" << 'PY'
import csv, sys
def table(p):
    return {(r["run_id"].rsplit("-r", 1)[0], int(r["t"])): r["prefix_sha256"] for r in csv.DictReader(open(p))}
new, old = table(sys.argv[1]), table(sys.argv[2])
diff = [k for k in new if old.get(k) != new[k]]
print("releases compared:", len(new), "byte differences:", len(diff), diff[:5])
assert new and not diff
PY
cat "$OUT/sha256-regression.txt"
$H results/followup/flock_prefix.py --hash blake3 --n 1024 4096 16384 --cutoff quarter zero --reps 3 --out "$OUT/e1-blake3"
$H results/followup/flock_prefix.py --hash blake3 --n 65536 --cutoff quarter zero --reps 3 --verify-reps 1 --out "$OUT/e1-blake3-long"
$H results/followup/flock_prefix.py --hash blake3 --n 4096 6144 8192 16384 65536 --every 1024 --cutoff zero --reps 3 --out "$OUT/tower-aligned"
for chain in blake3 sha256; do
  B=$F/compiler/target-native/release/flock-chain
  [ $chain = blake3 ] && B=$F/compiler/target-native-blake3/release/flock-chain
  for n in 1024 4096 8192 16384 65536; do
    D=$OUT/single/$chain-$n; mkdir -p "$D"
    RAYON_NUM_THREADS=4 /usr/bin/time -v -o "$D/prove.time.txt" taskset -c 0-3 "$B" prove --n $n --out "$D/proof" > "$D/prove.stdout" 2> "$D/prove.stderr"
    RAYON_NUM_THREADS=4 /usr/bin/time -v -o "$D/verify.time.txt" taskset -c 0-3 "$B" verify --dir "$D/proof" --reps 3 > "$D/verify.stdout" 2> "$D/verify.stderr"
  done
done
