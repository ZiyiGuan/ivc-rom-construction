[ -e "$HOME/AB_SETUP_OK" ] && { echo "already set up"; exit 0; }
mkdir -p "$OUT"
A=ivc-rom-artifact
(cd "$HOME/art2n/$A/baselines/nova" && RUSTFLAGS="-C target-cpu=x86-64-v4" cargo build --locked --release -j 7 --features kzg \
  --target-dir target-kzg --bin nova_sha256) > "$OUT/build-nova-v4.log" 2>&1 & n=$!
(cd "$HOME/art2/$A/baselines/flock" && CARGO_TARGET_DIR="$PWD/compiler/target-generic" RUSTUP_TOOLCHAIN=1.100.1 \
  cargo build --release --locked --manifest-path compiler/chain/Cargo.toml -j 7) > "$OUT/build-flock-generic.log" 2>&1 & g=$!
wait $n
wait $g || echo "FLOCK_GENERIC_BUILD_FAILED" | tee "$OUT/flock-generic.FAILED"
for f in "$HOME/art2/$A/prover/hashchain/target/release/background_sha256" "$HOME/art2n/$A/prover/hashchain/target/release/background_sha256" \
  "$HOME/art2l/$A/prover/hashchain/target/release/background_sha256" "$HOME/art2/$A/baselines/plonky2/target/release/plonky2_ivc" \
  "$HOME/art2n/$A/baselines/plonky2/target/release/plonky2_ivc" "$HOME/art2/$A/baselines/nova/target-kzg/release/nova_sha256" \
  "$HOME/art2n/$A/baselines/nova/target-kzg/release/nova_sha256" "$HOME/art/$A/baselines/flock/compiler/target-native/release/flock-chain" \
  "$HOME/art2/$A/baselines/flock/compiler/target-generic/release/flock-chain"; do
  [ -f "$f" ] || { echo "MISSING $f"; continue; }
  printf '%s  zmm=%s ymm=%s  %s\n' "$(sha256sum "$f" | cut -c1-16)" "$(objdump -d "$f" | grep -c '%zmm' || true)" \
    "$(objdump -d "$f" | grep -c '%ymm' || true)" "${f#$HOME/}"
done | tee "$OUT/binaries.txt"
for t in art2n art2l; do
  (cd "$HOME/$t/$A" && $H results/followup/ours_ivc.py --n 1024 1284 --reps 1 --verify-reps 1 --out "$OUT/check-$t") | tail -n 1
done
touch "$HOME/AB_SETUP_OK"
