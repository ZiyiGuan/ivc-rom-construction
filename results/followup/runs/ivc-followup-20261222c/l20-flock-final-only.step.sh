PKG=c1906fec822006628122ec9690ab10bbbe64429da14293594181bae5c8675941
mkdir -p "$OUT"
echo "$PKG  $HOME/flock-final-pkg.tar.gz" | sha256sum -c -
W=$HOME/flock-final
rm -rf "$W"; mkdir -p "$W/flock"
tar -xzf "$HOME/flock-final-pkg.tar.gz" -C "$W/flock"
ln -s "$HOME/art/ivc-rom-artifact/baselines/flock/upstream" "$W/flock/upstream"
test "$(git -C "$W/flock/upstream" rev-parse HEAD)" = d5050a6baaccec3270c0609dd74c9f8d75dd5f24
test -z "$(git -C "$W/flock/upstream" status --porcelain)"
(cd "$W/flock" && sha256sum compiler/chain/Cargo.toml compiler/chain/Cargo.lock compiler/chain/src/*.rs) > "$OUT/sources.sha256"
(cd "$W/flock" && export RUSTFLAGS="-C target-cpu=native" RUSTUP_TOOLCHAIN=1.100.1 &&
  CARGO_TARGET_DIR="$W/target-sha" cargo build --release --locked -j 14 --manifest-path compiler/chain/Cargo.toml &&
  CARGO_TARGET_DIR="$W/target-blake3" cargo build --release --locked -j 14 --features blake3-chain --manifest-path compiler/chain/Cargo.toml) \
  > "$OUT/build.log" 2>&1
SHA_B=$W/target-sha/release/flock-chain; BL_B=$W/target-blake3/release/flock-chain
sha256sum "$SHA_B" "$BL_B" > "$OUT/binaries.sha256"
run() { # chain n b0 last-release-sha256 rep
  case $1 in sha) B=$SHA_B ;; blake3) B=$BL_B ;; esac
  D="$OUT/$1-n$2-b$3-r$5"; mkdir -p "$D"
  taskset -c 0-3 perf stat -x, -e instructions:u,cycles:u -o "$D/prove.perf.csv" -- /usr/bin/time -v -o "$D/prove.time.txt" \
    env RAYON_NUM_THREADS=4 "$B" final --n "$2" --every 100 --min-hashes "$3" --out "$D/run" \
    > "$D/final.stdout" 2> "$D/final.stderr" || { echo "$1 n=$2 b0=$3 rep=$5 PROVE FAILED" | tee -a "$OUT/summary.txt"; return 0; }
  f=$(ls "$D/run/prefixes/"pfx-*.bin)
  got=$(sha256sum "$f" | cut -d' ' -f1)
  if [ "$got" = "$4" ]; then same=identical; elif [ "$4" = record ]; then same="recorded $got"; else same="DIFFERENT $got"; fi
  taskset -c 0-3 /usr/bin/time -v -o "$D/verify.time.txt" env RAYON_NUM_THREADS=4 "$B" verify-prefix --file "$f" --every 100 \
    --min-hashes "$3" --reps 3 > "$D/verify.stdout" 2> "$D/verify.stderr" && v=accepted || v=REJECTED
  echo "$1 n=$2 b0=$3 rep=$5 $(grep -E 'Elapsed|Maximum resident' "$D/prove.time.txt" | tr -s ' \t\n' ' ')last-release=$same verify=$v" | tee -a "$OUT/summary.txt"
  rm -rf "$D/run/proofs"; [ "$same" = identical ] && rm -f "$f" || true
}
cat > "$OUT/configs.txt" << 'CFG'
sha 262144 4096 616028a3a1aedd4d8b5bfafa9649106a4cd0f9b900bf8e17112cca1a222ead5e
sha 1048576 4096 record
CFG
for rep in 1 2 3; do
  if [ $rep = 2 ]; then tac "$OUT/configs.txt"; else cat "$OUT/configs.txt"; fi > "$OUT/order-r$rep.txt"
  while read -r c n b s; do run "$c" "$n" "$b" "$s" "$rep" < /dev/null; done < "$OUT/order-r$rep.txt"
done
if grep -q -E 'DIFFERENT|FAILED|REJECTED' "$OUT/summary.txt"; then echo "SOME RUNS FAILED OR DIFFER"; exit 1; fi
