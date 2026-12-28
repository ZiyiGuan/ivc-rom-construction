PKG=c1906fec822006628122ec9690ab10bbbe64429da14293594181bae5c8675941
mkdir -p "$OUT"
echo "$PKG  $HOME/flock-final-pkg.tar.gz" | sha256sum -c -
W=$HOME/flock-final
rm -rf "$W"; mkdir -p "$W/flock"
tar -xzf "$HOME/flock-final-pkg.tar.gz" -C "$W/flock"
ln -s "$HOME/art/ivc-rom-artifact/baselines/flock/upstream" "$W/flock/upstream"
test "$(git -C "$W/flock/upstream" rev-parse HEAD)" = d5050a6baaccec3270c0609dd74c9f8d75dd5f24
(cd "$W/flock" && RUSTFLAGS="-C target-cpu=native" RUSTUP_TOOLCHAIN=1.100.1 CARGO_TARGET_DIR="$W/target-sha" \
  cargo build --release --locked -j 14 --manifest-path compiler/chain/Cargo.toml) > "$OUT/build.log" 2>&1
B=$W/target-sha/release/flock-chain; sha256sum "$B" > "$OUT/binary.sha256"
run() { # n cap opt rep   (cap "whole" = one Flock proof of the whole chain)
  o=""; [ "$3" = 1 ] && o="--opt"
  D="$OUT/n$1-cap$2-opt$3-r$4"; mkdir -p "$D"
  if [ "$2" = whole ]; then set -- "$1" "$2" "$3" "$4" prove --n "$1" $o --out "$D/run"
  else set -- "$1" "$2" "$3" "$4" final --n "$1" --every 100 --min-hashes 4096 --max-hashes "$2" $o --out "$D/run"; fi
  n=$1; cap=$2; opt=$3; rep=$4; shift 4
  taskset -c 0-3 /usr/bin/time -v -o "$D/prove.time.txt" env RAYON_NUM_THREADS=4 "$B" "$@" > "$D/prove.stdout" 2> "$D/prove.stderr" \
    || { echo "n=$n cap=$cap opt=$opt rep=$rep PROVE FAILED" | tee -a "$OUT/summary.txt"; return 0; }
  if [ "$cap" = whole ]; then
    taskset -c 0-3 env RAYON_NUM_THREADS=4 "$B" verify --dir "$D/run" --reps 3 > "$D/verify.stdout" 2> "$D/verify.stderr" && v=accepted || v=REJECTED
  else
    f=$(ls "$D/run/prefixes/"pfx-*.bin); sha256sum "$f" > "$D/release.sha256"
    taskset -c 0-3 env RAYON_NUM_THREADS=4 "$B" verify-prefix --file "$f" --every 100 --min-hashes 4096 --max-hashes "$cap" $o --reps 3 \
      > "$D/verify.stdout" 2> "$D/verify.stderr" && v=accepted || v=REJECTED
  fi
  echo "n=$n cap=$cap opt=$opt rep=$rep $(grep Elapsed "$D/prove.time.txt" | sed 's/.*: //') verify=$v" | tee -a "$OUT/summary.txt"
  find "$D/run" -type f -name '*.bin' -delete
}
cat > "$OUT/configs.txt" << 'CFG'
1048576 whole 0
1048576 whole 1
1048576 0 0
1048576 204800 0
1048576 102400 0
1048576 102400 1
1048576 51200 0
1048576 25600 0
1048576 25600 1
1048576 12800 0
1048576 6400 0
1048576 6400 1
262144 whole 0
262144 whole 1
262144 0 0
262144 51200 0
262144 25600 0
262144 12800 0
262144 6400 0
CFG
for rep in 1 2 3; do
  if [ $rep = 2 ]; then tac "$OUT/configs.txt"; else cat "$OUT/configs.txt"; fi > "$OUT/order-r$rep.txt"
  while read -r n c o; do run "$n" "$c" "$o" "$rep" < /dev/null; done < "$OUT/order-r$rep.txt"
done
if grep -q -E 'FAILED|REJECTED' "$OUT/summary.txt"; then echo "SOME RUNS FAILED"; exit 1; fi
