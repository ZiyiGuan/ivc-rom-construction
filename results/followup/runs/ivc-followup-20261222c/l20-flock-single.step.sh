cd "$HOME/art/ivc-rom-artifact"
mkdir -p "$OUT"
B=$HOME/art/ivc-rom-artifact/baselines/flock/compiler/target-native/release/flock-chain
sha256sum "$B" > "$OUT/binary.sha256"
free -m > "$OUT/free-before.txt"
big() { find "$1" -type f -size +10M -exec sh -c 'for f; do echo "$(stat -c %s "$f") $(sha256sum "$f" | cut -d" " -f1) $f"; done' sh {} + >> "$OUT/deleted-large-files.txt"; find "$1" -type f -size +10M -delete; }
for rep in 1 2 3; do
  case $rep in 1) L="262144 1048576";; 2) L="1048576 262144";; 3) L="262144 1048576";; esac
  for n in $L; do
    D=$OUT/n$n-r$rep; mkdir -p "$D"
    taskset -c 0-3 perf stat -x, -e instructions:u,cycles:u -o "$D/prove.perf.csv" -- /usr/bin/time -v -o "$D/prove.time.txt" \
      env RAYON_NUM_THREADS=4 "$B" prove --n $n --out "$D/proof" > "$D/prove.stdout" 2> "$D/prove.stderr" \
      || echo "prove n=$n rep=$rep FAILED rc=$?" | tee "$D/FAILED"
    if [ ! -e "$D/FAILED" ]; then
      taskset -c 0-3 /usr/bin/time -v -o "$D/verify.time.txt" env RAYON_NUM_THREADS=4 "$B" verify --dir "$D/proof" --reps 3 \
        > "$D/verify.stdout" 2> "$D/verify.stderr" || echo "verify n=$n rep=$rep FAILED rc=$?" | tee "$D/FAILED"
    fi
    du -sb "$D/proof" > "$D/proof.du.txt" 2> /dev/null || true
    big "$D"
    echo "n=$n rep=$rep $(grep -E 'Elapsed|Maximum resident' "$D/prove.time.txt" | tr -s ' \t\n' ' ')"
  done
done
sudo -n dmesg 2> /dev/null | grep -i -E "out of memory|oom-kill" > "$OUT/oom.txt" || true
