[ -e "$HOME/AB_SETUP_OK" ] || { echo "step ab-setup did not finish"; exit 1; }
mkdir -p "$OUT"
N=$HOME/art/ivc-rom-artifact/baselines/flock/compiler/target-native/release/flock-chain
G=$HOME/art2/ivc-rom-artifact/baselines/flock/compiler/target-generic/release/flock-chain
[ -x "$G" ] || { echo "no generic Flock build"; echo "generic build failed" > "$OUT/SKIPPED"; exit 0; }
one() { # label binary n rep
  D="$OUT/$1-n$3-r$4"; mkdir -p "$D"
  taskset -c 0-3 /usr/bin/time -v -o "$D/prove.time.txt" env RAYON_NUM_THREADS=4 "$2" prove --n "$3" --out "$D/proof" > "$D/prove.stdout" 2> "$D/prove.stderr" || { echo "$1 n=$3 rep=$4 PROVE FAILED"; return 0; }
  taskset -c 0-3 env RAYON_NUM_THREADS=4 "$2" verify --dir "$D/proof" --reps 3 > "$D/verify.stdout" 2> "$D/verify.stderr" || echo "$1 n=$3 rep=$4 VERIFY FAILED"
  sha256sum "$D"/proof/* > "$D/proof.sha256" 2>/dev/null || true
  find "$D/proof" -type f -size +10M -delete
  echo "$1 n=$3 rep=$4 $(grep -E 'Elapsed|Maximum resident' "$D/prove.time.txt" | tr -s ' \t\n' ' ')"
}
for rep in 1 2 3; do for n in 65536 262144; do
  if [ $rep = 2 ]; then one generic "$G" $n $rep; one native "$N" $n $rep; else one native "$N" $n $rep; one generic "$G" $n $rep; fi
done; done
