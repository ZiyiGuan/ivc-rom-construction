[ -e "$HOME/AB_SETUP_OK" ] || { echo "step ab-setup did not finish"; exit 1; }
cd "$HOME/art2/ivc-rom-artifact"
export RAYON_NUM_THREADS=4
P="taskset -c 0-3 python3 -IB"
mkdir -p "$OUT"
big() { find "$1" -type f -size +10M -exec sh -c 'for f; do echo "$(stat -c %s "$f") $(sha256sum "$f" | cut -d" " -f1) $f"; done' sh {} + >> "$OUT/deleted-large-files.txt"; find "$1" -type f -size +10M -delete; }
one() { # n batch
  e=$((100 / $2)); D="$OUT/compress-every-n$1-b$2"
  if (cd baselines && $P native.py nova-bn254 --mode compress-every --every $e --batch $2 --n $1 --out "$D") > "$D.log" 2>&1; then
    echo "n=$1 batch=$2 every=$e $(python3 -I -c 'import json,sys; r=json.load(open(sys.argv[1])); print("prover_s=%.1f" % r["prover_s"])' "$D/record.json")" | tee -a "$OUT/summary.txt"
  else echo "n=$1 batch=$2 every=$e FAILED (see $D.log)" | tee -a "$OUT/summary.txt"; fi
  big "$D"
}
for b in 100 50 25 20 10; do one 1024 $b; done
LATEST="2026-12-23 11:15 UTC"
for b in 10 25 50; do
  if [ "$(date -u +%s)" -gt "$(date -u -d "$LATEST" +%s)" ]; then echo "n=16384 batch=$b SKIPPED (time guard)" | tee -a "$OUT/summary.txt"; continue; fi
  one 16384 $b
done
if grep -q FAILED "$OUT/summary.txt"; then echo "SOME RUNS FAILED"; exit 1; fi
