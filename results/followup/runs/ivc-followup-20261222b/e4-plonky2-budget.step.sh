[ -e "$HOME/art2/SETUP_OK" ] || { echo "~/art2 is not set up (step setup-art2)"; exit 1; }
LATEST="2026-12-23 12:45 UTC"
if [ "$(date -u +%s)" -gt "$(date -u -d "$LATEST" +%s)" ]; then
  echo "SKIPPED: started after $LATEST (time budget)"; mkdir -p "$OUT"; date -u > "$OUT/SKIPPED"; exit 0
fi
cd "$HOME/art2/ivc-rom-artifact"
export RAYON_NUM_THREADS=4
P="taskset -c 0-3 python3 -IB"
mkdir -p "$OUT"
big() { find "$1" -type f -size +10M -exec sh -c 'for f; do echo "$(stat -c %s "$f") $(sha256sum "$f" | cut -d" " -f1) $f"; done' sh {} + >> "$OUT/deleted-large-files.txt"; find "$1" -type f -size +10M -delete; }
$P baselines/plonky2/chunks.py --n 1700 --k 23 --circuits direct --out "$OUT/k23-direct"; big "$OUT/k23-direct"
$P baselines/plonky2/chunks.py --n 1700 --k 18 --circuits cyclic --out "$OUT/k18-cyclic"; big "$OUT/k18-cyclic"
/usr/bin/time -v -o "$OUT/direct-400.time.txt" taskset -c 0-3 baselines/plonky2/target/release/plonky2_chunks 800 400 std "$OUT/direct-400.json" --circuit direct --k 400 > "$OUT/direct-400.stdout" 2> "$OUT/direct-400.stderr"
