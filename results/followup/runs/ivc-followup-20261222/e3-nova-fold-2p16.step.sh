LATEST="2026-12-23 13:05 UTC"
[ -e "$HOME/art2/SETUP_OK" ] || { echo "~/art2 is not set up (step setup-art2)"; exit 1; }
if [ "$(date -u +%s)" -gt "$(date -u -d "$LATEST" +%s)" ]; then
  echo "SKIPPED: started after $LATEST (time budget)"; mkdir -p "$OUT"; date -u > "$OUT/SKIPPED"; exit 0
fi
cd "$HOME/art2/ivc-rom-artifact"
export RAYON_NUM_THREADS=4
P="taskset -c 0-3 python3 -IB"
mkdir -p "$OUT"
big() { find "$1" -type f -size +10M -exec sh -c 'for f; do echo "$(stat -c %s "$f") $(sha256sum "$f" | cut -d" " -f1) $f"; done' sh {} + >> "$OUT/deleted-large-files.txt"; find "$1" -type f -size +10M -delete; }
(cd baselines && $P native.py nova-bn254 --mode fold-only --n 65536 --out "$OUT/fold-only-65536"); big "$OUT/fold-only-65536"
