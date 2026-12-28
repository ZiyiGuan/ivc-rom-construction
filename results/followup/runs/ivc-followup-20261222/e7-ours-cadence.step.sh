[ -e "$HOME/art2/SETUP_OK" ] || { echo "~/art2 is not set up (step setup-art2)"; exit 1; }
cd "$HOME/art2/ivc-rom-artifact"
export RAYON_NUM_THREADS=4
P="taskset -c 0-3 python3 -IB"
mkdir -p "$OUT"
big() { find "$1" -type f -size +10M -exec sh -c 'for f; do echo "$(stat -c %s "$f") $(sha256sum "$f" | cut -d" " -f1) $f"; done' sh {} + >> "$OUT/deleted-large-files.txt"; find "$1" -type f -size +10M -delete; }
$P scripts/cadence.py --n 16384 --one-proof "$R/e2-one-proof-r1/run" --out "$OUT/cached"
$P scripts/cadence.py --n 16384 --low-memory --out "$OUT/low-memory"
big "$OUT"
