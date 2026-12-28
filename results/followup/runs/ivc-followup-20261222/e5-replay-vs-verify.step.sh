[ -e "$HOME/art2/SETUP_OK" ] || { echo "~/art2 is not set up (step setup-art2)"; exit 1; }
cd "$HOME/art2/ivc-rom-artifact"
export RAYON_NUM_THREADS=4
P="taskset -c 0-3 python3 -IB"
mkdir -p "$OUT"
big() { find "$1" -type f -size +10M -exec sh -c 'for f; do echo "$(stat -c %s "$f") $(sha256sum "$f" | cut -d" " -f1) $f"; done' sh {} + >> "$OUT/deleted-large-files.txt"; find "$1" -type f -size +10M -delete; }
$P scripts/replay_vs_verify.py --out "$OUT/default"
$P scripts/replay_vs_verify.py --profile native-paired-bcgm-g20-cap8192 --out "$OUT/cap8192"
$P scripts/replay_vs_verify.py --profile native-paired-bcgm-g20-cap4096 --out "$OUT/cap4096"
$P scripts/replay_vs_verify.py --n 65536 --n 262144 --out "$OUT/long"
big "$OUT"
