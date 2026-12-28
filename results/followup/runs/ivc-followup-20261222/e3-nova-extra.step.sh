[ -e "$HOME/art2/SETUP_OK" ] || { echo "~/art2 is not set up (step setup-art2)"; exit 1; }
cd "$HOME/art2/ivc-rom-artifact"
export RAYON_NUM_THREADS=4
P="taskset -c 0-3 python3 -IB"
mkdir -p "$OUT"
big() { find "$1" -type f -size +10M -exec sh -c 'for f; do echo "$(stat -c %s "$f") $(sha256sum "$f" | cut -d" " -f1) $f"; done' sh {} + >> "$OUT/deleted-large-files.txt"; find "$1" -type f -size +10M -delete; }
(cd baselines && $P native.py nova-bn254 --mode compress-once --n 1024 --out "$OUT/compress-once-1024"); big "$OUT/compress-once-1024"
(cd baselines && $P native.py nova-bn254 --mode compress-once --n 4096 --out "$OUT/compress-once-4096"); big "$OUT/compress-once-4096"
(cd baselines && $P native.py nova-bn254 --mode compress-each --n 1024 --out "$OUT/compress-each-1024"); big "$OUT/compress-each-1024"
(cd baselines && $P native.py nova-bn254 --mode compress-every --every 10 --n 16384 --out "$OUT/compress-every10-16384"); big "$OUT/compress-every10-16384"
(cd baselines && $P native.py nova-bn254 --mode fold-only --keygen-probe --n 100 --out "$OUT/keygen-probe-100"); big "$OUT/keygen-probe-100"
(cd baselines && $P native.py nova-bn254 --mode uncompressed-each --n 1024 --out "$OUT/uncompressed-each-1024"); big "$OUT/uncompressed-each-1024"
(cd baselines && $P native.py nova-pasta --mode fold-only --n 16384 --out "$OUT/pasta-fold-only-16384"); big "$OUT/pasta-fold-only-16384"
(cd baselines && $P native.py nova-pasta --mode compress-once --n 16384 --out "$OUT/pasta-compress-once-16384"); big "$OUT/pasta-compress-once-16384"
