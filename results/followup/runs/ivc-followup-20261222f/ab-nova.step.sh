[ -e "$HOME/AB_SETUP_OK" ] || { echo "step ab-setup did not finish"; exit 1; }
LATEST="2026-12-23 12:00 UTC"
if [ "$(date -u +%s)" -gt "$(date -u -d "$LATEST" +%s)" ]; then
  echo "SKIPPED: started after $LATEST (time budget)"; mkdir -p "$OUT"; date -u > "$OUT/SKIPPED"; exit 0
fi
export RAYON_NUM_THREADS=4
mkdir -p "$OUT"
one() { # tree mode n rep
  D="$OUT/$1-$2-n$3-r$4"
  (cd "$HOME/$1/ivc-rom-artifact/baselines" && taskset -c 0-3 python3 -IB native.py nova-bn254 --mode "$2" --n "$3" --out "$D") | tail -n 2
  find "$D" -type f -size +10M -delete
}
for rep in 1 2 3; do
  case $rep in 2) order="art2n art2";; *) order="art2 art2n";; esac
  for t in $order; do one $t fold-only 4096 $rep; done
done
one art2 compress-each 1024 1; one art2n compress-each 1024 1
