[ -e "$HOME/AB_SETUP_OK" ] || { echo "step ab-setup did not finish"; exit 1; }
LATEST="2026-12-23 11:30 UTC"
if [ "$(date -u +%s)" -gt "$(date -u -d "$LATEST" +%s)" ]; then
  echo "SKIPPED: started after $LATEST (time budget)"; mkdir -p "$OUT"; date -u > "$OUT/SKIPPED"; exit 0
fi
export RAYON_NUM_THREADS=4
mkdir -p "$OUT"
one() { # tree n rep
  (cd "$HOME/$1/ivc-rom-artifact/baselines" && taskset -c 0-3 python3 -IB native.py plonky2 --n "$2" --k 17 --out "$OUT/$1-n$2-r$3") | tail -n 2
}
for rep in 1 2 3; do
  case $rep in 2) order="art2n art2";; *) order="art2 art2n";; esac
  for t in $order; do one $t 1024 $rep; done
done
one art2n 4096 1; one art2 4096 1
