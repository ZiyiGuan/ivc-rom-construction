[ -e "$HOME/art2/SETUP_OK" ] || { echo "~/art2 is not set up (step setup-art2)"; exit 1; }
LATEST="2026-12-23 12:45 UTC"
if [ "$(date -u +%s)" -gt "$(date -u -d "$LATEST" +%s)" ]; then
  echo "SKIPPED: started after $LATEST (time budget)"; mkdir -p "$OUT"; date -u > "$OUT/SKIPPED"; exit 0
fi
cd "$HOME/art2/ivc-rom-artifact"
export RAYON_NUM_THREADS=4
mkdir -p "$OUT"
echo "7eaf1988d0c96724e2f80f5f949cabb738b27e23d9cb0f9b56509e6369c4f330  results/followup/ours_ivc.py" | sha256sum -c -
for p in native-paired-bcgm-g20 native-paired-bcgm-g20-cap4096; do
  $H results/followup/ours_ivc.py --profile $p --n 16384 --reps 3 --out "$OUT/$p"
done
