[ -e "$HOME/art2/SETUP_OK" ] || { echo "~/art2 is not set up (step l20-setup-ours)"; exit 1; }
LATEST="2026-12-23 08:30 UTC"
if [ "$(date -u +%s)" -gt "$(date -u -d "$LATEST" +%s)" ]; then
  echo "SKIPPED: started after $LATEST (time budget)"; mkdir -p "$OUT"; date -u > "$OUT/SKIPPED"; exit 0
fi
cd "$HOME/art2/ivc-rom-artifact"
export RAYON_NUM_THREADS=4
mkdir -p "$OUT"
echo "35821f6db58552507a9d9d380ae85715646630c55d7914db83f2f972a9e7844b  results/followup/ours_ivc.py" | sha256sum -c -
free -m > "$OUT/free-before.txt"
$H results/followup/ours_ivc.py --no-reference --n 1048576 --provers low-memory --reps 1 --verify-reps 3 --out "$OUT/ivc"
