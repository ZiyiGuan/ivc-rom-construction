[ -e "$HOME/art2/SETUP_OK" ] || { echo "~/art2 is not set up (step l20-setup-ours)"; exit 1; }
cd "$HOME/art2/ivc-rom-artifact"
mkdir -p "$OUT"
sh scripts/test.sh > "$OUT/test.log" 2>&1 && echo "test.sh OK" || echo "test.sh FAILED rc=$?"
tail -5 "$OUT/test.log"
