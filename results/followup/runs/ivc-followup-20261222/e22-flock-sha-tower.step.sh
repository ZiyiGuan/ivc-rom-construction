[ -e "$HOME/art2/SETUP_OK" ] || { echo "~/art2 is not set up (step setup-art2)"; exit 1; }
LATEST="2026-12-23 12:45 UTC"
if [ "$(date -u +%s)" -gt "$(date -u -d "$LATEST" +%s)" ]; then
  echo "SKIPPED: started after $LATEST (time budget)"; mkdir -p "$OUT"; date -u > "$OUT/SKIPPED"; exit 0
fi
mkdir -p "$OUT"
echo "3d5bc0f714b416aa3c82cf08a00c16d032f57dc91557e7312ce568be5f005c18  $HOME/sha-tower-pkg.tar.gz" | sha256sum -c -
cd "$HOME/art2/ivc-rom-artifact/baselines/flock/recursive"
echo "c185179c39786938c626791d6601042e1d13d70c119656e4b98d1724508dfd8d  run.py" | sha256sum -c -
tar -xzf "$HOME/sha-tower-pkg.tar.gz"
sha256sum run.py run_sha_tower.py patches/sha256-tower.patch sha_tower/Cargo.toml sha_tower/Cargo.lock sha_tower/src/main.rs | tee "$OUT/package.sha256"
export RUSTUP_TOOLCHAIN=1.100.1
W=$HOME/scratch/sha-tower
L="AWS m7i.4xlarge, RAYON_NUM_THREADS=4, taskset -c 0-3"
python3 -I run_sha_tower.py --out "$OUT/sha-tower" --work "$W" --leaves 8 32 --reps 3 --threads 4 --taskset 0-3 --tamper-at 8 --blake3-control --label "$L"
python3 -I run_sha_tower.py --skip-build --out "$OUT/sha-tower-k128" --work "$W" --leaves 128 --reps 3 --tamper-at 0 --threads 4 --taskset 0-3 --label "$L" || echo "K=128 FAILED rc=$?"
rm -rf "$W"
test -z "$(git -C ../upstream status --porcelain)"
