SUM=bb738333bbd1262aafaf13023540a4d5a0d8356be369a17db986c7fba36bf666
T=$HOME/art2
mkdir -p "$OUT"
rm -f "$T/SETUP_OK"
echo "$SUM  $HOME/art2.tar.gz" | sha256sum -c -
echo "3d5bc0f714b416aa3c82cf08a00c16d032f57dc91557e7312ce568be5f005c18  $HOME/sha-tower-pkg.tar.gz" | sha256sum -c -
rm -rf "$T"; mkdir -p "$T"; tar xzf "$HOME/art2.tar.gz" -C "$T"
cd "$T/ivc-rom-artifact"
git clone -q "$HOME/art/ivc-rom-artifact/baselines/flock/upstream" baselines/flock/upstream
git -C baselines/flock/upstream checkout -q --detach d5050a6baaccec3270c0609dd74c9f8d75dd5f24
cd baselines/flock/recursive
echo "c185179c39786938c626791d6601042e1d13d70c119656e4b98d1724508dfd8d  run.py" | sha256sum -c -
tar -xzf "$HOME/sha-tower-pkg.tar.gz"
sha256sum run.py run_sha_tower.py patches/sha256-tower.patch sha_tower/Cargo.toml sha_tower/Cargo.lock sha_tower/src/main.rs | tee "$OUT/package.sha256"
lsblk -o NAME,SIZE,TYPE,MOUNTPOINT > "$OUT/lsblk.txt"
dd if=/dev/zero of="$HOME/ddtest" bs=1M count=4096 oflag=direct 2> "$OUT/dd-write.txt"
dd if="$HOME/ddtest" of=/dev/null bs=1M iflag=direct 2> "$OUT/dd-read.txt"
rm -f "$HOME/ddtest"
tail -n 1 "$OUT/dd-write.txt" "$OUT/dd-read.txt"
touch "$T/SETUP_OK"
