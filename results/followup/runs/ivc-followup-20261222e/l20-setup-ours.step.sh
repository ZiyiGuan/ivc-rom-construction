SUM=bb738333bbd1262aafaf13023540a4d5a0d8356be369a17db986c7fba36bf666
T=$HOME/art2
mkdir -p "$OUT"
rm -f "$T/SETUP_OK"
echo "$SUM  $HOME/art2.tar.gz" | sha256sum -c -
echo "9d2a13c097d807628c706c10b7e031e5fafc7836b6077d1df77c39cd78f59af2  $HOME/l20-ours-pkg.tar.gz" | sha256sum -c -
rm -rf "$T"; mkdir -p "$T"; tar xzf "$HOME/art2.tar.gz" -C "$T"
cd "$T/ivc-rom-artifact"
cp PUSH_INFO.json "$OUT/PUSH_INFO.json"
echo "80acd0de0401  (the unpatched source, first 12 hex digits)" > "$OUT/source-before.txt"
sha256sum prover/hashchain/src/bin/background_sha256.rs >> "$OUT/source-before.txt"
tar xzf "$HOME/l20-ours-pkg.tar.gz" -C "$T"
cat > "$OUT/package.sha256" << 'EOF'
5f76cb17d37696c8f1f551a26896969d2620fc72f21d8a6c4f6ab7048345ff61  prover/hashchain/src/bin/background_sha256.rs
35821f6db58552507a9d9d380ae85715646630c55d7914db83f2f972a9e7844b  results/followup/ours_ivc.py
EOF
sha256sum -c "$OUT/package.sha256"
set -x
(cd prover/hashchain && cargo build --release --locked -j 12 --features hw-sha,heap --bin background_sha256 --bin replay_sha256)
sha256sum prover/hashchain/target/release/background_sha256 > "$OUT/binary.sha256"
python3 -IB scripts/run.py --fixtures
set +x
$H results/followup/ours_ivc.py --n 16384 --provers low-memory --reps 1 --verify-reps 1 --out "$OUT/check-2p14"
touch "$T/SETUP_OK"
