#!/usr/bin/env python3
"""Write the NATIVE affine-ladder levels of (profile, log_n, initial_k, rates) as a Ligerito
TOML that upstream scripts/affine_fold_params.py reads ([[levels]] with log_msg_cols, log_inv_rate,
log_num_interleaved, eta, queries). Mirrors crates/flock-core/src/pcs/ligerito/affine.rs:
level_shapes / native_ks / affine_ladder (queries: fewest t with t*(-log2 a) - t*log2(1+k/(a n))
>= 128 - grinding_bits, a = sqrt(rho) + 0.02)."""
import math, re, sys

ETA = 0.02

def split_levels(toml_path):
    levels, cur, top = [], None, {}
    for raw in open(toml_path):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        if line == "[[levels]]":
            cur = {}; levels.append(cur); continue
        if line.startswith("["):
            cur = None; continue
        m = re.fullmatch(r"(\w+)\s*=\s*(.+)", line)
        if not m:
            continue
        k, v = m.groups()
        try:
            v = float(v) if "." in v else int(v)
        except ValueError:
            v = v.strip('"')
        (cur if cur is not None else top)[k] = v
    return top, levels

def native_shapes(log_n, initial_k, recursive_ks, max_levels):
    c = log_n - initial_k
    shapes = [(initial_k, c)]
    for k in recursive_ks[:max_levels]:
        if c <= k or k > (1 << (c - k)):
            break
        c -= k
        shapes.append((k, c))
    return shapes

def queries(k, c, rate, grinding_bits):
    a = math.sqrt(2.0 ** -rate) + ETA
    per_query = -math.log2(a)
    n = 2.0 ** (c + rate)
    loss = math.log2(1 + k / (a * n))
    need = 128.0 - grinding_bits
    return math.ceil(need / (per_query - loss) - 1e-9)

def main():
    split_toml, rates, out = sys.argv[1], [int(x) for x in sys.argv[2].split(",")], sys.argv[3]
    top, lv = split_levels(split_toml)
    log_n, initial_k = top["log_n"], top["initial_k"]
    rks = [l["k_recursive"] for l in lv[1:]]
    shapes = native_shapes(log_n, initial_k, rks, len(rates) - 1)
    if len(shapes) != len(rates):
        sys.exit(f"ladder deeper than the native shapes: {shapes} vs rates {rates}")
    with open(out, "w") as f:
        f.write(f"# native affine ladder of {split_toml.split('/')[-1]}: log_n={log_n} initial_k={initial_k} rates={rates}\n")
        f.write(f"log_n = {log_n}\ninitial_k = {initial_k}\n")
        for li, ((k, c), rate) in enumerate(zip(shapes, rates)):
            g = lv[li]["grinding_bits"]
            t = queries(k, c, rate, g)
            f.write(f"\n[[levels]]\nlog_inv_rate = {rate}\nlog_msg_cols = {c}\nlog_num_interleaved = {k}\n"
                    f"eta = {ETA}\nqueries = {t}\ngrinding_bits = {g}\n")
    print(f"log_n={log_n} initial_k={initial_k} shapes(k,c)={shapes} rates={rates} -> {out}")

if __name__ == "__main__":
    main()
