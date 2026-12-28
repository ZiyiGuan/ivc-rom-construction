"""Certificate lengths l(n) of eq:proto:length for the installed plans (short tags,
eq:proto:tags) and for profile A1 (32-byte nodes).
Checks the port against tab:impl:plans, then prints A1's lengths.
"""
from math import ceil
import sys
sys.path.insert(0, '.')
from losses import INSTALLED, A1, G


def lg(x):
    assert x & (x - 1) == 0
    return x.bit_length() - 1


def delta(u):
    return max(1, (u - 1).bit_length())


def s0(u):
    return min(12, -(-166 // u))


def vartheta(a):
    if a >= 0:
        return 132 + a
    if a >= -2:
        return 131 + a
    return 133 + 2 * a


def k_bits(u, ell):
    return max(88, vartheta(s0(u) + delta(u) - ell))


def path_bytes(N, u, full):
    D = delta(u)
    v = lg(N)
    if full:
        return 32 * ((2 ** D - u) + u * (v - D))
    bits = (2 ** D - u) * k_bits(u, D) + u * sum(k_bits(u, l) for l in range(D + 1, v + 1))
    return -(-bits // 8)


def length(plan, full):
    n, L, e0, u0, sw = plan
    H = n * G // L
    S = len(sw)
    f = [8 * H]
    Ns = [e0 * L]
    us = [u0]
    Lc = L
    for (e, r, u) in sw:
        Lc //= r
        f.append(32 * r)
        Ns.append(e * Lc)
        us.append(u)
    rs = [None] + [r for (_, r, _) in sw]
    tot = 64 + 32 * (167 + 12 * lg(n)) + 72 * lg(H)
    for i in range(1, S + 1):
        tot += 80 + 64 * (rs[i] - 1) + us[i - 1] * f[i - 1] + path_bytes(Ns[i - 1], us[i - 1], full)
    tot += 32 * Lc + 8 + 32 * (rs[S] - 1) * us[S] + path_bytes(Ns[S], us[S], full)
    return tot


STATED = {64: 113871, 128: 125591, 256: 148575, 512: 194087, 1024: 284655, 2048: 118205,
          4096: 129027, 8192: 155116, 16384: 255292, 32768: 212241, 65536: 273161,
          131072: 368031, 262144: 558133}
for n, plan in INSTALLED.items():
    l = length(plan, False)
    print('installed n=%6d l=%7d stated %7d %s' % (n, l, STATED[n], 'ok' if l == STATED[n] else 'MISMATCH'))
    # tag range
    _, L, e0, u0, sw = plan
    ks = []
    Lc = L
    trees = [(e0 * L, u0)]
    for (e, r, u) in sw:
        Lc //= r
        trees.append((e * Lc, u))
    for (N, u) in trees:
        ks += [k_bits(u, l) for l in range(delta(u), lg(N) + 1)]
    print('      tag widths %d..%d' % (min(ks), max(ks)))
print()
A1L = {}
for n, plan in A1.items():
    A1L[n] = length(plan, True)
    print('A1 n=%6d l=%7d' % (n, A1L[n]))
print('A1 final 16,384:', 32 + A1L[8192] + A1L[4096])
print('A1 final 1,284:', 32 + 2 * A1L[512] + A1L[128] + A1L[64])
