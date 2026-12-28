#!/usr/bin/env python3
"""Concrete cost model for the SNARG for iteration of the paper.

Section 6 describes the batching construction. Appendix B of the supplement describes
the implemented SNARG used for comparison. Section, lemma and equation numbers refer
to the paper unless marked otherwise. The supplement gives the implementation's
plans in Table 14. We label the assumptions used to estimate asymptotic terms.

Run:   python3 -I cost_model.py               Markdown tables on stdout
       python3 -I cost_model.py --json FILE   also write every number to FILE

Unit of work: one "beq" (base-op equivalent) = one multiply-add in the 64-bit Goldilocks field as done by our
implemented prover. The time of one beq on 4 cores is calibrated by counting beq for our direct argument in the same
style and dividing its measured single-span job times by the count (function calibrate()).

Profiles:
  A-lit   the paper's SNARG as written (NAND leaf, checksums H_n R in every lower call, Boolean selection circuit,
          random gamma, multilinear tau-column, common message length L, rate 1/32, one field element per Merkle
          leaf, one full traversal per message computing all calls, keep all messages and trees), with parameters
          chosen from its error terms for 128-bit security (t/eps >= 2^128). The honest prover gets the best
          polynomial-multiplication algorithm, not the paper's "direct polynomial multiplication".
  A-lit-c the same with the paper's own choice a = u = kappa = c*nu, w = least power of two >= c*nu (Section 6.3.3),
          with c the least integer making the paper's accounting (Section 6.3.3, "The choice of c") give (Q+1)/4^64.
  A-opt   a hypothetical implementation with the changes listed in OPT_CHANGES. It models an AND/XOR leaf,
          explicit rows for lower calls with n <= 3b (X), first messages merged into the preceding prover messages (Y),
          field Horner for the selection polynomial (S), fixed gamma, per-message trees with packed leaves, grinding,
          a prover that visits only the needed calls and positions and streams its messages, pruned FFTs for the
          checksums, binary polynomial products, and the factorization (U, K_i) searched for least memory
          (A-opt) or least time (A-opt-fast). The opening for unequal message lengths is unproved. We also
          compute the memory estimate in Appendix A.1 with the common padding of Section 6.
          A-opt-r4 also uses rate 1/4, which the paper's opening does not
          support (it needs a list-decoding analysis like the implementation's). A-opt-r4-tau also replaces the
          multilinear tau-column by powers of tau, for which the paper's projection claim does not go through.
  B-<log B> the hybrid: rows of B steps at the bottom, batching levels only above B, everything else as A-opt. The
          implemented direct argument does not fit the batching interface of Section 6.1, so the leaf is the
          paper's single-round leaf on a B-step trace, the only leaf for which the paper's induction goes through.
"""

import argparse
import json
import math
from dataclasses import dataclass, replace

LOG2_3 = math.log2(3)


def log2(x):
    return math.log2(x)


def clog2(x):
    """ceil(log2 x), with clog2(1) = 0."""
    if x <= 1:
        return 0
    return int(math.ceil(math.log2(x) - 1e-12))


def pow2ceil(x):
    return 1 << clog2(x)


def sha_blocks(nbytes):
    """SHA-256 compressions for a message of nbytes (padding adds at least 9 bytes)."""
    return math.ceil((nbytes + 9) / 64)


# ------------------------------------------------------------------------------------------------------------------
# 1. Calibration data and modeling assumptions
# ------------------------------------------------------------------------------------------------------------------
DIRECT_PER_HASH_MS = (2.4, 3.4)      # cached prover, cap 8,192, 2^10..2^18 hashes, proof per 100 hashes, 4 cores
DIRECT_JOB_S = {4096: 12.0, 8192: 18.65}         # one cached span job on AWS m7i, 4 cores
DIRECT_JOB_LOWMEM_S = {4096: 23.2, 8192: 33.05}
DIRECT_CACHED_GIB = (4.0, 4.7)       # cap 8,192
DIRECT_LOWMEM_MIB = (105, 163)       # cap 8,192
DIRECT_LOWMEM_BYTES_PER_ROW = 5.2 * 1024          # uncapped low-memory prover, per row of the longest span
DIRECT_LOWMEM_BASE_MIB = 75.0
DIRECT_CERT_BYTES = {4096: 129_027, 8192: 155_116, 131072: 368_031}
DIRECT_VERIFY_MS = (28, 31)          # 16,384 hashes
BASELINE_PER_HASH_MS = (210, 263)    # Table 1, compressed Nova (100 hashes per fold) and Plonky2
MEM_CAP_BYTES = 64 * 2 ** 30         # the m7i.4xlarge has 64 GiB
VERIFY_CAP_MS = 3000.0               # searched factorizations must verify within 3 s (100 x ours) and have d >= 2

# Assumed gate counts for one SHA-256 compression in the Boolean circuit model.
# A-opt uses only the AND count. The NAND model uses all three counts (see leaf_model).
SHA_AND, SHA_XOR, SHA_INV = 22_573, 110_644, 1_856
STATE_BITS = 256

# ------------------------------------------------------------------------------------------------------------------
# 2. Costs of kernels in beq (ASSUMPTIONS, single choice; the time range from T_BEQ_RANGE absorbs their error)
# ------------------------------------------------------------------------------------------------------------------
EXT_MUL = 10.0        # multiplication in a 256-bit field (F_{p^4} or GF(2^256)); Karatsuba scaling for other sizes
SUB_MUL = 1.5         # multiplication in a 64-bit field (Goldilocks, GF(2^64))
SUB_ADD = 0.25
HASH = 40.0           # one SHA-256 compression
NATIVE_TRACE = 1000.0  # evaluate one SHA-256 step and extract its gate bits (per step and visit)
C_GKR = 40.0          # direct argument: beq per (row, layer input wire) of the layered sumcheck
C_OPEN0 = 35.0        # direct argument: beq per trace cell for Lambda and the block rounds
C_PF = 2.0            # pruned FFT for checksums: C_PF * log2(3b) butterflies per element
C_SC = 6.0            # sumcheck over the m equations and forming omega_j: big mults per committed element
NONCE_BITS = 64


def big_mul(w):
    return EXT_MUL * (w / 256) ** LOG2_3


def big_add(w):
    return max(0.25, w / 256)


# ------------------------------------------------------------------------------------------------------------------
# 3. Calibration against the direct argument (supplement, Appendices B.2 to B.6)
# ------------------------------------------------------------------------------------------------------------------
G_CELLS = 2048
LAYER_IN = [2048, 8192, 16384, 16384, 16384, 16384]   # W_0..W_5 (supplement/protocol.tex, "The step circuit")
LAYER_OUT_TOTAL = 8192 + 4 * 16384 + 2048            # W_1 + ... + W_6
DESC_WORDS = 1_010_140                               # words of the circuit description
NNZ = (DESC_WORDS - 2 - 6 - 2 * LAYER_OUT_TOTAL) // 2  # nonzero coefficients per step (427,242)
DIRECT_PLANS = {4096: dict(L=2 ** 18, e0=32, H=32, sw=[(128, 8, 51), (256, 8, 44), (512, 8, 39)]),
                8192: dict(L=2 ** 19, e0=16, H=32, sw=[(64, 16, 59), (512, 8, 40), (512, 8, 39)])}


def direct_span_cost(n):
    """beq and SHA-256 compressions for one cached certificate of n steps (plans of Table 14 of the supplement)."""
    p = DIRECT_PLANS[n]
    L, e0, H = p['L'], p['e0'], p['H']
    beq, hashes = 0.0, 0.0
    beq += n * (NNZ + sum(LAYER_IN))            # evaluate the six layers (base field)
    beq += n * sum(LAYER_IN) * C_GKR            # layered sumcheck, 167 + 12 lg n messages
    beq += 6 * NNZ * 4                          # projected coefficients, once per span
    N0 = e0 * L
    beq += H * N0 * log2(N0)                    # H coset NTTs of size N0, 2 beq per butterfly
    hashes += N0 * (sha_blocks(56 + 8 * H) + 2)  # leaves of T_0 and internal nodes
    beq += n * G_CELLS * C_OPEN0                # Lambda and the block rounds
    Lp = L
    for (e, r, u) in p['sw']:
        Nc = e * Lp
        beq += 4 * Nc * log2(Nc)                # extension-field NTT = 4 base NTTs
        hashes += (Nc // r) * (sha_blocks(56 + 32 * r) + 2)
        beq += (u + 1) * Lp * EXT_MUL           # geometric weight vectors in lambda'
        beq += (r + 2) * Lp * EXT_MUL           # Q_i and the two folds
        Lp //= r
    hashes += (clog2(H) + 2 * len(p['sw']) + 1) * 2 ** 20   # proofs of work, z = 20
    return beq, hashes


def calibrate():
    out = {}
    for n in (4096, 8192):
        beq, hashes = direct_span_cost(n)
        tot = beq + HASH * hashes
        out[n] = dict(beq=beq, hashes=hashes, total_beq=tot, beq_per_step=tot / n,
                      measured_s=DIRECT_JOB_S[n], ns_per_beq_4cores=DIRECT_JOB_S[n] / tot * 1e9,
                      ms_per_span_step=DIRECT_JOB_S[n] / n * 1e3)
    return out


CAL = calibrate()
T_BEQ_NS = sum(v['ns_per_beq_4cores'] for v in CAL.values()) / len(CAL)   # central value, 4 cores
T_BEQ_RANGE = (0.6 * T_BEQ_NS, 2.0 * T_BEQ_NS)   # ASSUMPTION: optimistic / pessimistic for the SNARG's kernels
CORE_SCALING = 141.7 / 39.3                       # measured 1 -> 4 threads speedup of our prover (supplement, Table 9)
DIRECT_SPAN_STEP_MS = (CAL[8192]['ms_per_span_step'], CAL[4096]['ms_per_span_step'])


# ------------------------------------------------------------------------------------------------------------------
# 4. Security parameters from the error terms
# ------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Sec:
    name: str
    a: int
    u: int
    kappa: int
    w: int
    z: int          # grinding bits before each selection reply and each query reply of the opening
    t: float        # -log2 of the per-reply error delta that the parameters meet
    note: str


def sec_params(kind, k, jbits, fixed_gamma=False):
    """Per-reply error delta (Section 6.3.3): delta <= 2*4^-a + (2/3)^u + 2^{O(nu)} poly(c)/q. Only one of the first
    two terms applies at a given reply (selection: Section 6.1.5, "The selected positions"; queries: Lemma 6.5), so
    each must be <= 2^-t by itself. q-terms (Sections 6.1.4 and 6.1.5, Lemmas 6.4 and 6.5): numerators at most T^2/2
    (bad gamma, absent if gamma is fixed) or about 2^(k + 26) (n r_j, 32 J L); we require them to be <= 2^-(t+2)."""
    lam = 64
    if kind == 'lit':
        # The paper's accounting (Section 6.3.3): per class (4D^2 2^-kappa + D delta) <= 2^(-2 lam - k - j - 2) with
        # D up to 4^lam, so delta <= 2^-(4 lam + k + j + 3) and kappa >= 6 lam + k + j + 5; then a = u = kappa = c nu.
        t = 4 * lam + k + jbits + 3
        nu = 1 + lam + k + jbits
        a_need = math.ceil((t + 1 + log2(3)) / 2)
        u_need = math.ceil((t + log2(3)) / log2(1.5))
        k_need = 6 * lam + k + jbits + 5
        c = math.ceil(max(a_need, u_need, k_need) / nu)
        w_need = t + 2 + 2 * k
        w = pow2ceil(max(c * nu, w_need))
        return Sec('lit', c * nu, c * nu, c * nu, w, 0, t,
                   f'paper: a=u=kappa=c*nu with c={c}, nu={nu}; (Q+1)/4^64 by Section 6.3.3')
    t = {'128': 128, '128g': 128, 'budget': 193, 'budgetg': 193}[kind]
    z = 20 if kind.endswith('g') else 0
    a = math.ceil((t + 1.5 - z) / 2)                  # 2*4^-a * 2^-z <= 2^-(t + 0.5)
    u = math.ceil((t + 0.5 - z) / log2(1.5))          # (2/3)^u * 2^-z <= 2^-(t + 0.5)
    num = (k + 26) if fixed_gamma else (2 * k - 1)
    w = pow2ceil(t + 2 + num)
    note = {'128': 't/eps >= 2^128 (per-reply delta <= 2^-128, collisions (D choose 2) 2^-256)',
            '128g': 'same with 20 bits of proof of work before selection and query replies',
            'budget': '2^-128 for at most 2^64 queries (delta <= 2^-193), as the installed profile',
            'budgetg': 'same with 20 bits of proof of work'}[kind]
    return Sec(kind, a, u, 256, w, z, t, note)


# ------------------------------------------------------------------------------------------------------------------
# 5. Profiles
# ------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Profile:
    name: str
    leaf: str              # 'nand' (Section 6.1) or 'and' (AND as product, XOR as field addition, inlined)
    X: bool                # explicit rows in lower calls with n <= 3b
    Y: bool                # each call's first message merged into the preceding prover message
    S: bool                # selection polynomial evaluated over F instead of a Boolean circuit (Section 6.1.3)
    fixed_gamma: bool      # gamma fixed of order >= T in a 64-bit subfield instead of random (Sections 6.1.3 and 6.1.4)
    tau_uni: bool          # fourth column of P_j = powers of tau instead of multilinear monomials (Section 6.1.2)
    common_L: bool         # pad every message to one length L (Sections 6.2.2 and 6.3.1)
    rate_inv: int          # |D_0| / L (Section 6.2.2: 32)
    leaf_width: int        # field elements per Merkle leaf (Section 6.2.2: one per position)
    traversal: str         # 'paper' (Section 6.1.6) or 'needed'
    checksum: str          # 'naive' or 'pfft'
    stream: bool           # keep only the current message (recompute every message once more for the opening)
    verifier: str          # 'dense' (writes all coefficients, Section 6.3.3) or 'structured'
    fact: str              # 'paper' (Section 6.3.3) or 'search'
    sec: str               # key of sec_params
    base_log: int = 0      # hybrid B: log2 of the steps per bottom row (0 = paper's U)


A_LIT = Profile('A-lit', 'nand', False, False, False, False, False, True, 32, 1, 'paper', 'naive', False, 'dense',
                'paper', '128')
A_LIT_C = replace(A_LIT, name='A-lit-c', sec='lit')
A_OPT = Profile('A-opt', 'and', True, True, True, True, False, False, 32, 16, 'needed', 'pfft', True, 'structured',
                'search', '128g')
A_OPT_FAST = replace(A_OPT, name='A-opt-fast', fact='search-time')
A_OPT_R4 = replace(A_OPT, name='A-opt-r4', fact='search-time', rate_inv=4)
A_OPT_R4_TAU = replace(A_OPT_R4, name='A-opt-r4-tau', tau_uni=True)
A_OPT_BUDGET = replace(A_OPT, name='A-opt-budget', sec='budgetg', fact='search-time')
A_OPT_PAPERFACT = replace(A_OPT, name='A-opt-paperfact', fact='paper')


def b_profile(base_log):
    return replace(A_OPT, name=f'B-2^{base_log}', base_log=base_log, fact='hybrid')


OPT_CHANGES = [
    ('AND/XOR leaf over GF(2^w): AND = product test, XOR inlined as addition', 'protocol; the paper allows any '
     'gate basis whose gate equations determine every wire (at height zero, Section 6.1.5 uses only determinism)'),
    ('X: a lower call with n <= 3b sends its rows explicitly', 'protocol; sound by the existing proof with H = I'),
    ('Y: merge each call\'s first message into the preceding prover message', 'protocol; same bad events'),
    ('S: field Horner for the selection polynomial', 'protocol; same "tests force routing" argument (Section 6.1.5)'),
    ('gamma fixed of order >= T in a 64-bit subfield', 'protocol; Section 6.1.4 uses only that the nodes gamma^r are '
     'distinct, so the bad event disappears'),
    ('separate tree sizes, 16 elements per leaf', 'The model assumes that shorter words can enter at the '
     'corresponding folding round. We have not proved this extension of Lemma 6.5.'),
    ('20 bits of proof of work before selection and query replies', 'protocol; the implementation\'s grinding '
     'lemma (supplement Lemma B.31)'),
    ('prover visits only needed calls and positions, pruned FFTs for checksums, binary polynomial products, '
     'streams messages', 'prover algorithm only'),
    ('factorization (U, K_i) searched', 'parameters only'),
]


# ------------------------------------------------------------------------------------------------------------------
# 6. Leaf models (per step of the iterated function)
# ------------------------------------------------------------------------------------------------------------------
def leaf_model(kind, k):
    """Trace wires and product tests per step, besides the S input bits per step.
    NAND (Section 6.1): AND = 2 NAND, XOR = 4 NAND, NOT = 1 NAND; the (k+1)-bit counter adds about 12(k+1) gates.
    AND: AND gates only (XOR inlined into the affine forms); about 6(k+1) for the counter."""
    if kind == 'nand':
        g = 2 * SHA_AND + 4 * SHA_XOR + SHA_INV + 12 * (k + 1)
    else:
        g = SHA_AND + 6 * (k + 1)
    return dict(wires=g, prods=g)


# ------------------------------------------------------------------------------------------------------------------
# 7. Factorizations
# ------------------------------------------------------------------------------------------------------------------
def split_even(total, parts):
    """total into `parts` positive summands differing by at most one, larger first (Section 6.3.3)."""
    q, r = divmod(total, parts)
    return [q + 1] * r + [q] * (parts - r)


def fact_paper(k):
    s = math.ceil(math.sqrt(k))           # Section 6.3.3: s = ceil(sqrt k), d = s - 1
    parts = split_even(k, s)
    return parts[0], parts[1:]            # U = 2^{k_0}, K_i = 2^{k_i}, i in [d]


def fact_candidates(k, dmax=7):
    for k0 in range(0, k):
        rest = k - k0
        for d in range(1, min(dmax, rest) + 1):
            yield k0, split_even(rest, d)


# ------------------------------------------------------------------------------------------------------------------
# 8. The structure of one SNARG instance
# ------------------------------------------------------------------------------------------------------------------
def structure(N, fact, prof, sec):
    """Calls, rows, tests and messages of Lemma 6.2 for one factorization (Sections 6.1.1 to 6.1.3)."""
    k = clog2(N)
    T = 2 ** k
    k0, ks = fact
    d = len(ks)
    U = 2 ** k0
    K = [None] + [2 ** x for x in ks]                 # K[1..d]
    Kmax = max(K[1:])
    S = STATE_BITS + k + 1                            # augmented state with a (k+1)-bit counter (Section 6.1)
    a, w = sec.a, sec.w
    b = 12 * a * Kmax                                 # Section 6.1
    B3 = 3 * b                                        # checksum rows per lower call (Section 6.1.3)
    leaf = leaf_model(prof.leaf, k)
    Ti = [U]
    for i in range(1, d + 1):
        Ti.append(Ti[-1] * K[i])                      # T_0 = U, T_i = K_i T_{i-1} (Section 6.1)
    assert Ti[d] == T
    n = {(d - 1, 0): K[d]}                            # first call: K_d rows (Section 6.1.2)
    for i in range(d - 1, 0, -1):
        for j in range(2 ** (d - 1 - i)):
            n[(i - 1, 2 * j)] = n[(i, j)] * K[i]      # primary call
            n[(i - 1, 2 * j + 1)] = n[(i, j)]         # selected call
    Pb = {i: sum(ks[h - 1] for h in range(i + 1, d + 1)) for i in range(d)}   # position bits at height i

    rows = {}   # (i, j) -> dict(r, q, R, msgs=[(kind, bits, big)])
    # Height 0 (Sections 6.1.2 and 6.1.3). Shared: copies of z, z', p, constant 1, the trace of U evaluations.
    C0 = 2 ** (d - 1)
    shared0 = 1 + 2 * S + Pb[0] + U * (S + leaf['wires'])
    r0 = [1 + Pb[0] + U * leaf['prods'] + (U + 3) * S + 5 * j for j in range(C0)]   # gates, chaining, endpoints,
    q0 = [2 * r - 1 for r in r0]                                                    # 4 per target, 1 per old product
    for j in range(C0):
        R = shared0 + sum(q0[:j + 1])                 # R_j contains R_0..R_{j-1} (Section 6.1.2)
        msgs = [('M1', shared0, sum(q0[:j])), ('M5', 0, q0[j])]
        rows[(0, j)] = dict(r=r0[j], q=q0[j], R=R, Rbits=shared0, msgs=msgs, n=n[(0, j)])
    # Heights i >= 1 (Sections 6.1.2 and 6.1.3)
    for i in range(1, d):
        Ki = K[i]
        shared = 1 + 2 * S + Pb[i] + (Ki - 1) * S     # copies, constant, boundaries E[1..K_i-1]
        sel = []
        for l in range(2 ** (d - 1 - i)):
            m = max(1, clog2(n[(i, l)]))
            if prof.S:
                sel.append((w, 2 * a - 2))            # (bits, big): field Horner + bit decomposition
            else:
                sel.append((w + (2 * a - 2) * (w * m + w), 0))   # Boolean Horner (ASSUMPTION: estimated size)
        mux = [(2 * S + 8 * l + 4) * (Ki - 1) for l in range(2 ** (d - 1 - i))]
        rlist, qlist = [], []
        for j in range(2 ** (d - 1 - i)):
            r = (1 + 2 * S + Pb[i] + sum(sel[l][0] + sel[l][1] + mux[l] for l in range(j + 1))
                 + 4 * (Ki - 1) * j + 8 * j + (Ki + 1) + j)   # routing gates, Z checks, targets, K_i+1 children, old
            rlist.append(r)
            qlist.append(2 * r - 1)
        for j in range(2 ** (d - 1 - i)):
            Rbits = shared + sum(sel[l][0] for l in range(j + 1))
            R = (shared + sum(4 * Ki + 4 + sel[l][0] + sel[l][1] + mux[l] + qlist[l] for l in range(j + 1))
                 + 4 * Ki * j + 4 * (Ki - 1) * j)
            if j == 0:
                m1 = (shared, 0)
            else:
                prev_bits = shared + sum(sel[l][0] for l in range(j))
                prev_R = (shared + sum(4 * Ki + 4 + sel[l][0] + sel[l][1] + mux[l] + qlist[l] for l in range(j))
                          + 4 * Ki * (j - 1) + 4 * (Ki - 1) * (j - 1))
                m1 = (prev_bits, prev_R - prev_bits + 4 * Ki + 4 * (Ki - 1))
            msgs = [('M1',) + m1, ('M2', 0, 4 * Ki), ('M3', sel[j][0], sel[j][1] + mux[j]), ('M4', 0, 4),
                    ('M5', 0, qlist[j])]
            rows[(i, j)] = dict(r=rlist[j], q=qlist[j], R=R, Rbits=Rbits, msgs=msgs, n=n[(i, j)],
                                sel=sel[j], mux=mux[j])
    return dict(N=N, k=k, T=T, d=d, U=U, K=K, Kmax=Kmax, S=S, a=a, w=w, b=b, B3=B3, Ti=Ti, n=n, rows=rows,
                Pb=Pb, k0=k0, ks=ks, leaf=leaf)


def committed_messages(st, prof, sec):
    """List of committed messages with element counts and bytes (Sections 6.1.3 and 6.3.1)."""
    d, B3, w = st['d'], st['B3'], st['w']
    first = (d - 1, 0)
    big_b = w / 8
    sub_b = 8.0 if prof.fixed_gamma else big_b       # checksums/rows of bits: subfield if gamma is fixed
    seq = [dict(call=None, kind='M0', rows=1, bits=(st['K'][d] - 1) * st['S'], big=0, checksum=False)]

    def emit(i, j):
        row = st['rows'][(i, j)]
        nrow = row['n']
        if (i, j) == first:
            eff, ck = nrow, False
        elif prof.X and nrow <= B3:
            eff, ck = nrow, False
        else:
            eff, ck = B3, True
        out = []
        for (kind, bits, big) in row['msgs']:
            out.append(dict(call=(i, j), kind=kind, rows=eff, bits=bits, big=big, checksum=ck, nrow=nrow))
        return out

    def run(i, j):
        ms = emit(i, j)
        m = {x['kind']: x for x in ms}
        seq.append(m['M1'])
        if i > 0:
            run(i - 1, 2 * j)
            seq.append(m['M2'])
            seq.append(m['M3'])
            run(i - 1, 2 * j + 1)
            seq.append(m['M4'])
        seq.append(m['M5'])

    run(d - 1, 0)
    for x in seq:
        x['elems'] = x['rows'] * (x['bits'] + x['big'])
        x['bytes'] = x['rows'] * (x['bits'] * sub_b + x['big'] * big_b)
    groups = [[x] for x in seq]
    if prof.Y:
        # Each call's M1 joins the preceding prover message (variant Y of OPT_CHANGES).
        merged = []
        for x in seq:
            if x['kind'] == 'M1' and merged:
                merged[-1].append(x)
            else:
                merged.append([x])
        groups = merged
    trees = []
    for g in groups:
        trees.append(dict(parts=g, elems=sum(x['elems'] for x in g), bytes=sum(x['bytes'] for x in g)))
    return seq, trees


# ------------------------------------------------------------------------------------------------------------------
# 9. Prover work
# ------------------------------------------------------------------------------------------------------------------
def fft_big_product(r, w):
    """Product of two polynomials with r coefficients over GF(2^w) by additive FFT (3 transforms of size M)."""
    M = pow2ceil(2 * r)
    return 3 * M * log2(M) * (big_mul(w) / 2 + big_add(w)) + M * big_mul(w)


def binary_product(r, w):
    """G with bit coefficients times J with GF(2^w) coefficients: w products in GF(2)[X] (CLMUL Karatsuba,
    1.5 beq per 64x64 product) plus bit transposes."""
    words = max(1.0, r / 64)
    return w * 1.5 * words ** LOG2_3 + 4 * r * w / 64


def leaf_Q_cost(st, j, w):
    """Q_j = G_j J_j at one leaf (Section 6.1.3): bit coefficients except the j old-product factors (equation (11))."""
    r = st['rows'][(0, j)]['r']
    return min(fft_big_product(r, w), binary_product(r, w) + j * r * big_mul(w)) + 2 * j * r * big_add(w)


def leaf_proj_cost(st, j, prof, w):
    """Four projections pi_j at one leaf (Section 6.1.2). A, B, C use G_j(z), J_j(z) and the middle coefficient.
    Multilinear tau needs every coefficient of R_j (all Q_l, l <= j, computed); powers of tau need G_l(tau), J_l(tau)."""
    r = st['rows'][(0, j)]['r']
    shared = st['rows'][(0, j)]['Rbits']
    abc = 3 * r * big_add(w) + 4 * big_mul(w) + j * big_mul(w) + 2 * j * r * big_add(w)   # incl. old factors
    if prof.tau_uni:
        tau = shared * big_add(w) + 2 * (j + 1) * r * big_add(w) + (j + 1) * big_mul(w)
        return abc + tau
    qs = sum(st['rows'][(0, l)]['q'] for l in range(j + 1))
    return abc + shared * big_add(w) + qs * big_mul(w)     # Q products themselves are counted by the caller


def upper_row_cost(st, i, j, w):
    """Row of call j at one position of height i >= 1: Q_j by FFT, projections, selection and multiplexers."""
    row = st['rows'][(i, j)]
    r = row['r']
    sel_bits, sel_big = row['sel']
    return (fft_big_product(r, w) + (4 * r + row['R']) * big_mul(w) + sel_bits * SUB_ADD
            + sel_big * big_mul(w) + row['mux'] * big_mul(w))


def checksum_cost_per_row(x, st, prof, w):
    """Contribution of one row to H_n R for one message (Sections 6.1.3 and 6.1.6)."""
    if not x['checksum']:
        return 0.0
    B3 = st['B3']
    if prof.checksum == 'naive':
        # gamma^{h r} for h < 3b, then 3b multiply-adds per element (adds for bit entries)
        return B3 * big_mul(w) + B3 * (x['bits'] * big_add(w) + x['big'] * (big_mul(w) + big_add(w)))
    lg = log2(B3)
    sub = (SUB_MUL / 2 + SUB_ADD) if prof.fixed_gamma else (big_mul(w) / 2 + big_add(w))
    return C_PF * lg * (x['bits'] * sub + x['big'] * (big_mul(w) / 2 + big_add(w)))


def traversal_work(st, prof, seq):
    """Work of all the traversals that compute the reduction's messages (Section 6.1.6)."""
    d, T, Ti, w, U = st['d'], st['T'], st['Ti'], st['w'], st['U']
    ncalls = {h: 2 ** (d - 1 - h) for h in range(d)}
    leafQ = [leaf_Q_cost(st, j, w) for j in range(ncalls[0])]
    leafP = [leaf_proj_cost(st, j, prof, w) for j in range(ncalls[0])]
    upper = {(h, j): upper_row_cost(st, h, j, w) for h in range(1, d) for j in range(ncalls[h])}
    out = dict(leaf=0.0, upper=0.0, checksum=0.0, native=0.0, leaf_visits=0.0)

    if prof.traversal == 'paper':
        # Every message: traverse all T/U leaves and all positions, computing the prefixes of all calls (Section 6.1.6).
        per_trav_leaf = (T / U) * (U * NATIVE_TRACE + sum(leafQ) + sum(leafP))
        per_trav_upper = sum((T / Ti[h]) * sum(upper[(h, j)] for j in range(ncalls[h])) for h in range(1, d))
        J_red = len(seq)
        out['leaf'] = J_red * (per_trav_leaf - (T / U) * U * NATIVE_TRACE)
        out['native'] = J_red * T * NATIVE_TRACE
        out['upper'] = J_red * per_trav_upper
        out['leaf_visits'] = J_red * (T / U)
    else:
        for x in seq:
            if x['call'] is None:                       # M0: one pass over the computation for the boundaries
                out['native'] += T * NATIVE_TRACE / 10   # ASSUMPTION: plain hashing, no gate bits
                continue
            i, j = x['call']
            kind = x['kind']
            npos = x['nrow']                             # positions of the call at height i
            if i == 0:
                own = sum(leafQ[:j]) if kind == 'M1' else leafQ[j]
                out['leaf'] += npos * own
                out['native'] += npos * U * NATIVE_TRACE
                out['leaf_visits'] += npos
            else:
                c = {'M1': 2 * j - 1, 'M2': 2 * j, 'M3': 2 * j, 'M4': 2 * j + 1, 'M5': 2 * j + 1}[kind]
                below = npos * (Ti[i] // Ti[i - 1])      # children positions
                if kind == 'M4':
                    below = npos                         # only the selected children
                if kind == 'M1':
                    out['upper'] += npos * sum(upper[(i, l)] for l in range(j))
                    if j == 0:                           # boundaries E[u]: one plain pass over the call's spans
                        out['native'] += npos * Ti[i] * NATIVE_TRACE / 10
                if kind == 'M5':
                    out['upper'] += npos * upper[(i, j)]
                h = i - 1
                while h >= 0 and c >= 0:
                    cc = min(c, ncalls[h] - 1)
                    if h == 0:
                        out['leaf'] += below * sum(leafP[l] for l in range(cc + 1))
                        if not prof.tau_uni:
                            out['leaf'] += below * sum(leafQ[l] for l in range(cc + 1))
                        out['native'] += below * U * NATIVE_TRACE
                        out['leaf_visits'] += below
                    else:
                        out['upper'] += below * sum(upper[(h, l)] for l in range(cc + 1))
                    if h > 0:
                        below = below * (Ti[h] // Ti[h - 1])
                    c = 2 * c + 1
                    h -= 1
    for x in seq:
        if x['call'] is not None:
            out['checksum'] += x['nrow'] * checksum_cost_per_row(x, st, prof, w)
    if prof.stream:                                  # every message is recomputed once more for the opening
        for key in ('leaf', 'upper', 'checksum', 'native', 'leaf_visits'):
            out[key] *= 2
    return out


def commit_cost(trees, st, prof, sec, L):
    """RS encoding on D_0 of size rate_inv * len (additive FFT) and the Merkle tree (Sections 6.2.2 and 6.3.1).
    ASSUMPTION: the common input is hashed once, so a node hashes a 56-byte header plus its contents."""
    w, kappa = st['w'], sec.kappa
    beq, hashes = 0.0, 0.0
    for t in trees:
        if prof.common_L:
            length, bytes_per = L, w / 8
            mulc = big_mul(w) / 2 + big_add(w)
        else:
            length = pow2ceil(max(1, t['elems']))
            bytes_per = t['bytes'] / max(1, t['elems'])
            frac_big = (bytes_per - 8) / (w / 8 - 8) if prof.fixed_gamma and w / 8 > 8 else 1.0
            frac_big = min(1.0, max(0.0, frac_big))
            mulc = frac_big * (big_mul(w) / 2 + big_add(w)) + (1 - frac_big) * (SUB_MUL / 2 + SUB_ADD)
        npts = prof.rate_inv * length
        beq += npts * log2(npts) * mulc
        nleaves = npts / prof.leaf_width
        hashes += nleaves * sha_blocks(56 + prof.leaf_width * bytes_per) + nleaves * sha_blocks(56 + 2 * kappa / 8)
    return beq, hashes


# ------------------------------------------------------------------------------------------------------------------
# 10. One evaluation
# ------------------------------------------------------------------------------------------------------------------
def evaluate(N, prof, fact=None):
    k = clog2(N)
    jbits = clog2(leaf_model(prof.leaf, k)['wires'] + 1)
    sec = sec_params(prof.sec, k, jbits, prof.fixed_gamma)
    if fact is None:
        fact = fact_paper(k)
    st = structure(N, fact, prof, sec)
    seq, trees = committed_messages(st, prof, sec)
    w, u, kappa = st['w'], sec.u, sec.kappa
    J = len(trees)
    maxe = max(t['elems'] for t in trees)
    L = pow2ceil(maxe)
    ell = clog2(L)
    total_elems = sum(t['elems'] for t in trees)
    total_bytes = sum(t['bytes'] for t in trees)
    # m: K_d row tests of the first call (equation (9)) and 2 x 3b x 4 link equations per call at positive
    # height (equations (12) and (13))
    m = st['K'][st['d']] + sum(2 * 4 * min(st['B3'], st['rows'][(i - 1, 2 * j)]['n'] if prof.X else st['B3'])
                                for (i, j) in st['rows'] if i >= 1)
    trav = traversal_work(st, prof, seq)
    c_beq, c_hash = commit_cost(trees, st, prof, sec, L)
    sc_beq = C_SC * total_elems * big_mul(w)               # Lemma 6.4 and omega_j (Section 6.2.1)
    open_beq = 2 * total_elems * big_mul(w)                # combining pairs (proof of Lemma 6.5)
    open_beq += 2 * u * L * big_mul(w)                     # weight updates (equation (23)), all rounds
    npts = prof.rate_inv * L
    open_beq += npts * log2(npts) * (big_mul(w) / 2 + big_add(w))   # halving rounds re-encode (proof of Lemma 6.5)
    open_hash = npts * (sha_blocks(56 + 2 * w / 8) + sha_blocks(56 + 2 * kappa / 8))
    if prof.stream:
        c_beq, c_hash = 2 * c_beq, 2 * c_hash
    n_sel = 2 ** (st['d'] - 1) - 1                          # selection replies
    n_query = ell + 1                                       # query replies of the opening
    grind_hash = (n_sel + n_query) * 2 ** sec.z if sec.z else 0
    prover = dict(leaf=trav['leaf'], upper=trav['upper'], checksum=trav['checksum'], native=trav['native'],
                  commit=c_beq + HASH * c_hash, sumcheck=sc_beq, opening=open_beq + HASH * open_hash,
                  grinding=HASH * grind_hash)
    prover_total = sum(prover.values())
    T = st['T']
    beq_per_step = prover_total / N
    ms_per_step = beq_per_step * T_BEQ_NS * 1e-6
    passes = (len(seq) if prof.traversal == 'paper' else trav['leaf_visits'] / (T / st['U']))

    # Memory (Sections 6.1.6 and 6.3.1)
    if not prof.stream:
        per_tree = lambda t: (L * w / 8 + prof.rate_inv * L * w / 8 + 2 * prof.rate_inv * L * kappa / 8) \
            if prof.common_L else (t['bytes'] * (1 + prof.rate_inv) + 2 * prof.rate_inv * t['elems'] / prof.leaf_width * kappa / 8)
        mem = sum(per_tree(t) for t in trees) + maxe * w / 8
    else:
        # Zero padding is implicit. Only the combined coefficient vector occupies all L positions.
        worst = 0.0
        for t in trees:
            ck = any(x['checksum'] for x in t['parts'])
            f = (2.0 if ck and prof.checksum == 'pfft' else 1.0) + 1.0   # accumulator (+ FFT buffer) + one coset
            worst = max(worst, t['bytes'] * f)
        mem = worst + L * w / 8                                       # plus the combined coefficient vector
    # Proof length (proof of Lemma 6.5; sumcheck: Lemma 6.4)
    paths0 = 0.0
    for t in trees:
        Lt = L if prof.common_L else pow2ceil(max(1, t['elems']))
        paths0 += w + clog2(prof.rate_inv * Lt) * kappa
    bits = J * kappa + (2 * clog2(m) + 1) * w + 2 * clog2(J) * w
    for i in range(ell):
        op = paths0 if i == 0 else 2 * w + (clog2(prof.rate_inv * L) - i) * kappa
        bits += kappa + u * op + 2 * w
    bits += w + u * (2 * w + clog2(prof.rate_inv) * kappa)
    bits += (n_sel + n_query) * NONCE_BITS if sec.z else 0
    proof_bytes = bits / 8
    # Verifier
    vh = 0.0
    for t in trees:
        Lt = L if prof.common_L else pow2ceil(max(1, t['elems']))
        vh += u * (clog2(prof.rate_inv * Lt) * sha_blocks(56 + 2 * kappa / 8) + sha_blocks(56 + w / 8))
    vh += sum(u * (clog2(prof.rate_inv * L) - i + 1) * 2 for i in range(1, ell + 1))
    vh += 2 ** sec.z * 0 + (n_sel + n_query)
    if prof.verifier == 'dense':
        vf = 2 * J * L * (big_mul(w) + big_add(w))          # Section 6.3.3: writes all coefficients of equation (18)
    else:
        vf = 0.0
        for (i, j), row in st['rows'].items():
            vf += 2 * 4 * (st['B3'] + row['R']) * big_mul(w)   # rank-4 structure of omega_j on each checksum
            vf += 3 * row['r'] * big_mul(w)                     # coefficients of A_j, B_j, C_j
        vf += st['K'][st['d']] * st['rows'][(st['d'] - 1, 0)]['R'] * big_mul(w)   # first-call row tests
    vf += u * ell * ell * big_mul(w)                       # final weight (proof of Lemma 6.5)
    verify_ms = (vf + HASH * vh) * T_BEQ_NS * CORE_SCALING * 1e-6
    return dict(N=N, profile=prof.name, sec=sec.name, a=st['a'], u=u, kappa=kappa, w=w, z=sec.z, d=st['d'],
                U=st['U'], K=st['K'][1:], B3=st['B3'], J=J, J_reduction=len(seq), passes=passes,
                max_msg_elems=maxe, L=L, total_committed_elems=total_elems, total_committed_bytes=total_bytes,
                prover_beq=prover, prover_beq_total=prover_total, beq_per_step=beq_per_step,
                ms_per_step=ms_per_step,
                ms_per_step_range=(beq_per_step * T_BEQ_RANGE[0] * 1e-6, beq_per_step * T_BEQ_RANGE[1] * 1e-6),
                memory_bytes=mem, proof_bytes=proof_bytes, verify_ms=verify_ms, m=m,
                leaf_row=st['rows'][(0, 0)]['R'], leaf_row_last=st['rows'][(0, 2 ** (st['d'] - 1) - 1)]['R'],
                leaf_r=st['rows'][(0, 0)]['r'], fact=(st['k0'], list(st['ks'])),
                top_trees=[dict(bytes=t['bytes'], elems=t['elems'],
                                parts=[dict(call=x['call'], kind=x['kind'], rows=x['rows'], nrow=x.get('nrow'),
                                            bits=x['bits'], big=x['big'], checksum=x['checksum'])
                                       for x in t['parts']])
                           for t in sorted(trees, key=lambda t: -t['bytes'])[:3]])


def evaluate_best(N, prof):
    """Factorization search for A-opt: least time within MEM_CAP_BYTES, else least memory."""
    k = clog2(N)
    if prof.fact == 'paper':
        return evaluate(N, prof)
    if prof.fact == 'hybrid':
        kb = prof.base_log
        if k <= kb:
            return None
        rest = k - kb
        d = max(1, math.ceil(math.sqrt(rest)))       # as in Section 6.3.3, with the bottom rows of B steps in place of U
        return evaluate(N, prof, (kb, split_even(rest, d)))
    keyf = key_time if prof.fact == 'search-time' else key_time_mem
    best = None
    for fact in fact_candidates(k):
        if len(fact[1]) < 2:
            continue                                   # d = 1: no batching, the verifier reads all N rows
        res = evaluate(N, prof, fact)
        if res['verify_ms'] > VERIFY_CAP_MS:
            continue
        if best is None or keyf(res) < keyf(best):
            best = res
    return best


def least_memory(N, prof):
    best = None
    for fact in fact_candidates(clog2(N)):
        if len(fact[1]) < 2:
            continue
        res = evaluate(N, prof, fact)
        if best is None or res['memory_bytes'] < best['memory_bytes']:
            best = res
    return best


def key_time(r):
    return r['ms_per_step']


def key_time_mem(r):
    fits = r['memory_bytes'] <= MEM_CAP_BYTES
    return (0, r['ms_per_step']) if fits else (1, r['memory_bytes'])


# ------------------------------------------------------------------------------------------------------------------
# 11. IVC estimate: our direct argument for spans of at most 8,192 steps, the SNARG for longer spans
# ------------------------------------------------------------------------------------------------------------------
def ivc_extra_ms_per_hash(N, prof, cache):
    """Paired radix-4 schedule with b0 = 4,096 (supplement/protocol.tex, "Proved spans"): left children of length 4096*4^j
    cover half the steps, pairs of length 8192*4^j cover all. Spans <= 8,192 are proved by the direct argument (its
    measured 2.4-3.4 ms per hash already includes them); every longer span by the SNARG."""
    extra = 0.0
    n_left, n_pair = 4096 * 4, 8192 * 4
    while n_left <= N:
        for (n, frac) in ((n_left, 0.5), (n_pair, 1.0)):
            if n <= N:
                key = (prof.name, n)
                if key not in cache:
                    cache[key] = evaluate_best(n, prof)
                res = cache[key]
                if res is not None:
                    extra += frac * res['ms_per_step']
        n_left *= 4
        n_pair *= 4
    return extra


# ------------------------------------------------------------------------------------------------------------------
# 12. Output
# ------------------------------------------------------------------------------------------------------------------
def fmt_bytes(x):
    for unit, s in ((2 ** 60, 'EiB'), (2 ** 50, 'PiB'), (2 ** 40, 'TiB'), (2 ** 30, 'GiB'), (2 ** 20, 'MiB'),
                    (2 ** 10, 'KiB')):
        if x >= unit:
            return f'{x / unit:.3g} {s}'
    return f'{x:.0f} B'


def fmt_time_ms(x):
    if x >= 3600e3:
        return f'{x / 3600e3:.3g} h'
    if x >= 1e3:
        return f'{x / 1e3:.3g} s'
    return f'{x:.3g} ms'


def fmt_e(x):
    return f'{x:.2e}'


def direct_memory_bytes(N):
    """Our direct argument: cached prover with cap 8,192 (4.0-4.7 GiB), low-memory prover uncapped (5.2 KiB per row
    of the longest span, N/2 rows)."""
    return DIRECT_CACHED_GIB[1] * 2 ** 30, DIRECT_LOWMEM_BASE_MIB * 2 ** 20 + DIRECT_LOWMEM_BYTES_PER_ROW * N / 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--json', help='write all results to this file')
    args = ap.parse_args()
    Ns = [2 ** 16, 2 ** 18, 2 ** 20, 2 ** 24, 2 ** 30]
    main_profiles = [A_LIT, A_OPT_FAST, A_OPT] + [b_profile(x) for x in (16, 18, 20)]
    extra_profiles = [A_LIT_C, A_OPT_R4, A_OPT_R4_TAU, A_OPT_BUDGET, A_OPT_PAPERFACT]
    ivc_profiles = {A_LIT.name, A_OPT_FAST.name, A_OPT_R4.name, A_OPT_R4_TAU.name}
    results, cache = [], {}
    for prof in main_profiles + extra_profiles:
        for N in Ns:
            res = evaluate_best(N, prof)
            if res is None:
                results.append(dict(N=N, profile=prof.name, applicable=False))
                continue
            res['applicable'] = True
            if prof.name in ivc_profiles:
                extra = ivc_extra_ms_per_hash(N, prof, cache)
                res['ivc_ms_per_hash'] = (DIRECT_PER_HASH_MS[0] + extra, DIRECT_PER_HASH_MS[1] + extra)
            results.append(res)
    by_prof = {}
    for r in results:
        by_prof.setdefault(r['profile'], []).append(r)

    print('# SNARG for iteration: concrete cost model\n')
    print('Generated by cost_model.py.\n')
    print('## Assumptions for the memory estimate in Appendix A.1\n')
    print(f'We assume {SHA_AND:,} AND gates, {SHA_XOR:,} XOR gates and {SHA_INV:,} inverters per SHA-256 '
          'compression in the Boolean circuit model. The NAND model uses all three counts. '
          'A-opt incorporates XOR and inversion into affine forms, so only the AND count enters its estimate.\n')
    print('A-opt models an unproved extension of Lemma 6.5 that allows unequal message lengths. '
          'For comparison we also use the common padded length of Section 6 and one field element per leaf. '
          'The streaming prover represents zero padding implicitly.\n')
    check_n = 2 ** 16
    padded = evaluate_best(check_n, replace(A_OPT, common_L=True, leaf_width=1))
    original = next(r for r in by_prof[A_OPT.name] if r['N'] == check_n)
    print(f"At {check_n:,} hashes the estimated peak is {fmt_bytes(original['memory_bytes'])} for A-opt "
          f"and {fmt_bytes(padded['memory_bytes'])} with common padding.\n")
    print('## Calibration against the direct argument (one cached span job, 4 cores)\n')
    print('| span | modeled beq | SHA-256 compressions | measured | ns per beq (4 cores) | ms per span-step |')
    print('|---:|---:|---:|---:|---:|---:|')
    for n, v in CAL.items():
        print(f"| {n:,} | {fmt_e(v['beq'])} | {fmt_e(v['hashes'])} | {v['measured_s']} s | "
              f"{v['ns_per_beq_4cores']:.3f} | {v['ms_per_span_step']:.2f} |")
    print(f'\nCentral time per beq on 4 cores: {T_BEQ_NS:.3f} ns; range used for the SNARG: '
          f'{T_BEQ_RANGE[0]:.3f}-{T_BEQ_RANGE[1]:.3f} ns. Direct argument per span-step: '
          f'{DIRECT_SPAN_STEP_MS[0]:.2f}-{DIRECT_SPAN_STEP_MS[1]:.2f} ms.\n')

    def table(names, title):
        print(f'## {title}\n')
        print('| N | profile | d, U, K_i | 3b | passes | beq per step | ms per step (range) | x direct span | '
              'IVC per hash | x Nova/Plonky2 | memory | proof | verify |')
        print('|---|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|')
        for name in names:
            for r in by_prof[name]:
                if not r.get('applicable'):
                    print(f"| 2^{clog2(r['N'])} | {r['profile']} | n/a: N <= B, a single direct proof "
                          f"| | | | | | | | | | |")
                    continue
                lo, hi = r['ms_per_step_range']
                xd = r['ms_per_step'] / DIRECT_SPAN_STEP_MS[0]
                ivc = r.get('ivc_ms_per_hash')
                ivc_s = ''
                if ivc:
                    ivc_s = (fmt_time_ms(ivc[0]) if ivc[1] / ivc[0] < 1.05
                             else f"{fmt_time_ms(ivc[0])}-{fmt_time_ms(ivc[1])}")
                xb = (f"{ivc[0] / BASELINE_PER_HASH_MS[1]:.2g}-{ivc[1] / BASELINE_PER_HASH_MS[0]:.2g}"
                      if ivc else '')
                K = r['K']
                Ks = f"{K[0]}" if len(set(K)) == 1 else ','.join(str(x) for x in K)
                print(f"| 2^{clog2(r['N'])} | {r['profile']} | {r['d']}, {r['U']}, {Ks} | {r['B3']:,} | "
                      f"{r['passes']:.3g} | {fmt_e(r['beq_per_step'])} | {fmt_time_ms(r['ms_per_step'])} "
                      f"({fmt_time_ms(lo)}-{fmt_time_ms(hi)}) | {xd:.3g} | {ivc_s} | {xb} | "
                      f"{fmt_bytes(r['memory_bytes'])} | {fmt_bytes(r['proof_bytes'])} | "
                      f"{fmt_time_ms(r['verify_ms'])} |")
        print()

    print('Prover time is for one SNARG proof of an N-step span, divided by N. "x direct span" divides it by '
          f'{DIRECT_SPAN_STEP_MS[0]:.2f} ms, our cached direct prover per step of an 8,192-step span. "IVC per hash" '
          'adds the SNARG proofs of all spans longer than 8,192 steps of the paired schedule (b0 = 4,096) to the '
          'measured 2.4-3.4 ms per hash of our direct argument; "x Nova/Plonky2" divides it by the 210-263 ms per '
          'hash of compressed Nova (100 hashes per fold) and Plonky2 in Table 1. '
          'Memory: largest working set of the prover.\n')
    table([p.name for p in main_profiles], 'Main table')
    table([p.name for p in extra_profiles], 'Sensitivity')

    print('## Parameters\n')
    print('| profile | N | a | u | kappa | w | z | J | L | leaf r per row | max message | committed | prover beq total |')
    print('|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for r in results:
        if not r.get('applicable'):
            continue
        print(f"| {r['profile']} | 2^{clog2(r['N'])} | {r['a']} | {r['u']} | {r['kappa']} | {r['w']} | {r['z']} | "
              f"{r['J']} | 2^{clog2(r['L'])} | {fmt_e(r['leaf_r'])} | {fmt_e(r['max_msg_elems'])} el | "
              f"{fmt_bytes(r['total_committed_bytes'])} | {fmt_e(r['prover_beq_total'])} |")

    print('\n## Where the prover time goes (share of beq)\n')
    keys = ['leaf', 'upper', 'checksum', 'native', 'commit', 'sumcheck', 'opening', 'grinding']
    print('| profile | N | ' + ' | '.join(keys) + ' |')
    print('|---|---|' + '---:|' * len(keys))
    for r in results:
        if not r.get('applicable'):
            continue
        tot = r['prover_beq_total']
        print(f"| {r['profile']} | 2^{clog2(r['N'])} | " +
              ' | '.join(f"{100 * r['prover_beq'][k] / tot:.1f}%" for k in keys) + ' |')

    print('\n## The largest committed messages at N = 2^20\n')
    print('A message of a lower call has 3b checksum rows, or its n rows when they are sent explicitly (X); each '
          'row has `bits` bit coordinates and `big` field coordinates (mostly Q coefficients).\n')
    print('| profile | bytes | parts: (height, call) kind, rows sent [rows of the call], bits + big per row |')
    print('|---|---:|---|')
    for name in (A_LIT.name, A_OPT_FAST.name, A_OPT.name):
        r = next(x for x in by_prof[name] if x['N'] == 2 ** 20)
        for t in r['top_trees']:
            parts = '; '.join(f"{x['call']} {x['kind']}, {x['rows']:,} [{x['nrow'] if x['nrow'] else 1:,}], "
                              f"{x['bits']:.3g} + {x['big']:.3g}" for x in t['parts'])
            print(f"| {name} | {fmt_bytes(t['bytes'])} | {parts} |")

    print('\n## Memory beyond 2^30: least-memory factorization against our uncapped low-memory prover\n')
    print('Search over all factorizations with d >= 2, without the 3 s cap on verification.\n')
    print('| N | A-opt least memory | d, U, K_i | its verification | direct, low-memory, uncapped |')
    print('|---|---:|---|---:|---:|')
    for kk in (30, 33, 36, 39):
        r = least_memory(2 ** kk, A_OPT)
        K = r['K']
        Ks = f"{K[0]}" if len(set(K)) == 1 else ','.join(str(x) for x in K)
        print(f"| 2^{kk} | {fmt_bytes(r['memory_bytes'])} | {r['d']}, {r['U']}, {Ks} | "
              f"{fmt_time_ms(r['verify_ms'])} | {fmt_bytes(direct_memory_bytes(2 ** kk)[1])} |")

    print('\n## Our direct argument for comparison\n')
    print('| N | memory cached, cap 8,192 | memory low-memory, uncapped | final proof, cap 8,192 |')
    print('|---|---:|---:|---:|')
    for N in Ns:
        mc, ml = direct_memory_bytes(N)
        proof = 155_116 * max(1, N // 8192 - 1) + 129_027
        print(f'| 2^{clog2(N)} | {fmt_bytes(mc)} | {fmt_bytes(ml)} | about {fmt_bytes(proof)} |')

    if args.json:
        with open(args.json, 'w') as f:
            json.dump(dict(calibration=CAL, t_beq_ns=T_BEQ_NS, t_beq_range=T_BEQ_RANGE,
                           direct_span_step_ms=DIRECT_SPAN_STEP_MS, results=results,
                           opt_changes=OPT_CHANGES,
                           assumed_gates_per_compression=dict(AND=SHA_AND, XOR=SHA_XOR, INV=SHA_INV),
                           common_padding_check=dict(N=check_n, memory_bytes=padded['memory_bytes'])),
                      f, indent=1, default=str)


if __name__ == '__main__':
    main()
