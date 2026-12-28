"""Recompute every local loss of tab:impl:losses for the installed plans and
for profile A1 (native-t128), with exact rational arithmetic.

Written for the proof in supplement/proof.tex.
Inputs are only the formulas of the protocol appendix (eq:proto:agreement,
tab:impl:losses, eq:proto:tags) and the plan tables; nothing is imported
from the repository.
"""
from fractions import Fraction as Fr
from math import comb, isqrt, log2, ceil
import sys

P = (1 << 64) - (1 << 32) + 1
Q = P ** 4
MU = Fr(-(-(1 << 512) // Q), 1 << 512)
MSTAR = (1 << 64) + (1 << 32)
G = 2048
Z = 20


def lg(x):
    x = Fr(x)
    n, d = x.numerator, x.denominator
    sn, sd = n.bit_length(), d.bit_length()
    a = n >> max(0, sn - 60)
    b = d >> max(0, sd - 60)
    return log2(a) + max(0, sn - 60) - log2(b) - max(0, sd - 60)


def ceil_sqrt(y):
    y = Fr(y)
    a = isqrt(y.numerator // y.denominator)
    while a * a < y:
        a += 1
    while a > 0 and (a - 1) * (a - 1) >= y:
        a -= 1
    return a


def theta_circ_sq(m, e):
    return Fr((2 * m + 1) ** 2, 4 * m * m * e)


def theta_used(m, e):
    # ceil(2^128 * theta_circ) / 2^128
    return Fr(ceil_sqrt(theta_circ_sq(m, e) * (1 << 256)), 1 << 128)


def D_of(m, e):
    # floor((theta - 1/e)/(theta^2 - 1/e)) at theta = (2m+1)/(2m sqrt e)
    # = floor((2m(2m+1) sqrt(e) - 4m^2)/(4m+1))
    x = isqrt(e * (2 * m * (2 * m + 1)) ** 2)
    return (x - 4 * m * m) // (4 * m + 1)


def D_direct(theta, e):
    theta = Fr(theta)
    assert theta * theta > Fr(1, e)
    return int((theta - Fr(1, e)) // (theta * theta - Fr(1, e)))


def E_of(m, e, h, N):
    # ceil((1/3) (m+1/2)^7 e^{3/2} h N^2) = ceil(sqrt((2m+1)^14 e^3 h^2 N^4 / (9 * 2^14)))
    return ceil_sqrt(Fr((2 * m + 1) ** 14 * e ** 3 * h * h * N ** 4, 9 * (1 << 14)))


def s0_of(u):
    return min(12, -(-166 // u))


def trees(plan):
    """plan = (n, L, e0, u0, [(e_i, r_i, u_i)]) -> list of tree dicts."""
    n, L, e0, u0, sw = plan
    H = n * G // L
    out = [dict(i=0, L=L, Lprev=None, e=e0, N=e0 * L, u=u0, h=1, c=Fr(H, 2), r=None)]
    Lc = L
    for i, (e, r, u) in enumerate(sw, start=1):
        Lprev = Lc
        Lc = Lc // r
        out.append(dict(i=i, L=Lc, Lprev=Lprev, e=e, N=e * Lc, u=u, h=r - 1, c=Fr(1), r=r))
    return H, out


def choose_m(t, cap, mcap=None):
    best = None
    m = 3
    while True:
        if mcap is not None and m > mcap:
            break
        loss = MU * (t['c'] * E_of(m, t['e'], t['h'], t['N']) + 2 * t['h'] * D_of(m, t['e']))
        if loss <= cap:
            best = m
            m += 1
        else:
            break
    assert best is not None
    return best


def plan_losses(plan, rule):
    """rule = 'installed' or 'A1'. Returns list of (name, loss) after discounts."""
    n, L, e0, u0, sw = plan
    H, ts = trees(plan)
    if rule == 'installed':
        cap = Fr(1, (1 << 110) * MSTAR)
        mcap = None
    else:
        cap = Fr(1, 1 << 110)
        mcap = 152
    for t in ts:
        t['m'] = choose_m(t, cap, mcap)
        t['D'] = D_of(t['m'], t['e'])
        t['E'] = E_of(t['m'], t['e'], t['h'], t['N'])
        t['theta'] = theta_used(t['m'], t['e'])
        # sanity: D at the rounded threshold is at most D at the exact one
        assert D_direct(t['theta'], t['e']) <= t['D']
        assert t['theta'] < 1 and t['theta'] ** 2 > Fr(1, t['e'])
    D0 = ts[0]['D']
    L_ = []
    L_.append(('alpha,rho', (n + G - 1) * D0 * MU, False))
    L_.append(('layer rounds, eta', 2 * D0 * MU, False))
    L_.append(('block gamma', MU * (Fr(H, 2) * ts[0]['E'] + 2 * D0), True))
    for t in ts[1:]:
        i = t['i']
        prev = ts[i - 1]
        L_.append(('a_%d' % i, MU * comb(t['D'], 2) * (t['Lprev'] - 1), False))
        L_.append(('xi_%d' % i, MU * t['D'] * (prev['u'] + 1), False))
        L_.append(('beta_%d' % i, MU * (t['E'] + 2 * (t['r'] - 1) * t['D']), True))
    for t in ts:
        gam = 1 + Fr(2 * t['u'] * t['N'], 1 << 256)
        if rule == 'installed':
            s0 = s0_of(t['u'])
            th = max(t['theta'], Fr(1, 1 << s0))
            loss = gam * (th + Fr(MSTAR, 1 << 88)) ** t['u']
        else:
            loss = gam * t['theta'] ** t['u']
        L_.append(('positions T_%d' % t['i'], loss, True))
    res = []
    for name, loss, pow_ in L_:
        res.append((name, loss / (1 << Z) if pow_ else loss, pow_))
    return H, ts, res


INSTALLED = {
    64: (64, 1 << 14, 4, 176, [(16, 8, 88), (16, 8, 88)]),
    128: (128, 1 << 14, 4, 176, [(16, 8, 88), (16, 8, 88)]),
    256: (256, 1 << 14, 4, 176, [(16, 8, 88), (16, 8, 88)]),
    512: (512, 1 << 14, 4, 176, [(16, 8, 88), (16, 8, 88)]),
    1024: (1024, 1 << 14, 4, 176, [(16, 8, 88), (16, 8, 88)]),
    2048: (2048, 1 << 18, 32, 72, [(128, 8, 51), (512, 8, 40), (512, 8, 39)]),
    4096: (4096, 1 << 18, 32, 72, [(128, 8, 51), (256, 8, 44), (512, 8, 39)]),
    8192: (8192, 1 << 19, 16, 90, [(64, 16, 59), (512, 8, 40), (512, 8, 39)]),
    16384: (16384, 1 << 19, 4, 179, [(16, 8, 89), (64, 8, 59), (256, 16, 44)]),
    32768: (32768, 1 << 20, 8, 120, [(64, 8, 60), (256, 16, 45), (512, 16, 39)]),
    65536: (65536, 1 << 21, 4, 182, [(64, 16, 60), (256, 16, 45), (512, 16, 39)]),
    131072: (131072, 1 << 21, 4, 183, [(64, 16, 60), (256, 16, 45), (512, 16, 39)]),
    262144: (262144, 1 << 21, 4, 184, [(64, 16, 60), (256, 16, 45), (512, 16, 39)]),
}

A1 = {
    64: (64, 1 << 14, 4, 111, [(16, 8, 56), (16, 8, 56)]),
    128: (128, 1 << 14, 4, 111, [(16, 8, 56), (16, 8, 56)]),
    256: (256, 1 << 14, 4, 111, [(16, 8, 56), (16, 8, 56)]),
    512: (512, 1 << 14, 4, 111, [(16, 8, 56), (16, 8, 56)]),
    1024: (1024, 1 << 14, 4, 111, [(16, 8, 56), (16, 8, 56)]),
    4096: (4096, 1 << 17, 32, 45, [(256, 8, 28), (512, 8, 25), (512, 8, 25)]),
    8192: (8192, 1 << 18, 16, 56, [(128, 16, 32), (512, 8, 25), (512, 8, 25)]),
    16384: (16384, 1 << 19, 4, 111, [(16, 8, 56), (64, 8, 37), (256, 16, 28)]),
}

CONFIGS = {
    '1284': [64, 128, 256, 512, 1024],
    '2^10': [256, 512, 1024],
    '2^12': [1024, 2048, 4096],
    '2^14': [4096, 8192, 16384],
    '2^14 cap 8192': [4096, 8192],
    '2^14 cap 4096': [4096],
    '2^16': [4096, 8192, 16384, 32768, 65536],
    '2^16 cap 8192': [4096, 8192],
    '2^16 cap 4096': [4096],
    '2^18': [4096, 8192, 16384, 32768, 65536, 131072, 262144],
    '2^18 cap 8192': [4096, 8192],
    '2^18 cap 4096': [4096],
}


def level_bounded(nu):
    b = Fr(5, 3) * MSTAR * nu + Fr(comb(MSTAR, 2), 1 << 256)
    return b, -lg(b)


def main():
    print('mu = 2^%.10f' % lg(MU))
    print('e^(1/2) < 5/3:', (Fr(5, 3)) ** 2 > Fr(271828182845904523536, 10 ** 20))
    allres = {}
    print('\n=== installed plans ===')
    for n, plan in INSTALLED.items():
        H, ts, res = plan_losses(plan, 'installed')
        allres[n] = res
        mx = max(res, key=lambda x: x[1])
        print('n=%6d H=%3d m=%s D=%s theta=%s  max %s = 2^%.4f' % (
            n, H, [t['m'] for t in ts], [t['D'] for t in ts],
            ['%.5f' % float(t['theta']) for t in ts], mx[0], lg(mx[1])))
        undis = max((r for r in res if not r[2]), key=lambda x: x[1])
        print('        largest undiscounted: %s = 2^%.4f' % (undis[0], lg(undis[1])))
        # largest of each category
        for name, loss, pw in res:
            if lg(loss) > -194.3:
                print('        near nu: %s 2^%.4f' % (name, lg(loss)))
    print('\n=== configurations (installed) ===')
    for cfg, ns in CONFIGS.items():
        nu = max(l for n in ns for (_, l, _) in allres[n])
        b, lv = level_bounded(nu)
        print('%-14s nu = 2^%.6f  bound = 2^-%.6f' % (cfg, lg(nu), lv))
    nu_all = max(l for n in INSTALLED for (_, l, _) in allres[n])
    print('union of all plans: nu = 2^%.6f, bound 2^-%.6f' % (lg(nu_all), level_bounded(nu_all)[1]))
    # exact checks of the stated rounded values
    for cfg, ns, stated in (('2^14', CONFIGS['2^14'], Fr(-1940466, 10000)),
                            ('1284', CONFIGS['1284'], Fr(-1940089, 10000))):
        nu = max(l for n in ns for (_, l, _) in allres[n])
        print(cfg, 'nu <= 2^%s ?' % float(stated), lg(nu) <= float(stated))
    print('\n=== A1 plans ===')
    a1res = {}
    for n, plan in A1.items():
        H, ts, res = plan_losses(plan, 'A1')
        a1res[n] = res
        mx = max(res, key=lambda x: x[1])
        print('n=%6d H=%3d m=%s D=%s E=2^%s theta=%s  max %s = 2^%.4f' % (
            n, H, [t['m'] for t in ts], [t['D'] for t in ts],
            ['%.2f' % lg(t['E']) for t in ts],
            ['%.5f' % float(t['theta']) for t in ts], mx[0], lg(mx[1])))
        undis = max((r for r in res if not r[2]), key=lambda x: x[1])
        print('        largest undiscounted: %s = 2^%.4f' % (undis[0], lg(undis[1])))
        for name, loss, pw in sorted(res, key=lambda r: -r[1])[:4]:
            print('        %s 2^%.4f' % (name, lg(loss)))
    nuA1 = max(l for n in A1 for (_, l, _) in a1res[n])
    print('A1 nu = 2^%.6f' % lg(nuA1))
    for k in ('1284', '16384'):
        ns = [64, 128, 256, 512, 1024] if k == '1284' else [4096, 8192, 16384]
        print('A1', k, 'nu = 2^%.6f' % lg(max(l for n in ns for (_, l, _) in a1res[n])))
    # level: largest lam with nu + (x-1)/2^257 <= 1/x, x = 2^lam
    from decimal import Decimal, getcontext
    getcontext().prec = 80
    a = Decimal(1) / Decimal(2) ** 257
    nn = Decimal(nuA1.numerator) / Decimal(nuA1.denominator)
    b = nn - a
    x = (-b + (b * b + 4 * a).sqrt()) / (2 * a)
    lam = x.ln() / Decimal(2).ln()
    print('A1 level lambda = %s' % lam)
    # check stated 128.3168 exactly: nu + (x-1)/2^257 <= 1/x at x = 2^128.3168 (use Decimal)
    for st in ('128.3168', '128.3169', '128.3'):
        xx = Decimal(2) ** Decimal(st)
        ok = nn + (xx - 1) * a <= 1 / xx
        print('  level %s holds: %s' % (st, ok))


if __name__ == '__main__':
    main()
