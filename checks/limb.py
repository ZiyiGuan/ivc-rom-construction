"""Roots of the limb range polynomial R(v) = sum_i 2^i (bit_i(v)^2 - bit_i(v)) over F_p.

bit_i is the polynomial of degree <= 15 over F_p with bit_i(s) = bit i of s for
s in {0,...,15}. We check: (1) sum_i 2^i bit_i(v) = v as polynomials;
(2) R = prod_{s<16} (v - s) * T exactly, with deg T = 14 (and deg R = 30);
(3) gcd(T, v^p - v) = 1 over F_p, i.e. T has no root in F_p.
Also the carry polynomials Z_c and their roots.
Pure Python, no imports from the repository.
"""
P = (1 << 64) - (1 << 32) + 1


def inv(a):
    return pow(a % P, P - 2, P)


def trim(a):
    a = [x % P for x in a]
    while a and a[-1] == 0:
        a.pop()
    return a


def add(a, b):
    n = max(len(a), len(b))
    return trim([(a[i] if i < len(a) else 0) + (b[i] if i < len(b) else 0) for i in range(n)])


def scal(c, a):
    return trim([c * x for x in a])


def mul(a, b):
    if not a or not b:
        return []
    r = [0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        if x:
            for j, y in enumerate(b):
                r[i + j] = (r[i + j] + x * y) % P
    return trim(r)


def divmod_(a, b):
    a = trim(a)
    b = trim(b)
    q = [0] * max(0, len(a) - len(b) + 1)
    ib = inv(b[-1])
    a = a[:]
    while len(a) >= len(b) and a:
        c = a[-1] * ib % P
        k = len(a) - len(b)
        q[k] = c
        for i, y in enumerate(b):
            a[i + k] = (a[i + k] - c * y) % P
        a = trim(a)
    return trim(q), a


def gcd(a, b):
    a, b = trim(a), trim(b)
    while b:
        a, b = b, divmod_(a, b)[1]
    return scal(inv(a[-1]), a) if a else a


def powmod(base, e, mod):
    r = [1]
    b = divmod_(base, mod)[1]
    while e:
        if e & 1:
            r = divmod_(mul(r, b), mod)[1]
        b = divmod_(mul(b, b), mod)[1]
        e >>= 1
    return r


def lagrange(points):
    """points: list of (x, y). Returns coefficient list over F_p."""
    res = []
    for i, (xi, yi) in enumerate(points):
        num = [1]
        den = 1
        for j, (xj, _) in enumerate(points):
            if j != i:
                num = mul(num, [-xj, 1])
                den = den * (xi - xj) % P
        res = add(res, scal(yi * inv(den), num))
    return res


def ev(a, x):
    r = 0
    for c in reversed(a):
        r = (r * x + c) % P
    return r


bits = [lagrange([(s, (s >> i) & 1) for s in range(16)]) for i in range(4)]
for i in range(4):
    assert len(bits[i]) - 1 <= 15
    for s in range(16):
        assert ev(bits[i], s) == (s >> i) & 1
lin = []
for i in range(4):
    lin = add(lin, scal(1 << i, bits[i]))
assert lin == [0, 1], lin
print('(1) sum_i 2^i bit_i(v) = v: ok')
R = []
for i in range(4):
    R = add(R, scal(1 << i, add(mul(bits[i], bits[i]), scal(-1, bits[i]))))
print('deg R =', len(R) - 1)
Pi = [1]
for s in range(16):
    Pi = mul(Pi, [-s, 1])
T, rem = divmod_(R, Pi)
assert rem == [], rem
print('(2) R = prod (v-s) * T, deg T =', len(T) - 1)
vp = powmod([0, 1], P, T)
g = gcd(add(vp, [0, -1]), T)
print('(3) gcd(T, v^p - v) =', g)
assert g == [1]
# also: T(s) != 0 for s in 0..15 is irrelevant; T has no root in F_p at all.
# Limb output identity: sum 2^i bit_i^2 = v + R
out = []
for i in range(4):
    out = add(out, scal(1 << i, mul(bits[i], bits[i])))
assert out == add([0, 1], R)
print('limb output = v + R(v): ok')

# carries
Z1 = [0, -1, 1]  # k^2 - k
zz = [-3, 2]  # z = 2k - 3
z2 = mul(zz, zz)
Z2 = mul(add(z2, [-1]), add(z2, [-9]))
pr = [1]
for s in range(4):
    pr = mul(pr, [-s, 1])
assert Z2 == scal(16, pr)
zz = [-7, 2]
z2 = mul(zz, zz)
Z3 = [1]
for o in (1, 3, 5, 7):
    Z3 = mul(Z3, add(z2, [-o * o]))
pr = [1]
for s in range(8):
    pr = mul(pr, [-s, 1])
assert Z3 == scal(256, pr)
pr = [1]
for s in range(2):
    pr = mul(pr, [-s, 1])
assert trim(Z1) == pr
print('Z_1 = prod_{s<2}(k-s), Z_2 = 16 prod_{s<4}(k-s), Z_3 = 256 prod_{s<8}(k-s): ok')
print('7 * 2^32 < 2^35 < p:', 7 * (1 << 32) < (1 << 35) < P)
