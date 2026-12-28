"""Distinct-degree factorization of the degree-14 quotient T of the limb range
polynomial over F_p: does T have roots in F_{p^2}, F_{p^3}, F_{p^4}?"""
import sys
sys.path.insert(0, '.')
import importlib.util
spec = importlib.util.spec_from_file_location('limb', 'limb.py')
# re-run limb.py definitions quietly
src = open('limb.py').read().split("bits = [lagrange")[0]
ns = {}
exec(src, ns)
P = ns['P']; lagrange = ns['lagrange']; add = ns['add']; scal = ns['scal']; mul = ns['mul']
divmod_ = ns['divmod_']; gcd = ns['gcd']; powmod = ns['powmod']; trim = ns['trim']
bits = [lagrange([(s, (s >> i) & 1) for s in range(16)]) for i in range(4)]
R = []
for i in range(4):
    R = add(R, scal(1 << i, add(mul(bits[i], bits[i]), scal(-1, bits[i]))))
Pi = [1]
for s in range(16):
    Pi = mul(Pi, [-s, 1])
T, rem = divmod_(R, Pi)
assert rem == []
# distinct degree factorization
f = T[:]
h = [0, 1]
degs = {}
for k in range(1, 15):
    if len(f) - 1 < 2 * k:
        if len(f) > 1:
            degs[len(f) - 1] = degs.get(len(f) - 1, 0) + (len(f) - 1)
        break
    h = powmod(h, P, f)  # x^{p^k} mod f
    g = gcd(add(h, [0, -1]), f)
    if len(g) > 1:
        degs[k] = len(g) - 1  # total degree of factors of degree k
        f = divmod_(f, g)[0]
        h = divmod_(h, f)[1] if len(f) > 1 else [0]
print('total degree of irreducible factors of T by factor degree:', degs)
for ext in (1, 2, 3, 4):
    has = any(ext % k == 0 for k in degs)
    print('T has a root in F_{p^%d}: %s' % (ext, has))
