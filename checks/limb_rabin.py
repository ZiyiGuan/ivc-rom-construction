"""Rabin irreducibility test for the degree-14 quotient T (independent of the
distinct-degree loop)."""
src = open('limb.py').read().split("bits = [lagrange")[0]
ns = {}
exec(src, ns)
P = ns['P']; lagrange = ns['lagrange']; add = ns['add']; scal = ns['scal']; mul = ns['mul']
divmod_ = ns['divmod_']; gcd = ns['gcd']; powmod = ns['powmod']
bits = [lagrange([(s, (s >> i) & 1) for s in range(16)]) for i in range(4)]
R = []
for i in range(4):
    R = add(R, scal(1 << i, add(mul(bits[i], bits[i]), scal(-1, bits[i]))))
Pi = [1]
for s in range(16):
    Pi = mul(Pi, [-s, 1])
T, rem = divmod_(R, Pi)
assert rem == [] and len(T) - 1 == 14
def frob(k):
    h = [0, 1]
    for _ in range(k):
        h = powmod(h, P, T)
    return h
x14 = frob(14)
print('T | x^{p^14} - x:', add(x14, [0, -1]) == [])
for k in (2, 7):
    g = gcd(add(frob(k), [0, -1]), T)
    print('gcd(x^{p^%d} - x, T) = %s' % (k, g))
