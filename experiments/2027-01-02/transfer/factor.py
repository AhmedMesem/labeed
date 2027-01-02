"""Polynomial arithmetic over F2 and F4 for boolean functions in (a,b,s).

A boolean function's ANF is a multilinear polynomial over F2. Its irreducible factorization over a
field F (F2 or F4) gives the factor count used as the alternative cost key.
Polynomials are dicts {(ea,eb,es): coeff}. Coefficients: 0/1 for F2, 0..3 for F4.
"""
import itertools
from grammar import anf

# ---- F4 = {0,1,w,w^2}, w^2 = w+1 ----
def f4mul(x, y):
    if x == 0 or y == 0: return 0
    lg = {1:0, 2:1, 3:2}; ex = {0:1, 1:2, 2:3}
    return ex[(lg[x] + lg[y]) % 3]
def f4inv(x): return {1:1, 2:3, 3:2}[x]
def f4add(x, y): return x ^ y
def field(q):
    if q == 2: return dict(add=lambda x,y: x^y, mul=lambda x,y: x&y, inv=lambda x: x, one=1, elems=[0,1])
    return dict(add=f4add, mul=f4mul, inv=f4inv, one=1, elems=[0,1,2,3])

# ---- polynomial ops ----
def norm(P): return {m: c for m, c in P.items() if c}
def padd(P, Q, F): 
    R = dict(P)
    for m, c in Q.items():
        R[m] = F['add'](R.get(m, 0), c)
    return norm(R)
def pscale(P, c, F):
    if c == 0: return {}
    return norm({m: F['mul'](v, c) for m, v in P.items()})
def pmul(P, Q, F):
    R = {}
    for m1, c1 in P.items():
        for m2, c2 in Q.items():
            m = tuple(m1[i]+m2[i] for i in range(3))
            R[m] = F['add'](R.get(m, 0), F['mul'](c1, c2))
    return norm(R)
def pdeg(P): return max((sum(m) for m in P), default=-1)
def from_tt(tt, q=2):
    v = anf(tt); P = {}
    for mask in range(8):
        if v[mask]:
            # mask bit0 = s, bit1 = b, bit2 = a  -> exponent tuple (ea,eb,es)
            P[(1 if mask & 4 else 0, 1 if mask & 2 else 0, 1 if mask & 1 else 0)] = 1
    return P

def linear_forms(q):
    """All linear polynomials up to nonzero scalar, coefficients in F_q."""
    F = field(q); out = []
    seen = set()
    for c0, ca, cb, cs in itertools.product(F['elems'], repeat=4):
        if ca == 0 and cb == 0 and cs == 0: continue
        L = norm({(0,0,0): c0, (1,0,0): ca, (0,1,0): cb, (0,0,1): cs})
        key = None
        for s in F['elems']:
            if s == 0: continue
            scaled = pscale(L, s, F)
            k2 = tuple(sorted(scaled.items()))
            if key is None or k2 < key: key = k2
        if key in seen: continue
        seen.add(key); out.append(L)
    return out

def div_linear(P, L, F):
    """Exact division of P by the linear polynomial L. Returns quotient or None."""
    # choose the variable to divide by: one with nonzero coefficient in L
    var = next(i for i in range(3) if any(m[i] for m in L))
    cl = next(c for m, c in L.items() if sum(m) == 1 and m[var])
    L = pscale(L, F['inv'](cl), F)                    # normalise so the var coefficient is 1
    mrest = norm({m: c for m, c in L.items() if m[var] == 0})   # everything except var, constant included
    # group P by exponent of var
    layers = {}
    for m, c in P.items():
        e = m[var]; m2 = list(m); m2[var] = 0
        layers.setdefault(e, {})[tuple(m2)] = c
    d = max(layers)
    if d == 0: return None            # P does not involve the variable L is linear in
    Q = {}
    # synthetic division: Q_{d-1} = P_d ; Q_{e-1} = P_e - mrest*Q_e ; rem = P_0 - mrest*Q_0
    Ql = {d-1: layers[d]}
    for e in range(d-1, 0, -1):
        Ql[e-1] = padd(layers.get(e, {}), pmul(mrest, Ql[e], F), F)   # char 2: add is subtract
    rem = padd(layers.get(0, {}), pmul(mrest, Ql[0], F), F)
    if rem: return None
    for e, poly in Ql.items():
        for m, c in poly.items():
            mm = list(m); mm[var] = e
            Q[tuple(mm)] = c
    return norm(Q)

def factor_count(P, q):
    """Number of irreducible factors (with multiplicity); units are not counted."""
    F = field(q); P = norm(P); n = 0
    if not P: return 0
    if pdeg(P) == 0: return 0
    forms = linear_forms(q)
    while pdeg(P) > 0:
        found = None
        for L in forms:
            Q = div_linear(P, L, F)
            if Q is not None: found = Q; break
        if found is None: return n + 1          # irreducible (deg <= 3)
        P = found; n += 1
    return n

def has_linear_factor(P, q):
    F = field(q)
    return any(div_linear(P, L, F) is not None for L in linear_forms(q))

if __name__ == '__main__':
    # validate on the identity x^3 + y^3 = (x+y)(x^2+xy+y^2), in variables a and b
    a3b3 = {(3,0,0):1, (0,3,0):1}
    quad = {(2,0,0):1, (1,1,0):1, (0,2,0):1}
    lin  = {(1,0,0):1, (0,1,0):1}
    for q in (2,4):
        F = field(q)
        print('q=%d  a^3+b^3 factors %d | a^2+ab+b^2 factors %d | (a+b) factors %d'%(
            q, factor_count(a3b3,q), factor_count(quad,q), factor_count(lin,q)))
        print('   product check:', pmul(lin, quad, F) == a3b3)

def factor_list(P, q):
    """List of irreducible factors (with multiplicity)."""
    F = field(q); P = norm(P); out = []
    if not P or pdeg(P) == 0: return out
    forms = linear_forms(q)
    while pdeg(P) > 0:
        found = None
        for L in forms:
            Q = div_linear(P, L, F)
            if Q is not None: found = (L, Q); break
        if found is None: out.append(P); break
        out.append(found[0]); P = found[1]
    return out
