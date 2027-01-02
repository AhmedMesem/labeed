"""Arithmetic expression space over F_7 (7 = 1 mod 3, so cube roots of unity exist: 2 and 4).

Polynomials in x,y over F_7, degree <= 3, as dicts {(i,j): coeff}.
MITM join condition is the identity itself: pairs (A,B) with A + B = 0. The number of projective
solutions of x^k + y^k = 0 is the number of matches, and that is claimed to equal the number of
linear factors.

COST MODEL (stated, both forms complete):
  element        log2(7) = 2.807 bits
  monomial token log2(10) = 3.322 bits  (one of the 10 monomials of degree <= 3 in x,y)
  factor marker  log2(3) = 1.585 bits  (the factor's degree, 1..3)
  expanded cost  = terms * (element + monomial token)
  factored cost  = sum over irreducible factors of [factor marker + terms_in_factor * (element + token)]
"""
import itertools, math, json
import numpy as np

P = 7
def add(a, b): return (a + b) % P
def sub(a, b): return (a - b) % P
def mul(a, b): return (a * b) % P
def inv(a): return pow(int(a), P-2, P)
def neg(a): return (-a) % P

def norm(A): return {m: c % P for m, c in A.items() if c % P}
def padd(A, B):
    R = dict(A)
    for m, c in B.items(): R[m] = (R.get(m, 0) + c) % P
    return norm(R)
def psub(A, B):
    R = dict(A)
    for m, c in B.items(): R[m] = (R.get(m, 0) - c) % P
    return norm(R)
def pmul(A, B):
    R = {}
    for m1, c1 in A.items():
        for m2, c2 in B.items():
            m = (m1[0]+m2[0], m1[1]+m2[1]); R[m] = (R.get(m, 0) + c1*c2) % P
    return norm(R)
def pscale(A, c): return norm({m: v*c for m, v in A.items()})
def pdeg(A): return max((sum(m) for m in A), default=-1)
def pval(A, x, y): return sum(c * pow(x, i, P) * pow(y, j, P) for (i, j), c in A.items()) % P

def linear_forms():
    """All linear polynomials in x,y up to nonzero scalar."""
    out, seen = [], set()
    for c0, c1, c2 in itertools.product(range(P), repeat=3):
        if c1 == 0 and c2 == 0: continue
        L = norm({(0,0): c0, (1,0): c1, (0,1): c2})
        key = min(tuple(sorted(pscale(L, s).items())) for s in range(1, P))
        if key in seen: continue
        seen.add(key); out.append(L)
    return out

def div_linear(A, L):
    """Exact division by a linear L; returns quotient or None. Handles char != 2."""
    var = next(i for i in range(2) if any(m[i] for m in L))
    cl = next(c for m, c in L.items() if sum(m) == 1 and m[var])
    L = pscale(L, inv(cl))
    mrest = norm({m: c for m, c in L.items() if m[var] == 0})   # everything except var, constant included
    layers = {}
    for m, c in A.items():
        e = m[var]; m2 = list(m); m2[var] = 0
        layers.setdefault(e, {})[tuple(m2)] = c
    d = max(layers)
    if d == 0: return None
    Ql = {d-1: layers[d]}
    for e in range(d-1, 0, -1):
        Ql[e-1] = psub(layers.get(e, {}), pmul(mrest, Ql[e]))
    rem = psub(layers.get(0, {}), pmul(mrest, Ql[0]))
    if rem: return None
    Q = {}
    for e, poly in Ql.items():
        for m, c in poly.items():
            mm = list(m); mm[var] = e
            Q[tuple(mm)] = c
    return norm(Q)

def factor_list(A):
    """Irreducible factors, for degree <= 3 (a cubic with no linear factor is irreducible)."""
    A = norm(A); out = []
    if not A or pdeg(A) == 0: return out
    forms = linear_forms()
    while pdeg(A) > 0:
        found = None
        for L in forms:
            Q = div_linear(A, L)
            if Q is not None: found = (L, Q); break
        if found is None: out.append(A); break
        out.append(found[0]); A = found[1]
    return out

EL = math.log2(P); TOK = math.log2(10); MARK = math.log2(3)
def cost_expanded(A): return len(A) * (EL + TOK)
def cost_factored(A):
    fl = factor_list(A)
    return sum(MARK + len(f) * (EL + TOK) for f in fl)

def join_count(k):
    """Projective solutions of x^k + y^k = 0 over F_7."""
    sols = set()
    for x in range(P):
        for y in range(P):
            if (x, y) == (0, 0): continue
            if (pow(x, k, P) + pow(y, k, P)) % P == 0:
                for s in range(1, P):
                    if (x*s) % P == 0 and (y*s) % P == 0: continue
                    sols.add(tuple(sorted(((x*s) % P, (y*s) % P))))
    # projective: normalise by scaling so the first nonzero coordinate is 1
    proj = set()
    for x, y in sols:
        if x != 0: proj.add((1, (y * inv(x)) % P))
        else: proj.add((0, 1))
    return proj

def binom(k):
    A = {}
    if 1 % P: A[(k, 0)] = 1 % P
    A[(0, k)] = 1 % P
    return norm(A)

if __name__ == '__main__':
    print('F_7: elements cost %.3f bits; monomial token %.3f; factor marker %.3f' % (EL, TOK, MARK))
    print()
    print('IDENTITY x^k + y^k = 0 : matches vs linear factors')
    for k in range(1, 7):
        A = binom(k)
        if not A: continue
        jc = len(join_count(k)); fl = factor_list(A)
        print(f'  k={k}: {jc} projective matches, {len(fl)} irreducible factors '
              f'({sum(1 for f in fl if pdeg(f)==1)} linear)')
