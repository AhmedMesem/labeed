"""Cost model with the norm form as a primitive.

PRIMITIVE SET (this is a design decision and travels with every number below):
  E  field element                     log2 7 = 2.807 bits
  M  monomial token (one of 10 of deg<=3)   log2 10 = 3.322 bits
  F  factor marker (linear / quadratic / cubic)  log2 3 = 1.585 bits
  N  norm symbol N(a + b*omega) = a^2 - a*b + b^2   1.585 bits
A term costs E + M. A linear factor costs F + terms*(E+M). A homogeneous quadratic factor that is a
scalar multiple of a norm costs N + (nonzero coefficients of a and b)*(E) + (E if the scalar is not 1).
"""
import itertools, math, numpy as np
from arith import (P, norm, pdeg, pmul, pscale, psub, padd, factor_list, cost_expanded, EL, TOK, MARK,
                   binom, join_count, div_linear, linear_forms)

_NORMTAB = None
def _build_table():
    """All homogeneous quadratics that are scalar multiples of a norm, with the fewest coefficients."""
    global _NORMTAB
    tab = {}
    for a1, a2, b1, b2 in itertools.product(range(P), repeat=4):
        if a1 == 0 and a2 == 0 and b1 == 0 and b2 == 0: continue
        A = (a1*a1 - a1*b1 + b1*b1) % P
        B = (2*a1*a2 - (a1*b2 + a2*b1) + 2*b1*b2) % P
        C = (a2*a2 - a2*b2 + b2*b2) % P
        if (A,B,C) == (0,0,0): continue
        base = next(k for k in (A,B,C) if k)
        invb = pow(base, P-2, P)
        key = tuple(((k*invb) % P) for k in (A,B,C))
        ncoef = sum(1 for v in (a1,a2,b1,b2) if v) + (1 if base != 1 else 0)
        if key not in tab or ncoef < tab[key]: tab[key] = ncoef
    _NORMTAB = tab
    return tab

def norm_repr(Q):
    """If homogeneous quadratic Q == c*N(a+b*omega), return (c, ncoeff) with fewest coefficients."""
    if pdeg(Q) != 2 or any(sum(m) != 2 for m in Q): return None
    tab = _NORMTAB or _build_table()
    A = Q.get((2,0), 0); B = Q.get((1,1), 0); C = Q.get((0,2), 0)
    base = next((k for k in (A,B,C) if k), None)
    if base is None: return None
    invb = pow(base, P-2, P)
    key = tuple(((k*invb) % P) for k in (A,B,C))
    if key not in tab: return None
    return (base, tab[key])

def cost_factored_norm(A):
    """Factor fully, then price any quadratic that is a norm form as one norm when that is cheaper.
    The norm is a coarser stopping point: over F_7 a norm form usually also splits into two linear
    factors, and the model takes whichever representation costs fewer bits."""
    fl = factor_list(A)
    items = []
    for f in fl:
        items.append([f, MARK + len(f)*(EL+TOK)])
    # merge pairs of linear factors whose product is a norm form
    changed = True
    while changed:
        changed = False
        for i in range(len(items)):
            for j in range(i+1, len(items)):
                if pdeg(items[i][0]) != 1 or pdeg(items[j][0]) != 1: continue
                prod = pmul(items[i][0], items[j][0])
                r = norm_repr(prod)
                if r is None: continue
                cn = MARK + r[1]*EL
                if cn < items[i][1] + items[j][1]:
                    items = [it for k, it in enumerate(items) if k not in (i, j)] + [[prod, cn]]
                    changed = True; break
            if changed: break
    for it in items:
        if pdeg(it[0]) == 2:
            r = norm_repr(it[0])
            if r is not None:
                cn = MARK + r[1]*EL
                if cn < it[1]: it[1] = cn
    return sum(it[1] for it in items), items

if __name__ == '__main__':
    print('primitives: E %.3f  M %.3f  F %.3f  N %.3f bits' % (EL, TOK, MARK, MARK))
    print()
    print('=== BINOMIALS, re-priced with the norm primitive ===')
    print('%-8s %10s %10s %10s %10s %8s' % ('k','expanded','fact w/o N','fact w/ N','gain','factors'))
    for k in range(1, 7):
        A = binom(k)
        ce = cost_expanded(A)
        cf0 = sum(MARK + len(f)*(EL+TOK) for f in factor_list(A))
        cf1, det = cost_factored_norm(A)
        print('%-8d %10.2f %10.2f %10.2f %10.2f   %s' % (k, ce, cf0, cf1, ce-cf1, [d[0] for d in det]))
    print()
    print('x^3+y^3 factored with the norm:', [(dict(it[0]), round(it[1],2)) for it in cost_factored_norm(binom(3))[1]])
