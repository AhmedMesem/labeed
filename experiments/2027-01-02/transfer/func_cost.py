"""Regenerate results/func_cost.json -- the per-function cost table behind L5 and L6.

Every one of the 256 boolean functions of (a,b,s) is described in four ways:

  mono  monomial key     3 + 3k bits, k = number of ANF monomials (3 bits per monomial named)
  f2    F2 factor key    deg + r2 bits, r2 = irreducible factor count over F2
  f4    F4 factor key    2*(deg + r4) bits, r4 = irreducible factor count over F4
  sup   factored form with the factor identity charged:
        sum over irreducible factors of (3 + 3*|support|) bits

deg is the ANF degree (-1 for the zero polynomial). A constant (deg 0 or -1) is priced as one
monomial token in every key (3 bits monomial key, 3 bits F2 key, 4 bits F4 key): a constant
still has to be written down, and it has no factors to count.

Input index convention matches grammar.anf: bit0 = s, bit1 = b, bit2 = a.

Reproduce:  python3 func_cost.py     (writes results/func_cost.json, exits nonzero on mismatch
                                     against the stored table if one is present)
"""
import json, os, sys
from factor import from_tt, factor_list, pdeg, norm
from grammar import anf

OUT = 'results/func_cost.json'


def row(tt):
    P = from_tt(tt)
    deg = pdeg(P)
    k = len(P)
    mono = 3 + 3 * k
    r2 = len(factor_list(P, 2))
    r4 = len(factor_list(P, 4))
    if deg <= 0:
        f2, f4, sup = 3, 4, 3
    else:
        f2 = deg + r2
        f4 = 2 * (deg + r4)
        sup = sum(3 + 3 * len(Q) for Q in factor_list(P, 2))
    return dict(k=k, deg=deg, r2=r2, r4=r4, mono=mono, f2=f2, f4=f4, sup=sup)


def main():
    table = {str(tt): row(tt) for tt in range(256)}
    old = None
    if os.path.exists(OUT):
        old = json.load(open(OUT))
    if old is not None and old != table:
        diff = [tt for tt in table if old.get(tt) != table[tt]]
        print('MISMATCH on %d functions: %s' % (len(diff), diff[:10]))
        print('stored  %s' % old.get(diff[0]))
        print('rebuilt %s' % table[diff[0]])
        sys.exit(1)
    json.dump(table, open(OUT, 'w'), indent=1)
    n = len(table)
    print('256 functions written to %s' % OUT)
    print('mean monomial key %.2f bits' % (sum(r['mono'] for r in table.values()) / n))
    print('mean F2 key      %.2f bits' % (sum(r['f2'] for r in table.values()) / n))
    print('mean F4 key      %.2f bits' % (sum(r['f4'] for r in table.values()) / n))
    print('mean factored    %.2f bits' % (sum(r['sup'] for r in table.values()) / n))
    from collections import Counter
    print('F2 factor counts', sorted(Counter(r['r2'] for r in table.values()).items()))
    print('F4 factor counts', sorted(Counter(r['r4'] for r in table.values()).items()))
    print('distinct (deg,r2) descriptions', len({(r['deg'], r['r2']) for r in table.values()}))
    print('largest class', max(Counter((r['deg'], r['r2']) for r in table.values()).values()))
    print('F2/F4 disagreements', sum(1 for r in table.values() if r['r2'] != r['r4']))


if __name__ == '__main__':
    main()
