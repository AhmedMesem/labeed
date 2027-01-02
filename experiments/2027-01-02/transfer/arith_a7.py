"""Regenerate results/A7.json -- the F_7 identity table behind L4 and L3.

For k = 1..6 the binomial A = x^k + y^k over F_7 is described two ways with the cost model
stated at the head of arith.py:

  bits_exp  terms * (element + monomial token)                      expanded
  bits_fac  sum over irreducible factors of (marker + terms*(e+tok)) factored
  gain      bits_exp - bits_fac  (negative = factoring costs more)
  nlin      number of linear factors
  joins     projective solutions of x^k + y^k = 0  (the MITM join count)

Reproduce:  python3 arith_a7.py    (writes results/A7.json, exits nonzero on mismatch)
"""
import json, os, sys
from arith import EL, TOK, MARK, binom, cost_expanded, cost_factored, factor_list, join_count, pdeg

OUT = 'results/A7.json'


def main():
    rows = []
    for k in range(1, 7):
        A = binom(k)
        fl = factor_list(A)
        rows.append(dict(
            k=k,
            terms=len(A),
            bits_exp=cost_expanded(A),
            factors=len(fl),
            bits_fac=cost_factored(A),
            gain=cost_expanded(A) - cost_factored(A),
            nlin=sum(1 for f in fl if pdeg(f) == 1),
            joins=len(join_count(k)),
        ))
    old = json.load(open(OUT))['binomials'] if os.path.exists(OUT) else None
    if old is not None and old != rows:
        print('MISMATCH against stored results/A7.json')
        for o, r in zip(old, rows):
            if o != r:
                print(' stored  ', o)
                print(' rebuilt ', r)
        sys.exit(1)
    json.dump(dict(binomials=rows), open(OUT, 'w'), indent=1)
    print('k   terms  bits_exp   factors  bits_fac   gain      nlin  joins')
    for r in rows:
        print('%-3d %-6d %-10.3f %-8d %-10.3f %-9.3f %-5d %d' % (
            r['k'], r['terms'], r['bits_exp'], r['factors'], r['bits_fac'], r['gain'], r['nlin'], r['joins']))


if __name__ == '__main__':
    main()
