"""Cost language: + and x only, no powers, no norm symbol, over F_7.

An expression is a tree. Leaves are variables (x, y) or field elements. Internal nodes are + or x.
Cost in bits = nodes x log2(alphabet), alphabet = {x, y, +, x, 0..6} = 11 symbols, so 3.459 bits
per node. The node count itself is reported alongside, because it depends on no pricing choice at
all. Expansion and factoring are the two directions of the distributive law, so the comparison is
between the expanded tree and the factored tree of the same polynomial, at every grouping level.
"""
import math, itertools
from arith import P, norm, pdeg, pmul, factor_list, div_linear, linear_forms, binom

ALPHA = 11
PER_NODE = math.log2(ALPHA)

def mono_nodes(i, j, c):
    """Nodes for c * x^i * y^j with only + and x."""
    leaves = i + j + (1 if c % P != 1 else 0)     # each occurrence of a variable is a leaf
    if leaves == 0: return 1                      # the constant 1
    prods = max(0, (i + j) - 1) + (1 if c % P != 1 and (i or j) else 0)
    return leaves + prods

def expanded_nodes(A):
    terms = sorted(A.items())
    n = sum(mono_nodes(i, j, c) for (i, j), c in terms)
    return n + max(0, len(terms) - 1)

def poly_nodes_flat(F): return expanded_nodes(F)     # a factor written out flat

def grouped_nodes(groups):
    """Node count of a product of groups, each group a list of factors multiplied inside."""
    total = 0
    for g in groups:
        inner = sum(poly_nodes_flat(f) for f in g) + max(0, len(g) - 1)
        total += inner
    return total + max(0, len(groups) - 1)

def partitions(items):
    """All set partitions of a list (small lists only)."""
    if not items: yield []
    else:
        first, rest = items[0], items[1:]
        for part in partitions(rest):
            for i in range(len(part)):
                yield part[:i] + [[first] + part[i]] + part[i+1:]
            yield [[first]] + part

def best_factored_nodes(A):
    """Best grouping with AT LEAST TWO factors. A single group is the expanded form and is excluded,
    otherwise the comparison would be degenerate (expanded would always be its own best grouping)."""
    fl = factor_list(A)
    if len(fl) <= 1: return None, None
    best, barg = None, None
    for part in partitions(fl):
        if len(part) < 2: continue
        groups = []
        for g in part:
            acc = {}
            for f in g: acc = pmul(acc, f) if acc else dict(f)
            groups.append(acc)
        n = grouped_nodes([[g] for g in groups])
        if best is None or n < best: best, barg = n, groups
    return best, barg

def best_nodes(A):
    e = expanded_nodes(A); f, arg = best_factored_nodes(A)
    if f is None: return (e, 'expanded', [A])
    return (e, 'expanded', [A]) if e <= f else (f, 'factored', arg)

if __name__ == '__main__':
    print('alphabet %d symbols -> %.3f bits per node' % (ALPHA, PER_NODE))
    print()
    print('=== BINOMIALS ===')
    for k in range(1, 7):
        A = binom(k)
        e = expanded_nodes(A); f, arg = best_factored_nodes(A)
        print('  x^%d+y^%d: expanded %2d nodes (%.2f bits) | factored %s nodes (%s bits) | %s' % (
            k, k, e, e*PER_NODE, ('%2d' % f) if f is not None else ' -', ('%.2f' % (f*PER_NODE)) if f is not None else '  -  ',
            'expanded wins by %d nodes' % (f-e) if f is not None and e < f else ('factored wins by %d' % (e-f) if f is not None and f < e else 'tie')))
