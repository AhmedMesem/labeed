"""Energy domain: bits are logarithmic in energy.

RULES (as given): a variable over F_7 has energy 7. A product multiplies energies. A sum adds
energies. Bits = log2(energy).

CONSTANTS: two variants, because the rule does not say and it matters.
  B  every F_7 element costs energy 7 (a constant is a symbol with 7 values) -- the literal reading
  A  constants cost energy 1 (free scalars) -- the reading implied by the hand check of about 11.4
     bits for the factored x^3+y^3
Both are reported; the ordering is checked under both.
"""
import math, numpy as np
from arith import P, norm, pdeg, pmul, factor_list, binom

def mono_energy(i, j, c, const_energy):
    e = 7 ** (i + j)
    if c % P != 1: e *= const_energy
    return e

def expanded_energy(A, const_energy=7):
    return sum(mono_energy(i, j, c, const_energy) for (i, j), c in A.items())

def factored_energy(A, const_energy=7):
    fl = factor_list(A)
    if len(fl) <= 1: return None
    e = 1
    for f in fl: e *= expanded_energy(f, const_energy)
    return e

def bits(e): return math.log2(e) if e else 0.0

if __name__ == '__main__':
    print('=== BINOMIALS, energy domain ===')
    print('%-9s %14s %14s %14s' % ('domain', 'expanded bits', 'factored bits B', 'factored bits A'))
    for k in range(1, 7):
        A = binom(k)
        eb = bits(expanded_energy(A))
        fb = factored_energy(A, 7); fa = factored_energy(A, 1)
        print('%-9s %14.2f %14s %14s' % (
            f'x^{k}+y^{k}', eb,
            ('%.2f' % bits(fb)) if fb else 'none',
            ('%.2f' % bits(fa)) if fa else 'none'))
