"""Three enumeration orders over the same space and the same stream domains.

A  fewest variables, then fewest steps, then bit cost
B  similarity-first (agreement with the found set on (f,g,s0), then bit cost)
C  bit cost first

'Variables' = variables appearing in the ANF of f or g, out of {a,b,s}.
'Steps' = sequential transitions per bit. In this space every program is one transition per bit,
so the step key is constant and A reduces to (variables, cost). That is stated, not hidden.
"""
import numpy as np, json, os, time
from grammar import anf
from stream import (TAB, CF, F, G, S0, COST, SPACE, build, scan, sims, struct, identical,
                    seed_programs, MIXES, N_PER_STREAM, TAIL)

def vars_of(tt):
    v = anf(tt); mask = 0
    for m in range(8):
        if v[m]: mask |= m
    return mask

VMASK_F = np.array([vars_of(f) for f in range(256)], dtype=np.int64)
VARS = np.array([bin(VMASK_F[f] | VMASK_F[g]).count('1') for f, g in zip(F, G)], dtype=np.int64)
STEPS = np.ones_like(VARS)          # constant in this space

def keyA(f, g, s0): return (int(VARS[f*512+g*2+s0]), int(STEPS[f*512+g*2+s0]), int(CF[f]+CF[g]+1), f, g, s0)
def keyC(f, g, s0, found): return (int(CF[f]+CF[g]+1), -max(sims(dict(f=f,g=g,s0=s0), found), default=0), f, g, s0)
def keyB(f, g, s0, found): return (-max(sims(dict(f=f,g=g,s0=s0), found), default=0), int(CF[f]+CF[g]+1), f, g, s0)

def first_exact(exact, key):
    return min(exact, key=lambda p: key(p['f'], p['g'], p['s0']))

def position(exact, best, key):
    kb = key(best['f'], best['g'], best['s0'])
    n = 0
    for f in range(256):
        for g in range(256):
            for s0 in (0,1):
                if key(f,g,s0) < kb: n += 1
    return n + 1

def cached_exact(mix, i, prog, k):
    p = f'cache/dom_{mix}_{i}.json'
    if os.path.exists(p): return json.load(open(p))
    os.makedirs('cache', exist_ok=True)
    tr, va, te = build(prog, k, seed=i)
    ex = scan(tr, te, k)
    json.dump(ex, open(p,'w'))
    return ex

if __name__ == '__main__':
    R = json.load(open('results/S_stream.json'))
    seeds = seed_programs()
    seedset = [dict(f=s['f'], g=s['g'], s0=s['s0'], cost=int(CF[s['f']]+CF[s['g']]+1)) for s in seeds]
    out = []
    for mixname in MIXES:
        rows = [r for r in R if r['mix']==mixname]
        found = list(seedset)
        for r in rows:
            ex = cached_exact(mixname, r['i'], r['prog'], r['k'])
            cheapest = min(ex, key=lambda q: (q['cost'], q['f'], q['g'], q['s0']))
            rec = dict(mix=mixname, i=r['i'], kind=r['kind'], k=r['k'], tail=r['tail'],
                       measured=r['measured'], n_exact=len(ex), cost_cheapest=cheapest['cost'])
            for name, key, args in [('A', keyA, ()), ('B', keyB, (found,)), ('C', keyC, (found,))]:
                b = first_exact(ex, lambda f,g,s0,k=key,a=args: k(f,g,s0,*a))
                rec[f'{name}_prog'] = [b['f'], b['g'], b['s0']]
                rec[f'{name}_cost'] = b['cost']
                rec[f'{name}_m'] = position(ex, b, lambda f,g,s0,k=key,a=args: k(f,g,s0,*a))
            rec['same_AB'] = rec['A_prog'] == rec['B_prog']
            rec['same_AC'] = rec['A_prog'] == rec['C_prog']
            out.append(rec)
            if not r['tail'] and not identical(cheapest, found):
                found.append(cheapest); found = found[-8:]
            print(f"{mixname:16s} {r['i']:2d} {r['kind']:12s}->{r['measured']:11s} "
                  f"A {rec['A_m']:6d}(c{rec['A_cost']:2d})  B {rec['B_m']:6d}(c{rec['B_cost']:2d})  C {rec['C_m']:6d}(c{rec['C_cost']:2d})  ABsame {rec['same_AB']}", flush=True)
        json.dump(out, open('results/O.json','w'), indent=1)
