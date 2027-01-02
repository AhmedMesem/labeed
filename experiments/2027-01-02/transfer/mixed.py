"""Mixed space: folded programs (p distinct transitions, k/p loop steps) against unrolled
(k transitions, 1 pass). Both exact on the same data, each charged its own full description.

For a period-p program:
  variables = p distinct transitions
  steps     = k/p loop iterations
  bits      = 3p + ceil(log2(k/p)) + 1        (folded)
  unrolled  = 3k + 1, variables k, steps 1
Alphabet, MITM split and held-out verification are the same as unrolled.py.
"""
import numpy as np, itertools, json, math
from unrolled import (run, exact, min_period, bits_factored, bits_expanded, mitm, K,
                      search_factored)
from rnn import make_split

def find_at_period(p, a, b, y, use_mitm=False):
    """An exact program whose minimal period is exactly p, or None."""
    if p == K:
        r = mitm(a, b, y)
        if r is None: return None
        return r if r['period'] == K else None
    for pat in itertools.product(range(8), repeat=p):
        seq = list(pat) * (K // p)
        if min_period(seq) != p: continue
        for s0 in (0, 1):
            if exact(seq, a, b, y, s0): return dict(seq=seq, s0=s0, period=p)
    return None

if __name__ == '__main__':
    def mk(seq, s0, n=4000, seed=1):
        rng = np.random.default_rng(seed); lim = 1 << K
        a = rng.integers(0, lim, n); b = rng.integers(0, lim, n)
        A = np.stack([(a >> i) & 1 for i in range(K)], 1); B = np.stack([(b >> i) & 1 for i in range(K)], 1)
        return A, B, run(seq, A, B, s0)
    rows = []
    cases = [(t, None, None) for t in ['add','sub','xor','and','or','nand','nor','xnor','mult']]
    cases += [('synth_p1', [0]*8, 0), ('synth_p2', [0,1]*4, 0), ('synth_p4', [0,0,1,1]*2, 0),
              ('synth_p8', [0]*7+[3], 0)]
    for name, seq, s0 in cases:
        if seq is None:
            tr, va, te = make_split(name, 8, 4000, 1000, 8000, seed=0)
            a = tr[0].argmax(2)//2; b = tr[0].argmax(2)%2; y = tr[1]
            ate = te[0].argmax(2)//2; bte = te[0].argmax(2)%2; yte = te[1]
        else:
            a, b, y = mk(seq, s0); ate, bte, yte = mk(seq, s0, n=8000, seed=99)
        avail = []
        for p in (1, 2, 4, 8):
            r = find_at_period(p, a, b, y, use_mitm=(p == K))
            if r is None: continue
            held = exact(r['seq'], ate, bte, yte, r['s0'])
            avail.append(dict(p=p, seq=r['seq'], s0=r['s0'], bits=bits_factored(p),
                              variables=p, steps=K//p, heldout=held))
        rows.append(dict(domain=name, avail=avail))
        print(f"{name:10s} periods with an exact program: {[v['p'] for v in avail]}")
        for v in avail:
            print(f"    p={v['p']}: vars {v['variables']}, steps {v['steps']}, {v['bits']:2d} bits, seq {v['seq']} s0={v['s0']}, held-out {v['heldout']}")
    json.dump(rows, open('results/M.json','w'), indent=1)
