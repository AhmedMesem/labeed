"""Seed -> discover -> remove seeds -> re-measure.

Program space unchanged: 1-bit state machine (f, g, s0), 131,072 programs, exhaustive.
Prior = an enumeration order over that space. Seeds = programs given up front.
Nothing domain-specific is added anywhere.

Phases:
  A  seeds + prior updated from each discovery
  B  no seeds, prior updated from each discovery
  BASE fixed lexicographic order, no prior, no seeds
  BASE_RANDOM expectation under a uniformly random order = S/(n_exact+1)
"""
import numpy as np, json, os, time
from rnn import make_split
from grammar import cost_anf

N_BITS = 64000; TRAIN_N, VAL_N = 4000, 1000; SPACE = 131072
def nex(k): return N_BITS // k
TAB = np.array([[(g >> ((a<<2)|(b<<1)|s)) & 1 for a in range(2) for b in range(2) for s in range(2)]
                for g in range(256)], dtype=np.uint8)

SEQ = [('add',8,'anchor'), ('add',9,'same program as D1'), ('add',10,'same program as D1'),
       ('xor',8,'seed rule'), ('and',8,'seed rule'), ('or',8,'new, state-free shape'),
       ('nand',8,'new, state-free shape'), ('sub',8,'new, stateful shape'),
       ('add',11,'TAIL: same program as D1'), ('nor',8,'TAIL: new, state-free'),
       ('sub',9,'TAIL: same program as D8'), ('xnor',8,'TAIL: new, state-free')]
TAIL_FROM = 8

def scan(task, k, seed=0):
    tr, va, te = make_split(task, k, TRAIN_N, VAL_N, nex(k), seed=seed)
    Xtr, Ytr = tr[0], tr[1]; Xte, Yte = te[0], te[1]
    ctr = Xtr.argmax(2); atr, btr = ctr//2, ctr%2
    cte = Xte.argmax(2); ate, bte = cte//2, cte%2
    n = len(Ytr); idx0 = atr[:, 0]*4 + btr[:, 0]*2
    cand = [(int(g), s0) for s0 in (0,1) for g in np.nonzero((TAB[:, idx0+s0] == Ytr[None,:,0]).all(1))[0]]
    exact = []
    for (g, s0) in cand:
        for f in range(256):
            s = np.full(n, s0, dtype=np.int64); e = 0
            for i in range(k):
                idx = atr[:, i]*4 + btr[:, i]*2 + s
                e += int((TAB[g][idx] != Ytr[:, i]).sum())
                if e: break
                s = TAB[f][idx]
            if e: continue
            s = np.full(len(Yte), s0, dtype=np.int64); e2 = 0
            for i in range(k):
                idx = ate[:, i]*4 + bte[:, i]*2 + s
                e2 += int((TAB[g][idx] != Yte[:, i]).sum()); s = TAB[f][idx]
            if e2 == 0: exact.append(dict(f=f, g=g, s0=s0, cost=cost_anf(f)[0]+cost_anf(g)[0]+1))
    return exact

def cached_scan(task, k):
    p = f'cache/{task}{k}.json'
    if os.path.exists(p): return json.load(open(p))
    os.makedirs('cache', exist_ok=True)
    ex = scan(task, k); json.dump(ex, open(p, 'w'))
    return ex

def sim(p, q): return (p['f']==q['f']) + (p['g']==q['g']) + (p['s0']==q['s0'])

def pos_fixed(b):
    return 1 + b['f']*512 + b['g']*2 + b['s0']

def pos_costfirst(ex, found):
    """cost, then similarity, then lexicographic."""
    key = lambda p: (p['cost'], -max([sim(p,q) for q in found], default=0), p['f'], p['g'], p['s0'])
    b = min(ex, key=key)
    lower = sum(1 for f in range(256) for g in range(256) for s0 in (0,1)
                if cost_anf(f)[0]+cost_anf(g)[0]+1 < b['cost'])
    tie = [dict(f=f,g=g,s0=s0,cost=cost_anf(f)[0]+cost_anf(g)[0]+1)
           for f in range(256) for g in range(256) for s0 in (0,1)
           if cost_anf(f)[0]+cost_anf(g)[0]+1 == b['cost']]
    tie.sort(key=lambda p: (-max([sim(p,q) for q in found], default=0), p['f'], p['g'], p['s0']))
    idx = [i for i,p in enumerate(tie) if (p['f'],p['g'],p['s0'])==(b['f'],b['g'],b['s0'])][0]
    return b, lower + idx + 1

def pos_simfirst(ex, found):
    """similarity first, then cost, then lexicographic."""
    key = lambda p: (-max([sim(p,q) for q in found], default=0), p['cost'], p['f'], p['g'], p['s0'])
    b = min(ex, key=key); kb = key(b); n = 0
    for f in range(256):
        cf = cost_anf(f)[0]
        for g in range(256):
            c = cf + cost_anf(g)[0] + 1
            for s0 in (0,1):
                if (-max([sim(dict(f=f,g=g,s0=s0), q) for q in found], default=0), c, f, g, s0) < kb: n += 1
    return b, n + 1

SEEDS = [dict(f=None, g=None, s0=None, cost=None, name='xor'),
         dict(f=None, g=None, s0=None, cost=None, name='and'),
         dict(f=None, g=None, s0=None, cost=None, name='add')]

def resolve_seeds():
    """Seeds are the three rules of the hand-written vocabulary: xor, and, addition."""
    out = []
    for task, k in [('xor',8), ('and',8), ('add',8)]:
        ex = cached_scan(task, k)
        b = min(ex, key=lambda p: (p['cost'], p['f'], p['g'], p['s0']))
        out.append(dict(b, name=task))
    return out

def run_phase(seeds, order, label):
    found = list(seeds); rows = []
    for i, (task, k, note) in enumerate(SEQ):
        ex = cached_scan(task, k)
        b, m = (pos_simfirst if order == 'sim' else pos_costfirst)(ex, found)
        cat = ('seed' if any(sim(b,s)==3 for s in seeds) else
               'repeat' if any(sim(b,s)==3 for s in found) else
               'shape' if any(sim(b,s)>=2 for s in found) else 'novel')
        rows.append(dict(i=i+1, task=f'{task}{k}', note=note, m=m, cost=b['cost'],
                         f=b['f'], g=b['g'], s0=b['s0'], cat=cat, n_exact=len(ex),
                         base_fixed=pos_fixed(min(ex, key=lambda p:(p['f'],p['g'],p['s0']))),
                         base_rand=SPACE/(len(ex)+1)))
        if i < TAIL_FROM:
            if not any(sim(b,s)==3 for s in found): found.append(b)
    return dict(label=label, rows=rows, found=found)

if __name__ == '__main__':
    seeds = resolve_seeds()
    print('SEEDS:', [(s['name'], s['cost']) for s in seeds], 'seed bits', sum(s['cost'] for s in seeds))
    out = {}
    for order in ('sim', 'cost'):
        out[f'A_{order}'] = run_phase(seeds, order, f'A with seeds, prior {order}-first')
        out[f'B_{order}'] = run_phase([], order, f'B no seeds, prior {order}-first')
    json.dump(out, open('results/L.json','w'), indent=1)
    print('done')
