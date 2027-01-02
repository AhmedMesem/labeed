"""Does the search improve with use? Sequence of domains, three enumeration orders.

Orders (all over the SAME 131,072-program space; only the visiting order changes):
  FIXED   : lexicographic by (f, g, s0)
  MDL     : (ANF cost, f, g, s0)                  - description-length prior only
  PRIOR   : (ANF cost, -similarity, f, g, s0)     - MDL plus agreement with programs already found
similarity(p) = max over found programs q of [1(f==fq) + 1(g==gq) + 1(s0==s0q)] / 3
The prior is updated after each in-sequence domain with that domain's cheapest exact program.
Nothing domain-specific is added; the space is unchanged.
"""
import numpy as np, json, time
from rnn import make_split
from grammar import anf, cost_anf

N_BITS = 64000; TRAIN_N, VAL_N = 4000, 1000
def nex(k): return N_BITS // k
TAB = np.array([[(g >> ((a<<2)|(b<<1)|s)) & 1 for a in range(2) for b in range(2) for s in range(2)]
                for g in range(256)], dtype=np.uint8)

def scan(task, k, seed=0):
    """All programs exact on train and on held-out, with ANF cost."""
    tr, va, te = make_split(task, k, TRAIN_N, VAL_N, nex(k), seed=seed)
    Xtr, Ytr = tr[0], tr[1]; Xte, Yte = te[0], te[1]
    ctr = Xtr.argmax(2); atr, btr = ctr//2, ctr%2
    cte = Xte.argmax(2); ate, bte = cte//2, cte%2
    n = len(Ytr)
    idx0 = atr[:, 0]*4 + btr[:, 0]*2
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
            if e2 == 0:
                exact.append(dict(f=f, g=g, s0=s0, cost=cost_anf(f)[0]+cost_anf(g)[0]+1))
    return exact

def sim(p, q):
    return (1 if p['f'] == q['f'] else 0) + (1 if p['g'] == q['g'] else 0) + (1 if p['s0'] == q['s0'] else 0)

def position(exact, key, space=131072):
    """Rank (1-based) of the first exact program under an ordering key over the whole space."""
    # count programs that sort strictly before the best exact program under key
    best = min(exact, key=key)
    return best

def order_positions(exact, found):
    """For each ordering, the first exact program and the number of candidates examined before it."""
    out = {}
    kfix = lambda p: (p['f'], p['g'], p['s0'])
    kmdl = lambda p: (p['cost'], p['f'], p['g'], p['s0'])
    kpr  = lambda p: (p['cost'], -max([sim(p, q) for q in found], default=0), p['f'], p['g'], p['s0'])
    kpr2 = lambda p: (-max([sim(p, q) for q in found], default=0), p['cost'], p['f'], p['g'], p['s0'])
    for name, key in [('fixed', kfix), ('mdl', kmdl), ('prior', kpr), ('prior2', kpr2)]:
        b = min(exact, key=key)
        out[name] = b
    return out

def count_before(best, found, mode):
    """Exact number of programs that precede `best` under each ordering (space is 131,072)."""
    if mode == 'fixed':
        return 1 + best['f']*512 + best['g']*2 + best['s0']
    # cost-first orders: all programs with lower cost, then tie-breaks inside the same cost
    lower = sum(1 for f in range(256) for g in range(256) for s0 in (0,1)
                if cost_anf(f)[0]+cost_anf(g)[0]+1 < best['cost'])
    tie = []
    for f in range(256):
        for g in range(256):
            for s0 in (0,1):
                if cost_anf(f)[0]+cost_anf(g)[0]+1 == best['cost']:
                    tie.append(dict(f=f, g=g, s0=s0))
    if mode == 'mdl':
        tie.sort(key=lambda p: (p['f'], p['g'], p['s0']))
    elif mode == 'prior':
        tie.sort(key=lambda p: (-max([sim(p, q) for q in found], default=0), p['f'], p['g'], p['s0']))
        tie.sort(key=lambda p: (-max([sim(p, q) for q in found], default=0), p['f'], p['g'], p['s0']))
        idx = [i for i, p in enumerate(tie) if (p['f'], p['g'], p['s0']) == (best['f'], best['g'], best['s0'])][0]
        return lower + idx + 1
    # prior2: similarity first, then cost, then lexicographic; count over the whole space
    def key2(p):
        return (-max([sim(p, q) for q in found], default=0), p['cost'], p['f'], p['g'], p['s0'])
    kb = key2(best); n = 0
    for f in range(256):
        for g in range(256):
            for s0 in (0, 1):
                p = dict(f=f, g=g, s0=s0, cost=cost_anf(f)[0]+cost_anf(g)[0]+1)
                if key2(p) < kb: n += 1
    return n + 1

SEQ = [('add',8,'repeat-anchor'), ('add',9,'same program as D1'), ('add',10,'same program as D1'),
       ('xor',8,'new program, state-free shape'), ('and',8,'new program, state-free shape'),
       ('or',8,'new program, state-free shape'), ('nand',8,'new program, state-free shape'),
       ('sub',8,'new program, stateful shape'),
       ('add',11,'TAIL: same program as D1'), ('nor',8,'TAIL: new, state-free'),
       ('sub',9,'TAIL: same program as D8'), ('xnor',8,'TAIL: new, state-free')]
TAIL_FROM = 8   # index 8 onwards is the held-out tail; the prior is frozen before it

if __name__ == '__main__':
    rows = []; found = []
    for i, (task, k, note) in enumerate(SEQ):
        t0 = time.time(); ex = scan(task, k); dt = time.time()-t0
        b = order_positions(ex, found)
        r = dict(i=i+1, task=f'{task}{k}', note=note, n_exact=len(ex), secs=round(dt,2),
                 cost_cheapest=min(p['cost'] for p in ex), found={})
        for mode in ('fixed', 'mdl', 'prior', 'prior2'):
            p = b[mode]
            r['found'][mode] = dict(f=p['f'], g=p['g'], s0=p['s0'], cost=p['cost'],
                                    m=count_before(p, found, mode))
        rows.append(r)
        # the prior learns from this domain unless we are in the frozen tail
        if i < TAIL_FROM:
            cheapest = min(ex, key=lambda p: (p['cost'], p['f'], p['g'], p['s0']))
            if all(sim(cheapest, q) < 3 for q in found): found.append(cheapest)
        print(f"D{i+1:2d} {r['task']:8s} exact {r['n_exact']:4d}  m_fixed {r['found']['fixed']['m']:6d}  "
              f"m_mdl {r['found']['mdl']['m']:5d}  m_prior {r['found']['prior']['m']:5d}  m_prior2 {r['found']['prior2']['m']:5d}  cost {r['cost_cheapest']:3d}  {note}", flush=True)
    json.dump(dict(rows=rows, prior_programs=found), open('results/P.json','w'), indent=1)
