"""General grammar search: a program space, not a named taxonomy.

PROGRAM SPACE. A program is (f, g, s0): a 1-bit state machine over the input bits.
  s' = f(a_i, b_i, s),  o_i = g(a_i, b_i, s),  s starts at s0.
f and g range over all boolean functions of 3 variables (256 each), s0 over {0,1}.
Space size 256*256*2 = 131,072 programs, enumerated exhaustively. Nothing is named:
the search is never told which target it is looking at, and the same enumeration runs
on every target.

PRICING CONVENTION (stated, since the law has no encoder term). A boolean function is
coded by its algebraic normal form as: 3 bits of length, then 3 bits per monomial present,
over the 7 non-constant monomials {a,b,s,ab,as,bs,abs} plus the constant term.
Program cost = cost(f) + cost(g) + 1 bit for s0.  Alternatives reported too.
"""
import numpy as np, json, time
from rnn import make_split

N_BITS = 64000; TRAIN_N, VAL_N = 4000, 1000
def nex(k): return N_BITS // k
MONO = [(1,0,0),(0,1,0),(0,0,1),(1,1,0),(1,0,1),(0,1,1),(1,1,1),(0,0,0)]  # a b s ab as bs abs 1

def anf(tt):
    a = np.array([(tt >> i) & 1 for i in range(8)], dtype=np.uint8)
    for bit in range(3):
        for m in range(8):
            if m & (1 << bit): a[m] ^= a[m ^ (1 << bit)]
    return a          # a[m] = ANF coefficient of monomial with variable-mask m (bit0=a,bit1=b,bit2=s)

def cost_anf(tt):
    """3 bits of length + 3 bits per monomial present (constant term included as one monomial)."""
    k = int(anf(tt).sum()); return 3 + 3*k, k

def anf_str(tt):
    # index bit2 = a, bit1 = b, bit0 = s, so ANF mask bit0 = s, bit1 = b, bit2 = a
    v = anf(tt); names = {0:'1',1:'s',2:'b',4:'a',3:'bs',5:'as',6:'ab',7:'abs'}
    terms = [names[m] for m in range(8) if v[m]]
    return ' ^ '.join(terms) if terms else '0'

def enumerate_programs(tr, te, k, task):
    Xtr, Ytr = tr[0], tr[1]; Xte, Yte = te[0], te[1]
    ctr = Xtr.argmax(2); atr, btr = ctr//2, ctr%2
    cte = Xte.argmax(2); ate, bte = cte//2, cte%2
    gtab = np.array([[(g >> ((a<<2)|(b<<1)|s)) & 1 for a in range(2) for b in range(2) for s in range(2)]
                     for g in range(256)], dtype=np.uint8)
    ftab = gtab.copy()
    n = len(Ytr)
    # stage 1: at position 0 the state is s0, so only (g, s0) can be filtered there
    idx0 = atr[:, 0]*4 + btr[:, 0]*2
    cand = []
    for s0 in (0, 1):
        out = gtab[:, idx0 + s0]                       # (256, n)
        ok = (out == Ytr[None, :, 0]).all(1)
        for g in np.nonzero(ok)[0]: cand.append((int(g), s0))
    # stage 2: full simulation for every f, pruning on the first wrong bit
    exact_tr = []
    for (g, s0) in cand:
        for f in range(256):
            s = np.full(n, s0, dtype=np.int64); e = 0
            for i in range(k):
                idx = atr[:, i]*4 + btr[:, i]*2 + s
                e += int((gtab[g][idx] != Ytr[:, i]).sum())
                if e: break
                s = ftab[f][idx]
            if e == 0: exact_tr.append((f, g, s0))
    # stage 3: score the train-exact programs on held-out data
    res = []
    for (f, g, s0) in exact_tr:
        s = np.full(len(Yte), s0, dtype=np.int64); e = 0
        for i in range(k):
            idx = ate[:, i]*4 + bte[:, i]*2 + s
            e += int((gtab[g][idx] != Yte[:, i]).sum()); s = ftab[f][idx]
        res.append(dict(f=int(f), g=int(g), s0=int(s0), heldout_errors=int(e), exact_heldout=(e == 0),
                        f_anf=anf_str(f), g_anf=anf_str(g),
                        cost_anf=cost_anf(f)[0]+cost_anf(g)[0]+1, cost_flat=17,
                        f_terms=int(anf(f).sum()), g_terms=int(anf(g).sum())))
    # stage 4: exhaustive verification of every held-out-exact program on the FULL input grid
    lim = 1 << k
    ga, gb = np.meshgrid(np.arange(lim), np.arange(lim), indexing='ij')
    ga, gb = ga.ravel(), gb.ravel()
    if task == 'add':   fy = (ga + gb) % lim
    elif task == 'mult':fy = (ga * gb) % lim
    elif task == 'xor': fy = ga ^ gb
    elif task == 'sub': fy = (ga - gb) % lim
    elif task == 'and': fy = ga & gb
    for p in res:
        if not p['exact_heldout']: continue
        s_ = np.full(len(ga), p['s0'], dtype=np.int64); e = 0
        for i in range(k):
            idx = ((ga >> i) & 1)*4 + ((gb >> i) & 1)*2 + s_
            e += int((gtab[p['g']][idx] != ((fy >> i) & 1)).sum())
            s_ = ftab[p['f']][idx]
        p['fullgrid_errors'] = int(e)
    return dict(space=131072, position0_survivors=len(cand), full_scored=len(cand)*256,
                exact_on_train=len(exact_tr), programs=res)

if __name__ == '__main__':
    out = []
    for task, k in [('add',9), ('add',10), ('xor',8), ('sub',8), ('and',8), ('mult',8)]:
        tr, va, te = make_split(task, k, TRAIN_N, VAL_N, nex(k), seed=0)
        t0 = time.time(); r = enumerate_programs(tr, te, k, task); dt = time.time()-t0
        ex = [p for p in r['programs'] if p['exact_heldout']]
        ex.sort(key=lambda p: p['cost_anf'])
        print(f"== {task}{k}: space {r['space']}  pos0 survivors {r['position0_survivors']}  "
              f"fully scored {r['full_scored']}  exact on train {r['exact_on_train']}  "
              f"exact on held-out {len(ex)}  {dt:.1f}s", flush=True)
        for p in ex[:3]:
            print(f"   cost {p['cost_anf']:3d} bits | s'={p['f_anf']} | o={p['g_anf']} | s0={p['s0']}", flush=True)
        bad = [p for p in r['programs'] if not p['exact_heldout']]
        if bad: print(f"   {len(bad)} programs exact on the training sample but wrong on held-out", flush=True)
        out.append(dict(task=f'{task}{k}', k=k, secs=dt, **r))
    json.dump(out, open('results/G.json', 'w'), indent=1)
