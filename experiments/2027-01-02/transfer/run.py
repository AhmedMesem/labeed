"""Domain transfer in bits. LOCAL implementation. J = N*H + 8V + log2(M), M=2 -> +1 bit.
Resumable: every finished run is appended to results/*.jsonl and skipped on re-entry."""
import numpy as np, json, os, sys, time
from rnn import make_split, init_rnn, forward, scores, train, V_rnn

N_BITS = 64000; TRAIN_N, VAL_N = 4000, 1000; HID = 32
ITERS = 3000; ITERS_MULT = 6000
SEEDS_A = list(range(6)); SEEDS = list(range(4))
RANKS = [0, 1, 2, 4, 8, 16, 32]
TARGETS = [('add', 9), ('add', 10), ('xor', 8), ('sub', 8), ('mult', 8)]

def J(H, V): return N_BITS*H + 8*V + 1.0
def nex(k): return N_BITS // k
def done(path):
    if not os.path.exists(path): return set()
    out = set()
    for line in open(path):
        try: r = json.loads(line); out.add((r['tag'], r['seed']))
        except Exception: pass
    return out
def append(path, rec):
    with open(path, 'a') as f: f.write(json.dumps(rec)+'\n')
def record(tag, seed, V, s, extra=None):
    r = dict(tag=tag, seed=seed, V=int(V), N=int(s['N']), bit_acc=s['bit_acc'], ex_acc=s['ex_acc'],
             H=s['H'], J=J(s['H'], V), data_bits=N_BITS*s['H'], param_bits=8*V, alpha_bits=1.0)
    if extra: r.update(extra)
    return r
def loadA(s): return {k: np.load(f'models/A{s}_{k}.npy') for k in ['Wx','Wh','bh','Wo','bo']}

def stage_a():
    os.makedirs('models', exist_ok=True)
    have = done('results/A.jsonl')
    for s in SEEDS_A:
        if ('A_add8', s) in have: continue
        tr, va, te = make_split('add', 8, TRAIN_N, VAL_N, nex(8), seed=s)
        p = init_rnn(s, HID); t0 = time.time()
        p, hist = train(p, tr, va, iters=ITERS, bs=256, lr=1e-2, seed=s, log_every=2000)
        sc = scores(forward(p, te[0])[1], te[1])
        for k, v in p.items(): np.save(f'models/A{s}_{k}.npy', v)
        append('results/A.jsonl', record('A_add8', s, V_rnn(HID), sc, dict(hist=hist, secs=round(time.time()-t0,1))))
        print('A', s, round(sc['bit_acc'],5), flush=True)

def stage_t():
    have = done('results/T.jsonl')
    for task, k in TARGETS:
        name = f'{task}{k}'
        it = ITERS if task != 'mult' else ITERS_MULT
        for s in SEEDS:
            tr, va, te = make_split(task, k, TRAIN_N, VAL_N, nex(k), seed=s)
            if (f'{name}|scratch', s) not in have:
                p = init_rnn(s, HID)
                p, hist = train(p, tr, va, iters=it, bs=256, lr=1e-2, seed=s, log_every=it)
                sc = scores(forward(p, te[0])[1], te[1])
                append('results/T.jsonl', record(f'{name}|scratch', s, V_rnn(HID), sc, dict(hist=hist)))
                print('scratch', name, s, round(sc['bit_acc'],4), flush=True)
            if (f'{name}|finetune', s) not in have:
                p2 = loadA(s)
                p2, hist2 = train(p2, tr, va, iters=it, bs=256, lr=1e-2, seed=s, log_every=it)
                sc2 = scores(forward(p2, te[0])[1], te[1])
                append('results/T.jsonl', record(f'{name}|finetune', s, V_rnn(HID), sc2, dict(hist=hist2)))
                print('finetune', name, s, round(sc2['bit_acc'],4), flush=True)
            pA = loadA(s)
            for r in RANKS:
                if (f'{name}|sub{r}', s) in have: continue
                if r == 0:
                    sc3 = scores(forward(pA, te[0])[1], te[1]); Vsub = 0
                else:
                    rng = np.random.default_rng(7+s)
                    Ad = {'B': rng.normal(0, 1/np.sqrt(HID), (HID, r)), 'C': np.zeros((r, HID))}
                    Ad, _ = train(Ad, tr, va, iters=ITERS, bs=256, lr=1e-2, seed=s, keys=['B','C'],
                                  A=Ad, base=pA, log_every=ITERS)
                    sc3 = scores(forward(pA, te[0], A=Ad)[1], te[1]); Vsub = 2*HID*r
                append('results/T.jsonl', record(f'{name}|sub{r}', s, Vsub, sc3, dict(rank=r)))
                print('sub', name, r, s, round(sc3['bit_acc'],4), flush=True)

def stage_s():
    have = done('results/S.jsonl')
    for h in [16, 32, 64]:
        for inner in [1, 2, 4, 8]:
            for s in SEEDS:
                tag = f'add8|h{h}|inner{inner}'
                if (tag, s) in have: continue
                tr, va, te = make_split('add', 8, TRAIN_N, VAL_N, nex(8), seed=s)
                p = init_rnn(s, h)
                p, hist = train(p, tr, va, iters=ITERS, bs=256, lr=1e-2, seed=s, inner=inner, log_every=ITERS)
                sc = scores(forward(p, te[0], inner=inner)[1], te[1])
                append('results/S.jsonl', record(tag, s, V_rnn(h), sc, dict(h=h, inner=inner, steps=8*inner)))
                print('steps', h, inner, s, round(sc['bit_acc'],4), flush=True)

if __name__ == '__main__':
    {'a': stage_a, 't': stage_t, 's': stage_s}[sys.argv[1]]()
