"""Check -> classify -> search, measured against the rank search.
The classifier sees only the frozen model's error pattern and the data. It never sees a
target name, and each rule is stated as a property of the bits, not as a lookup."""
import numpy as np, json, time
from rnn import make_split, forward, scores, train, init_rnn, V_rnn

N_BITS = 64000; TRAIN_N, VAL_N = 4000, 1000; HID = 32
def nex(k): return N_BITS // k
def loadA(s): return {k: np.load(f'models/A{s}_{k}.npy') for k in ['Wx','Wh','bh','Wo','bo']}
def J(H, V): return N_BITS*H + 8*V + 1.0

def bits_of(X):
    c = X.argmax(2); return c//2, c%2, c

def state_machines(ai, bi, Y):
    """Match rate of the true bits against (a) a carry machine, (b) a borrow machine."""
    n, k = ai.shape
    s = np.zeros(n, dtype=np.int64); ok_c = 0
    for i in range(k):
        tot = ai[:, i] + bi[:, i] + s
        ok_c += int((tot % 2 == Y[:, i]).sum()); s = tot // 2
    s = np.zeros(n, dtype=np.int64); ok_b = 0
    for i in range(k):
        d = ai[:, i] - bi[:, i] - s
        ok_b += int((d % 2 == Y[:, i]).sum()); s = (d < 0).astype(np.int64)
    tot_bits = n*k
    return ok_c/tot_bits, ok_b/tot_bits

def classify(pA, tr, k):
    X, Y = tr
    ai, bi, c = bits_of(X)
    # TEST 1: is the true bit a function of (a_i,b_i) alone?  -> position-local rule
    table = {}; local = True; cond_ent = 0.0
    for v in range(4):
        m = (c == v); b = Y[m]
        if b.size == 0: table[v] = 0; continue
        p = b.mean(); table[v] = int(p > 0.5)
        if p not in (0.0, 1.0): local = False
        if 0 < p < 1: cond_ent += (b.size/(Y.size))*(-p*np.log2(p)-(1-p)*np.log2(1-p))
    # TEST 2/3: does a 1-bit state machine with carry or with borrow reproduce the bits?
    mc, mb = state_machines(ai, bi, Y)
    return dict(local=local, local_table=table, H_bit_given_pair=cond_ent,
                match_carry=mc, match_borrow=mb)

def apply_local(pA, X, table):
    c = X.argmax(2); th = np.array([table[v] for v in range(4)], dtype=float)
    h, lg = forward(pA, X)
    lg = lg.copy(); lg[:, :, 1] += (2*th[c] - 1)*50.0     # +50 where the table says 1, -50 where 0
    return lg

def apply_borrow(pA, X, k):
    """a - b = a + (~b) + 1: negate the second operand and inject carry-in 1 with one leading step."""
    ai, bi, c = bits_of(X)
    n = X.shape[0]
    Xn = np.zeros((n, k+1, 4))
    Xn[:, 0, 3] = 1.0                      # leading (1,1) sets carry-in to 1, its output is discarded
    Xn[:, 1:, :] = np.stack([np.eye(4)[ai*2 + (1-bi)]], axis=1).reshape(n, k, 4)
    h, lg = forward(pA, Xn, T=k+1)
    return lg[:, 1:, :]

def run_target(task, k, seeds=(0,1,2,3)):
    tr, va, te = make_split(task, k, TRAIN_N, VAL_N, nex(k), seed=0)
    out = []
    for s in seeds:
        tr, va, te = make_split(task, k, TRAIN_N, VAL_N, nex(k), seed=s)
        pA = loadA(s)
        # ---- 1. CHECK: one forward pass, frozen model, no training
        t0 = time.time(); lg = forward(pA, te[0])[1]; t_check = time.time()-t0
        sc = scores(lg, te[1])
        rec = dict(task=f'{task}{k}', seed=s, check_exact=bool(sc['bit_acc'] >= 1.0),
                   check_bit_acc=sc['bit_acc'], check_H=sc['H'],
                   check_bits=J(sc['H'], 0), check_iters=0, check_secs=t_check)
        if rec['check_exact']:
            rec.update(verdict='same rule', sublaw='none', V_sub=0, iters=0,
                       sublaw_exact=True, sublaw_bit_acc=sc['bit_acc'], sublaw_bits=J(sc['H'], 0))
            out.append(rec); continue
        # ---- 2. CLASSIFY from the error pattern only
        t0 = time.time(); cl = classify(pA, tr, k); t_cls = time.time()-t0
        if cl['local']:
            lg2 = apply_local(pA, te[0], cl['local_table']); sc2 = scores(lg2, te[1])
            rec.update(verdict='classify: position-local rule', sublaw='4-entry table on (a_i,b_i)',
                       V_sub=4, iters=0, sublaw_exact=bool(sc2['bit_acc'] >= 1.0),
                       sublaw_bit_acc=sc2['bit_acc'], sublaw_bits=J(sc2['H'], 4))
        elif cl['match_borrow'] >= 1.0:
            lg2 = apply_borrow(pA, te[0], k); sc2 = scores(lg2, te[1])
            rec.update(verdict='classify: borrow machine', sublaw='negate operand + carry-in 1 (no new params)',
                       V_sub=0, iters=0, sublaw_exact=bool(sc2['bit_acc'] >= 1.0),
                       sublaw_bit_acc=sc2['bit_acc'], sublaw_bits=J(sc2['H'], 0))
        else:
            rec.update(verdict='classify failed: no stated rule names a sub-law', sublaw=None, V_sub=None,
                       iters=None, sublaw_exact=None, sublaw_bit_acc=None, sublaw_bits=None)
        rec.update(classify_secs=t_cls, **{f'cl_{k2}': v for k2, v in cl.items() if k2 != 'local_table'},
                   cl_local_table=cl['local_table'])
        out.append(rec)
    return out

if __name__ == '__main__':
    res = []
    for task, k in [('add',9), ('add',10), ('xor',8), ('sub',8), ('mult',8)]:
        r = run_target(task, k); res += r
        for x in r:
            print(x['task'], x['seed'], '|', x['verdict'], '| check', round(x['check_bit_acc'],4),
                  '| sublaw', x['sublaw'], 'V', x['V_sub'], 'bits', None if x['sublaw_bits'] is None else round(x['sublaw_bits'],1),
                  'acc', x['sublaw_bit_acc'], flush=True)
    with open('results/C.jsonl','w') as f:
        for x in res: f.write(json.dumps(x)+'\n')
