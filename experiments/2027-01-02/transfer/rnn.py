"""Recurrent bit-algorithm learner. Local implementation, numpy only.

Sequence: k steps, step i reads one-hot(a_i*2+b_i, 4) (LSB first), emits one output bit.
Optional inner>1: the cell is applied `inner` times per position (weight shared) before
emitting, so sequential steps = k*inner while V is unchanged.
"""
import numpy as np

def bits(x, k): return np.stack([(x >> i) & 1 for i in range(k)], axis=1)

def make_data(task, k, n, seed):
    rng = np.random.default_rng(seed); lim = 1 << k
    a = rng.integers(0, lim, n); b = rng.integers(0, lim, n)
    if task == 'add':   y = (a + b) % lim
    elif task == 'mult':y = (a * b) % lim
    elif task == 'xor': y = a ^ b
    elif task == 'sub': y = (a - b) % lim
    else: raise ValueError(task)
    A, B, Y = bits(a, k), bits(b, k), bits(y, k)
    X = np.zeros((n, k, 4)); X[np.arange(n)[:, None], np.arange(k)[None, :], A*2+B] = 1.0
    return X, Y.astype(np.int64)

def init_rnn(seed, hid=32, scale=1.0):
    rng = np.random.default_rng(seed)
    return dict(Wx=rng.normal(0, scale/np.sqrt(4), (4, hid)), Wh=rng.normal(0, 1.2/np.sqrt(hid), (hid, hid)),
                bh=np.zeros(hid), Wo=rng.normal(0, 1.0/np.sqrt(hid), (hid, 2)), bo=np.zeros(2))

def V_rnn(hid): return 4*hid + hid*hid + hid + 2*hid + 2

def expand(X, inner):
    n, k, d = X.shape
    E = np.repeat(X, inner, axis=1)
    return E, np.arange(inner-1, k*inner, inner)

def Wh_eff(p, A=None):
    if A is None: return p['Wh']
    return p['Wh'] + A['B'] @ A['C']

def forward(p, X, T=None, inner=1, A=None, keep=False):
    n, k, _ = X.shape; T = T or k
    Xe = np.zeros((n, T*inner, 4))
    for t in range(T):
        if t < k: Xe[:, t*inner:(t+1)*inner] = X[:, t:t+1]
    Wh = Wh_eff(p, A)
    hs = np.zeros((n, T*inner+1, Wh.shape[0]))
    for s in range(T*inner):
        hs[:, s+1] = np.tanh(Xe[:, s] @ p['Wx'] + hs[:, s] @ Wh + p['bh'])
    idx = np.arange(inner-1, T*inner, inner)
    logits = hs[:, idx+1] @ p['Wo'] + p['bo']
    return (hs, logits, Xe, idx) if keep else (hs, logits)

def scores(logits, Y):
    pred = (logits[:, :, 1] > logits[:, :, 0]).astype(np.int64)
    m = logits.max(2, keepdims=True); lse = np.log(np.exp(logits-m).sum(2, keepdims=True)) + m
    lp = np.minimum(logits - lse, 0.0)   # a code length cannot be negative; clip float64 rounding
    tot = float((-(lp[:,:,0]*(1-Y) + lp[:,:,1]*Y)).sum())
    return dict(bit_acc=float((pred==Y).mean()), ex_acc=float((pred==Y).all(1).mean()),
                bits=tot, N=int(Y.size), H=tot/Y.size/np.log(2))

def _grads(p, Xe, idx, logits, Y, A, need_all=True):
    n, S, hid = Xe.shape[0], Xe.shape[1], p['Wh'].shape[0]
    g = np.exp(logits - logits.max(2, keepdims=True)); g /= g.sum(2, keepdims=True)
    g[:, :, 0] -= (1-Y); g[:, :, 1] -= Y; g /= n
    gr = {}
    if need_all:
        gr['Wo'] = np.einsum('nth,ntc->hc', _hs[:, idx+1], g); gr['bo'] = g.sum((0,1))
    else:
        gr['Wo'] = np.zeros_like(p['Wo']); gr['bo'] = np.zeros_like(p['bo'])
    dWo = gr['Wo']
    dh_next = np.zeros((n, hid))
    dWx = np.zeros_like(p['Wx']); dWh = np.zeros_like(p['Wh']); dbh = np.zeros_like(p['bh'])
    dlogits_full = np.zeros((n, S, 2)); dlogits_full[:, idx] = g
    for s in range(S-1, -1, -1):
        dh = dlogits_full[:, s] @ p['Wo'].T + dh_next
        da = dh * (1 - _hs[:, s+1]**2)
        dWx += Xe[:, s].T @ da; dWh += _hs[:, s].T @ da; dbh += da.sum(0)
        dh_next = da @ Wh_eff(p, A).T
    gr['Wx'], gr['Wh'], gr['bh'] = dWx, dWh, dbh
    return gr

_hs = None
def train(p, tr, va, iters=3000, bs=256, lr=1e-2, wd=0.0, seed=0, keys=None, T=None, inner=1,
          A=None, base=None, log_every=500, target_acc=1.0, stop=True, verbose=False):
    global _hs
    X, Y = tr; Xv, Yv = va
    keys = keys or list(p.keys())
    m = {k: np.zeros_like(p[k]) for k in keys}; v = {k: np.zeros_like(p[k]) for k in keys}
    rng = np.random.default_rng(seed+7); b1_, b2_, eps = 0.9, 0.999, 1e-8
    hist = []
    for it in range(1, iters+1):
        idxs = rng.integers(0, len(Y), bs)
        pb = base if base is not None else p
        hs, logits, Xe, idx = forward(pb, X[idxs], T=T, inner=inner, A=A, keep=True)
        _hs = hs
        gr = _grads(pb, Xe, idx, logits, Y[idxs], A, need_all=(A is None))
        if A is not None:
            # d/dB, d/dC of the rank-r correction Wh + B C, via dWh
            dWh = gr['Wh']
            gr['B'] = dWh @ A['C'].T; gr['C'] = A['B'].T @ dWh
        for kk in keys:
            gk = gr[kk]
            m[kk] = b1_*m[kk] + (1-b1_)*gk; v[kk] = b2_*v[kk] + (1-b2_)*gk*gk
            mh = m[kk]/(1-b1_**it); vh = v[kk]/(1-b2_**it)
            p[kk] -= lr*(mh/(np.sqrt(vh)+eps) + wd*p[kk])
        if it % log_every == 0 or it == iters:
            s = scores(forward(base if base is not None else p, Xv, T=T, inner=inner, A=A)[1], Yv)
            hist.append((it, round(s['bit_acc'],4), round(s['ex_acc'],4)))
            if stop and s['bit_acc'] >= target_acc: break
            if verbose: print(hist[-1], flush=True)
    return p, hist

def make_split(task, k, n_train, n_val, n_test, seed):
    """Disjoint train/val/test by construction: a fixed test set, train/val drawn from its complement."""
    lim = 1 << k; rng = np.random.default_rng(999)
    perm = rng.permutation(lim*lim)
    test_idx = perm[:n_test]; pool = perm[n_test:]
    r2 = np.random.default_rng(1000+seed)
    pick = r2.choice(len(pool), n_train+n_val, replace=False)
    tr_idx, va_idx = pool[pick[:n_train]], pool[pick[n_train:n_train+n_val]]
    def build(idx):
        a, b = idx // lim, idx % lim
        if task == 'add':   y = (a + b) % lim
        elif task == 'mult':y = (a * b) % lim
        elif task == 'xor': y = a ^ b
        elif task == 'sub': y = (a - b) % lim
        elif task == 'and': y = a & b
        elif task == 'or': y = a | b
        elif task == 'nand': y = (~(a & b)) & (lim-1)
        elif task == 'nor': y = (~(a | b)) & (lim-1)
        elif task == 'xnor': y = (~(a ^ b)) & (lim-1)
        A, B, Y = bits(a, k), bits(b, k), bits(y, k)
        X = np.zeros((len(idx), k, 4)); X[np.arange(len(idx))[:,None], np.arange(k)[None,:], A*2+B] = 1.0
        return X, Y.astype(np.int64)
    out = [build(tr_idx), build(va_idx), build(test_idx)]
    lim = 1 << k
    test_idx2 = test_idx
    a2, b2 = test_idx2 // lim, test_idx2 % lim
    if task == 'add':   y2 = (a2 + b2) % lim
    elif task == 'mult':y2 = (a2 * b2) % lim
    elif task == 'xor': y2 = a2 ^ b2
    elif task == 'sub': y2 = (a2 - b2) % lim
    elif task == 'and': y2 = a2 & b2
    elif task == 'or': y2 = a2 | b2
    elif task == 'nand': y2 = (~(a2 & b2)) & (lim-1)
    elif task == 'nor': y2 = (~(a2 | b2)) & (lim-1)
    elif task == 'xnor': y2 = (~(a2 ^ b2)) & (lim-1)
    return out[0], out[1], (out[2][0], out[2][1], y2)
