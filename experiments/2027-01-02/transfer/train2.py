import numpy as np
from dl import *

def init_mlp2(seed, hid, in_dim=2*TOK, nout=NOUT, in_scale=1.0):
    rng = np.random.default_rng(seed)
    return dict(W1=rng.normal(0, in_scale/np.sqrt(2.0), (in_dim, hid)), b1=np.zeros(hid),
                W2=rng.normal(0, 1.0/np.sqrt(hid), (hid, nout)), b2=np.zeros(nout))

def fwd(p, X):
    z = np.tanh(X @ p['W1'] + p['b1'])
    return z, z @ p['W2'] + p['b2']

def ceb(p, X, y):
    lg = fwd(p, X)[1]; m = lg.max(1, keepdims=True)
    lse = np.log(np.exp(lg-m).sum(1, keepdims=True)) + m
    return float(-(lg - lse)[np.arange(len(y)), y].mean()/np.log(2))

def accb(p, X, y):
    return float((fwd(p, X)[1].argmax(1) == y).mean())

def train_mb(p, tr, va, iters=15000, bs=128, lr=1e-2, wd=0.0, log_every=1000, seed=0, keys=None, verbose=False):
    X, y = tr; Xv, yv = va
    keys = keys or list(p.keys())
    m = {k: np.zeros_like(p[k]) for k in keys}; v = {k: np.zeros_like(p[k]) for k in keys}
    rng = np.random.default_rng(seed+999)
    b1_, b2_, eps = 0.9, 0.999, 1e-8
    hist = []
    for t in range(1, iters+1):
        idx = rng.integers(0, len(y), bs)
        xb, yb = X[idx], y[idx]
        z, lg = fwd(p, xb)
        mm = lg.max(1, keepdims=True); lse = np.log(np.exp(lg-mm).sum(1, keepdims=True)) + mm
        g = np.exp(lg - lse); g[np.arange(len(yb)), yb] -= 1.0; g /= bs
        gr = {'W2': z.T @ g, 'b2': g.sum(0)}
        dz = (g @ p['W2'].T) * (1 - z**2)
        gr['W1'] = xb.T @ dz; gr['b1'] = dz.sum(0)
        for k in keys:
            gk = gr[k]
            m[k] = b1_*m[k] + (1-b1_)*gk
            v[k] = b2_*v[k] + (1-b2_)*gk*gk
            mh = m[k]/(1-b1_**t); vh = v[k]/(1-b2_**t)
            p[k] -= lr*(mh/(np.sqrt(vh)+eps) + wd*p[k])
        if t % log_every == 0:
            hist.append((t, accb(p, Xv, yv), ceb(p, Xv, yv)))
            if verbose: print(hist[-1], flush=True)
    return p, hist
