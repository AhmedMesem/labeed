"""Domain-transfer in bits: shared harness.

Everything here is a LOCAL implementation. J is priced with
    J = N*H + 8*V + log2(M)
as LAWS.md line 1 states it. No repo binary is used or available.
"""
import numpy as np, json, hashlib, os, time

TOK = 128          # input token alphabet (a and b each one-hot over TOK)
NOUT = 128         # output alphabet
HID = 64           # trunk width
V_MLP = (2*TOK)*HID + HID + HID*NOUT + NOUT
M = NOUT

def onehot(x, k=TOK):
    o = np.zeros((len(x), k))
    o[np.arange(len(x)), x] = 1.0
    return o

def grid_task(name):
    if name == 'add64':
        n = 64; A, B = np.meshgrid(np.arange(n), np.arange(n), indexing='ij'); Y = (A + B) % 64
    elif name == 'add128':
        n = 128; A, B = np.meshgrid(np.arange(n), np.arange(n), indexing='ij'); Y = (A + B) % 128
    elif name == 'mult64':
        n = 64; A, B = np.meshgrid(np.arange(n), np.arange(n), indexing='ij'); Y = (A * B) % 64
    elif name == 'xor64':
        n = 64; A, B = np.meshgrid(np.arange(n), np.arange(n), indexing='ij'); Y = A ^ B
    elif name == 'sub64':
        n = 64; A, B = np.meshgrid(np.arange(n), np.arange(n), indexing='ij'); Y = (A - B) % 64
    else:
        raise ValueError(name)
    X = np.concatenate([onehot(A.ravel()), onehot(B.ravel())], axis=1)
    return X, Y.ravel().astype(np.int64)

def split(name, n_train, n_val, n_test, seed):
    X, y = grid_task(name)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y))
    tr, va, te = idx[:n_train], idx[n_train:n_train+n_val], idx[n_train+n_val:n_train+n_val+n_test]
    return (X[tr], y[tr]), (X[va], y[va]), (X[te], y[te])

def init_mlp(seed, hid=HID, scale=None):
    rng = np.random.default_rng(seed)
    s = scale if scale is not None else 1.0/np.sqrt(2*TOK)
    return dict(W1=rng.normal(0, s, (2*TOK, hid)), b1=np.zeros(hid),
                W2=rng.normal(0, 1.0/np.sqrt(hid), (hid, NOUT)), b2=np.zeros(NOUT))

def forward(p, X):
    z = np.tanh(X @ p['W1'] + p['b1'])
    return z, z @ p['W2'] + p['b2']

def logprobs(logits):
    m = logits.max(axis=1, keepdims=True)
    lse = np.log(np.exp(logits - m).sum(axis=1, keepdims=True)) + m
    return logits - lse

def ce_bits(p, X, y):
    lp = logprobs(forward(p, X)[1])
    return float(-lp[np.arange(len(y)), y].mean() / np.log(2))

def acc(p, X, y):
    return float((forward(p, X)[1].argmax(1) == y).mean())

def train_adam(p, tr, va, iters=4000, lr=3e-3, params=None, stop_acc=1.0, stop_bits=1e-3):
    X, y = tr; Xv, yv = va
    keys = list((params or p).keys())
    m = {k: np.zeros_like(p[k]) for k in keys}; v = {k: np.zeros_like(p[k]) for k in keys}
    b1_, b2_, eps = 0.9, 0.999, 1e-8
    hist = []
    for t in range(1, iters+1):
        z, logits = forward(p, X)
        lp = logprobs(logits)
        g = np.exp(lp); g[np.arange(len(y)), y] -= 1.0; g /= len(y)
        grads = {}
        grads['W2'] = z.T @ g; grads['b2'] = g.sum(0)
        dz = (g @ p['W2'].T) * (1 - z**2)
        grads['W1'] = X.T @ dz; grads['b1'] = dz.sum(0)
        for k in keys:
            gk = grads[k]
            m[k] = b1_*m[k] + (1-b1_)*gk
            v[k] = b2_*v[k] + (1-b2_)*gk*gk
            mh = m[k]/(1-b1_**t); vh = v[k]/(1-b2_**t)
            p[k] -= lr * mh/(np.sqrt(vh)+eps)
        if t % 100 == 0 or t == iters:
            a = acc(p, Xv, yv); b = ce_bits(p, Xv, yv)
            hist.append((t, a, b))
            if a >= stop_acc and b <= stop_bits:
                break
    return p, hist

def J(H_bits, V, N, M_=M):
    return N*H_bits + 8*V + float(np.log2(M_))

def hash_params(p):
    h = hashlib.sha256()
    for k in sorted(p):
        h.update(k.encode()); h.update(np.ascontiguousarray(p[k], dtype=np.float64).tobytes())
    return h.hexdigest()[:16]
