import numpy as np
from dl import onehot

def grid(name):
    """Return X (one-hot a|b), y, n_in, n_out."""
    if name.startswith('add'):
        n = int(name[3:]); A,B = np.meshgrid(np.arange(n),np.arange(n),indexing='ij'); Y=(A+B)%n
    elif name.startswith('mult'):
        n = int(name[4:]); A,B = np.meshgrid(np.arange(n),np.arange(n),indexing='ij'); Y=(A*B)%n
    elif name.startswith('xor'):
        n = int(name[3:]); A,B = np.meshgrid(np.arange(n),np.arange(n),indexing='ij'); Y=A^B
    elif name.startswith('sub'):
        n = int(name[3:]); A,B = np.meshgrid(np.arange(n),np.arange(n),indexing='ij'); Y=(A-B)%n
    else: raise ValueError(name)
    X = np.concatenate([onehot(A.ravel(),n), onehot(B.ravel(),n)],axis=1)
    return X, Y.ravel().astype(np.int64), 2*n, n

def split(name, n_train, n_val, n_test, seed):
    X,y,n_in,n_out = grid(name)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y))
    a,b,c = idx[:n_train], idx[n_train:n_train+n_val], idx[n_train+n_val:n_train+n_val+n_test]
    return (X[a],y[a]), (X[b],y[b]), (X[c],y[c]), n_in, n_out
