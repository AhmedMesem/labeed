import time, numpy as np
from dl import *
print('V_MLP', V_MLP, '8V', 8*V_MLP, 'log2M', np.log2(M))
for name in ['add64','add128','mult64','xor64']:
    tr, va, te = split(name, 2048, 512, 1024, seed=1)
    t0=time.time()
    p = init_mlp(1)
    p, hist = train_adam(p, tr, va, iters=4000, lr=3e-3)
    dt=time.time()-t0
    print(f'{name:8s} train {acc(p,*tr):.3f} val {acc(p,*va):.3f} test {acc(p,*te):.3f} '
          f'Htest {ce_bits(p,*te):.4f} Htrain {ce_bits(p,*tr):.4f} iters {hist[-1][0]} {dt:.1f}s')
