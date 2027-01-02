"""Unrolled space: k positions, one transition per position, from a small stated alphabet.

ALPHABET (8 kinds), each a map (a,b,s) -> (s', o). Index by (a<<2)|(b<<1)|s as elsewhere.
  A0 carry    s'=(a&b)|(a&s)|(b&s)  o=a^b^s
  A1 borrow   s'=(~a&b)|(~a&s)|(b&s) o=a^b^s
  A2 nostate  s'=0                  o=a^b
  A3 and      s'=0                  o=a&b
  A4 or       s'=0                  o=a|b
  A5 hold     s'=s                  o=a^b^s
  A6 flip     s'=1-s                o=a^b
  A7 const0   s'=0                  o=0

COSTS (honest charge, both encodings complete):
  expanded : 3 bits per position (naming one of 8 kinds) + 1 bit for s0        = 3k+1
  factored : the sequence is written as a period-p pattern repeated k/p times,
             3p bits for the pattern + ceil(log2(k/p)) bits for the repeat count
             + 1 bit for s0.  Only p dividing k is allowed.
For k=8: p=1 -> 7 bits, p=2 -> 9, p=4 -> 14, p=8 -> 25.
"""
import numpy as np, json, itertools, math, time
from rnn import make_split

K = 8
def kind_tables():
    T = np.zeros((8, 8, 2), dtype=np.int64)   # [kind][idx][0]=s', [1]=o
    for idx in range(8):
        a, b, s = (idx >> 2) & 1, (idx >> 1) & 1, idx & 1
        maj = (a & b) | (a & s) | (b & s)
        bor = ((1-a) & b) | ((1-a) & s) | (b & s)
        rows = [(maj, a ^ b ^ s), (bor, a ^ b ^ s), (0, a ^ b), (0, a & b),
                (0, a | b), (s, a ^ b ^ s), (1 - s, a ^ b), (0, 0)]
        for kk, (s2, o) in enumerate(rows):
            T[kk, idx] = (s2, o)
    return T
TAB = kind_tables()

def run(seq, a, b, s0):
    """seq: list of kinds (length k). a,b: (n,k) bit arrays. Returns (n,k) output bits."""
    n, k = a.shape
    s = np.full(n, s0, dtype=np.int64)
    out = np.zeros((n, k), dtype=np.int64)
    for i in range(k):
        idx = a[:, i]*4 + b[:, i]*2 + s
        out[:, i] = TAB[seq[i], :, 1][idx]
        s = TAB[seq[i], :, 0][idx]
    return out

def exact(seq, a, b, y, s0):
    return bool((run(seq, a, b, s0) == y).all())

def min_period(seq):
    k = len(seq)
    for p in range(1, k+1):
        if k % p == 0 and all(seq[i] == seq[i % p] for i in range(k)): return p
    return k

def bits_factored(p, k=K):
    return 3*p + math.ceil(math.log2(k//p)) + 1

def bits_expanded(k=K): return 3*k + 1

def search_factored(a, b, y, a_probe=None, b_probe=None, y_probe=None):
    """Cheapest factored program: smallest minimal period that admits an exact program."""
    for p in [1, 2, 4]:
        for pat in itertools.product(range(8), repeat=p):
            seq = list(pat) * (K // p)
            for s0 in (0, 1):
                if exact(seq, a, b, y, s0):
                    return dict(seq=seq, s0=s0, period=min_period(seq), bits=bits_factored(min_period(seq)), via=f'direct p={p}')
    # p = 8: meet in the middle on the middle state s4
    res = mitm(a, b, y)
    return res

def mitm(a, b, y, nprobe=200):
    """Enumerate 8^4 first halves and 8^4 second halves, join on the middle state."""
    n = len(y); pr = slice(0, min(nprobe, n))
    ap, bp, yp = a[pr], b[pr], y[pr]
    first = []
    for pat in itertools.product(range(8), repeat=4):
        for s0 in (0, 1):
            s = np.full(len(yp), s0, dtype=np.int64); ok = True
            for i in range(4):
                idx = ap[:, i]*4 + bp[:, i]*2 + s
                if not (TAB[pat[i], :, 1][idx] == yp[:, i]).all(): ok = False; break
                s = TAB[pat[i], :, 0][idx]
            if ok: first.append((pat, s0, s.copy()))
    second = []
    for pat in itertools.product(range(8), repeat=4):
        masks = []
        for s4 in (0, 1):
            s = np.full(len(yp), s4, dtype=np.int64); ok = np.ones(len(yp), dtype=bool)
            for i in range(4):
                idx = ap[:, i+4]*4 + bp[:, i+4]*2 + s
                ok &= (TAB[pat[i], :, 1][idx] == yp[:, i+4])
                s = TAB[pat[i], :, 0][idx]
            masks.append(ok)
        second.append((pat, masks[0], masks[1]))
    for (p1, s0, s4v) in first:
        for (p2, ok0, ok1) in second:
            compat = np.where(s4v == 1, ok1, ok0).all()
            if not compat: continue
            seq = list(p1) + list(p2)
            if exact(seq, a, b, y, s0):
                return dict(seq=seq, s0=s0, period=min_period(seq), bits=bits_factored(min_period(seq)),
                            via='mitm', halves=(len(first), len(second)))
    return None

if __name__ == '__main__':
    print('expanded cost', bits_expanded(), 'bits;  factored costs p=1,2,4,8:', [bits_factored(p) for p in (1,2,4,8)])
    print('alphabet', 8, 'kinds; space', 2*8**K, 'programs; MITM halves', 2*8**4, 'each')
    out = []
    for task in ['add','sub','xor','and','or','nand','nor','xnor','mult']:
        tr, va, te = make_split(task, 8, 4000, 1000, 8000, seed=0)
        a = tr[0].argmax(2)//2; b = tr[0].argmax(2)%2; y = tr[1]
        ate = te[0].argmax(2)//2; bte = te[0].argmax(2)%2; yte = te[1]
        t0 = time.time(); r = search_factored(a, b, y); dt = time.time()-t0
        if r is None:
            print(f'{task}: no exact program in the unrolled space ({dt:.1f}s)'); out.append(dict(task=task, found=False)); continue
        held = exact(r['seq'], ate, bte, yte, r['s0'])
        rec = dict(task=task, found=True, seq=r['seq'], s0=r['s0'], period=r['period'],
                   bits_factored=r['bits'], bits_expanded=bits_expanded(), gain=bits_expanded()-r['bits'],
                   via=r['via'], heldout_exact=held, secs=round(dt,1))
        out.append(rec)
        print(f"{task}: seq {r['seq']} s0={r['s0']} period {r['period']} | factored {r['bits']} vs expanded {bits_expanded()} bits (gain {rec['gain']}) | held-out exact {held} | {r['via']} | {dt:.1f}s", flush=True)
    json.dump(out, open('results/U.json','w'), indent=1)
