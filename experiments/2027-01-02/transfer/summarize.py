import json, numpy as np, sys
from collections import defaultdict

def load(path):
    return [json.loads(l) for l in open(path)]

def agg(recs, key):
    d = defaultdict(list)
    for r in recs: d[key(r)].append(r)
    return d

def stats(vals):
    v = np.array(vals, dtype=float)
    return dict(n=len(v), mean=float(v.mean()), sd=float(v.std(ddof=1)) if len(v)>1 else 0.0,
                min=float(v.min()), max=float(v.max()))

if __name__ == '__main__':
    T = load('results/T.jsonl'); A = load('results/A.jsonl')
    print('A base models: J mean %.1f  H mean %.3e  V %d' % (np.mean([r['J'] for r in A]), np.mean([r['H'] for r in A]), A[0]['V']))
    d = agg(T, lambda r: r['tag'])
    order = ['add9','add10','xor8','sub8','mult8']
    print('\n%-16s %3s %8s %8s %9s %9s %9s %9s' % ('condition','n','V','bitacc','H','J','data_bits','param_bits'))
    for name in order:
        for tag in [f'{name}|scratch', f'{name}|finetune'] + [f'{name}|sub{r}' for r in [0,1,2,4,8,16,32]]:
            if tag not in d: continue
            rs = d[tag]
            print('%-16s %3d %8d %8.5f %9.2e %9.1f %9.2f %9.0f' % (
                tag.split('|')[1], len(rs), rs[0]['V'], np.mean([r['bit_acc'] for r in rs]),
                np.mean([r['H'] for r in rs]), np.mean([r['J'] for r in rs]),
                np.mean([r['data_bits'] for r in rs]), np.mean([r['param_bits'] for r in rs])))
        print()
