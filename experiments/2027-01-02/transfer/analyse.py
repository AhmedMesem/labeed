import json, numpy as np
L = json.load(open('results/L.json'))
def show(key):
    d = L[key]; rows = d['rows']
    print(f"--- {d['label']}")
    print('%-5s %-8s %-30s %8s %8s %7s %6s' % ('i','domain','note','m','m_fixed','m_rand','cat'))
    for r in rows:
        print('%-5d %-8s %-30s %8d %8d %7.0f %6s' % (r['i'], r['task'], r['note'], r['m'], r['base_fixed'], r['base_rand'], r['cat']))
    inseq = [r for r in rows if r['i'] <= 8]; tail = [r for r in rows if r['i'] > 8]
    for name, grp in [('in-sequence', inseq), ('tail', tail), ('all', rows)]:
        sf = sum(np.log2(r['base_fixed']) - np.log2(r['m']) for r in grp)
        sr = sum(np.log2(r['base_rand']) - np.log2(r['m']) for r in grp)
        print('  %-12s saving vs fixed %+7.1f bits   vs random-order %+7.1f bits  (n=%d)' % (name, sf, sr, len(grp)))
    return rows
A = show('A_sim'); B = show('B_sim'); show('A_cost'); show('B_cost')
print()
print('=== SEED CONTRIBUTION (A vs B, sim-first) ===')
for a, b in zip(A, B):
    print('%-8s m_A %8d  m_B %8d  delta %+8d  cat_A %-7s cat_B %-7s' % (a['task'], a['m'], b['m'], b['m']-a['m'], a['cat'], b['cat']))
print()
print('=== POST-REMOVAL vs FROM SCRATCH (B vs fixed-order baseline) ===')
for b in B:
    print('%-8s m_B %8d  m_scratch %8d  ratio %6.2f  cat %-7s' % (b['task'], b['m'], b['base_fixed'], b['m']/b['base_fixed'], b['cat']))
