"""Four stored objects over one examined archive, and the composite, priced in bits.

The harness is the archive's own: the 1-bit-state program space of grammar.py (131,072
programs), the 12-domain sequence of loop.py, and the rule that a domain is solved when the
first exact program is reached in the search order. What this file adds is the store.

A search here is a total order over the space. `m` is the position at which the first exact
program is reached, so the search costs log2(m) bits and the answer costs its own ANF
description. Every arm is an order plus the description of what it stores:

    J(arm) = sum_domains ( program_bits + log2(m) ) + store_bits(arm)

FOUR ARMS, EACH A STORED OBJECT

  1 penalty features   Guided Local Search: features that recur among the programs examined and
                       rejected are demoted on the next domain. Feature = the ANF mask of the
                       output function g (what the machine prints), 8 bits. Store = the feature
                       -> penalty table, 8 + 4 bits an entry, entries with a non-zero penalty.
  2 injected patterns  Pattern Injection Local Search: the (g, s0) pairs that recur among the
                       elites are injected as a block of candidates at the front of the order.
                       Store = the pattern list, 8 + 1 + 3 bits a pattern.
  3 delta of two elites The component that differs between two elites is not what makes them
                       exact, so candidates that match an elite on the other components are
                       promoted. Store = the elite reference and the delta, 17 + 2 + 9 bits.
  4 cheap classifier   Predict exactness from a 100-bit probe of the domain's training data
                       instead of scoring the program on the full 4,000-bit set. Store = the
                       probe threshold, 6 bits; the probe is domain data and is not stored.

THE COMPOSITE

One examined archive (elites plus the rejects of the domains already solved) described once,
and the four rules as fixed procedures over it, each with its own parameters. Its J is the
archive's description plus the four parameter sets, and the question is whether that is less
than the sum of the four separate J. If the sharing is real the archive is described once
instead of four times; if it is not, the composite pays for an archive no single arm needed.

Everything is priced by the convention the archive states: a boolean function is 3 bits of
length plus 3 bits a monomial of its ANF, and a program is cost(f) + cost(g) + 1 bit for s0.
"""
import json
import math
import os

import numpy as np

from grammar import anf, cost_anf
from loop import SEQ, TAB, TAIL_FROM, cached_scan, make_split, nex, sim

SPACE = 131072
COST = [cost_anf(f)[0] for f in range(256)]
PROGRAMS = [(f, g, s0) for f in range(256) for g in range(256) for s0 in (0, 1)]
INDEX = {p: i for i, p in enumerate(PROGRAMS)}
F_MASK = [int(np.packbits([anf(g)[m] for m in range(8)]).tobytes()[0]) for g in range(256)]

# The probe the classifier reads: the first PROBE positions of a domain's training sample.
PROBE = 100


def program_bits(p):
    return COST[p[0]] + COST[p[1]] + 1


def domain_data(task, k):
    """The exact set, and the probe the classifier may read, for one domain."""
    ex = cached_scan(task, k)
    exact = {(p['f'], p['g'], p['s0']) for p in ex}
    tr, _va, _te = make_split(task, k, 4000, 1000, nex(k), seed=0)
    x = tr[0].argmax(2).reshape(-1)[:PROBE]
    y = tr[1].reshape(-1)[:PROBE]
    a = (x // 2).astype(np.int64)
    b = (x % 2).astype(np.int64)
    return exact, a, b, y.astype(np.int64)


def probe_hits(a, b, y):
    """How many of the probe's bits each program gets right, without scoring it on the set."""
    f = np.array([p[0] for p in PROGRAMS], dtype=np.int64)
    g = np.array([p[1] for p in PROGRAMS], dtype=np.int64)
    s = np.array([p[2] for p in PROGRAMS], dtype=np.int64)
    hits = np.zeros(SPACE, dtype=np.int64)
    for t in range(a.shape[0]):
        idx = a[t] * 4 + b[t] * 2 + s
        hits += (TAB[g, idx] == y[t])
        s = TAB[f, idx]
    return hits


class Arm:
    """One stored object: its description in bits, and the key it sorts the space by."""

    name = 'arm'
    bits = 0

    def key(self):
        raise NotImplementedError


class Fixed(Arm):
    """The baseline: the lexicographic order, nothing stored."""

    name = 'fixed'

    def observe(self, examined, answer):
        pass

    def key(self):
        return np.array([p[0] * 512 + p[1] * 2 + p[2] for p in PROGRAMS])


class Penalty(Arm):
    """1. GLS: demote the output shapes that were common among the programs examined and rejected."""

    name = 'penalty'

    def __init__(self):
        self.seen = {}
        self.rejected = {}

    def observe(self, examined, answer):
        for p in examined:
            mask = F_MASK[p[1]]
            self.seen[mask] = self.seen.get(mask, 0) + 1
            if p != answer:
                self.rejected[mask] = self.rejected.get(mask, 0) + 1

    def penalty(self, mask):
        seen = self.seen.get(mask, 0)
        return 0.0 if not seen else self.rejected.get(mask, 0) / seen

    @property
    def bits(self):
        return sum(12 for mask in self.rejected if self.penalty(mask) > 0.0)

    def key(self):
        pen = np.array([self.penalty(F_MASK[g]) for (_f, g, _s0) in PROGRAMS])
        base = np.array([p[0] * 512 + p[1] * 2 + p[2] for p in PROGRAMS])
        # A demoted shape sorts after every shape that was not demoted, and the demotions are
        # ordered by how often they were rejected.
        return np.round(pen * 15) * 1e9 + base


class Patterns(Arm):
    """2. PILS: inject the (g, s0) pairs that recur among the elites as a block of candidates."""

    name = 'patterns'

    def __init__(self):
        self.count = {}

    def observe(self, examined, answer):
        k = (answer[1], answer[2])
        self.count[k] = self.count.get(k, 0) + 1

    def injected(self):
        return {k for k, n in self.count.items() if n >= 2}

    @property
    def bits(self):
        return sum(12 for _ in self.injected())

    def key(self):
        inj = self.injected()
        head = np.array([0 if (g, s0) in inj else 1 for (_f, g, s0) in PROGRAMS])
        base = np.array([p[0] * 512 + p[1] * 2 + p[2] for p in PROGRAMS])
        return head * 1e9 + base


class Delta(Arm):
    """3. The delta between two elites: promote candidates that match an elite off the delta."""

    name = 'delta'

    def __init__(self):
        self.elites = []

    def observe(self, examined, answer):
        self.elites.append(answer)

    @property
    def bits(self):
        if len(self.elites) < 2:
            return 0
        a, b = self.elites[-2], self.elites[-1]
        differing = [i for i in range(3) if a[i] != b[i]]
        return 17 + 2 + 9 * len(differing)

    def key(self):
        base = np.array([p[0] * 512 + p[1] * 2 + p[2] for p in PROGRAMS])
        if len(self.elites) < 2:
            return base
        a, b = self.elites[-2], self.elites[-1]
        keep = [i for i in range(3) if a[i] == b[i]]
        if not keep:
            return base
        head = np.array([0 if all(p[i] == a[i] for i in keep) else 1 for p in PROGRAMS])
        return head * 1e9 + base


class Classifier(Arm):
    """4. A threshold on a 100-bit probe predicts exactness without the full evaluation."""

    name = 'classifier'

    def __init__(self):
        self.threshold = PROBE + 1  # nothing passes until a domain has been seen
        self.hits = []              # the probe's hits, one array a domain already solved
        self.labels = []            # whether each program was exact there

    def observe_domain(self, hits, exact):
        label = np.zeros(SPACE, dtype=bool)
        for p in exact:
            label[INDEX[p]] = True
        self.hits.append(hits)
        self.labels.append(label)

    def observe(self, examined, answer):
        pass

    def fit(self):
        """The threshold that maximises balanced accuracy on the domains already seen."""
        if not self.hits:
            return
        h = np.concatenate(self.hits)
        e = np.concatenate(self.labels)
        pos = int(e.sum())
        neg = int(len(e) - pos)
        if pos == 0 or neg == 0:
            return
        best = (-1.0, self.threshold)
        for t in range(PROBE + 1):
            above = h >= t
            tp = int((above & e).sum())
            fp = int((above & ~e).sum())
            score = 0.5 * tp / pos + 0.5 * (neg - fp) / neg
            if score > best[0]:
                best = (score, t)
        self.threshold = best[1]

    @property
    def bits(self):
        return 0 if self.threshold > PROBE else 6

    def key(self, hits):
        head = (hits < self.threshold).astype(np.float64)
        base = np.array([p[0] * 512 + p[1] * 2 + p[2] for p in PROGRAMS])
        return head * 1e9 + base


class Composite(Arm):
    """The four rules over one examined archive, the archive described once."""

    name = 'composite'

    def __init__(self, rejects=32):
        self.penalty = Penalty()
        self.patterns = Patterns()
        self.delta = Delta()
        self.classifier = Classifier()
        self.rejects = rejects
        self.archive = []      # (program, is_elite)
        self.hits = None

    def observe(self, examined, answer):
        self.penalty.observe(examined, answer)
        self.patterns.observe(examined, answer)
        self.delta.observe(examined, answer)
        for p in examined[: self.rejects]:
            self.archive.append((p, False))
        self.archive.append((answer, True))

    def observe_domain(self, hits, exact):
        self.classifier.observe_domain(hits, exact)

    def fit(self):
        self.classifier.fit()

    @property
    def archive_bits(self):
        return sum(program_bits(p) + 1 for p, _elite in self.archive)

    @property
    def bits(self):
        # One description: the archive, the four rules' parameters, and the four weights that
        # combine them (3 bits each, so a weight of 0..7).
        return (self.archive_bits + self.penalty.bits + self.patterns.bits
                + self.delta.bits + self.classifier.bits + 12)

    def key(self, hits=None):
        base = np.array([p[0] * 512 + p[1] * 2 + p[2] for p in PROGRAMS])
        score = np.zeros(SPACE)
        # 1. demote the shapes that were common among the rejects
        pen = np.array([self.penalty.penalty(F_MASK[g]) for (_f, g, _s0) in PROGRAMS])
        score += np.round(pen * 15)
        # 2. inject the patterns
        inj = self.patterns.injected()
        score -= np.array([1.0 if (g, s0) in inj else 0.0 for (_f, g, s0) in PROGRAMS])
        # 3. promote what matches an elite off the delta
        if len(self.delta.elites) >= 2:
            a, b = self.delta.elites[-2], self.delta.elites[-1]
            keep = [i for i in range(3) if a[i] == b[i]]
            if keep:
                score -= np.array([1.0 if all(p[i] == a[i] for i in keep) else 0.0
                                   for p in PROGRAMS])
        # 4. promote what the classifier expects to be exact
        if hits is not None and self.classifier.threshold <= PROBE:
            score -= (hits >= self.classifier.threshold).astype(np.float64)
        return score * 1e6 + base


def run_arm(arm, domains, kind):
    """Walk the sequence with one arm. Returns its rows and the programs it examined."""
    rows = []
    for i, (task, k, note) in enumerate(domains):
        exact, a, b, y = DOMAINS[(task, k)]
        hits = HITS[(task, k)] if kind in ('classifier', 'composite') else None
        if kind in ('classifier', 'composite'):
            arm.fit()
            order = np.argsort(arm.key(hits), kind='stable')
        else:
            order = np.argsort(arm.key(), kind='stable')
        m = None
        examined = []
        for pos in order:
            p = PROGRAMS[int(pos)]
            examined.append(p)
            if p in exact:
                m = len(examined)
                answer = p
                break
        if m is None:
            rows.append(dict(i=i + 1, task=f'{task}{k}', note=note, m=SPACE, found=False,
                             cost=0, store=arm.bits))
            break
        if kind in ('classifier', 'composite'):
            arm.observe_domain(hits, exact)
        arm.observe(examined, answer)
        rows.append(dict(i=i + 1, task=f'{task}{k}', note=note, m=m, found=True,
                         cost=program_bits(answer), store=arm.bits,
                         f=answer[0], g=answer[1], s0=answer[2],
                         base_fixed=BASE_FIXED[(task, k)]))
    return rows


def totals(rows):
    search = sum(math.log2(r['m']) for r in rows)
    program = sum(r['cost'] for r in rows)
    store = rows[-1]['store'] if rows else 0
    return dict(program=program, search=search, store=store,
                j=program + search + store, exact=sum(1 for r in rows if r['found']))


DOMAINS = {}
HITS = {}
BASE_FIXED = {}


def prepare():
    for task, k, _note in SEQ:
        DOMAINS[(task, k)] = domain_data(task, k)
        exact, a, b, y = DOMAINS[(task, k)]
        HITS[(task, k)] = probe_hits(a, b, y)
        first = min(exact, key=lambda p: (p[0], p[1], p[2]))
        BASE_FIXED[(task, k)] = INDEX[first] + 1


def main():
    prepare()
    out = {}
    print('%-12s %6s %8s %10s %10s %10s' % ('arm', 'exact', 'program', 'search', 'store', 'J'))
    for kind, arm in [('fixed', Fixed()), ('penalty', Penalty()), ('patterns', Patterns()),
                      ('delta', Delta()), ('classifier', Classifier()),
                      ('composite8', Composite(8)), ('composite32', Composite(32)),
                      ('composite64', Composite(64))]:
        rows = run_arm(arm, SEQ, kind)
        t = totals(rows)
        out[kind] = dict(rows=rows, totals=t)
        print('%-12s %6d %8.1f %10.1f %10d %10.1f' % (kind, t['exact'], t['program'],
                                                       t['search'], t['store'], t['j']))
        for r in rows:
            print('   %2d %-8s m %6d %s' % (r['i'], r['task'], r['m'], r['note']))
    json.dump(out, open('results/arms.json', 'w'), indent=1)
    return out


if __name__ == '__main__':
    main()
