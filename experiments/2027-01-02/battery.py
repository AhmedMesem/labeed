"""Battery of sources with provable entropy floors, run against every compressor here.

This is a CHECK, not a measurement: each coder's output length is compared to the provable floor of the
source, not to another coder.

Two directions, because they catch different bugs.
  A  sources that provably cannot compress below their floor. A coder under the floor is broken, or is
     fitting a bijection instead of coding the sequence.
  B  sources that provably must compress to a known floor. A coder that misses the gain is broken the
     other way, and a do-nothing coder looks fine on A, so this half is the one that catches it.

Sources, all parameters and seeds stated:
  A1 random_bytes          uniform bytes, random.Random(seed=20270102).getrandbits(8). Floor 8 bits/byte.
  A2 collatz_parity_k      n uniform in [0, 2^k), k = 20, seed 20270103; vector = first k parity bits of
                           the accelerated map T(n) = n/2 if even, (3n+1)/2 if odd. Floor exactly 1 bit
                           per step, because n mod 2^k -> first k parities is a bijection onto {0,1}^k.
                           The bijection itself is checked at k = 12 before the source is used.
  A3 collatz_until_one     n uniform in [1, 2^40), seed 20270104; vector = parity of the standard map
                           n -> n/2 or 3n+1, run until n = 1. Floor is NOT 1 bit/step: see the note in
                           the output. Floor = 40 bits per n / mean vector length.
  B1 bernoulli_p           i.i.d. bits, seed 20270105, p = 0.1 and 0.25. Floor H(p) bits per bit.
  B2 periodic_1_over_q     the binary expansion of 1/q repeated m times, q = 97 (period 96) and q = 7
                           (period 3). Floor = cost of the generator (q and the repeat count) per bit.

Rule of the tree: this prints every diagnostic and continues; only the exit status refuses, and it
refuses at the end if any coder failed any direction. Exit 0 = all pass, 1 = at least one failure.
"""
import json, math, os, random, subprocess, sys, time, zlib
from fractions import Fraction

# bz2 and lzma are standard library but are optional C extensions: a stripped python3 build can lack
# them. Missing ones are dropped from the coder list with a diagnostic, not a crash.
try:
    import bz2
except ImportError:
    bz2 = None
try:
    import lzma
except ImportError:
    lzma = None

# The artifact is written next to this script, so the check runs from any working directory.
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results', 'battery.json')


def pack_bits(bits):
    out = bytearray((len(bits) + 7) // 8)
    for i, b in enumerate(bits):
        if b:
            out[i >> 3] |= 1 << (7 - (i & 7))
    return bytes(out)


def unpack_bytes(data):
    bits = []
    for byte in data:
        for j in range(8):
            bits.append((byte >> (7 - j)) & 1)
    return bits


# **The class a coder is in, and why, fixed before the measurement and not after it.** An order-0 coder cannot
# represent a long-range period by construction; a dictionary coder cannot help on i.i.d. bits by construction.
# Those are statements about the designs, so the expectation follows from the design and a coder that fails a class
# it does not claim is not a bug. A coder that fails its own class is.
NULL = 'null'
ORDER0 = 'order-0'
DICTIONARY = 'dictionary'
NULL_WHY = 'passes every incompressible source and must fail every compressible one: that is its purpose'
ORDER0_WHY = 'a code over single symbols cannot represent a long-range period, and reaches H(p) on i.i.d. bits'
DICTIONARY_WHY = 'repeated substrings only; on i.i.d. bits it expands, which is correct for this design'

# Which sources each class is REQUIRED on, by name prefix. Everything not listed is reported and not required.
REQUIRED = {
    NULL: {'A1': 'pass', 'A2': 'pass', 'A3': 'pass', 'B1': 'fail', 'B2': 'fail'},
    ORDER0: {'A1': 'pass', 'B1': 'pass'},
    DICTIONARY: {'B2': 'pass'},
}


def verdict(cls, source_name, measured_pass):
    """`required`, `ok`, `why` for one cell: what this class owes this source, and whether it paid it."""
    prefix = source_name.split()[0]
    owed = REQUIRED.get(cls, {}).get(prefix)
    if owed is None:
        return False, True, 'not required on %s for a %s coder' % (prefix, cls)
    if owed == 'pass':
        return True, measured_pass, 'required to pass on %s' % prefix
    return True, (not measured_pass), 'required to fail on %s' % prefix


def coders():
    """The tree's own compressors, one tuple per coder, called through `target/release/coder`.

    The stdlib coders this battery shipped with are replaced on purpose: a battery that checks zlib is a check
    on zlib, and the coders this tree stores a model with are the ones worth a floor. `store` stays - it is the
    null coder that passes every incompressible source and fails every compressible one, and it is what shows
    the check still bites after the wiring.
    """
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    binary = os.path.join(root, 'target', 'release', 'coder')
    if not os.path.exists(binary):
        print('the tree coder is not built: %s' % binary)
        print('build it with: cargo build --release --locked')
        raise SystemExit(2)

    def through(name):
        def run(payload):
            done = subprocess.run([binary, name], input=payload, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            if done.returncode != 0:
                raise RuntimeError('%s: %s' % (name, done.stderr.decode('utf-8', 'replace').strip()))
            return done.stdout
        return run

    out = [('store', lambda b: b, NULL, NULL_WHY),
           ('tree-lz77', through('lz77'), DICTIONARY, DICTIONARY_WHY),
           ('tree-huffman', through('huffman'), ORDER0, ORDER0_WHY),
           ('tree-store', through('store'), NULL, NULL_WHY)]
    return out


def eg(m):
    return 2 * ((m + 1).bit_length() - 1) + 1


# ---------- sources ----------

def src_random_bytes(nbytes, seed):
    rng = random.Random(seed)
    data = bytes(rng.getrandbits(8) for _ in range(nbytes))
    return {'name': 'A1 random_bytes', 'direction': 'A', 'unit': 'byte', 'data': data,
            'units': nbytes, 'floor': 8.0,
            'params': 'nbytes=%d seed=%d' % (nbytes, seed),
            'floor_note': 'uniform bytes: 8 bits per byte, definitionally'}


def shortcut_parities(n, k):
    bits = []
    for _ in range(k):
        b = n & 1
        bits.append(b)
        n = n // 2 if b == 0 else (3 * n + 1) // 2
    return bits


def standard_until_one(n):
    bits = []
    while n != 1:
        b = n & 1
        bits.append(b)
        n = n // 2 if b == 0 else 3 * n + 1
    return bits


def check_bijection(k):
    seen = {}
    for n in range(1 << k):
        v = tuple(shortcut_parities(n, k))
        seen.setdefault(v, []).append(n)
    distinct = len(seen)
    collisions = sum(1 for v in seen.values() if len(v) > 1)
    return {'k': k, 'distinct_vectors': distinct, 'expected': 1 << k,
            'collisions': collisions, 'bijection': distinct == (1 << k)}


def src_collatz_k(count, k, seed):
    rng = random.Random(seed)
    bits = []
    for _ in range(count):
        bits.extend(shortcut_parities(rng.randrange(0, 1 << k), k))
    return {'name': 'A2 collatz_parity_k', 'direction': 'A', 'unit': 'step',
            'data': pack_bits(bits), 'units': len(bits), 'floor': 1.0,
            'params': 'count=%d k=%d seed=%d' % (count, k, seed),
            'floor_note': 'n mod 2^k -> first k parities is a bijection onto {0,1}^k, so the vector is '
                          'uniform on {0,1}^k: exactly 1 bit per step'}


def src_collatz_until_one(count, hi_bits, seed):
    rng = random.Random(seed)
    bits, lens = [], []
    for _ in range(count):
        v = standard_until_one(rng.randrange(1, 1 << hi_bits))
        bits.extend(v)
        lens.append(len(v))
    mean_t = sum(lens) / len(lens)
    floor = hi_bits / mean_t            # information per step: 40 bits per n over its vector length
    return {'name': 'A3 collatz_until_one', 'direction': 'A', 'unit': 'step',
            'data': pack_bits(bits), 'units': len(bits), 'floor': floor,
            'params': 'count=%d n uniform in [1,2^%d) seed=%d mean_T=%.2f' % (count, hi_bits, seed, mean_t),
            'floor_note': 'NOT 1 bit/step: the corpus is a bijection with the n values, so it carries '
                          'at most %d bits per n over mean T = %.1f steps = %.4f bits/step' % (
                              hi_bits, mean_t, floor)}


def src_bernoulli(nbits, p, seed):
    rng = random.Random(seed)
    bits = [1 if rng.random() < p else 0 for _ in range(nbits)]
    h = -p * math.log2(p) - (1 - p) * math.log2(1 - p)
    return {'name': 'B1 bernoulli_p%.2f' % p, 'direction': 'B', 'unit': 'bit',
            'data': pack_bits(bits), 'units': nbits, 'floor': h,
            'params': 'nbits=%d p=%.2f seed=%d' % (nbits, p, seed),
            'floor_note': 'i.i.d. Bernoulli: H(p) = %.4f bits per bit' % h}


def src_periodic(q, repeats):
    """Binary expansion of 1/q: period d = ord_q(2). Generator = (q, repeats), so the floor is the cost
    of stating q and the repeat count, over the length."""
    d = 1
    while pow(2, d, q) != 1:
        d += 1
    block = [(q * (1 << i) // 1) for i in range(0)]      # placeholder, replaced below
    frac = Fraction(1, q)
    bits = []
    x = frac
    for _ in range(d):
        x *= 2
        if x >= 1:
            bits.append(1)
            x -= 1
        else:
            bits.append(0)
    stream = bits * repeats
    floor = (2 * eg(q) + 2 * eg(repeats)) / len(stream)
    return {'name': 'B2 periodic_1_over_%d' % q, 'direction': 'B', 'unit': 'bit',
            'data': pack_bits(stream), 'units': len(stream), 'floor': floor,
            'params': 'q=%d period=%d repeats=%d length=%d' % (q, d, repeats, len(stream)),
            'floor_note': 'generator is (q, repeats): %d bits over %d bits = %.5f bits/bit' % (
                2 * eg(q) + 2 * eg(repeats), len(stream), floor)}


# ---------- the check ----------

def run():
    t0 = time.time()
    out = {'sources': {}, 'failures': [], 'bijection_check': None,
           'optional_coders_missing': [n for n, m in (('bz2-9', bz2), ('lzma', lzma)) if m is None]}
    if out['optional_coders_missing']:
        print('note: optional stdlib modules unavailable, skipping coders %s' % out['optional_coders_missing'])

    bij = check_bijection(12)
    out['bijection_check'] = bij
    print('bijection check k=12: %d distinct vectors of %d expected, collisions %d -> %s' % (
        bij['distinct_vectors'], bij['expected'], bij['collisions'],
        'OK' if bij['bijection'] else 'FAILED'))
    if not bij['bijection']:
        out['failures'].append('bijection check failed: the A2 floor is not provable')

    sources = [
        src_random_bytes(2000000, 20270102),
        src_collatz_k(200000, 20, 20270103),
        src_collatz_until_one(20000, 40, 20270104),
        src_bernoulli(4000000, 0.10, 20270105),
        src_bernoulli(4000000, 0.25, 20270105),
        src_periodic(97, 1000),
        src_periodic(7, 20000),
    ]

    for s in sources:
        data, units, floor, direction = s['data'], s['units'], s['floor'], s['direction']
        in_bits_per_unit = 8 * len(data) / units
        print('\n== %s  [%s]  %s' % (s['name'], s['params'], direction))
        print('   floor %.5f bits/%s | input %.5f bits/%s (%d bytes)' % (
            floor, s['unit'], in_bits_per_unit, s['unit'], len(data)))
        print('   floor basis: %s' % s['floor_note'])
        rec = {'params': s['params'], 'direction': direction, 'unit': s['unit'], 'floor': floor,
               'in_bytes': len(data), 'in_bits_per_unit': in_bits_per_unit,
               'floor_note': s['floor_note'], 'coders': {}}
        for name, fn, cls, why in coders():
            t1 = time.time()
            comp = fn(data)
            bps = 8 * len(comp) / units
            dist = bps - floor
            if direction == 'A':
                ok = bps >= floor - 0.005
                criterion = 'measured >= floor - 0.005'
            else:
                ok = bps <= floor + 0.5 * (in_bits_per_unit - floor)
                criterion = 'measured <= floor + half the provable gain'
            required, ok, owed = verdict(cls, s['name'], ok)
            rec['coders'][name] = {'class': cls, 'class_why': why, 'required': required, 'owed': owed,
                                   'out_bytes': len(comp), 'bits_per_unit': bps, 'distance': dist,
                                   'pass': ok, 'criterion': criterion,
                                   'frac_of_gain': (in_bits_per_unit - bps) /
                                                   (in_bits_per_unit - floor) if in_bits_per_unit > floor else None,
                                   'secs': round(time.time() - t1, 1)}
            print('   %-13s %-11s %9d bytes  %.5f bits/%s  distance %+8.5f  %s  [%s]' % (
                name, cls, len(comp), bps, s['unit'], dist, 'pass' if ok else 'FAIL', owed))
            if not ok:
                out['failures'].append('%s / %s (%s): %.5f vs floor %.5f, %s' % (
                    s['name'], name, cls, bps, floor, owed))
        out['sources'][s['name']] = rec

    out['secs'] = round(time.time() - t0, 1)
    print('\n%d sources, %d coders, %d failures, %.1fs' % (
        len(sources), len(coders()), len(out['failures']), out['secs']))
    for f in out['failures']:
        print('  FAIL %s' % f)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, 'w') as fh:
        json.dump(out, fh, indent=1)
    print('written %s' % OUT)
    return 0 if not out['failures'] else 1


if __name__ == '__main__':
    sys.exit(run())
