#!/usr/bin/env python3
"""Count the store from the checkpoint on disk, without reading a number out of the binary.

    python3 tools/verify_store.py ckpt/bw4.bin 6 [7244]

The store is what the model ships: a cell the quantizer packed costs six bits, one 64-bit scale a group, and
every cell no quantizer touched costs eight bits. The shapes are solved from the header and the cell count,
so a file read at the wrong shape fails here instead of agreeing with a wrong number.

What this proves: the cell count and the store's arithmetic. What it does not prove: the choice of rules
itself - six bits, one group a row, a scale at 64 bits - which are the tree's definitions and are applied
here as they are written there.
"""
import math
import struct
import sys

PACKED = {0, 3, 4, 5, 6, 7, 8, 10, 12, 13, 14, 15, 16}


def shapes(alphabet, d, max_len, cells):
    """The 27 fields, with the feed-forward width solved from the cell count.

    `convq`/`convk`/`convv` (`d * CONV`), `gate` (`GATE`) and the second layer's fields (`LAYERS`) are not in
    the header, so a file written with any of them does not close and says so instead of guessing.
    """
    fixed = 11 * d * d + 2 * alphabet * d + max_len * d + 4 * d + d
    rest = cells - fixed
    if rest <= 0 or rest % (2 * d + 1):
        raise SystemExit(f"the shapes do not close: {cells} cells, {rest} left over {2 * d + 1}, and CONV, GATE, LAYERS and the shared keys are not in the header")
    ff = rest // (2 * d + 1)
    return ff, [
        ("embed", alphabet * d), ("lift", 4 * d), ("pos", max_len * d),
        ("wq1", d * d), ("wk1", d * d), ("wv1", d * d), ("wo1", d * d), ("wc", d * d),
        ("w1", ff * d), ("c1", ff), ("w2", d * ff), ("c2", d),
        ("w1b", 0), ("w2b", 0), ("c1b", 0), ("c2b", 0),
        ("wq2", d * d), ("wk2", d * d), ("wv2", d * d), ("wo2", d * d),
        ("head", alphabet * d), ("pred", d * d), ("chan", d * d),
        ("convq", 0), ("convk", 0), ("convv", 0), ("gate", 0),
    ]


def main(argv):
    if len(argv) < 2:
        raise SystemExit(__doc__)
    path = argv[1]
    quant = int(argv[2]) if len(argv) > 2 else 0
    expect = int(argv[3]) if len(argv) > 3 else None

    raw = open(path, "rb").read()
    if len(raw) < 24:
        raise SystemExit("the file is shorter than its header")
    alphabet, d, max_len = struct.unpack_from("<QQQ", raw, 0)
    body = len(raw) - 24
    if body % 8:
        raise SystemExit("the body is not whole doubles")
    cells = body // 8
    ff, fields = shapes(alphabet, d, max_len, cells)
    if sum(n for _, n in fields) != cells:
        raise SystemExit(f"the shapes sum to {sum(n for _, n in fields)} and the file holds {cells}")

    rows = [d, 0, d, d, d, d, d, d, ff, 0, d, 0, ff, d, 0, 0, d, d, d, d, d, d, d, d, d, 0, 0, 0, d]
    steps = (1 << (quant - 1)) - 1 if quant > 0 else 0
    bits = packed = groups = loose = 0
    for i, (_, n) in enumerate(fields):
        if n == 0:
            continue
        width = rows[i] or n
        inn = ff if i == 10 else d
        if quant > 0 and i in PACKED and inn and n >= inn and steps <= 127:
            g = math.ceil(n / width)
            packed += n
            groups += g
            bits += 6 * n + 64 * g
        else:
            loose += n
            bits += 8 * n
    v = math.ceil(bits / 8)
    match = "" if expect is None else f"|expect {expect}|match {int(expect == v)}"
    print(f"STORE|{path}|quant {quant}|cells {cells}|alphabet {alphabet}|d {d}|ff {ff}|max word {max_len}|packed cells {packed}|groups {groups}|loose cells {loose}|bits {bits}|V {v} bytes{match}|measured")
    if expect is not None and expect != v:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
