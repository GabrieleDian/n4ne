#!/usr/bin/env python3
"""Null-polygon limits of the five-point l-loop integrand (l = 1, 2, 3) of arXiv:2612.17527 from localised on-shell diagrams.

    lim prod_{i=1}^k x^2_{i,i+1}  F_5^(l)  =  prod_{i=1}^k y^2_{i,i+1}  [ (A_k^2)^(L) ]_{rho^4 at the m = k-5 polygon integration points}

with L = l - m loop points off the polygon (eq. polygonLimit there). L = 0 (trees) and L = 1 (one-loop integrands) are checked:
(l, k) = (1,5), (1,6), (2,6), (2,7), (3,7), (3,8), for all inequivalent positions of the integration points on the polygon.

Left side: the published files correlator{6,7,8}cpp.m (or small.m) of the ancillary files, read as they are; the invariants are evaluated from
their definition by n4ne.superinv (determinants) and summed over the permutations that survive the projection. No code of that paper is used.
Right side: n4ne.fivepoint.five_point_limit. The component of a stacked pair of diagrams is one 4m x 4m determinant; no Grassmann algebra.
Nothing is fitted: the ratio must be 1.

Controls that must fail: the products of two non-MHV factors left out; one coefficient of the correlator (the middle term) changed by one unit.

USAGE   python3 scripts/fivepoint_limits.py ANC l k [points] [prime index]       ANC = the folder anc/ of the arXiv source
"""
import itertools
import os
import random
import re
import sys
import time

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))
from n4ne.fivepoint import five_point_limit                         # noqa: E402
from n4ne.superinv import Oracle, OracleTables                      # noqa: E402

PRIMES = (2147483647, 2147483629, 2147483587, 2147483579)


# ------------------------------------------------------------------ the published correlator
def read(path):
    """prefactor and the list of (coefficient, invariant, [((i, j), power)], eps labels or None)"""
    text = re.sub(r"\(\*.*?\*\)", "", open(path).read(), flags=re.S)
    head, body = text.split("(\n", 1) if "(\n" in text else text.split("(", 1)
    num = re.search(r"(-?\d+)\s*/\s*(\d+)", head)
    pre = (int(num.group(1)), int(num.group(2)))
    out = []
    ints = lambda s: tuple(int(q) for q in re.findall(r"\d+", s))
    for m in re.finditer(r"\((-?\d+)\)\*(Inv\[.*?\]\])((?:\*(?:xxx|epsx)\[\{[\d, ]+\}\](?:\^\d+)?)*)", body):
        chains = [ints(c) for c in re.findall(r"x\[([\d, ]+)\]", m.group(2))]
        inv = ("4", chains[0]) if len(chains) == 1 else ("2",) + tuple(chains)
        xx = [(ints(a), int(b or 1)) for a, b in re.findall(r"xxx\[\{([\d, ]+)\}\](?:\^(\d+))?", m.group(3))]
        ep = re.findall(r"epsx\[\{([\d, ]+)\}\]", m.group(3))
        assert len(ep) <= 1
        out.append((int(m.group(1)), inv, xx, ints(ep[0]) if ep else None))
    assert len(out) == body.count("Inv["), (len(out), body.count("Inv["))
    return pre, out


def integrand_numerator(pre, terms, tb, n):
    """sum over S_n of the terms, invariants with an outer label > 5 set to zero, times the prefactor (mod p)"""
    p = tb.p
    allp = np.array(list(itertools.permutations(range(n))), dtype=np.int64)
    tot = 0
    cache = {}
    for t in sorted(terms, key=lambda t: t[1]):
        inv = t[1]
        outer = tuple(sorted(set(inv[1]) if inv[0] == "4" else {inv[1][0], inv[1][-1], inv[2][0], inv[2][-1]}))
        if outer not in cache:
            cache[outer] = allp[(allp[:, [q - 1 for q in outer]] < 5).all(axis=1)]
        tot += t[0] * tb.symmetrised([t], cache[outer])[0]
    return tot * pre[0] * pow(pre[1], -1, p) % p


# ------------------------------------------------------------------ kinematics
def placements(k):
    """the positions (0-based) of the k - 5 integration points on the k-gon, up to rotations and reflections"""
    seen, out = set(), []
    for c in itertools.combinations(range(k), k - 5):
        orb = {tuple(sorted((s * x + r) % k for x in c)) for s in (1, -1) for r in range(k)}
        if not orb & seen:
            out.append(min(orb))
        seen |= orb
    return out


def point(l, k, pos, p, rnd):
    """twistor lines x and y of the 5 + l points; polygon order; labels are 0-based, 0..4 external"""
    n = 5 + l
    vec = lambda: [rnd.randrange(1, p) for _ in range(4)]
    Z = [vec() for _ in range(k)]
    ext, lag = iter(rnd.sample(range(5), 5)), iter(range(5, k))
    order = [next(lag) if i in pos else next(ext) for i in range(k)]
    x = [None] * n
    for i, q in enumerate(order):
        x[q] = [Z[i - 1], Z[i]]
    for q in range(k, n):
        x[q] = [vec(), vec()]
    y = [[vec(), vec()] for _ in range(n)]
    return Z, order, x, y


def main():
    anc, l, k = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    npts = int(sys.argv[4]) if len(sys.argv) > 4 else 2
    p = PRIMES[int(sys.argv[5]) if len(sys.argv) > 5 else 0]
    n, m, L = 5 + l, k - 5, l - (k - 5)
    assert L in (0, 1)
    rnd = random.Random(f"{l}-{k}-{p}")
    pre, corr = read(os.path.join(anc, "results", f"{n}points", f"correlator{n}cpp.m"))
    print(f"l = {l}, k = {k}, m = {m}, L = {L}; prime {p}; {len(corr)} terms", flush=True)
    bad = 0
    for pos in placements(k):
        for _ in range(npts):
            t0 = time.time()
            Z, order, x, y = point(l, k, pos, p, rnd)
            O = Oracle(x, y, p)
            mu = list(range(20, 4 * n))
            tb = OracleTables(O, mu, rnd)
            lhs = integrand_numerator(pre, corr, tb, n)
            edges = {tuple(sorted((order[i], order[i - 1]))) for i in range(k)}
            den = 1
            for e in itertools.combinations(range(n), 2):
                v = int(tb.xx[e])
                assert (v == 0) == (e in edges)
                den = den * (1 if e in edges else v) % p
            lhs = lhs * pow(den, -1, p) % p
            t1 = time.time()
            # the amplitudes
            yp, ins = [y[q] for q in order], [q >= 5 for q in order]
            loop = x[k] if L else None
            parts = five_point_limit(Z, yp, ins, p, loop, parts=True)
            rhs = sum(parts) % p
            ratio = lhs * pow(rhs, -1, p) % p
            ratio = ratio if ratio < p // 2 else ratio - p
            # controls: the products of two non-MHV factors left out; one coefficient of the correlator changed by one unit
            ctl = [(parts[0] + parts[-1]) % p != rhs] if m >= 2 else []
            t = len(corr) // 2
            one = integrand_numerator(pre, [(1,) + corr[t][1:]], tb, n)
            ctl.append(one != 0)
            ok = ratio == 1
            bad += not ok or not all(ctl)
            print(f"  positions {pos}, order {[q + 1 for q in order]}: ratio {ratio}, controls differ {ctl}, "
                  f"{t1 - t0:.1f}s + {time.time() - t1:.1f}s", flush=True)
    print("FAILED" if bad else "all ratios are 1", bad)
    return bad


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
