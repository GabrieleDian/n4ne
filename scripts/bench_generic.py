"""Time per kinematic point of generic bosonised products (trees, and a one-loop integrand times a tree), one core: native library, and for
trees the Python prototype where it is short. Every native value is compared with the recursion started from another leg.
usage: bench_generic.py [seconds per case]"""
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from n4ne import bosonised as bz, generic  # noqa: E402
from n4ne.bcfw import amplitude, narayana, originals  # noqa: E402
from n4ne.field import GF  # noqa: E402

P = 2**61 - 1
CASES = [(8, 2, 0), (8, 3, 1), (10, 3, 0), (10, 4, 2), (10, 5, 2), (12, 4, 0), (12, 4, 2), (12, 6, 3), (12, 8, 4), (13, 6, 3), (14, 4, 2), (14, 6, 3)]
limit = float(sys.argv[1]) if len(sys.argv) > 1 else 3.0
print("| n | K | sectors | pairs of diagrams | native, ms per point | Python, ms per point | ratio |\n|---|---|---|---|---|---|---|")
for n, K, k1 in CASES:
    rng = random.Random(n * 100 + K)
    Z = [[rng.randrange(P) for _ in range(K + 4)] for _ in range(n)]
    Y = [[rng.randrange(P) for _ in range(K + 4)] for _ in range(K)]
    pairs = narayana(n, k1) * narayana(n, K - k1)
    t, reps = time.perf_counter(), 0
    while reps == 0 or (time.perf_counter() - t < limit / 3 and reps < 2000):
        v = generic.product(Z, Y, k1, P)
        reps += 1
    native = (time.perf_counter() - t) / reps * 1e3
    if v != generic.product(Z[1:] + Z[:1], Y, k1, P):
        raise SystemExit(f"n = {n}, K = {K}, k1 = {k1}: the rotated recursion disagrees")
    py = None
    if pairs < 3e4:
        F = GF(P)
        t = time.perf_counter()
        zh, w = bz.frame([[F(x) for x in r] for r in Z], [[F(x) for x in r] for r in Y], F)
        tw = originals(zh, F)
        B = amplitude(tw, K - k1, F)
        u = bz.stacked_value([(s * q, c + d) for s, c in amplitude(tw, k1, F) for q, d in B], w).v
        py = (time.perf_counter() - t) * 1e3
        if u != v:
            raise SystemExit("Python disagrees")
    print(f"| {n} | {K} | {k1} x {K - k1} | {pairs:,} | {native:.3g} | {'' if py is None else f'{py:.3g}'} | {'' if py is None else f'{py / native:.0f}'} |", flush=True)
LOOP = [(8, 0, 0), (8, 2, 2), (8, 4, 2), (10, 3, 3), (10, 6, 3), (12, 0, 0), (12, 4, 4), (12, 8, 4), (14, 0, 0), (14, 3, 3), (16, 2, 2), (20, 0, 0), (20, 1, 1)]
print("\nOne loop:\n\n| n | K | sectors | ms per point |\n|---|---|---|---|")
for n, K, k1 in LOOP:
    rng = random.Random(n * 100 + K)
    Z, Y, AB = [[[rng.randrange(P) for _ in range(K + 4)] for _ in range(a)] for a in (n, K, 2)]
    t, reps = time.perf_counter(), 0
    while reps == 0 or (time.perf_counter() - t < limit / 3 and reps < 2000):
        v = generic.product(Z, Y, k1, P, loop=AB)
        reps += 1
    native = (time.perf_counter() - t) / reps * 1e3
    if v != generic.product(Z[1:] + Z[:1], Y, k1, P, loop=AB):
        raise SystemExit(f"n = {n}, K = {K}, k1 = {k1}, one loop: the rotated value disagrees")
    print(f"| {n} | {K} | {k1} (one loop) x {K - k1} | {native:.3g} |", flush=True)
