"""Time per point of the bosonised correlator at a generic point (no limit), one core. usage: bench_correlator.py [largest loop order]"""
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from n4ne import correlator, published_fgraphs  # noqa: E402

p, r = 2147483647, random.Random(1)
m = lambda a, b: [[r.randrange(p) for _ in range(b)] for _ in range(a)]
print("| loops | points N | f-graphs | seconds per point, one core |\n|---|---|---|---|")
for L in range(1, int(sys.argv[1]) + 1 if len(sys.argv) > 1 else 7):
    N = L + 4
    g = published_fgraphs(L)
    X, Y, best = [m(2, 2 * N) for _ in range(N)], m(2 * N - 4, 2 * N), 1e9
    for _ in range(3):
        t = time.perf_counter()
        correlator(X, Y, g, p)
        best = min(best, time.perf_counter() - t)
        if best > 60:
            break
    print(f"| {L} | {N} | {len(g)} | {best:.3g} |", flush=True)
