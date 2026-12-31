"""Time of gradient against one value of product modulo 2^61 - 1 at the same random points, one thread. python gradient_cost.py"""
import time
import numpy as np
from n4ne import gradient, product

P = 2**61 - 1


def best(f, reps=7):
    out = []
    for _ in range(reps):
        t = time.perf_counter(); f(); out.append(time.perf_counter() - t)
    return min(out)


if __name__ == "__main__":
    r = np.random.default_rng(1)
    print("  n  K k1 | components | gradient, ms: median, max over the points | one value mod p, ms | median ratio | estimated error: median, max")
    for n, K, k1 in [(7, 1, 0), (7, 2, 0), (8, 2, 0), (8, 3, 0), (8, 4, 2), (9, 3, 0), (10, 3, 0), (10, 4, 2)]:
        g, v, e = [], [], []
        for _ in range(15):
            Z, Y = r.integers(-60, 60, (n, K + 4)), r.integers(-60, 60, (K, K + 4))
            try: e.append(gradient(Z, Y, k1)[3])
            except ArithmeticError: continue
            g.append(best(lambda: gradient(Z, Y, k1))); v.append(best(lambda: product(Z.tolist(), Y.tolist(), k1, P)))
        print("%3d %2d %2d | %4d | %.2f %.2f | %.3f | %.1f | %.0e %.0e" % (n, K, k1, (n + K) * (K + 4), 1e3 * np.median(g), 1e3 * max(g), 1e3 * np.median(v), np.median(np.array(g) / v), np.median(e), max(e)))
