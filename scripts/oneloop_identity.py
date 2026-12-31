"""sum_k L_{n,k}(l) * A_{n,r-k} = A_{n,r} lim xi^(n) F^(n-3), r = n - 4, at random points of bosonised space: the one-loop integrands of the
library against the correlator with one free point. usage: oneloop_identity.py <n> <points> <threads> <prime> [<prime> ...]
Controls: every sector k and every f-graph must contribute, so that a change of the weight of any sector, or of any one coefficient, spoils
the equality."""
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from n4ne import bosonised as bz, graph_values, published_fgraphs, product, tree  # noqa: E402
from n4ne.field import GF  # noqa: E402
from n4ne.lightlike import load_fgraphs  # noqa: E402
from n4ne.linalg import det  # noqa: E402

n, npts, th, *primes = map(int, sys.argv[1:])
K, ok = n - 4, bool(primes) and npts > 0
graphs = published_fgraphs(n - 3) if n <= 11 else load_fgraphs(n - 3)
for p in primes:
    F, rng = GF(p), random.Random(n * p)
    m = lambda a: [[rng.randrange(p) for _ in range(n)] for _ in range(a)]
    pts = [(m(n), m(K), m(2)) for _ in range(npts)]
    t0, lhs, A, x2 = time.time(), [], [], []
    for Z, Y, AB in pts:
        lhs.append([product(Z, Y, k, p, th, AB) for k in range(K + 1)])
        A.append(tree(Z, Y, p, th))
    t1 = time.time()
    for Z, Y, AB in pts:
        zh, _ = bz.frame([[F(x) for x in r] for r in Z + AB], [[F(x) for x in r] for r in Y], F)
        line = lambda i: (n, n + 1) if i == n else ((i - 1) % n, i)
        x2.append({(i, j): det([zh[q] for q in line(i) + line(j)]) for i in range(n + 1) for j in range(i + 1, n + 1)
                   if j == n or j - i not in (1, n - 1)})
    W = graph_values(x2, n + 1, graphs, p, n, th)
    t2 = time.time()
    c = [g[2].numerator * pow(g[2].denominator, -1, p) % p for g in graphs]
    for q in range(npts):
        rhs = sum(int(a) * b for a, b in zip(W[q], c)) * A[q] % p
        s = sum(lhs[q]) % p
        agree = s == rhs != 0
        sectors, limits = sum(x != 0 for x in lhs[q]), sum(int(w) != 0 for w in W[q])
        ok &= agree and A[q] != 0 and sectors == K + 1 and limits == len(graphs)
        print(f"n = {n}, p = {p}, point {q}: agrees {agree}, nonzero sectors {sectors} of {K + 1}, f-graphs with nonzero "
              f"limit {limits} of {len(graphs)}", flush=True)
    print(f"  {th} threads: amplitudes {t1 - t0:.1f} s, correlator {t2 - t1:.1f} s", flush=True)
print("ALL AGREE" if ok else "DISAGREEMENT")
sys.exit(not ok)
