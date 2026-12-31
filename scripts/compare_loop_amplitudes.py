"""Our trees and one-loop integrands against the Mathematica package loop_amplitudes (arXiv:1303.4734), which obtains them from the BCFW
recursion: values at the same rational points, and times. usage: compare_loop_amplitudes.py <loop_amplitudes.m> <work dir> n,k[,loops] [...]
Without loops both the tree and the one-loop integrand are compared. The values must be equal for trees and opposite at one loop, where the
sign conventions differ, in every case; a timeout counts as a failure."""
import random
import subprocess
import sys
import time
from fractions import Fraction
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from n4ne import tree  # noqa: E402
from n4ne.field import GF, residue  # noqa: E402
from n4ne.linalg import det  # noqa: E402

P = [2**61 - 1, 2147483629]
if len(sys.argv) < 4:
    sys.exit(__doc__)
package, work, cases = sys.argv[1], Path(sys.argv[2]), [tuple(map(int, a.split(","))) for a in sys.argv[3:]]
work.mkdir(parents=True, exist_ok=True)
rng = random.Random(7)
m = lambda a, b: [[rng.randint(-9, 9) for _ in range(b)] for _ in range(a)]
wl = lambda x: "{" + ",".join(map(wl, x)) + "}" if isinstance(x, (list, tuple)) else str(x)


def point(n):
    """z_1..z_n, X_1, X_2, A, B with no vanishing <i j k l> of external twistors: at small integers one often vanishes, and most of them are
    spurious poles of the single terms."""
    while True:
        z = m(n + 4, 4)
        if all(det([[GF(P[0])(x) for x in z[i]] for i in c]) != 0 for c in combinations(range(n), 4)):
            return z


pts = [(n, k, point(n), m(k, n), list(l) or [0, 1]) for n, k, *l in cases]
(work / "points.m").write_text(wl(pts))
subprocess.run(["math", "-noprompt", "-script", str(Path(__file__).with_suffix(".wl")), package, str(work / "points.m"), str(work / "out.tsv")],
               check=True, capture_output=True)
rows = [r.split("\t") for r in (work / "out.tsv").read_text().splitlines()]
cases = [(n, k, z, w, l) for n, k, z, w, ls in pts for l in ls]
assert len(rows) == len(cases), "Mathematica did not finish"
print("| n | k | loops | terms (Mathematica) | generation, s | exact evaluation, s | machine precision, s | "
      "this library, one core, ms | equal at both primes |\n|" + "---|" * 9)
ok = True
for r, (n, k, z, w, l) in zip(rows, cases):
    Z = [[w[a][i] for a in range(k)] + z[i] for i in range(n)]
    Y = [[int(i == j) for j in range(k + 4)] for i in range(k)]
    AB = [[0] * k + z[n + 2], [0] * k + z[n + 3]] if l else None
    assert list(map(int, r[:3])) == [n, k, l], f"Mathematica returned the case {r[:3]} instead of {(n, k, l)}"
    agree, best = r[7] != "timeout", 1e9
    for p in P if agree else []:
        for _ in range(6 if p == P[0] else 1):
            t = time.perf_counter()
            x = tree(Z, Y, p, loop=AB)
            if p == P[0]:
                best = min(best, time.perf_counter() - t)
        agree &= x == (-1) ** l * residue(Fraction(r[7]), p) % p != 0             # the package has the opposite sign at one loop
    ok &= agree
    print(f"| {n} | {k} | {l} | {int(r[3]):,} | {float(r[4]):.3g} | {float(r[5]):.3g} | {float(r[6]):.3g} | {best * 1e3:.3g} | {r[7] if r[7] == 'timeout' else agree} |", flush=True)
print("ALL AGREE" if ok else "DISAGREEMENT")
sys.exit(not ok)
