"""The double cuts of the crossing pairs of boxes on which x^2(l1,l2) = 0 as well: is there an order of the eight residues that avoids the
problem?  usage: crossing_branches.py [n ...]

On a crossing pair no term with a pole at x^2(l1,l2) = 0 can have the eight external poles, by planarity. A term with seven of them and this
pole could contribute where x^2(l1,l2) vanishes on the cut. It does not if the residue in one inverse propagator t is taken last, where
(1) x^2(l1,l2) depends on t to first order, so that it is not zero while the other seven residues are taken, and
(2) the seven other propagators are still a crossing configuration, so that no planar term has all of them and the pole.
The script looks for such a t on every double cut of the pairs used in fix_oneloop.py and fix_large.py, at one random external point."""
import itertools
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from n4ne.field import GF  # noqa: E402
from n4ne.linalg import det  # noqa: E402
from n4ne.oneloop import Quad, cut_lines, dot, line  # noqa: E402

p = 2147483647
F = GF(p)


def crossing(b, c, n):
    """No closed arc between consecutive elements of c contains b (three or four points each)."""
    return not any(all((x - c[i]) % n <= (c[(i + 1) % len(c)] - c[i]) % n for x in b) for i in range(len(c)))


def coefficient(L, l1, l2, m):
    """d(l1 l2) / dt_m, t_m = (l1 L_m), when the other three (l1 L_a) stay zero and l1 stays a line, up to a nonzero factor: the coefficient of
    L_m in the expansion of l2 on L and the two cut solutions l1."""
    E = [list(x) for x in L] + [list(x) for x in l1]
    E[m] = list(l2)
    return det(E)


for n in map(int, sys.argv[1:] or range(6, 11)):
    rng = random.Random(n)
    z = [[F(rng.randrange(p)) for _ in range(4)] for _ in range(n)]
    X = [line(z[i - 1], z[i]) for i in range(n)]
    boxes = list(itertools.combinations(range(n), 4))
    turn = lambda b, t: tuple(sorted((a + t) % n for a in b))
    first = boxes if n < 10 else [b for b in boxes if min(turn(b, t) for t in range(n)) == b] + [(2, 3, j, j + 1) for j in range(4, 8)]
    pairs = {tuple(sorted((b, c))) for b in first for c in boxes if crossing(b, c, n)}
    total = sum(crossing(b, c, n) for b, c in itertools.combinations_with_replacement(boxes, 2))
    Y = {b: cut_lines([X[a] for a in b]) for b in boxes}
    count, bad = Counter(), []
    for b, c in sorted(pairs):
        for i, j in itertools.product(range(2), repeat=2):
            if b == c and i == j:
                continue
            count["cuts"] += 1
            if dot(Y[b][i], Y[c][j]) != 0:
                continue
            count["with x^2(l1,l2) = 0"] += 1
            good = [(d[m]) for d, e, l, k in ((b, c, Y[b], Y[c][j]), (c, b, Y[c], Y[b][i])) for m in range(4)
                    if crossing([a for a in d if a != d[m]], e, n) and coefficient([X[a] for a in d], l, k, m) != 0]
            count["of these with a good last residue"] += bool(good)
            if not good:
                bad.append((b, i, c, j))
    print(f"n = {n}: crossing pairs {total}, used {len(pairs)}; {dict(count)}; without: {bad[:3]}", flush=True)
