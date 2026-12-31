"""n4ne.fourpoint: the bosonised four-point correlator against explicit sums, its weights, and its polygon limit against the
squared amplitude at a frozen point of the correlahedron space."""
import itertools
import random
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from n4ne import fourpoint as co, generic  # noqa: E402
from n4ne.correlahedron import frozen_point  # noqa: E402
from n4ne.field import GF  # noqa: E402
from n4ne.fgraphs import published_fgraphs as co_graphs  # noqa: E402
from n4ne.lightlike import load_fgraphs  # noqa: E402
from n4ne.linalg import det  # noqa: E402

P = 2147483647


@pytest.fixture(scope="module", autouse=True)
def library():
    r = subprocess.run(["make", "-C", str(ROOT / "native"), "cpu"], capture_output=True, text=True)
    if r.returncode:
        pytest.skip("cannot build the native programs: " + r.stderr[-300:])


def point(N, seed):
    g = random.Random(seed)
    vec = lambda: [g.randrange(P) for _ in range(2 * N)]
    return [[vec(), vec()] for _ in range(N)], [vec() for _ in range(2 * N - 4)]


def explicit(x2, N, graphs):
    """The sum over the distinct labelled graphs, term by term."""
    tot = 0
    for edges, num, c, *_ in graphs:
        seen = set()
        for s in itertools.permutations(range(N)):
            seen.add((tuple(sorted(tuple(sorted((s[a], s[b]))) for a, b in edges)),
                      tuple(sorted((tuple(sorted((s[a], s[b]))), m) for (a, b), m in num.items()))))
        for den, nu in seen:
            v = c.numerator * pow(c.denominator, -1, P)
            for q in den:
                v = v * pow(x2[q], -1, P) % P
            for q, m in nu:
                v = v * pow(x2[q], m, P) % P
            tot += v
    return tot % P


def test_one_loop_formula():
    """EHM eqs. (25), (28): <X_1..X_5>^4 / prod <Y X_i X_j>, with every bracket a 10 x 10 determinant."""
    X, Y = point(5, 1)
    F = GF(P)
    f = lambda rows: det([[F(x) for x in r] for r in rows]).v
    v = pow(f([a for q in X for a in q]), 4, P)
    for i in range(5):
        for j in range(i + 1, 5):
            v = v * pow(f(Y + X[i] + X[j]), -1, P) % P
    G = load_fgraphs(1)
    assert co.correlator(X, Y, G, P) * pow(G[0][2].numerator, -1, P) % P == v * pow(G[0][2].denominator, -1, P) % P != 0


@pytest.mark.parametrize("L", [2, 3])
def test_explicit_sum(L):
    X, Y = point(4 + L, L)
    G = load_fgraphs(L)
    d, x2 = co.brackets(X, Y, P)
    assert co.correlator(X, Y, G, P) == pow(d, 4, P) * explicit(x2, 4 + L, G) % P != 0


@pytest.mark.parametrize("L", [4, 5])
def test_symmetry_and_weights(L):
    N = 4 + L
    X, Y = point(N, 10 + L)
    G = load_fgraphs(L)
    a = co.correlator(X, Y, G, P)
    X2 = [X[3], X[0]] + [X[i] for i in range(N) if i not in (0, 3)]
    X3 = [[[(2 * u + 5 * v) % P for u, v in zip(*X[0])], [(u + 3 * v) % P for u, v in zip(*X[0])]]] + X[1:]     # GL(2), det = 1
    Y2 = [[7 * y % P for y in Y[0]], [(u + 4 * v) % P for u, v in zip(Y[1], Y[0])]] + Y[2:]                    # det = 7
    b, c, e = co.correlator([X2, X3, X], [Y, Y, Y2], G, P)
    assert a == b == c != 0
    # weight -4 in every point: N(N - 1)/2 pairs would give 4N/2 net factors <Y X_i X_j>^-1
    assert e * pow(7, 2 * N, P) % P == a


@pytest.mark.parametrize("n", [6, 7, 8])
def test_polygon_limit_is_the_squared_amplitude(n):
    """At the frozen point of EHM eq. (53) the adjacent brackets vanish, and lim xi F = (1/2) sum_k A_k * A_{n-4-k} / A_{n-4} with the
    bosonised amplitudes at (Zhat, Yhat). A changed coefficient is rejected."""
    g = random.Random(n)
    Zh = [[g.randrange(P) for _ in range(n)] for _ in range(n)]
    Yh = [[g.randrange(P) for _ in range(n)] for _ in range(n - 4)]
    F = GF(P)
    Y, X = frozen_point([[F(x) for x in z] for z in Zh], [[F(x) for x in y] for y in Yh], F)
    _, x2 = co.brackets(X, Y, P)
    assert all((x2[q] == 0) == (q[1] - q[0] in (1, n - 1)) for q in x2)
    G = load_fgraphs(n - 4)
    rhs = generic.squared(Zh, Yh, P) * pow(2 * generic.tree(Zh, Yh, P), -1, P) % P
    x2 = {q: v for q, v in x2.items() if v}
    assert co.polygon_limit(x2, n, G, P) == rhs != 0
    bad = [(G[0][0], G[0][1], G[0][2] + 1)] + G[1:]
    assert co.polygon_limit(x2, n, bad, P) != rhs


def test_high_numerator_powers():
    """The 7-loop f-graph with a numerator edge of multiplicity 5: conformal weight 4 at every point, which a wrong power would spoil."""
    g = [x for x in co_graphs(7) if max(x[1].values(), default=0) == 5]
    assert len(g) == 1
    rng = random.Random(5)
    x2 = {(i, j): rng.randrange(1, P) for i in range(11) for j in range(i + 1, 11)}
    lam = [rng.randrange(1, P) for _ in range(11)]
    y2 = {(i, j): v * lam[i] * lam[j] % P for (i, j), v in x2.items()}
    a, b = (int(co.graph_values(q, 11, g, P)[0]) for q in (x2, y2))
    s = 1
    for l in lam:
        s = s * pow(l, -4, P) % P
    assert a and b == a * s % P
