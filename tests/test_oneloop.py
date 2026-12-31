"""The one-loop integrands: known MHV integrand, Python reference, independence of the auxiliary line and of the starting leg, and
the light-like limit of the correlator with one free point."""
import random
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from n4ne import bosonised as bz, fourpoint as co, generic as g, oneloop as ol  # noqa: E402
from n4ne.bcfw import amplitude, originals  # noqa: E402
from n4ne.field import GF  # noqa: E402
from n4ne.lightlike import load_fgraphs  # noqa: E402
from n4ne.linalg import det  # noqa: E402

PRIMES = [2147483647, 2147483629, 2**61 - 1]                          # the second one is 1 mod 4


@pytest.fixture(scope="module", autouse=True)
def library():
    r = subprocess.run(["make", "-C", str(ROOT / "native"), "cpu"], capture_output=True, text=True)
    if r.returncode:
        pytest.skip("cannot build the native programs: " + r.stderr[-300:])


def point(n, K, p, seed):
    r = random.Random(seed)
    m = lambda a: [[r.randrange(p) for _ in range(K + 4)] for _ in range(a)]
    return m(n), m(K), m(2)


@pytest.mark.parametrize("p", PRIMES)
@pytest.mark.parametrize("n", [4, 5, 6, 8])
def test_mhv_integrand(n, p):
    """sum_{i<j} <AB (1 i i+1) cap (1 j j+1)>^2 / (<AB 1 i><AB i i+1><AB i+1 1><AB 1 j><AB j j+1><AB j+1 1>), arXiv:1008.2958."""
    F = GF(p)
    Z, Y, AB = point(n, 0, p, n)
    z, (A, B) = [[F(x) for x in v] for v in Z], [[F(x) for x in v] for v in AB]
    br = lambda *q: det(list(q))
    tot = F(0)
    for i in range(1, n - 1):
        for j in range(i + 1, n - 1):
            t, u = (z[0], z[i], z[i + 1]), (z[0], z[j], z[j + 1])
            den = F(1)
            for a, b, c in (t, u):
                den = den * br(A, B, a, b) * br(A, B, b, c) * br(A, B, c, a)
            tot = tot + (br(A, *t) * br(B, *u) - br(B, *t) * br(A, *u)) ** 2 / den
    assert g.tree(Z, Y, p, loop=AB) == tot.v != 0


@pytest.mark.parametrize("p", PRIMES)
@pytest.mark.parametrize("n,K,k1", [(5, 1, 1), (6, 2, 1), (7, 2, 2), (8, 2, 2)])
def test_python_reference(n, K, k1, p):
    """n = 8, K = k1 = 2 contains the two four-mass boxes, whose cut lines are in F_{p^2} at some of these points."""
    F = GF(p)
    Z, Y, AB = point(n, K, p, n + K)
    zh, w = bz.frame([[F(x) for x in r] for r in Z + AB], [[F(x) for x in r] for r in Y], F)
    tw = originals(zh[:n], F)
    r = random.Random(9)
    X = [[F(r.randrange(p)) for _ in range(4)] for _ in range(2)]
    loops, trees = ol.terms(tw, k1, zh[n], zh[n + 1], X, F), amplitude(tw, K - k1, F)
    v = ol.rational(bz.stacked_value([(s * t, C + D) for s, C in loops for t, D in trees], [x[:n] for x in w]))
    assert g.product(Z, Y, k1, p, loop=AB) == v.v != 0


@pytest.mark.parametrize("p", PRIMES)
@pytest.mark.parametrize("n,K,k1", [(6, 1, 1), (8, 2, 2), (8, 3, 2), (9, 3, 3), (10, 4, 2)])
def test_auxiliary_line_rotation_and_weights(n, K, k1, p):
    Z, Y, AB = point(n, K, p, 3 * n + K)
    v = g.product(Z, Y, k1, p, loop=AB)
    assert v and v == g.product(Z, Y, k1, p, loop=AB, xseed=5) == g.product(Z[1:] + Z[:1], Y, k1, p, loop=AB)
    A, B = AB
    AB2 = [[(3 * a + 2 * b) % p for a, b in zip(A, B)], [(a + 3 * b) % p for a, b in zip(A, B)]]                       # det 7
    AB3 = [[(a + 5 * y) % p for a, y in zip(A, Y[0])], B]                                                              # shift by Y
    assert g.product(Z, Y, k1, p, loop=AB2) * pow(7, 4, p) % p == v == g.product(Z, Y, k1, p, loop=AB3)


@pytest.mark.parametrize("p", PRIMES[:2])
@pytest.mark.parametrize("n", [5, 6, 7, 8, 9])
def test_correlator_with_one_free_point(n, p):
    """sum_k L_k * A_{r-k} = A_r lim xi F^(n-3), r = n - 4. A changed f-graph coefficient is rejected."""
    F = GF(p)
    Z, Y, AB = point(n, n - 4, p, n)
    zh, _ = bz.frame([[F(x) for x in r] for r in Z + AB], [[F(x) for x in r] for r in Y], F)
    line = lambda i: (n, n + 1) if i == n else ((i - 1) % n, i)
    x2 = {(i, j): det([zh[q] for q in line(i) + line(j)]).v for i in range(n + 1) for j in range(i + 1, n + 1)
          if j == n or j - i not in (1, n - 1)}
    lhs, A, G = g.squared(Z, Y, p, loop=AB), g.tree(Z, Y, p), load_fgraphs(n - 3)
    assert lhs == 2 * A * co.polygon_limit(x2, n + 1, G, p, n) % p != 0
    bad = [(G[0][0], G[0][1], G[0][2] + 1)] + G[1:]
    assert lhs != 2 * A * co.polygon_limit(x2, n + 1, bad, p, n) % p


@pytest.mark.parametrize("p", PRIMES)
@pytest.mark.parametrize("n", [5, 6, 7, 8])
def test_parity(n, p):
    """The anti-MHV integrand over its tree is the MHV one at the dual twistors W_i = (i-1 i i+1), with the dual loop line."""
    F = GF(p)
    Z, Y, AB = point(n, n - 4, p, 5 * n)
    zh, _ = bz.frame([[F(x) for x in r] for r in Z + AB], [[F(x) for x in r] for r in Y], F)
    e = [[F(int(i == j)) for j in range(4)] for i in range(4)]
    plane = lambda a, b, c: [det([a, b, c, x]).v for x in e]
    A, B = zh[n:]
    zh = zh[:n]
    W = [plane(zh[i - 1], zh[i], zh[(i + 1) % n]) for i in range(n)]
    v = g.tree(W, [], p, loop=[plane(A, B, e[0]), plane(A, B, e[1])]) * pow(det([A, B, e[0], e[1]]).v, 4, p) % p
    assert g.tree(Z, Y, p, loop=AB) == v * g.tree(Z, Y, p) % p != 0


def test_many_points():
    p = PRIMES[0]
    q = [point(8, 2, p, s) for s in range(5)]
    Z, Y, AB = zip(*q)
    assert g.tree(Z, Y, p, threads=2, loop=AB) == [g.tree(z, y, p, loop=a) for z, y, a in q]
    assert g.squared(Z, Y, p, loop=AB) == [g.squared(z, y, p, loop=a) for z, y, a in q]


@pytest.mark.parametrize("p", PRIMES + [101])
def test_cut_solutions(p):
    """On each solution of a box: eps(X, b, l_i) = -(X l_i) J_i, J_1 = -J_2, J^2 = det(a_i a_j), also when the solutions are in F_{p^2}."""
    F, r, quads = GF(p), random.Random(p), 0
    for _ in range(40):
        z = [[F(r.randrange(p)) for _ in range(4)] for _ in range(8)]
        L = [ol.line(z[2 * i], z[2 * i + 1]) for i in range(4)]
        X = ol.line(*[[F(r.randrange(p)) for _ in range(4)] for _ in range(2)])
        try:
            sol = ol.cut_lines(L)
        except ZeroDivisionError:
            continue
        J = [ol.jacobian(l, L) for l in sol]
        quads += isinstance(J[0], ol.Quad)
        for l, j in zip(sol, J):
            assert any(x != 0 for x in l) and all(ol.dot(l, e) == 0 for e in L) and ol.dot(l, l) == 0
            assert det([X] + L + [l]) + ol.dot(X, l) * j == 0
            assert j * j - det([[ol.dot(a, b) for b in L] for a in L]) == 0
        assert J[0] + J[1] == 0
    assert quads > 5


def test_cut_solutions_exceptional_pencil():
    F = GF(5)
    z = [[F(x) for x in v] for v in ((3, 2, 1, 1), (3, 4, 2, 4), (2, 3, 4, 0), (1, 0, 3, 1))]
    L = [ol.line(z[i - 1], z[i]) for i in range(4)]
    for l in ol.cut_lines(L):
        assert any(x != 0 for x in l) and all(ol.dot(l, e) == 0 for e in L) and ol.dot(l, l) == 0


@pytest.mark.parametrize("n,k", [(6, 1), (7, 2), (8, 2)])
def test_external_auxiliary_line(n, k):
    """X = x_1, which leaves the boxes and the parity-odd pentagons that contain x_1."""
    p = PRIMES[1]
    F = GF(p)
    Z, Y, AB = point(n, k, p, n)
    zh, w = bz.frame([[F(x) for x in r] for r in Z + AB], [[F(x) for x in r] for r in Y], F)
    t = ol.terms(originals(zh[:n], F), k, zh[n], zh[n + 1], (zh[n - 1], zh[0]), F)
    assert g.tree(Z, Y, p, loop=AB) == ol.rational(bz.stacked_value(t, [x[:n] for x in w])).v


@pytest.mark.parametrize("n,k", [(6, 0), (6, 1), (6, 2), (7, 1), (7, 2), (8, 2)])
def test_triple_cuts(n, k):
    """The residue theorem on every triple cut T: sum_{d not in T} (R_{Td,1} + R_{Td,2}) = 0, R alternating in the four propagators. It is
    what makes the integrand independent of X, and it fails without the orientation signs."""
    from itertools import combinations
    p = PRIMES[1]
    F = GF(p)
    Z, Y, _ = point(n, k, p, n + k)
    zh, w = bz.frame([[F(x) for x in r] for r in Z], [[F(x) for x in r] for r in Y], F)
    tw = originals(zh, F)
    L = [ol.line(zh[i - 1], zh[i]) for i in range(n)]
    rho = {}
    for b in combinations(range(n), 4):
        R = [bz.stacked_value(ol.residue(tw, k, b, l, F)[1], w) or F(0) for l in ol.cut_lines([L[i] for i in b])]
        rho[b] = ol.rational(R[0] + R[1])
    assert any(x != 0 for x in rho.values())
    for T in combinations(range(n), 3):
        assert sum((rho[tuple(sorted((*T, d)))] * (-1) ** sum(t > d for t in T) for d in range(n) if d not in T), F(0)) == 0
