"""The public interface: input types, rational values, the shipped f-graph data, the tour."""
import os
import random
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import n4ne  # noqa: E402
from n4ne import bosonised as bz  # noqa: E402
from n4ne.bcfw import amplitude, originals  # noqa: E402
from n4ne.field import GF, QQ, over_Q, primes, residue  # noqa: E402
from n4ne.fourpoint import automorphisms  # noqa: E402

P = 2147483647


@pytest.fixture(scope="module", autouse=True)
def library():
    r = subprocess.run(["make", "-C", str(ROOT / "native"), "cpu"], capture_output=True, text=True)
    if r.returncode:
        pytest.skip("cannot build the native programs: " + r.stderr[-300:])


def test_primes():
    g = primes(2**31)
    assert [next(g) for _ in range(3)] == [2147483647, 2147483629, 2147483587]
    assert list(primes(30)) == [29, 23, 19, 17, 13, 11, 7, 5, 3, 2]


def test_over_Q():
    for x in (Fraction(0), Fraction(-3, 7), Fraction(5**60, 3**70), Fraction(-7)):
        assert over_Q(lambda p: residue(x, p)) == x
        assert over_Q(lambda p: residue(x, p), below=600) == x           # small primes, some of them bad


@pytest.mark.parametrize("n,K,k1", [(6, 1, 0), (7, 2, 1)])
def test_rational_values(n, K, k1):
    """Rational values of the native library against the Python reference over Q, at a rational point."""
    r = random.Random(n)
    m = lambda a: [[Fraction(r.randint(-9, 9), r.randint(1, 5)) for _ in range(K + 4)] for _ in range(a)]
    Z, Y = m(n), m(K)
    zh, w = bz.frame(Z, Y, QQ)
    tw = originals(zh, QQ)
    ref = bz.stacked_value([(s * t, C + D) for s, C in amplitude(tw, k1, QQ) for t, D in amplitude(tw, K - k1, QQ)], w)
    assert over_Q(lambda p: n4ne.product(Z, Y, k1, p)) == ref != 0


def test_input_types():
    r = random.Random(3)
    Z, Y = [[[r.randrange(P) for _ in range(5)] for _ in range(a)] for a in (6, 1)]
    F = GF(P)
    v = n4ne.tree(Z, Y, P)
    assert v == n4ne.tree([[F(x) for x in z] for z in Z], [[x - P for x in y] for y in Y], P)
    with pytest.raises(ValueError):
        n4ne.tree([[GF(7)(1)] * 5] * 6, Y, P)
    with pytest.raises(TypeError):
        n4ne.tree([[0.5] * 5] * 6, Y, P)
    with pytest.raises(ZeroDivisionError):
        n4ne.tree([Z[0]] * 6, Y, P)
    with pytest.raises(ValueError):
        n4ne.graph_values({}, 5, [], 2**61 - 1)


def test_shipped_data():
    """The number of f-graphs with nonzero coefficient (arXiv:1609.00007), and the values of the published files."""
    assert [len(n4ne.published_fgraphs(L)) for L in range(1, 9)] == [1, 1, 1, 3, 7, 26, 127, 1060]
    assert [(g[2], automorphisms(6, g[0], g[1])) for g in n4ne.published_fgraphs(2)] == [(1, 48)]
    data = Path(os.environ.get("N4_FGRAPHS", ROOT / "data" / "f_graphs"))
    for L in (4, 5, 6):
        N = 4 + L
        r = random.Random(L)
        x2 = {(i, j): r.randrange(1, P) for i in range(N) for j in range(i + 1, N)}
        other = n4ne.read_fgraphs(data / f"f_graph_{L}.parquet")              # skipped without the data (conftest.py)
        assert n4ne.fgraph_sum(x2, N, n4ne.published_fgraphs(L), P) == n4ne.fgraph_sum(x2, N, other, P) != 0


def test_tour():
    sys.path.insert(0, str(ROOT / "examples"))
    import tour  # noqa: F401  (its two assertions are the test)


def test_mixed_array_types():
    """Any mixture of lists and arrays of any integer type gives the same values, for one point and for many."""
    import numpy as np
    r = random.Random(8)
    Z, Y, AB = [[[r.randrange(P) for _ in range(5)] for _ in range(a)] for a in (6, 1, 2)]
    v, w = n4ne.tree(Z, Y, P), n4ne.tree(Z, Y, P, loop=AB)
    forms = [lambda x: x, lambda x: np.array(x, np.uint64), lambda x: np.array(x, np.int64), lambda x: np.array(x, object)]
    for f in forms:
        for g in forms:
            assert n4ne.tree(f(Z), g(Y), P) == v and n4ne.tree(f([Z, Z]), g([Y, Y]), P) == [v, v]
            assert n4ne.tree(f([Z, Z]), g([Y, Y]), P, loop=f([AB, AB])) == [w, w] and n4ne.tree(f(Z), g(Y), P, loop=g(AB)) == w


def test_overlapping_calls():
    """Calls from several Python threads at different primes."""
    from concurrent.futures import ThreadPoolExecutor
    r = random.Random(4)
    Z, Y, AB = [[[r.randrange(P) for _ in range(6)] for _ in range(a)] for a in (7, 2, 2)]
    qs = [2147483647, 2147483629, 2**61 - 1]
    ref = {(q, l): n4ne.tree(Z, Y, q, loop=AB if l else None) for q in qs for l in (0, 1)}
    with ThreadPoolExecutor(6) as ex:
        jobs = [(k, ex.submit(n4ne.tree, Z, Y, k[0], 1, AB if k[1] else None)) for k in list(ref) * 100]
        assert all(j.result() == ref[k] for k, j in jobs)


def test_refused_arguments():
    r = random.Random(1)
    m = lambda a, b: [[r.randrange(P) for _ in range(b)] for _ in range(a)]
    Z, Y = m(6, 5), m(1, 5)
    assert n4ne.tree(m(4, 4), [], P) == 1
    for bad in (lambda: n4ne.product(Z, Y, 2**32, P), lambda: n4ne.product(Z, Y, -1, P), lambda: n4ne.squared(m(6, 3), [], P),
                lambda: n4ne.tree(Z, m(2, 5), P), lambda: n4ne.tree([Z, Z], [Y], P), lambda: n4ne.tree(Z, Y, 2**62 + 1),
                lambda: n4ne.correlator([[m(2, 10) for _ in range(5)]] * 2, [m(6, 10)], n4ne.published_fgraphs(1), P)):
        with pytest.raises(ValueError):
            bad()
    X, Yc = [m(2, 10) for _ in range(5)], m(6, 10)
    with pytest.raises(ZeroDivisionError):                                # |Aut| = 120
        n4ne.fgraph_sum({(i, j): 1 for i in range(5) for j in range(i + 1, 5)}, 5, n4ne.published_fgraphs(1), 5)
    assert n4ne.correlator([X, X], [Yc, Yc], n4ne.published_fgraphs(1), P)[0] == n4ne.correlator(X, Yc, n4ne.published_fgraphs(1), P)


def test_malformed_graphs(tmp_path):
    from n4ne.fgraphs import parse_dial, read_fgraphs
    for d in ("B,a", "b,", "bb,aa", "b,a,z"):
        with pytest.raises(ValueError):
            parse_dial(d)
    e, _, c, dial, _ = n4ne.published_fgraphs(1)[0]
    (tmp_path / "g.tsv").write_text(f"Dial\tNumerator\tcoeff_num\tcoeff_den\n{dial}\ta,z\t1\t1\n")
    with pytest.raises(ValueError):
        read_fgraphs(tmp_path / "g.tsv")
    x2 = {(i, j): 1 for i in range(5) for j in range(i + 1, 5)}
    for g in ((e[:-1] + [(0, 9)], {}, c), (e + [e[0]], {}, c), (e, {(0, 7): 1}, c), (e, {(0, 0): 1}, c)):
        with pytest.raises(ValueError):
            n4ne.graph_values(x2, 5, [g], P)


def test_over_Q_bad_modulus():
    """The reconstruction must not use a denominator that is a zero divisor of the modulus."""
    assert over_Q(lambda p: 1365 % p, below=60) == 1365
    with pytest.raises(ArithmeticError):
        over_Q(lambda p: 1365 % p, below=14)


def test_numpy_integers():
    import numpy as np
    p = 4611686018427387847
    x = GF(p)(np.uint64(p - 1))
    assert x * x == 1
    with pytest.raises(TypeError):
        GF(p)(Fraction(1, 2))
