"""libn4ne (n4ne.generic): amplitudes and products at generic (Z, Y), against the Python prototype, AmplituhedronLG's expressions,
rotated recursions (other on-shell diagrams, same amplitude), the change of basis of Y, and the maximal sector."""
import random
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from n4ne import bosonised as bz, generic  # noqa: E402
from n4ne.bcfw import amplitude, originals  # noqa: E402
from n4ne.field import GF  # noqa: E402
from n4ne.linalg import det  # noqa: E402

P1, P2 = 2**61 - 1, 2147483647
EXPRS = dict(line.rstrip("\n").split("\t") for line in open(ROOT / "tests" / "data" / "amplituhedronlg_exprs.tsv"))


@pytest.fixture(scope="module", autouse=True)
def library():
    r = subprocess.run(["make", "-C", str(ROOT / "native"), "cpu"], capture_output=True, text=True)
    if r.returncode:
        pytest.skip("cannot build native/libn4ne.so: " + r.stderr[-300:])


def point(n, K, p, seed):
    rng = random.Random(seed)
    return ([[rng.randrange(p) for _ in range(K + 4)] for _ in range(n)], [[rng.randrange(p) for _ in range(K + 4)] for _ in range(K)])


def python_value(Z, Y, k1, p):
    F = GF(p)
    K, n = len(Y), len(Z)
    zhat, w = bz.frame([[F(x) for x in r] for r in Z], [[F(x) for x in r] for r in Y], F)
    tw = originals(zhat, F)
    return bz.stacked_value([(s * t, c + d) for s, c in amplitude(tw, k1, F) for t, d in amplitude(tw, K - k1, F)], w).v


@pytest.mark.parametrize("p", [P1, P2])
@pytest.mark.parametrize("n,K,k1", [(6, 1, 0), (7, 2, 0), (7, 2, 1), (8, 2, 0), (8, 3, 0), (8, 3, 1), (8, 4, 2), (9, 3, 1), (9, 4, 2)])
def test_equals_python(n, K, k1, p):
    Z, Y = point(n, K, p, 100 * n + 10 * K + k1)
    assert generic.product(Z, Y, k1, p) == python_value(Z, Y, k1, p) != 0


@pytest.mark.parametrize("name,k1", [("NMHVR7", 0), ("N2MHV7BCFW", 0), ("NMHVSQ7", 1), ("NMHVSQ8", 1)])
def test_equals_amplituhedronlg(name, k1):
    n, K = int(name[-1]) if name[-1].isdigit() else 7, 1 if name.startswith("NMHVR") else 2
    F = GF(P1)
    Z, Y = point(n, K, P1, 3)
    want = bz.value(EXPRS[name], [[F(x) for x in r] for r in Z], [[F(x) for x in r] for r in Y], F).v
    assert generic.product(Z, Y, k1, P1) == want != 0


@pytest.mark.parametrize("n,K,k1", [(8, 3, 1), (9, 4, 2), (10, 4, 1), (10, 5, 2)])
def test_rotated_recursion(n, K, k1):
    """Below the maximal degree: the recursion from another leg uses other diagrams and gives the same function; a reordering that
    is not a symmetry does not."""
    Z, Y = point(n, K, P1, 7)
    a = generic.product(Z, Y, k1, P1)
    assert a == generic.product(Z[3:] + Z[:3], Y, k1, P1) == generic.product(Z[::-1], Y, k1, P1) != 0
    assert a != generic.product([Z[1], Z[0]] + Z[2:], Y, k1, P1)


def test_change_of_basis_of_Y():
    n, K = 9, 3
    Z, Y = point(n, K, P1, 8)
    G = [[2, 1, 5], [0, 3, 7], [1, 1, 4]]
    Y2 = [[sum(g * Y[a][j] for a, g in enumerate(r)) % P1 for j in range(K + 4)] for r in G]
    d = det([[GF(P1)(x) for x in r] for r in G]).v
    for k1 in (0, 1):
        assert generic.product(Z, Y2, k1, P1) * pow(d, K + 4, P1) % P1 == generic.product(Z, Y, k1, P1)


def test_many_points_and_squared():
    pts = [point(8, 2, P2, s) for s in range(5)]
    many = generic.squared([z for z, _ in pts], [y for _, y in pts], P2, threads=2)
    one = [(2 * python_value(z, y, 0, P2) + python_value(z, y, 1, P2)) % P2 for z, y in pts]
    assert many == one == [generic.squared(z, y, P2) for z, y in pts]


def test_refusals():
    Z, Y = point(8, 2, P2, 1)
    with pytest.raises(ZeroDivisionError):
        generic.tree([Z[0], Z[0]] + Z[2:], Y, P2)
    with pytest.raises(ValueError):
        generic.product(Z, Y, 3, P2)
    with pytest.raises(ValueError):
        generic.tree(Z[:5], Y, P2)                     # K > n - 4
