"""The stacked on-shell diagrams against AmplituhedronLG's bosonised expressions at GENERIC points (Z, Y) of
amplituhedron space, not only at the single-set components of test_m0.py.

In a frame of determinant 1 adapted to Y, Z_i = (w_i; zhat_i): the BCFW terms (s, C*) are computed from the projected
twistors zhat, and the bosonised value of sum s delta^{4K}(C* chi) is sum s det(C* w^T)^4. The component rule of
test_m0.py is the special case w = the unit rows of a k-set S."""
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from n4ne import bosonised as bz  # noqa: E402
from n4ne.bcfw import amplitude, originals  # noqa: E402
from n4ne.field import GF, QQ  # noqa: E402

P1, P2 = 2**61 - 1, 2**31 - 1
EXPRS = dict(line.rstrip("\n").split("\t")
             for line in open(Path(__file__).parent / "data" / "amplituhedronlg_exprs.tsv"))


def zvander(n, k, F):
    """AmplituhedronLG's ZVander[n, k]: row r is (i^(2^r))_{i=1..n}, r = 0..k+3 (all ordered minors positive)."""
    return [[F(i ** (2 ** r)) for r in range(k + 4)] for i in range(1, n + 1)]


def point(n, k, F, seed, vander=False):
    rng = random.Random(seed)
    p = getattr(F, "p", None)
    rnd = (lambda: F(rng.randrange(p))) if p else (lambda: F(rng.randint(-9, 9)))
    Z = zvander(n, k, F) if vander else [[rnd() for _ in range(k + 4)] for _ in range(n)]
    Y = [[rnd() for _ in range(k + 4)] for _ in range(k)]
    return Z, Y


def ours(n, k, Z, Y, F, product=False):
    zhat, w = bz.frame(Z, Y, F)
    tw = originals(zhat, F)
    if product:   # (A_{n,1})^2 as stacked pairs, K = 2
        a1 = amplitude(tw, 1, F)
        terms = [(s1 * s2, c1 + c2) for s1, c1 in a1 for s2, c2 in a1]
    else:
        terms = amplitude(tw, k, F)
    return bz.stacked_value(terms, w), terms, w


CASES = ([(f"NMHVR{n}", n, 1, False) for n in (5, 6, 7, 8)] + [(f"NMHVmaximal{n}", n, n - 4, False) for n in (5, 6, 7, 8)]
         + [("N2MHV7BCFW", 7, 2, False)] + [(f"NMHVSQ{n}", n, 2, True) for n in (6, 7, 8)])


@pytest.mark.parametrize("name,n,k,product", CASES)
@pytest.mark.parametrize("prime", [P1, P2])
def test_generic_points(name, n, k, product, prime):
    F = GF(prime)
    for seed, vander in ((1, False), (2, False), (3, True)):
        Z, Y = point(n, k, F, seed, vander)
        v, _, _ = ours(n, k, Z, Y, F, product)
        assert v == bz.value(EXPRS[name], Z, Y, F) and v != 0, (name, seed, vander)


def test_n7k2_rationals():
    """N2MHV7BCFW at a generic rational point and at ZVander[7, 2] with a rational Y: equal exactly."""
    for seed, vander in ((5, False), (6, True)):
        Z, Y = point(7, 2, QQ, seed, vander)
        v, _, _ = ours(7, 2, Z, Y, QQ)
        assert v == bz.value(EXPRS["N2MHV7BCFW"], Z, Y, QQ) and v != 0


def test_frame_independence():
    """The value does not depend on Y's basis: Y -> G Y (det G = 1) leaves both sides unchanged."""
    F = GF(P1)
    Z, Y = point(7, 2, F, 7)
    Y2 = [[a + 3 * b for a, b in zip(Y[0], Y[1])], Y[1]]
    a, b = ours(7, 2, Z, Y, F)[0], ours(7, 2, Z, Y2, F)[0]
    assert a == b == bz.value(EXPRS["N2MHV7BCFW"], Z, Y2, F)


def test_negative_control():
    """One A_{7,2} term with its sign flipped: rejected at a generic point."""
    F = GF(P1)
    Z, Y = point(7, 2, F, 1)
    _, terms, w = ours(7, 2, Z, Y, F)
    s, C = terms[0]
    assert bz.stacked_value([(-s, C)] + terms[1:], w) != bz.value(EXPRS["N2MHV7BCFW"], Z, Y, F)
