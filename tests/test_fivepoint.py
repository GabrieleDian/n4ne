"""five_point_limit: the one-loop five-point integrand of arXiv:2612.17527, its independence of gauge choices, and the bosonised product."""
import itertools
import random

import numpy as np
import pytest

from n4ne import oneloop, product
from n4ne.bcfw import amplitude, originals
from n4ne.field import GF
from n4ne.fivepoint import five_point_limit, pair_sum
from n4ne.superinv import Oracle, OracleTables

P = 2**31 - 1
# 1920 x the one-loop correlator, correlator6cpp.m of 2612.17527: (coefficient, chains of the invariant, x^2 factors)
ONE_LOOP = [(16, ((1, 3, 2), (1, 4, 3)), ((1, 5), (2, 6))), (-3, ((1, 3, 2), (1, 4, 2)), ((1, 2), (5, 6))),
            (6, ((1, 3, 2), (1, 4, 2)), ((1, 5), (2, 6))), (4, ((1, 3, 2), (1, 2, 3)), ((1, 4), (5, 6)))]


def setup(n, rng, inserted):
    vec = lambda: [rng.randrange(1, P) for _ in range(4)]
    return [vec() for _ in range(n)], [[vec(), vec()] for _ in range(n)], [i in inserted for i in range(n)], (vec(), vec()), vec


@pytest.mark.parametrize("k", [5, 6])
def test_one_loop_correlator(k):
    rng = random.Random(k)
    Z, y, ins, loop, vec = setup(k, rng, [2] if k == 6 else [])
    order = [0, 1, 5, 2, 3, 4] if k == 6 else [0, 1, 2, 3, 4]
    x, ys = [loop] * 6, [[vec(), vec()] for _ in range(6)]
    for i, q in enumerate(order):
        x[q], ys[q] = [Z[i - 1], Z[i]], y[i]
    tb = OracleTables(Oracle(x, ys, P), list(range(20, 24)), rng)
    perms = np.array(list(itertools.permutations(range(6))))
    lhs = sum(c * tb.symmetrised([(c, ("2",) + inv, [(e, 1) for e in xx], None)], perms)[0] for c, inv, xx in ONE_LOOP)
    den = 1920
    for e in itertools.combinations(range(6), 2):
        den = den * (int(tb.xx[e]) or 1) % P
    assert lhs * pow(den, -1, P) % P == five_point_limit(Z, y, ins, P, loop if k == 5 else None)


@pytest.mark.parametrize("n,inserted,one_loop", [(6, [0], False), (6, [0], True), (7, [0, 2], False), (7, [1, 2], True)])
def test_independence(n, inserted, one_loop):
    """of the y's of the inserted points, of the auxiliary line X, and of the choice of the first twistor"""
    rng = random.Random(n)
    Z, y, ins, loop, vec = setup(n, rng, inserted)
    loop = loop if one_loop else None
    v = five_point_limit(Z, y, ins, P, loop)
    y2 = [[vec(), vec()] if q else r for q, r in zip(ins, y)]
    rot = lambda a: a[3:] + a[:3]
    assert v and five_point_limit(rot(Z), rot(y2), rot(ins), P, loop, X=(vec(), vec())) == v
    y3 = [r if q else [vec(), vec()] for q, r in zip(ins, y)]
    assert five_point_limit(Z, y3, ins, P, loop) != v
    with pytest.raises(ValueError):
        five_point_limit(Z, y, [False] * n, P)


@pytest.mark.parametrize("n,k1,k2", [(6, 1, 0), (7, 1, 1), (8, 1, 2)])
def test_reduces_to_the_bosonised_product(n, k1, k2):
    """for chi_i^A = sum_j w_ij phi_j^A the 4K x 4K determinant is the fourth power of the K x K one"""
    rng, K, F = random.Random(n), k1 + k2, GF(P)
    z = [[F(rng.randrange(P)) for _ in range(4)] for _ in range(n)]
    w = [[rng.randrange(P) for _ in range(K)] for _ in range(n)]
    chi = [[[F(w[i][j] if B == A else 0) for j in range(K) for B in range(4)] for A in range(4)] for i in range(n)]
    tw = originals(z, F)
    top = pair_sum(amplitude(tw, k1, F), amplitude(tw, k2, F), chi, F)
    Z = [[c.v for c in z[i]] + w[i] for i in range(n)]
    Y = [[0] * 4 + [int(i == j) for j in range(K)] for i in range(K)]
    assert top.v == product(Z, Y, k1, P) % P


def test_four_mass_box():
    """one loop at eight points, where a four-mass box needs the quadratic extension (an AttributeError until 2026-12-27)"""
    ins = [i in (0, 2, 4) for i in range(8)]
    for seed in range(20):
        rng = random.Random(seed)
        vec = lambda: [rng.randrange(1, P) for _ in range(4)]
        Z, y, loop = [vec() for _ in range(8)], [[vec(), vec()] for _ in range(8)], (vec(), vec())
        zs = [[GF(P)(c) for c in r] for r in Z]
        lines = [oneloop.line(zs[i - 1], zs[i]) for i in range(8)]
        if any(isinstance(oneloop.cut_lines(lines[s::2])[0][0], oneloop.Quad) for s in (0, 1)):
            break
    else:
        pytest.fail("no point with a quadratic extension")
    rot = lambda a: a[1:] + a[:1]
    v = five_point_limit(Z, y, ins, P, loop)
    assert v and v == five_point_limit(rot(Z), rot(y), rot(ins), P, loop, X=(vec(), vec()))


def test_tables_at_generic_coordinates():
    """Inv[x[i,j,k,l]] in the vectorised tables at coordinates of order p (an overflow until 2026-12-26)"""
    rng = random.Random(3)
    v = lambda: [[rng.randrange(P) for _ in range(4)] for _ in range(2)]
    O, mu = Oracle([v() for _ in range(6)], [v() for _ in range(6)], P), list(range(20, 24))
    tb = OracleTables(O, mu, rng)
    W = O.null(mu)
    T = O.T_table(W, O.kappa(mu, W, rng))
    for q in ((0, 1, 2, 3), (4, 0, 3, 1)):
        assert int(tb.I4[q]) == O.inv4(T, q)
