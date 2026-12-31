"""gradient: value and derivatives against exact rational values (over_Q) at the same point; poles and bad arguments."""
import random
from fractions import Fraction as F

import numpy as np
import pytest

from n4ne import gradient, over_Q, product

real = lambda M: np.array(M, dtype=float)
frac = lambda x: F(*np.longdouble(x).as_integer_ratio())


@pytest.mark.parametrize("n,K,k1", [(6, 1, 0), (6, 2, 1), (7, 2, 0), (7, 3, 1), (8, 3, 0), (8, 4, 2), (9, 3, 1)])
def test_against_exact(n, K, k1):
    rng = random.Random(n * 100 + K * 10 + k1)
    mat = lambda a: [[F(rng.randint(-60, 60), 8) for _ in range(K + 4)] for _ in range(a)]       # exact in floating point
    Z, Y, U, V = mat(n), mat(K), mat(n), mat(K)
    f = lambda t: over_Q(lambda p: product([[a + t * b for a, b in zip(r, s)] for r, s in zip(Z, U)],
                                           [[a + t * b for a, b in zip(r, s)] for r, s in zip(Y, V)], k1, p))
    v, dZ, dY, error = gradient(real(Z), real(Y), k1)
    v0, h = f(F(0)), F(1, 10**10)
    assert abs(frac(v) / v0 - 1) < 1e-14 and error < 1e-13
    exact = (f(h) - f(-h)) / (2 * h)                                     # along (U, V); the truncation error is O(h^2)
    assert abs(frac((dZ * real(U)).sum() + (dY * real(V)).sum()) / exact - 1) < 1e-13


def test_spurious_pole_of_the_first_leg():
    """a point of the amplituhedron on a spurious pole: another leg is used"""
    Z, Y = [[x**j for j in range(5)] for x in range(-2, 4)], [[4, -1, 9, -1, 33]]
    v, _, _, error = gradient(Z, Y)
    assert abs(float(v) / (421 / 103680) - 1) < 1e-14 and error < 1e-13


def test_poles():
    """the error estimate follows the loss of digits towards a physical pole (value 1/h), and on a pole of all legs nothing is returned"""
    Z = np.triu(np.ones((5, 5)))
    for h in (2.0**-10, 2.0**-20, 2.0**-30):
        v, _, _, error = gradient(Z, [[1, 2, 3, 4, 4 + h]])
        assert abs(float(v * h) - 1) < 4 * error < 1e-6
    with pytest.raises(ArithmeticError):
        gradient(Z, [[1, 2, 3, 4, 4]])
    t, c = np.arange(1, 9) * np.pi / 8, []                               # the cyclic Z at n = 8, K = 2: finite, but spurious poles for every leg
    for a in (1, 3, 5): c += [np.cos(a * t), np.sin(a * t)]
    with pytest.raises(ArithmeticError):
        gradient(np.array(c).T, np.eye(2, 6))


def test_derivatives_near_a_spurious_pole_of_all_legs():
    """Y is in the amplituhedron and the physical brackets are of order one: accurate value (175/9), but for small h no accurate derivative.
    Until 2026-12-27 dZ[2, 4] = 4294967306 was returned at h = 2^-48, with an estimated error of 1e-6"""
    returned = 0
    for i in range(8, 53, 4):
        h = 2.0**-i
        Z = [[0, 1, 0, 0, 0], [0, 0, 1, 0, 0], [0, 0, 0, 1, 0], [0, 0, 0, 0, 1], [1, -1, 2, -3, h], [1, h, -1, 1, -1]]
        try:
            v, dZ, _, error = gradient(Z, [[1, 0, 0, 0, 0]])
        except ArithmeticError:
            continue
        returned += 1
        assert abs(float(v) / (175 / 9) - 1) < 10 * h and abs(float(dZ[2, 4]) - 6) < 100 * h + 1e-4
    assert 0 < returned < 12


def test_scaling():
    """rows of very different size, and the largest K: the shifted twistors must stay in the range of the floating point numbers"""
    r = np.random.default_rng(1)
    Z, Y = r.integers(-60, 61, (12, 12)), np.eye(8, 12, dtype=int)
    v0 = over_Q(lambda p: product(Z.tolist(), Y.tolist(), 0, p))
    v, dZ, dY, _ = gradient(Z, Y)
    assert abs(frac(v) / v0 - 1) < 1e-13
    a, b = 2.0**r.integers(-90, 91, 12), 2.0**r.integers(-20, 21, 8)
    w, eZ, eY, _ = gradient(Z * a[:, None], Y * b[:, None])
    c = np.prod(b.astype(np.longdouble))**-12
    assert abs(w / (c * v) - 1) < 1e-13
    assert abs(eZ * a[:, None] / c - dZ).max() < 1e-12 * abs(dZ).max() and abs(eY * b[:, None] / c - dY).max() < 1e-12 * abs(dY).max()


def test_arguments():
    r = np.random.default_rng(1); Z4, Z6, Y = r.normal(size=(6, 4)), r.normal(size=(7, 6)), r.normal(size=(2, 6))
    v, dZ, dY, _ = gradient(Z4, [])
    assert v == 1 and dZ.shape == (6, 4) and dY.shape == (0, 4) and not dZ.any()
    a, b = gradient(Z6, Y, 0), gradient(Z6, Y, 2)
    assert abs(a[0] / b[0] - 1) < 1e-15 and abs(a[1] - b[1]).max() < 1e-13 * abs(a[1]).max()
    for bad in [(Z6, Y, 3), (Z6, Y[:, :5]), (Z6 * np.nan, Y), (Z6, np.ones((2, 6))), ([1, 2], []), (r.normal(size=(13, 13)), r.normal(size=(9, 13)))]:
        with pytest.raises(ValueError):
            gradient(*bad)
    with pytest.raises(TypeError):
        gradient(Z6, Y, 0.5)
