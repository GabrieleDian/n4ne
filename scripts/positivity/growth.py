"""Canonical functions that grow along a line of the Grassmannian on which every <Y W>, W in the dual, is non-decreasing.

1. m = 2, k = 3, n = 7: Y(t) = (Y1 + t V, Y2, Y3) with V, Y2, Y3 in span(Z2, Z4, Z6) runs into the vertex Z2^Z4^Z6. Six of the seven poles
   are constant in t, Omega(t) = N(t) / (const (2040 + 129600 t)) with N of degree 2, so Omega grows like t = t^((k-1)(m-1)-1).
2. m = 4, k = 2, n = 7 : 2 a^2 b^2 e^5 Omega(Y(t)) -> 1 + 2 t as e -> 0, linear in t, hence
   not log-convex."""
import sys
from fractions import Fraction as F
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "m2"))
from ex import det, solve
from gkx import omega
from vert import inside


def example_m2():
    Z = [[F(x) ** j for j in range(5)] for x in range(-3, 4)]
    comb = lambda c: [sum(F(a) * Z[i][j] for a, i in zip(c, (1, 3, 5))) for j in range(5)]
    c = [[-2, -1, 0], [0, 2, 2], [1, 0, -2]]
    assert det(c) > 0                                       # V^Y2^Y3 = 6 Z2^Z4^Z6: a point of the closed amplituhedron
    V, Y2, Y3 = map(comb, c)
    Y1 = [F(x) for x in (3, 0, 3, 1, 2)]
    return Z, lambda t: [[a + F(t) * b for a, b in zip(Y1, V)], Y2, Y3]


def limit_m4(t, e, a=1, b=1):
    from n4ne import over_Q, product
    Z = [[int(i == j) for j in range(6)] for i in range(6)] + [[-1, 1, -1, 1, -1, 1]]
    t, e = F(t), F(e)
    Y = [[F(1), F(0), -e**2, F(-a), -3 * e**2, F(-2 * b)], [F(0), F(1), e, a * (1 + t), 2 * e**2, F(b)]]
    return 2 * a**2 * b**2 * e**5 * over_Q(lambda p: product(Z, Y, 0, p))


if __name__ == "__main__":
    Z, Y = example_m2()
    ts = [0, 1, 2, 4, 8, 16, 10**3, 10**6]
    assert all(inside(Z, Y(t)) for t in ts)
    print("m=2, k=3, n=7: Omega(t)/Omega(2):", [(t, "%.4g" % float(omega(Z, Y(t)) / omega(Z, Y(2)))) for t in ts])
    for e in (F(1, 10**2), F(1, 10**4), F(1, 10**6)):
        print("m=4, k=2, n=7: e = %.0e" % float(e), "2 a^2 b^2 e^5 Omega at t = -1/5, 0, 1/5:", ["%.6f" % float(limit_m4(t, e)) for t in (F(-1, 5), 0, F(1, 5))])
