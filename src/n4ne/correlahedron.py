"""Correlahedron brackets and the maximal light-like limit by "freeze and project".

Eden, Heslop, Mason, arXiv:1701.00453 (EHM). The n-point correlator potential of Grassmann degree 4(n+k) is a function
g_{n;k}(Y, X) with Y in Gr(n+k, 4+n+k) and each point a 2-plane X_i = (X_{i1}, X_{i2}) in 4+n+k dimensions. The
maximal light-like limit (EHM eq. 53) freezes Y_i = X_{i2} - X_{i+1,1} (i = 1..n), keeps Y_{n+p} = Yhat_p, and
substitutes X_{i2} = -Zhat_i, X_{i1} = -Zhat_{i-1} - Y_{i-1}; the result a_{n;k}(Yhat, Zhat) is the bosonised
amplitude squared on Gr(k, 4+k).

Coordinates: the basis {Y_1, ..., Y_n, e_1, ..., e_{4+k}} of EHM eq. (38), so Y_i is the i-th unit vector and Zhat_i,
Yhat_p live in the last 4+k coordinates.
"""
from .linalg import det


def frozen_point(zhat, yhat, field):
    """(Y, X) after freezing: Y a list of n+k rows, X[i] = (X_{i1}, X_{i2}) for i = 0..n-1 (0-based, cyclic).
    zhat: n vectors of length 4+k; yhat: k vectors of length 4+k."""
    n, m = len(zhat), len(zhat[0])
    D = n + m
    zero = field(0)

    def unit(i):
        v = [zero] * D
        v[i] = field(1)
        return v

    def emb(z):
        return [zero] * n + list(z)

    Y = [unit(i) for i in range(n)] + [emb(y) for y in yhat]
    X = []
    for i in range(n):
        x2 = [-c for c in emb(zhat[i])]
        x1 = [-a - b for a, b in zip(emb(zhat[i - 1]), unit((i - 1) % n))]
        X.append((x1, x2))
    return Y, X


class Brackets:
    """Cached correlahedron brackets at one point (Y, X) with n points in D = 2n + k' dimensions (here only the NMN
    case is needed, but nothing below depends on it).
      big(i, a)        = <X_11 X_12 ... ^X_{ia} ... X_n2> (-1)^a   (EHM eq. 29; a = 1, 2; all 2n-1 others in order)
      yxx(i, j)        = <Y X_i X_j>
      yxxx(i, a, j, k, c) = <Y X_{ia} X_j X_{kc}>
    Point labels are 0-based."""

    def __init__(self, Y, X):
        self.Y, self.X = Y, X
        self.n = len(X)
        self.D = len(Y[0])
        self._c = {}

    def _get(self, key, f):
        v = self._c.get(key)
        if v is None:
            v = self._c[key] = f()
        return v

    def big(self, i, a):
        def f():
            rows = [self.X[j][b] for j in range(self.n) for b in (0, 1) if not (j == i and b == a - 1)]
            assert len(rows) == self.D, "big brackets need D = 2n - 1"
            d = det(rows)
            return d if a % 2 == 0 else -d
        return self._get(("big", i, a), f)

    def yxx(self, i, j):
        return self._get(("yxx", i, j), lambda: det(self.Y + [self.X[i][0], self.X[i][1], self.X[j][0], self.X[j][1]]))

    def yxxx(self, i, a, j, k, c):
        return self._get(("yxxx", i, a, j, k, c),
                         lambda: det(self.Y + [self.X[i][a - 1], self.X[j][0], self.X[j][1], self.X[k][c - 1]]))
