"""One-loop integrands of all N^kMHV superamplitudes from their leading singularities (Python reference, exact arithmetic).

The integrand of A_{n,k}, divided by the MHV tree, at the loop line l = (A B), with <AB a> = <A B a-1 a> and x_a = (a-1 a):

    L_{n,k}(l) = sum_{boxes b = (a,b,c,d)} sum_{i=1,2} R_{b,i} [J_b(l_i) - e_b(l)] / (2 <AB a><AB b><AB c><AB d>),
    e_b(l) = eps(X, a, b, c, d, l) / (X.l),

where l_1, l_2 are the two lines that meet the four lines of the box, J_b is the Jacobian of the four cut conditions, R_{b,i} the residue of
the integrand as a form (the leading singularity, with its orientation sign), eps the 6 x 6 determinant of Pluecker coordinates and X any
fixed line: the sum does not depend on it (paper, section 2.4). Since e_b(l_i) = -J_b(l_i) and J_b(l_1) = -J_b(l_2), the bracket is
2 J_b(l_i) at l_i and 0 at the other solution.

Leading singularity in momentum supertwistors: the line l meets (a-1 a) in a point alpha_a. A corner with the particles a..b-1 is the
tree A(alpha_a, a, .., b-1, alpha_b). The points on l are collinear, and each linear relation among them is a row of C (it annihilates
the bosonic twistors): two rows when the four points are distinct, one (an R-invariant) when l passes through one external twistor, none
when it passes through two.

terms(tw, k, A, B, X, field) returns (s, C) terms as bcfw.amplitude does. The pairs of solutions of the four-mass boxes may live in
F_{p^2}; such terms carry Quad numbers, and the sum of the two solutions is in F_p.
"""
from itertools import combinations

from .bcfw import Tw, amplitude, lin, rinv
from .field import ModP
from .linalg import det

PAIRS = list(combinations(range(4), 2))


class Quad:
    """a + b w with w^2 = d, d a non-square in Z/p."""
    __slots__ = ("a", "b", "d", "p")

    def __init__(self, a, b, d, p):
        self.a, self.b, self.d, self.p = a % p, b % p, d, p

    def _c(self, o):
        if isinstance(o, Quad):
            if (o.d, o.p) != (self.d, self.p):
                raise ValueError("two presentations of F_{p^2}")
            return o.a, o.b
        if isinstance(o, ModP):
            return o.v, 0
        if isinstance(o, int):
            return o, 0
        return None

    def _n(self, a, b):
        return Quad(a, b, self.d, self.p)

    def __add__(self, o):
        a, b = self._c(o)
        return self._n(self.a + a, self.b + b)
    __radd__ = __add__

    def __sub__(self, o):
        a, b = self._c(o)
        return self._n(self.a - a, self.b - b)

    def __rsub__(self, o):
        a, b = self._c(o)
        return self._n(a - self.a, b - self.b)

    def __mul__(self, o):
        a, b = self._c(o)
        return self._n(self.a * a + self.b * b % self.p * self.d, self.a * b + self.b * a)
    __rmul__ = __mul__

    def __neg__(self):
        return self._n(-self.a, -self.b)

    def inverse(self):
        n = (self.a * self.a - self.b * self.b % self.p * self.d) % self.p
        if n == 0:
            raise ZeroDivisionError("division by 0")
        i = pow(n, -1, self.p)
        return self._n(self.a * i, -self.b * i)

    def __truediv__(self, o):
        a, b = self._c(o)
        return self * self._n(a, b).inverse()

    def __rtruediv__(self, o):
        return self.inverse() * o

    def __pow__(self, e):
        r, x = self._n(1, 0), self if e >= 0 else self.inverse()
        e = abs(e)
        while e:
            if e & 1:
                r = r * x
            x = x * x
            e >>= 1
        return r

    def __eq__(self, o):
        a, b = self._c(o)
        return (self.a - a) % self.p == 0 and (self.b - b) % self.p == 0

    def __hash__(self):
        return hash((self.a, self.b))

    def conj(self):
        return self._n(self.a, -self.b)


def sqrt(x):
    """A square root of x in F_p, or in F_{p^2} when x is a non-square."""
    v, p = x.v, x.p
    if v and pow(v, (p - 1) // 2, p) != 1:
        d = next(d for d in range(2, p) if pow(d, (p - 1) // 2, p) != 1)          # one presentation of F_{p^2} for each p
        return Quad(0, sqrt(ModP(v * pow(d, -1, p), p)).v, d, p)
    if p % 4 == 3:
        return ModP(pow(v, (p + 1) // 4, p), p)
    q, s, z = p - 1, 0, 2                                              # Tonelli-Shanks
    while q % 2 == 0:
        q, s = q // 2, s + 1
    while pow(z, (p - 1) // 2, p) == 1:
        z += 1
    if not v:
        return ModP(0, p)
    m, c, t, r = s, pow(z, q, p), pow(v, q, p), pow(v, (q + 1) // 2, p)
    while t != 1:
        i, u = 0, t
        while u != 1:
            u, i = u * u % p, i + 1
        b = pow(c, 1 << (m - i - 1), p)
        m, c = i, b * b % p
        t, r = t * c % p, r * b % p
    return ModP(r, p)


def line(a, b):
    """Pluecker coordinates of (a b), in the order of PAIRS."""
    return [a[i] * b[j] - a[j] * b[i] for i, j in PAIRS]


def dot(u, v):
    """<a b c d> for the lines u = (a b), v = (c d)."""
    return u[0] * v[5] - u[1] * v[4] + u[2] * v[3] + u[3] * v[2] - u[4] * v[1] + u[5] * v[0]


def cut_lines(L):
    """The two lines that meet the four lines L (generic)."""
    # {l : dot(l, L_i) = 0} is spanned by u, w; then dot(u + t w, u + t w) = 0
    M = [[r[5], -r[4], r[3], r[2], -r[1], r[0]] for r in L]
    for fr in combinations(range(6), 2):
        pv = [c for c in range(6) if c not in fr]
        A = [[r[c] for c in pv] for r in M]
        d = det(A)
        if d != 0:
            break
    else:
        raise ZeroDivisionError("the four lines are dependent")
    sol = []
    for f in fr:
        v = [d * 0] * 6
        v[f] = d
        for i, c in enumerate(pv):
            v[c] = -det([[r[f] if j == i else x for j, x in enumerate(row)] for r, row in zip(M, A)])
        sol.append(v)
    u, w = sol
    a, b, c = dot(w, w), dot(u, w), dot(u, u)                          # a t^2 + 2 b t + c
    if a == 0:
        u, w, a, c = w, u, c, a
    if a == 0:                                                          # both vectors are lines
        w, a = [x + y for x, y in zip(u, w)], b + b
    r = sqrt(b * b - a * c)
    if r == 0:
        raise ZeroDivisionError("the two cut solutions coincide")
    return [[x * a + y * (e * r - b) for x, y in zip(u, w)] for e in (1, -1)]


def wedge(l, z):
    """l ^ z in the dual space: zero iff the line l contains z."""
    q = lambda i, j: l[PAIRS.index((i, j))]
    return [q(i, j) * z[k] - q(i, k) * z[j] + q(j, k) * z[i] for i, j, k in combinations(range(4), 3)]


def two_points(l):
    """Two points of the line l."""
    m = [[l[0] * 0] * 4 for _ in range(4)]
    for (i, j), x in zip(PAIRS, l):
        m[i][j], m[j][i] = x, -x
    for i, j in PAIRS:
        if m[i][j] != 0:
            return m[i], [x / m[i][j] for x in m[j]]                    # m_i ^ m_j = m_ij l


def jacobian(l, L):
    """det d<l L_i> / d(l), with the measure <AB d^2A><AB d^2B>."""
    a, b = two_points(l)
    one = l[0] * 0 + 1
    for f in PAIRS:
        v = [[one if i == c else one * 0 for i in range(4)] for c in f]
        V = det([a, b, *v])
        if V != 0:
            break
    return det([[dot(line(v[0], b), e), dot(line(v[1], b), e), dot(line(a, v[0]), e), dot(line(a, v[1]), e)] for e in L]) / V ** 2


def collinear(tw, lines, P):
    """Four distinct collinear points alpha_t = xi_t z_{i-} + eta_t z_i on the four lines: (S, two rows). The rows of p are the two relations
    among the alpha_t, and S = J R = -1 / ((12)(23)(34)(41) prod xi_t eta_t), (ij) the minors of p: the Jacobian J of the cut cancels."""
    pt = [lin(x, tw[i], y, tw[j]) for (i, j), (x, y) in zip(lines, P)]
    a, b, c, d = pt
    i, j = next((i, j) for i, j in PAIRS if a.z[i] * b.z[j] - a.z[j] * b.z[i] != 0)
    m = lambda x, y: x.z[i] * y.z[j] - x.z[j] * y.z[i]
    (u, v), (u4, v4) = [(m(q, b) / m(a, b), m(a, q) / m(a, b)) for q in (c, d)]              # c = u a + v b, d = u4 a + v4 b
    s = -1 / (u * v4 * (u * v4 - u4 * v))
    for x, y in P:
        s = s / (x * y)
    return s, [[u * x + v * y - z for x, y, z in zip(a.coef, b.coef, c.coef)], [u4 * x + v4 * y - z for x, y, z in zip(a.coef, b.coef, d.coef)]]


def residue(tw, k, b, l, field):
    """(J_b(l), the terms of R_{b,i}): the box b (0-based, increasing) of L_{n,k} at the cut line l."""
    n = len(tw)
    lines = [((i - 1) % n, i) for i in b]
    P, bar = [], []
    for i, j in lines:
        lo, hi = wedge(l, tw[i].z), wedge(l, tw[j].z)
        c = next(c for c in range(4) if lo[c] != 0 or hi[c] != 0)
        P.append((hi[c], -lo[c]))
    for t in range(4):
        i, j = b[t], b[(t + 1) % 4]
        bar.append((j - i) % n == 1 and P[t][0] == 0)                   # l passes through the only particle of the corner
    m = 4 - sum(bar)
    if k < m - 2:
        return None, []
    J = jacobian(l, [line(tw[i].z, tw[j].z) for i, j in lines])
    sign = -1 if True in bar and bar.index(True) % 2 else 1             # orientation
    if m == 4:
        s, rows = collinear(tw, lines, P)
        s = s / J
    elif m == 3:
        t = bar.index(True)
        o = [lines[(t + 2) % 4], lines[(t + 3) % 4]]
        s, r = rinv(tw[b[t]], *[tw[q] for e in o for q in e])
        rows = [r]
    else:
        s, rows = field(1), []
    out = [(k - m + 2, s * sign, rows)]
    pt = [lin(x, tw[i], y, tw[j]) for (i, j), (x, y) in zip(lines, P)]
    for t in range(4):
        i, size = b[t], (b[(t + 1) % 4] - b[t]) % n
        if size < 3:
            continue
        corner = [pt[t], *[tw[(i + q) % n] for q in range(size)], pt[(t + 1) % 4]]
        T = {q: amplitude(corner, q, field) for q in range(0, min(out[0][0] if len(out) == 1 else k, size - 2) + 1)}
        out = [(left - q, s * a, R + C) for left, s, R in out for q in T if q <= left for a, C in T[q]]
    return J, [(s, R) for left, s, R in out if left == 0]


def terms(tw, k, A, B, X, field):
    """The terms (s, C) of L_{n,k} at the loop line (A B) (two 4-vectors), with the auxiliary line X = (X1, X2)."""
    n = len(tw)
    zs = [t.z for t in tw]
    L = [line(zs[i - 1], zs[i]) for i in range(n)]
    ab, x = line(A, B), line(*X)
    d = [dot(ab, e) for e in L]
    dx = dot(ab, x)
    out = []
    for b in combinations(range(n), 4):
        den = 2 * d[b[0]] * d[b[1]] * d[b[2]] * d[b[3]]
        E = [x] + [L[i] for i in b]
        e0 = det(E + [ab]) / dx
        for l in cut_lines([L[i] for i in b]):
            J, R = residue(tw, k, b, l, field)
            out += [(s * (J - e0) / den, C) for s, C in R]
    return out


def rational(x):
    """An element of F_p that was computed in F_{p^2}."""
    if isinstance(x, Quad):
        if x.b:
            raise ArithmeticError("the sum over the two cut solutions is not in F_p")
        return ModP(x.a, x.p)
    return x
