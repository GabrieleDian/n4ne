"""Segments in the amplituhedron on which its canonical function, or a product of amplitudes, is not log-convex, in exact arithmetic.

If Omega(Y) = int dmu(W) f(<Y W>) with mu >= 0 supported on <Y W> > 0 and f(x) = exp(-x) or x^-(K+4), then along Y + t V (one row of Y
moves, so the Pluecker coordinates are linear in t) Omega^(-1/(K+4)) is concave in t, and Omega log-convex,
Omega(Y)^2 <= Omega(Y - d V) Omega(Y + d V). All the examples violate the second, weaker property. K = 1 is the control: there Omega is the volume of the dual polytope."""
import json
from decimal import Decimal as D, getcontext
from fractions import Fraction as F
from itertools import combinations
from pathlib import Path

from n4ne import bosonised, over_Q, product

getcontext().prec = 60
# n, K, k1; Z: the n rows Z_i; C: Y = C Z; v: V = sum_i v_i Z_i moves the first row of Y. Found by clean.py, simplified by simp.py
CASES = {(c["n"], c["K"], c["k1"]): (c["Z"], c["C"], c["v"]) for c in json.load(open(Path(__file__).with_name("counterexamples.json")))}


def det(A):
    A, d = [[F(x) for x in r] for r in A], F(1)
    for c in range(len(A)):
        q = next((r for r in range(c, len(A)) if A[r][c]), None)
        if q is None:
            return F(0)
        if q != c:
            A[c], A[q], d = A[q], A[c], -d
        d *= A[c][c]
        for r in range(c + 1, len(A)):
            f = A[r][c] / A[c][c]
            A[r] = [x - f * y for x, y in zip(A[r], A[c])]
    return d


def positive(M):
    """all maximal minors of M (rows are the short side) are positive"""
    return all(det([[r[i] for i in I] for r in M]) > 0 for I in combinations(range(len(M[0])), len(M)))


def three_points(n, K, k1, Z, C, v, d=None):
    """(Omega(Y - d V), Omega(Y), Omega(Y + d V)), d, and the rows of Y"""
    Y = [[sum(F(c) * z[a] for c, z in zip(r, Z)) for a in range(K + 4)] for r in C]
    V = [sum(F(c) * z[a] for c, z in zip(v, Z)) for a in range(K + 4)]
    br = lambda w: [det([w] + Y[1:] + [Z[i], Z[(i + 1) % n], Z[j], Z[(j + 1) % n]])
                    for i in range(n) for j in range(i + 2, n) if (j + 1) % n != i]
    dist = min(abs(a / b) for a, b in zip(br(Y[0]), br(V)) if b)            # no physical pole for |t| < dist: still in the amplituhedron
    d = dist * F(3, 10) if d is None else d
    assert d < dist
    at = lambda t: [[a + t * b for a, b in zip(Y[0], V)]] + Y[1:]
    return [over_Q(lambda p: product(Z, at(t), k1, p)) for t in (-d, F(0), d)], d, [at(t) for t in (-d, F(0), d)]


def concavity(vals, K):
    """phi(middle) / mean(phi(ends)) - 1 for phi = Omega^(-1/(K+4)): >= 0 for a positive measure"""
    a, b, c = [(D(abs(x).denominator) / D(abs(x).numerator)) ** (D(1) / (K + 4)) for x in vals]
    return float(2 * b / (a + c) - 1)


if __name__ == "__main__":
    Z, C, v = CASES[7, 2, 0]
    assert positive([list(c) for c in zip(*Z)]) and positive(C)
    (a, b, c), d, pts = three_points(7, 2, 0, Z, C, v, F(4, 25))
    for t in (-d, d):
        assert positive([[x + t * y for x, y in zip(C[0], v)], C[1]])       # the ends are C Z with C positive too
    text = dict(l.rstrip("\n").split("\t")[:2] for l in open(Path(__file__).parents[2] / "tests/data/amplituhedronlg_exprs.tsv"))["N2MHV7BCFW"]
    assert [bosonised.value(text, [[F(x) for x in z] for z in Z], y, F) for y in pts] == [a, b, c]     # an independent expression
    print("A_{7,2}: Omega(Y)^2 - Omega(Y-dV) Omega(Y+dV) > 0:", b * b > a * c, " relative %.6e" % float(b * b / (a * c) - 1))
    print("         concavity of Omega^(-1/6): %.3e (a positive measure needs >= 0)" % concavity((a, b, c), 2))
    assert b * b > a * c
    for (n, K, k1), (Z, C, v) in CASES.items():
        assert positive([list(c) for c in zip(*Z)]) and positive(C)
        a, b, c = vals = three_points(n, K, k1, Z, C, v)[0]
        assert min(vals) > 0 and b * b > a * c and concavity(vals, K) < 0
        print("A_{%d,%d} * A_{%d,%d}: Omega(Y)^2 / (Omega(Y-dV) Omega(Y+dV)) = %.6f, concavity %.3e" % (n, k1, n, K - k1, float(b * b / (a * c)), concavity(vals, K)))
