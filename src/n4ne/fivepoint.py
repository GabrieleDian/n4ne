"""The squared tree superamplitude in the component seen by the five-point correlator's null-polygon limit.

The (5+l)-point Born-level supercorrelator component of the five-point l-loop integrand (rho = 0 at the external
points 1..5, rho^4 at the integration points 6..5+l) has, in the maximal null (5+l)-gon limit, the prediction
(Eden, Heslop, Korchemsky, Sokatchev, arXiv:1103.3714, 1103.4353)

    lim prod_{edges} x^2 C  =  prod_{edges} y^2 * top[ sum_{k1+k2=m} A_{n,k1} A_{n,k2} ],   m = n - 5 = l,

where top = the coefficient of prod_j rho_j^4 over the polygon integration points, and the chi's of the corner
twistors are linear forms in the 4m rho generators (EHKS 1103.4353 eq. 3.50). This is one sector below the four-point
top sector (k1 + k2 = n - 5 instead of n - 4), so the stack [C_sigma; C_tau] is not square in ker z and the
det^4 shortcut of ``topsector`` does not apply. Instead each stacked product is

    delta^{4m}([C_sigma; C_tau] chi) = prod_{rows r} prod_{A=1..4} (sum_a C[r][a] chi_a^A),

a product of 4m linear forms in the 4m generators, whose top coefficient is a single 4m x 4m determinant
(rows ordered row-major in (r, A), columns = generators in increasing order).
"""
from .bcfw import amplitude, originals
from .field import GF
from .linalg import det
from .oneloop import rational
from .oneloop import terms as loop_terms


def forms(c, chi, field):
    """The 4m x ngen matrix of the linear forms sum_a C[r][a] chi_a^A, rows ordered (r, A) row-major.
    chi[a][A] is the coefficient vector (length ngen) of chi_a^A in the generators."""
    ngen = len(chi[0][0])
    out = []
    for row in c:
        for A in range(4):
            v = [field(0)] * ngen
            for a, ca in enumerate(row):
                if ca != 0:
                    ch = chi[a][A]
                    v = [x + ca * y for x, y in zip(v, ch)]
            out.append(v)
    return out


def polygon_top(zs, chi, field, terms_by_k=None, sign_flip=None):
    """top[ sum_{k1+k2=m} A_{k1} A_{k2} ] with m = ngen / 4, from the stacked localised BCFW diagrams.
    zs: the n bosonic twistors; chi[a][A]: coefficient vectors of the chi's in the 4m rho generators.
    sign_flip = (k, i) flips the sign of BCFW term i of A_k (negative control)."""
    ngen = len(chi[0][0])
    assert ngen % 4 == 0
    m = ngen // 4
    if terms_by_k is None:
        tw = originals(zs, field)
        terms_by_k = {k: amplitude(tw, k, field) for k in range(m + 1)}
    if sign_flip is not None:
        k, i = sign_flip
        terms_by_k = dict(terms_by_k)
        terms_by_k[k] = [(-s if j == i else s, c) for j, (s, c) in enumerate(terms_by_k[k])]
    tot = field(0)
    for k1 in range(m + 1):
        for s1, c1 in terms_by_k[k1]:
            for s2, c2 in terms_by_k[m - k1]:
                tot = tot + s1 * s2 * det(forms(c1 + c2, chi, field))
    return tot


def chi_forms(ys, inserted, field):
    """The chi's of the corners of a null polygon as linear forms in the rho's of the polygon integration points (1103.4353 eq. 3.50).

    The i-th point of the polygon is the line (Z_{i-1} Z_i) with the y-plane ys[i] (two rows of 4); rho = 0 unless inserted[i]. The corner Z_i
    lies on the points i and i+1, so chi_i . y_{i,b} = rho_{i,2b} and chi_i . y_{i+1,b} = rho_{i+1,1b}. Returns chi[i][A], coefficient vectors in
    the 4m generators, ordered (point, alpha, b)."""
    k = len(ys)
    base = {i: 4 * t for t, i in enumerate(i for i in range(k) if inserted[i])}
    ngen = 4 * len(base)
    out = []
    for i in range(k):
        j = (i + 1) % k
        rows = ys[i] + ys[j]                                   # rows . chi_i = r
        d = det(rows)
        chi = []
        for A in range(4):
            v = [field(0)] * ngen
            for c in range(4):                                 # Cramer: the cofactor of (row c, column A)
                q, alpha = (i, 1) if c < 2 else (j, 0)
                if q in base:
                    minor = [[r[B] for B in range(4) if B != A] for e, r in enumerate(rows) if e != c]
                    v[base[q] + 2 * alpha + c % 2] = (det(minor) if (A + c) % 2 == 0 else -det(minor)) / d
            chi.append(v)
        out.append(chi)
    return out


def pair_sum(terms1, terms2, chi, field):
    """top[ sum s1 s2 delta((C1; C2) chi) ] for two lists of localised terms (s, C); terms1 may be a one-loop integrand."""
    a = [(s, forms(c, chi, field)) for s, c in terms1]
    b = [(s, forms(c, chi, field)) for s, c in terms2]
    tot = field(0)
    for s1, f1 in a:
        for s2, f2 in b:
            tot = tot + s1 * s2 * (det(f1 + f2) if f1 or f2 else field(1))
    return tot


def five_point_limit(Z, y, inserted, p, loop=None, X=None, parts=False):
    """prod_i y^2_{i,i+1} [ (A_n^2)^(L) ] at rho^4 of the inserted points, mod p: the limit of the five-point integrand F_5^(l) times
    prod_i x^2_{i,i+1} on the null n-gon with the points x_i = (Z_{i-1} Z_i) (arXiv:2612.17527, eq. polygonLimit).

    Z: n momentum twistors; y: n y-planes (two rows of 4); inserted: n booleans, n - 5 of them true (the integration points on the polygon,
    where the result does not depend on y); loop = (A, B): the line of one more integration point (L = 1), with X an auxiliary line on which
    the result does not depend. parts=True: the list of the sectors k = 0..n-5 of the first (loop) factor instead of the sum."""
    F = GF(p)
    n = len(Z)
    if not len(y) == len(inserted) == n or sum(map(bool, inserted)) != n - 5:
        raise ValueError("n twistors, n y-planes and n - 5 inserted points are needed")
    el = lambda rows: [[F(c) for c in r] for r in rows]
    zs, ys = el(Z), [el(q) for q in y]
    chi, tw, m = chi_forms(ys, inserted, F), originals(zs, F), n - 5
    second = [amplitude(tw, k, F) for k in range(m + 1)]
    first, f = second, F(1)
    if loop is not None:
        A, B = el(loop)
        X = el(X) if X is not None else el([[3, 1, 4, 15], [9, 2, 65, 35]])
        first, f = [loop_terms(tw, k, A, B, X, F) for k in range(m + 1)], F(2)
    for i in range(n):
        f = f * det(ys[i - 1] + ys[i])
    out = [rational(f * pair_sum(first[k], second[m - k], chi, F)).v for k in range(m + 1)]
    return out if parts else sum(out) % p
