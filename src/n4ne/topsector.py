"""The top sector of the squared tree superamplitude, as a scalar.

At total degree k1 + k2 = n - 4 every stacked matrix [C_sigma; C_tau] is (n-4) x n with rows in ker z, an
(n-4)-dimensional space. So [C_sigma; C_tau] = M K for one fixed basis K, and

    delta^{4(n-4)}([C_sigma; C_tau] chi) = det(M)^4 delta^{4(n-4)}(K chi),

which is the unique maximally nilpotent invariant. Restricting to any fixed set S of n-4 columns with det K_S != 0,
det(M) = det([C_sigma; C_tau]_S) / det(K_S), so ratios of top-sector objects are ratios of det(C_S)^4.

This returns the right-hand side of the duality (Heslop, Tran, arXiv:1803.11491, eq. 2.5) at tree level:

    R_n = (1/2) sum_{k=0}^{n-4} A_{n,k} A_{n,n-4-k} / A_{n,n-4},

which the n-gon light-like limit of xi^(n) F^(n-4) must equal.
"""
from .bcfw import amplitude, originals
from .linalg import det


def top_value(terms_by_k, n, field, cols=None):
    """sum_k sum_{sigma in A_k, tau in A_{n-4-k}} s_sigma s_tau det([C_sigma; C_tau]_S)^4 (unnormalised)."""
    r = n - 4
    s_cols = list(range(n - r, n)) if cols is None else list(cols)
    tot = field(0)
    for k in range(0, r + 1):
        for s1, c1 in terms_by_k[k]:
            for s2, c2 in terms_by_k[r - k]:
                d = det([[row[i] for i in s_cols] for row in c1 + c2])
                tot = tot + s1 * s2 * d ** 4
    return tot


def amplitudes(zs, field):
    """{k: BCFW terms of A_{n,k}} for k = 0..n-4."""
    n = len(zs)
    tw = originals(zs, field)
    return {k: amplitude(tw, k, field) for k in range(0, n - 3)}


def duality_rhs(zs, field, terms_by_k=None, cols=None):
    """R_n = (1/2) sum_k A_k A_{n-4-k} / A_{n-4}, a scalar."""
    n = len(zs)
    if terms_by_k is None:
        terms_by_k = amplitudes(zs, field)
    r = n - 4
    s_cols = list(range(n - r, n)) if cols is None else list(cols)
    (s0, c0), = terms_by_k[r]
    norm = s0 * det([[row[i] for i in s_cols] for row in c0]) ** 4
    return top_value(terms_by_k, n, field, s_cols) / (2 * norm)
