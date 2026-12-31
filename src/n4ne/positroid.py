"""Positroid data of the localised on-shell diagrams, and when the product of two of them vanishes.

Conventions. Columns are 0-based, a = 0..n-1.
- **Decorated permutation**, affine convention a <= f(a) <= a + n, extended by f(a + n) = f(a) + n:
  f(a) = min{j >= a : c_a in span(c_{a+1}, ..., c_j)}, with the columns read mod n. A loop (zero column) has
  f(a) = a and a coloop f(a) = a + n. The rank of the cell is k = sum_a (f(a) - a) / n.
- **Interval ranks.** The rank of the cyclic interval [i, i+L-1] (1 <= L <= n) is #{a in it : f(a) > i+L-1}: read
  the columns from right to left, and column a is new iff it is not in the span of a+1..i+L-1. The nullity
  L - rank counts the a in the interval whose image f(a) also lies in it.
- **Bases** come from the Grassmann necklace I_i = {f(j) mod n : j < i <= f(j)} and Oh's theorem (a k-set B is a
  basis iff B >=_i I_i in the Gale order of i < i+1 < ... < i-1, for every i).

The vanishing criteria:
- **any sector**, k = k1 + k2 <= n - 4: f_sigma f_tau = 0 iff some subset A of the columns has
  r_sigma(A) + r_tau(A) < min(k, k + 4 + |A| - n). The "if" direction is proved; the "only if" direction is a
  conjecture, verified on BCFW pairs.
- **top sector**, k = n - 4: it is enough to look at the cyclic intervals I with |I| <= n - 5, and the condition
  becomes nullity_sigma(I) + nullity_tau(I) > |I|.

Everything here is exact. Matrices are lists of rows of Python ints, or ModP, reduced mod p.
"""
from itertools import combinations


# ---------------------------------------------------------------------------------------------- linear algebra mod p

def _rank(rows, p):
    """The rank mod p of a list of integer row vectors."""
    m = [[x % p for x in r] for r in rows]
    rank, ncol = 0, len(m[0]) if m else 0
    for c in range(ncol):
        piv = next((i for i in range(rank, len(m)) if m[i][c]), None)
        if piv is None:
            continue
        m[rank], m[piv] = m[piv], m[rank]
        inv = pow(m[rank][c], p - 2, p)
        m[rank] = [x * inv % p for x in m[rank]]
        for i in range(len(m)):
            if i != rank and m[i][c]:
                f = m[i][c]
                m[i] = [(x - f * y) % p for x, y in zip(m[i], m[rank])]
        rank += 1
        if rank == len(m):
            break
    return rank


def _ints(C, p):
    return [[(x.v if hasattr(x, "v") else int(x)) % p for x in r] for r in C]


def column_rank(C, cols, p):
    """The rank mod p of the columns cols of the k x n matrix C."""
    if not cols or not C:
        return 0
    return _rank([[C[a][i] for a in range(len(C))] for i in cols], p)


def perm_of_matrix(C, n, p):
    """The decorated permutation (affine, tuple of f(0..n-1)) of the row span of C (k x n, k >= 0) mod p."""
    C = _ints(C, p)
    out = []
    for a in range(n):
        if all(r[a] == 0 for r in C):
            out.append(a)
            continue
        f = a + n
        for j in range(a + 1, a + n):
            cols = [x % n for x in range(a + 1, j + 1)]
            if column_rank(C, cols, p) == column_rank(C, cols + [a], p):
                f = j
                break
        out.append(f)
    return tuple(out)


def bases_of_matrix(C, n, p):
    """The k-sets of columns with a nonzero minor mod p."""
    C = _ints(C, p)
    k = len(C)
    return {frozenset(B) for B in combinations(range(n), k) if column_rank(C, list(B), p) == k}


# ------------------------------------------------------------------------------------------- combinatorics of f

def k_of(f):
    n = len(f)
    return sum(x - a for a, x in enumerate(f)) // n


def _aff(f, x):
    n = len(f)
    return f[x % n] + (x - x % n)


def interval_rank(f, i, L):
    """The rank of the cyclic interval i, i+1, ..., i+L-1 (1 <= L <= n)."""
    j = i + L - 1
    return sum(1 for a in range(i, i + L) if _aff(f, a) > j)


def interval_nullities(f):
    """N[i][L] = L - rank of the cyclic interval of length L starting at i (L = 0..n)."""
    n = len(f)
    return [[L - interval_rank(f, i, L) if L else 0 for L in range(n + 1)] for i in range(n)]


def necklace(f):
    """The Grassmann necklace (I_0, ..., I_{n-1}) of f."""
    n = len(f)
    return [frozenset(_aff(f, j) % n for j in range(i - n, i) if _aff(f, j) >= i) for i in range(n)]


def bases_of_perm(f):
    """The bases of the positroid of f, by Oh's theorem."""
    n, k = len(f), k_of(f)
    neck = necklace(f)
    out = set()
    for B in combinations(range(n), k):
        ok = True
        for i in range(n):
            b = sorted((x - i) % n for x in B)
            c = sorted((x - i) % n for x in neck[i])
            if any(x < y for x, y in zip(b, c)):
                ok = False
                break
        if ok:
            out.add(frozenset(B))
    return out


def length(f):
    """l(f) = #{(i, j) : 0 <= i < n, i < j, f(i) > f(j)} for the affine permutation f (inversions)."""
    n = len(f)
    return sum(1 for i in range(n) for j in range(i + 1, i + 2 * n + 1) if _aff(f, i) > _aff(f, j))


def cell_dim(f):
    """The dimension k(n-k) - l(f) of the positroid cell."""
    n, k = len(f), k_of(f)
    return k * (n - k) - length(f)


# -------------------------------------------------------------------------------- rank tables and matroid union

def rank_table(bases, n, k):
    """r(A) for every subset A of the n columns (bitmask index), from the bases: r(A) = max |A cap B|."""
    import numpy as np
    pop = np.array([bin(x).count("1") for x in range(1 << n)], dtype=np.int32)
    if k == 0:
        return np.zeros(1 << n, dtype=np.int32)
    masks = np.array([sum(1 << i for i in B) for B in bases], dtype=np.int64)
    A = np.arange(1 << n, dtype=np.int64)
    r = np.zeros(1 << n, dtype=np.int32)
    for s in range(0, len(masks), 256):
        r = np.maximum(r, pop[A[:, None] & masks[None, s:s + 256]].max(axis=1))
    return r


def union_rank(r1, r2, n):
    """The rank table of the matroid union (Edmonds): r(A) = |A| + min_{B subset A} (r1(B) + r2(B) - |B|)."""
    import numpy as np
    pop = np.array([bin(x).count("1") for x in range(1 << n)], dtype=np.int32)
    h = (r1.astype(np.int32) + r2 - pop).copy()
    for i in range(n):                     # subset-min transform, one bit at a time
        h = h.reshape(-1, 2, 1 << i)
        h[:, 1, :] = np.minimum(h[:, 1, :], h[:, 0, :])
        h = h.reshape(-1)
    return pop + h


def perm_of_rank(rt, n):
    """The decorated permutation of a matroid given by its rank table; for a non-positroid matroid it is the
    permutation of its positroid envelope."""
    def mask(cols):
        return sum(1 << (c % n) for c in cols)
    out = []
    for a in range(n):
        if rt[1 << a] == 0:
            out.append(a)
            continue
        f = a + n
        for j in range(a + 1, a + n):
            m = mask(range(a + 1, j + 1))
            if rt[m | (1 << a)] == rt[m]:
                f = j
                break
        out.append(f)
    return tuple(out)


# ---------------------------------------------------------------------------------------- vanishing criteria

def vanishes_subsets(r1, r2, n, k):
    """The general criterion: the product of two localised on-shell diagrams with rank tables r1, r2 and
    k = k1 + k2 <= n - 4 vanishes iff r1(A) + r2(A) < min(k, k + 4 + |A| - n) for some subset A."""
    import numpy as np
    pop = np.array([bin(x).count("1") for x in range(1 << n)], dtype=np.int32)
    need = np.minimum(k, k + 4 + pop - n)
    return bool(np.any(r1 + r2 < need))


def vanishes_top(N1, N2):
    """The top-sector criterion (k1 + k2 = n - 4) from the interval nullities of the two permutations: the
    product vanishes iff some cyclic interval I with |I| <= n - 5 has nullity_1(I) + nullity_2(I) > |I|."""
    n = len(N1)
    return any(N1[i][L] + N2[i][L] > L for i in range(n) for L in range(1, n - 4))
