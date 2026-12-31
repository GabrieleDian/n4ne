"""Superamplitudes and their products at generic points (Z, Y) of bosonised space, mod p, with the native library.

    tree(Z, Y, p)               A_{n,K}(Z, Y),  K = the number of rows of Y
    product(Z, Y, k1, p)        (A_{n,k1} * A_{n,K-k1})(Z, Y): both factors in the same bosonised space. It is not the product of
                                two separately bosonised amplitudes.
    squared(Z, Y, p)            sum_{k=0}^{K} A_{n,k} * A_{n,K-k}

With loop=AB, the loop line as two vectors of length K+4, these are the one-loop integrands at that line: tree gives L_{n,K}, product
gives L_{n,k1} * A_{n,K-k1} and squared 2 sum_k L_{n,k} * A_{n,K-k}. L is a rational function of the brackets <Y A B i-1 i> with weight
-4 in (A B); oneloop.py explains the construction and fixes its normalisation.

All amplitudes are divided by the MHV tree. Z has shape (n, K+4) and Y (K, K+4), or (points, n, K+4) and (points, K, K+4); entries
are integers, fractions or elements of Z/p, read mod p. The result is an int, or a list of ints. Normalisation: a bosonised delta^{4k}(C chi) is det(C w^T)^4, as
in bosonised.py. A point where a denominator vanishes raises ZeroDivisionError.
"""
from operator import index

import numpy as np

from .field import residue
from .native import library


def _array(x, p, many):
    """x mod p as contiguous uint64, with a leading axis for the points."""
    if isinstance(x, np.ndarray) and x.dtype == np.uint64:
        a = x % np.uint64(p)
    else:
        one = lambda m: [[residue(t, p) for t in r] for r in m]
        a = np.array([one(m) for m in x] if many else one(x), dtype=np.uint64)
    return np.ascontiguousarray(a if many else a[None])


def product(Z, Y, k1, p, threads=1, loop=None, xseed=1):
    p, k1 = index(p), index(k1)
    if not 2 < p < 1 << 62 or p % 2 == 0:
        raise ValueError(f"p = {p}: need an odd prime below 2^62")
    many = np.ndim(Z) == 3
    Z = _array(Z, p, many)
    npts, n, m = Z.shape
    K = m - 4
    if n < 4 or not 0 <= k1 <= K <= n - 4:
        raise ValueError(f"n = {n}, K = {K}, k1 = {k1}: need 0 <= k1 <= K <= n - 4")
    if len(Y) != (npts if many else K):
        raise ValueError(f"Z {Z.shape} needs {f'{npts} times ' if many else ''}{K} vectors Y")
    Y = _array(Y, p, many) if K else np.zeros((npts, 0, m), np.uint64)
    if Y.shape != (npts, K, m):
        raise ValueError(f"Z {Z.shape} needs Y of shape {(npts, K, m)}, got {Y.shape}")
    out, bad = np.zeros(npts, np.uint64), np.zeros(npts, np.uint8)
    if loop is None:
        err = library().n4ne_product(n, K, k1, p, npts, Z.ctypes.data, Y.ctypes.data, threads, out.ctypes.data, bad.ctypes.data)
    else:
        loop = _array(loop, p, many)
        if loop.shape != (npts, 2, m):
            raise ValueError(f"loop must have shape {(npts, 2, m)}, got {loop.shape}")
        err = library().n4ne_oneloop(n, K, k1, p, npts, Z.ctypes.data, Y.ctypes.data, loop.ctypes.data, xseed, threads, out.ctypes.data,
                                   bad.ctypes.data)
    if err:
        raise ValueError(f"n = {n}, K = {K}, k1 = {k1}, p = {p}: bad arguments")
    if bad.any():
        raise ZeroDivisionError(f"a denominator vanishes at point(s) {np.nonzero(bad)[0].tolist()[:5]}")
    return [int(x) for x in out] if many else int(out[0])


def tree(Z, Y, p, threads=1, loop=None):
    return product(Z, Y, 0 if loop is None else np.shape(Z)[-1] - 4, p, threads, loop)


def squared(Z, Y, p, threads=1, loop=None):
    K = np.shape(Z)[-1] - 4
    if K < 0:
        raise ValueError(f"Z has shape {np.shape(Z)}: the vectors need at least 4 components")
    if loop is not None:
        parts = [product(Z, Y, k, p, threads, loop) for k in range(K + 1)]
        return [2 * sum(row) % p for row in zip(*parts)] if np.ndim(Z) == 3 else 2 * sum(parts) % p
    parts = [product(Z, Y, k, p, threads) for k in range(K // 2 + 1)]
    mult = [1 if 2 * k == K else 2 for k in range(K // 2 + 1)]
    if np.ndim(Z) == 3:
        return [sum(m * x for m, x in zip(mult, row)) % p for row in zip(*parts)]
    return sum(m * x for m, x in zip(mult, parts)) % p
