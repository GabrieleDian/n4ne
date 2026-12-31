"""Derivatives of tree superamplitudes and of their products at real points of bosonised space, by backpropagation.

    value, dZ, dY, error = gradient(Z, Y, k1=0)

value is (A_{n,k1} * A_{n,K-k1})(Z, Y) as in generic.py, dZ and dY its derivatives with respect to all the components of Z and Y. The
calculation is in extended precision (80 bit where numpy.longdouble is), not exact, and it degrades near the poles, physical or spurious.
error is an estimate (not a bound) of the relative error of the value and of the largest derivatives, the largest of
- the effect on the value of a rounding error in each component of Z, Y and of the projected twistors, from the derivatives themselves,
  and of the cancellations among the diagrams;
- the violation of the identities sum_a Z_ia dZ_ia = 0, which hold because the value has weight zero in every Z_i;
- the violation of Z^T dZ + Y^T dY = -K value, which holds because the value becomes det(G)^(-K) times itself for Z -> Z G, Y -> Y G.
The last one sees errors of the derivatives close to a spurious pole, where they can lose twice as many digits as the value.
The spurious poles depend on the leg from which the recursion starts, the result does not: the other legs are tried until error < good,
and the best one is kept. If its error is larger than tol an ArithmeticError is raised.
"""
from operator import index

import numpy as np

from .native import library

LD = np.longdouble
EPS = np.finfo(LD).eps


def _frame(Y):
    """R, T: R in SO(K+4) with Y = T R[:K]. A double precision QR decomposition refined by Gram-Schmidt in extended precision."""
    K, m = Y.shape
    R = np.linalg.qr(Y.T.astype(float), mode="complete")[0].T.astype(LD)
    for i in range(m):
        v = Y[i].copy() if i < K else R[i]
        for _ in range(3):
            v = v - (R[:i] @ v) @ R[:i]
            v = v / np.sqrt(v @ v)
        R[i] = v
    if np.linalg.det(R.astype(float)) < 0:
        R[-1] = -R[-1]
    return R, Y @ R[:K].T


def _scales(M):
    """powers of two that bring the largest component of every row between 1/2 and 1"""
    a = abs(M).max(axis=1, initial=0)
    return np.ldexp(LD(1), -np.frexp(np.where(a > 0, a, LD(1)))[1])


def _inverse(T):
    X = np.linalg.inv(T.astype(float)).astype(LD)
    one = np.eye(len(T), dtype=LD)
    for _ in range(3):
        X = X @ (2 * one - T @ X)
    return X


def _det(T):
    T, d = T.copy(), LD(1)
    for c in range(len(T)):
        q = c + int(np.argmax(abs(T[c:, c])))
        if q != c:
            T[[c, q]] = T[[q, c]]
            d = -d
        d *= T[c, c]
        for r in range(c + 1, len(T)):
            T[r] = T[r] - T[r, c] / T[c, c] * T[c]
    return d


def _call(zw, size, n, K, k1):
    """value, derivatives and error estimate in the frame; size: bounds on the terms whose sums are the components zw"""
    zw = np.ascontiguousarray(zw)
    v, mag, g = np.zeros(1, LD), np.zeros(1, LD), np.zeros_like(zw)
    if library().n4ne_gradient(n, K, k1, zw.ctypes.data, v.ctypes.data, g.ctypes.data, mag.ctypes.data) < 0:
        raise ValueError(f"n = {n}, K = {K}, k1 = {k1}: bad arguments")
    v = v[0]
    if not (np.isfinite(v) and np.isfinite(g).all()) or v == 0:
        return v, g, np.inf
    broken = abs((zw * g).sum(axis=1)).max() / abs(v)                    # the exact value has weight zero in every Z_i
    error = max(broken, EPS * ((size * abs(g)).sum() + mag[0]) / abs(v))
    return v, g, float(error) if np.isfinite(error) else np.inf


def gradient(Z, Y, k1=0, good=1e-14, tol=1e-6):
    Z, Y, k1 = np.array(Z, dtype=LD), np.array(Y, dtype=LD), index(k1)
    if Z.ndim != 2:
        raise ValueError(f"Z has shape {Z.shape}: need (n, K+4)")
    n, m = Z.shape
    K = m - 4
    if K == 0 and Y.shape == (0,):
        Y = Y.reshape(0, 4)
    if not 0 <= k1 <= K <= min(n - 4, 8) or Y.shape != (K, m):
        raise ValueError(f"Z {Z.shape}, Y {Y.shape}, k1 = {k1}: need Z of shape (n, K+4), Y of shape (K, K+4), 0 <= k1 <= K <= min(n-4, 8)")
    if not (np.isfinite(Z).all() and np.isfinite(Y).all()):
        raise ValueError("Z and Y must be finite")
    sz, sy = _scales(Z), _scales(Y)                                       # weights 0 in Z_i and -(K+4) in Y_a: computed with rows of order one
    Z, Y, scale = Z * sz[:, None], Y * sy[:, None], np.prod(sy) ** (K + 4)
    if K and np.linalg.matrix_rank(Y.astype(float)) < K:
        raise ValueError("the rows of Y are linearly dependent")
    R, T = _frame(Y)
    iT, dT = _inverse(T), _det(T)
    A, B = Z @ R.T, abs(Z) @ abs(R.T)
    zw, size = np.hstack([A[:, K:], A[:, :K] @ iT]), np.hstack([B[:, K:], B[:, :K] @ abs(iT)])      # Z_i = sum_a w_ia Y_a + sum_b zhat_ib R_{K+b}
    zw[:, 0] *= dT                                                       # a frame of determinant 1
    size[:, 0] *= abs(dT)
    best = None
    for s in range(n):
        v, g, error = _call(np.roll(zw, -s, axis=0), np.roll(size, -s, axis=0), n, K, k1)
        if error < np.inf:
            g = np.roll(g, s, axis=0)
            gz, gw = g[:, :4].copy(), g[:, 4:]
            gz[:, 0] *= dT
            dZ = gz @ R[K:] + gw @ iT.T @ R[:K]
            # dY = a Y + b R[K:]: the value has weight -(K+4) in det a, and b shifts zhat by -w b
            dY = -(K + 4) * v * (iT.T @ R[:K]) - zw[:, 4:].T @ gz @ R[K:]
            ward = float(abs((Z.T @ dZ + Y.T @ dY) / v + K * np.eye(m)).max())
            error = max(error, float(EPS * (abs(Z * dZ).sum() + abs(Y * dY).sum()) / abs(v)), ward if np.isfinite(ward) else np.inf)
            if best is None or error < best[3]:
                best = v, dZ, dY, error
            if error < good:
                break
    if best is None or not best[3] <= tol:
        raise ArithmeticError(f"estimated relative error {best[3] if best else np.inf:.1e}: no accurate evaluation found. The point may be close to a pole, the value may be zero, or Z and Y badly conditioned")
    v, dZ, dY, error = best
    return v * scale, dZ * (scale * sz[:, None]), dY * (scale * sy[:, None]), error
