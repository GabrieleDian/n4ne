"""The four-point correlator in bosonised space, from its f-graphs, mod p < 2^31.

With N = 4 + L points, F^(L) = sum_G c_G f_G (f_G the sum over the inequivalent labellings of G) and Eden, Heslop, Mason,
arXiv:1701.00453, eq. (27), the maximally nilpotent correlator is

    correlator(X, Y) = <X_1 ... X_N>^4  F^(L)( x_ij^2 -> <Y X_i X_j> ),    X_i in Gr(2, 2N), Y in Gr(2N-4, 2N).

    correlator(X, Y, graphs, p)         that function at a generic point
    fgraph_sum(x2, N, graphs, p)        F^(L) at given x_ij^2 (generic, no light-like pair)
    polygon_limit(x2, N, graphs, p, k)  lim xi^(k) F^(L) on the light-like k-gon x_1..x_k (default k = N), the others free;
                                        xi^(k) = prod_{a<=k} x_{a,a+1}^2 x_{a,a+2}^2

graphs: a list of f-graphs (edges, numerator, coefficient), 0-based vertices; see n4ne.fgraphs. x2: a dict {(i, j): value},
i < j, 0-based; light-like pairs are omitted. For several points pass a list of dicts (or lists of X and Y): the result is a list.
The sum over labellings is a dynamic programme over partial labellings, not a sum of N! terms (native/llmat.cpp).

    polygon_distances(Z, Y, p, loop)    the x2 of the light-like polygon of the amplitudes at (Z, Y), and of the loop line
    graph_values(x2, N, graphs, p, k)   the matrix (points x graphs) of the f_G, or of their polygon limits, without the coefficients
"""
import ctypes

import numpy as np

from .bosonised import frame
from .field import GF, residue
from .linalg import det
from .native import graph_bytes, library


def automorphisms(n, edges, num):
    """|Aut| of the f-graph: vertex permutations that preserve the multiplicity (numerator - denominator) of every pair."""
    w = [[0] * n for _ in range(n)]
    for a, b in edges:
        w[a][b] -= 1
        w[b][a] -= 1
    for (a, b), m in num.items():
        w[a][b] += m
        w[b][a] += m
    prof = [tuple(sorted(r)) for r in w]
    img = []

    def go():
        v = len(img)
        if v == n:
            return 1
        c = 0
        for x in range(n):
            if x not in img and prof[x] == prof[v] and all(w[v][u] == w[x][img[u]] for u in range(v)):
                img.append(x)
                c += go()
                img.pop()
        return c
    return go()


def _values(x2, pairs, p):
    v = [residue(x2[q], p) for q in pairs]
    if 0 in v:
        raise ZeroDivisionError(f"x2 vanishes for the pair {pairs[v.index(0)]}")
    return v


def graph_values(x2, N, graphs, p, k=0, threads=1):
    """uint64 array (points x graphs), or one row for a single dict. k = 0: f_G at generic x_ij^2; k >= 4: lim xi^(k) f_G."""
    if p >= 1 << 31:
        raise ValueError("the correlator needs p < 2^31")
    if k == 0 and N > 15:
        raise ValueError("no limit: N <= 15")
    many = not isinstance(x2, dict)
    pairs = [(a, b) for a in range(N) for b in range(a + 1, N) if not (b < k and (b - a in (1, k - 1)))]
    pts = np.array([_values(q, pairs, p) for q in (x2 if many else [x2])], dtype=np.uint64)
    data, out, err = graph_bytes(graphs, N), np.zeros((len(pts), len(graphs)), np.uint32), ctypes.create_string_buffer(256)
    if library().n4ne_graphs(N, k, p, len(pts), pts.ctypes.data, data, len(data), len(graphs), threads, out.ctypes.data, err):
        raise ValueError(err.value.decode())
    out = out.astype(np.uint64)
    if k == 0:                                                          # the sum over all N! labellings, divided by |Aut|
        aut = [automorphisms(N, g[0], g[1]) for g in graphs]
        if any(a % p == 0 for a in aut):
            raise ZeroDivisionError(f"the order of an automorphism group vanishes mod {p}; use a prime larger than N")
        out = out * np.array([pow(a, -1, p) for a in aut], np.uint64) % np.uint64(p)
    return out if many else out[0]


def _combine(m, graphs, p):
    c = [g[2].numerator * pow(g[2].denominator, -1, p) % p for g in graphs]
    out = [sum(int(x) * y for x, y in zip(row, c)) % p for row in np.atleast_2d(m)]
    return out if m.ndim == 2 else out[0]


def fgraph_sum(x2, N, graphs, p, threads=1):
    return _combine(graph_values(x2, N, graphs, p, 0, threads), graphs, p)


def polygon_limit(x2, N, graphs, p, k=None, threads=1):
    return _combine(graph_values(x2, N, graphs, p, N if k is None else k, threads), graphs, p)


def polygon_distances(Z, Y, p, loop=None):
    """{(i, j): x_ij^2} mod p for polygon_limit, from the arguments of tree(Z, Y, p, loop=...): x_i is the line (i-1 i) projected through Y,
    0-based and cyclic, and x_n is the loop line. The light-like pairs are omitted."""
    F, n = GF(p), len(Z)
    zh, _ = frame([[F(residue(x, p)) for x in v] for v in [*Z, *([] if loop is None else loop)]], [[F(residue(x, p)) for x in v] for v in Y], F)
    line = lambda i: [zh[n], zh[n + 1]] if i == n else [zh[i - 1] if i else zh[n - 1], zh[i]]
    N = n + (loop is not None)
    return {(i, j): det(line(i) + line(j)).v for i in range(N) for j in range(i + 1, N) if j == n or j - i not in (1, n - 1)}


def brackets(X, Y, p):
    """(<X_1 ... X_N>, {(i, j): <Y X_i X_j>}) mod p. X: N pairs of vectors of length 2N; Y: 2N - 4 vectors."""
    F = GF(p)
    rows = [[F(residue(x, p)) for x in v] for pt in X for v in pt]
    zh, _ = frame(rows, [[F(residue(x, p)) for x in v] for v in Y], F)
    N = len(X)
    return det(rows).v, {(i, j): det([zh[2 * i], zh[2 * i + 1], zh[2 * j], zh[2 * j + 1]]).v for i in range(N) for j in range(i + 1, N)}


def correlator(X, Y, graphs, p, threads=1):
    many = np.ndim(X) == 4
    N = np.shape(X)[-3]
    if np.shape(X)[-3:] != (N, 2, 2 * N) or np.shape(Y) != np.shape(X)[:-3] + (2 * N - 4, 2 * N):
        raise ValueError(f"X has shape {np.shape(X)} and Y {np.shape(Y)}: need (N, 2, 2N) and (2N-4, 2N), or as many of each")
    b = [brackets(x, y, p) for x, y in (zip(X, Y) if many else [(X, Y)])]
    f = fgraph_sum([q for _, q in b], N, graphs, p, threads)
    out = [pow(d, 4, p) * v % p for (d, _), v in zip(b, f)]
    return out if many else out[0]
