"""Light-like n-gons in D dimensions over F_p, as the values x^2_ab of their non-adjacent pairs.

The vertices are x_0, ..., x_{n-1} with x_{a+1} - x_a = q_a null and sum_a q_a = 0. The metric is
v.w = v_0 w_1 + v_1 w_0 - sum_{i >= 2} v_i w_i (any non-degenerate form will do over F_p), so v is null when
v_1 = sum_{i >= 2} v_i^2 / (2 v_0).

Construction: q_0, ..., q_{n-3} are random null vectors; with Q their sum and k a random null vector,
q_{n-2} = alpha k and q_{n-1} = -Q - alpha k, with alpha = -Q^2 / (2 Q.k), are null and close the polygon. Every
light-like n-gon (up to translation) arises this way, so random points are generic points of the D-dimensional
light-like configuration space.

The pairs are ordered as in native/llmat (`evalx`): a < b lexicographically, skipping (a, a+1) and (0, n-1). For
D = 4 the values agree, up to the weights that L_G does not see, with the momentum-twistor ones
<a-1 a b-1 b> (tests/test_llmat.py).
"""
import random


def pairs(n):
    return [(a, b) for a in range(n) for b in range(a + 1, n) if b - a not in (1, n - 1)]


def pairs_partial(n, k):
    """The pairs a < b of n points that are not edges of the k-gon on 0..k-1, in the order of llmat evalp."""
    return [(a, b) for a in range(n) for b in range(a + 1, n) if not (b < k and b - a in (1, k - 1))]


def all_pairs(n):
    return [(a, b) for a in range(n) for b in range(a + 1, n)]


def dot(v, w, p):
    return (v[0] * w[1] + v[1] * w[0] - sum(x * y for x, y in zip(v[2:], w[2:]))) % p


def null_vector(D, p, rng):
    while True:
        v0 = rng.randrange(1, p)
        rest = [rng.randrange(p) for _ in range(D - 2)]
        v1 = sum(x * x for x in rest) % p * pow(2 * v0, p - 2, p) % p
        return [v0, v1] + rest


def lightlike_polygon(n, D, p, seed):
    """The vertices x_0..x_{n-1} (lists of D residues) of a random light-like n-gon in D dimensions mod p."""
    if D < 3:
        raise ValueError("need D >= 3")
    rng = random.Random(seed)
    while True:
        q = [null_vector(D, p, rng) for _ in range(n - 2)]
        Q = [sum(c) % p for c in zip(*q)]
        k = null_vector(D, p, rng)
        Qk, QQ = dot(Q, k, p), dot(Q, Q, p)
        if Qk == 0:
            continue
        alpha = (p - QQ) * pow(2 * Qk, p - 2, p) % p
        q.append([alpha * c % p for c in k])
        q.append([(-a - alpha * c) % p for a, c in zip(Q, k)])
        assert all(dot(v, v, p) == 0 for v in q) and all(sum(c) % p == 0 for c in zip(*q))
        x = [[0] * D]
        for v in q[:-1]:
            x.append([(a + b) % p for a, b in zip(x[-1], v)])
        return x


def lightlike_xsq(n, D, p, seed):
    """[x^2_ab for (a, b) in pairs(n)] of a random light-like n-gon in D dimensions mod p (all nonzero)."""
    for t in range(100):
        x = lightlike_polygon(n, D, p, seed * 1000 + t)
        out = []
        for a, b in pairs(n):
            d = [(u - w) % p for u, w in zip(x[a], x[b])]
            out.append(dot(d, d, p))
        if all(out):
            return out
    raise RuntimeError("no generic point")


def random_point(D, p, rng):
    return [rng.randrange(p) for _ in range(D)]


def partial_xsq(n, k, D, p, seed):
    """[x^2_ab for (a, b) in pairs_partial(n, k)]: a random light-like k-gon x_0..x_{k-1} in D dimensions mod p and
    n - k further random points x_k..x_{n-1} (all values nonzero). k = n is lightlike_xsq's configuration."""
    for t in range(100):
        rng = random.Random(seed * 1000 + t + 7)
        x = lightlike_polygon(k, D, p, seed * 1000 + t) + [random_point(D, p, rng) for _ in range(n - k)]
        out = []
        for a, b in pairs_partial(n, k):
            d = [(u - w) % p for u, w in zip(x[a], x[b])]
            out.append(dot(d, d, p))
        if all(out):
            return out
    raise RuntimeError("no generic point")


def generic_xsq(n, D, p, seed):
    """[x^2_ab for (a, b) in all_pairs(n)] of n random points in D dimensions mod p (all values nonzero)."""
    for t in range(100):
        rng = random.Random(seed * 1000 + t)
        x = [random_point(D, p, rng) for _ in range(n)]
        out = []
        for a, b in all_pairs(n):
            d = [(u - w) % p for u, w in zip(x[a], x[b])]
            out.append(dot(d, d, p))
        if all(out):
            return out
    raise RuntimeError("no generic point")
