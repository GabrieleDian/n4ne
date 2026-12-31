"""native/llmat against known small cases: the light-like terms, the rank of the f-graph light-like functions, and the
solution of the match against the published coefficients."""
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import ll_rank  # noqa: E402
from n4ne.lightlike import labelled_terms, load_fgraphs  # noqa: E402

P1 = 2147483647


@pytest.fixture(scope="module")
def binary():
    if not ll_rank.LLMAT.exists():
        subprocess.run(["make", "-C", str(ROOT / "native"), "cpu"], check=True, capture_output=True)
    return ll_rank.LLMAT


@pytest.mark.parametrize("L", [2, 3, 4, 5])
def test_rank_and_solution(binary, tmp_path, L):
    """Distinct terms per graph = lightlike.labelled_terms; full rank; the RHS is in the span and the unique solution is
    the published vector; the duplicated column is detected (negative control)."""
    n = L + 4
    cands = ll_rank.candidates(L)
    g = tmp_path / "g.bin"
    ll_rank.write_graphs([(e, nm, c) for e, nm, c, *_ in cands], n, g)
    seeds = [100 + s for s in range(len(cands) + 20)]
    pts = tmp_path / "pts.txt"
    ll_rank.write_points(n, P1, seeds, pts)
    m = tmp_path / "m.bin"
    subprocess.run([str(binary), "eval", str(n), str(P1), str(pts), str(g), str(m)], check=True, capture_output=True)
    stats = np.loadtxt(str(m) + ".stats", dtype=np.int64).reshape(-1, 3)
    for i, (e, nm, *_) in enumerate(cands):
        assert stats[i, 2] == len(labelled_terms(n, e, nm)[0])
    from fast_rhs import total_rhs
    x = tmp_path / "rhs.bin"
    ll_rank.write_matrix(np.array([[total_rhs(n, s, P1)] for s in seeds], dtype=np.uint32), x)
    rk, nul, free, kern, ein, sols = ll_rank.run_rank(P1, m, tmp_path / "r.txt", 1, x)
    assert rk == len(cands) and nul == 0 and ein == [True]
    assert [ll_rank.rat_recon(v, P1) for v in sols[0]] == [c for _, _, c, *_ in cands]
    M = ll_rank.read_matrix(m)
    ll_rank.write_matrix(np.hstack([M, M[:, :1]]), tmp_path / "dup.bin")
    rk2, nul2, *_ = ll_rank.run_rank(P1, tmp_path / "dup.bin", tmp_path / "r2.txt", 1)
    assert rk2 == rk and nul2 == 1


def test_lhs_value(binary, tmp_path):
    """At n = 9 the published combination sum_G c_G L_G equals lightlike.duality_lhs at a point."""
    from n4ne.field import GF, random_twistors
    from n4ne.lightlike import duality_lhs
    L, n = 5, 9
    cands = ll_rank.candidates(L)
    g = tmp_path / "g.bin"
    ll_rank.write_graphs([(e, nm, c) for e, nm, c, *_ in cands], n, g)
    pts = tmp_path / "pts.txt"
    ll_rank.write_points(n, P1, [7], pts)
    m = tmp_path / "m.bin"
    subprocess.run([str(binary), "eval", str(n), str(P1), str(pts), str(g), str(m)], check=True, capture_output=True)
    M = ll_rank.read_matrix(m).astype(object)
    c = [ll_rank.frac_mod(x, P1) for _, _, x, *_ in cands]
    F = GF(P1)
    want = duality_lhs(random_twistors(n, F, seed=7), F, load_fgraphs(L)).v
    assert int(sum(M[0, i] * c[i] for i in range(len(c))) % P1) == want


def test_kernel_as_fractions(binary, tmp_path):
    """ll_kernel.load_kernel rebuilds a planted rational relation C = A/2 - 3B as the same fractions at two primes."""
    import ll_kernel
    rng = np.random.default_rng(5)
    kerns = []
    for p in (P1, 2147483629):
        A, B, D = (rng.integers(0, p, 40).astype(object) for _ in range(3))
        C = (A * pow(2, p - 2, p) - 3 * B) % p
        ll_rank.write_matrix(np.array([A, B, C, D]).T.astype(np.uint32), tmp_path / f"m{p}.bin")
        ll_rank.run_rank(p, tmp_path / f"m{p}.bin", tmp_path / f"r{p}.txt", 1)
        kerns.append(ll_kernel.load_kernel(tmp_path / f"r{p}.txt", p))
    assert kerns[0] == kerns[1] == ([2], [{0: Fraction(-1, 2), 1: Fraction(3), 2: Fraction(1)}])


def test_fresh_check(binary, tmp_path):
    """A duplicated f-graph gives the relation L_G - L_G' = 0, which vanishes at fresh points; the shifted control does
    not."""
    import ll_kernel
    L, n = 4, 8
    graphs = [(e, num, c) for e, num, c, *_ in ll_rank.candidates(L)]
    graphs.append(graphs[1])
    kern = [{1: Fraction(-1), len(graphs) - 1: Fraction(1)}, {0: Fraction(1)}]
    vanish, control = ll_kernel.fresh_check(n, graphs, kern, 2147483587, [11, 12, 13], tmp_path)
    assert vanish == [True, False] and control == [False, False]


def test_evalx_equals_eval(binary, tmp_path):
    """`llmat evalx` fed the twistor brackets <a-1 a b-1 b> as x^2 gives the same matrix as `llmat eval`."""
    from n4ne.field import GF, random_twistors
    from n4ne.linalg import det
    from n4ne.polygon import pairs
    L, n = 5, 9
    cands = ll_rank.candidates(L)
    g = tmp_path / "g.bin"
    ll_rank.write_graphs([(e, nm, c) for e, nm, c, *_ in cands], n, g)
    seeds = [31, 32, 33]
    ll_rank.write_points(n, P1, seeds, tmp_path / "pts.txt")
    F = GF(P1)
    with open(tmp_path / "xsq.txt", "w") as f:
        for s in seeds:
            z = random_twistors(n, F, seed=s)
            f.write(" ".join(str(det([z[a - 1], z[a], z[b - 1], z[b]]).v) for a, b in pairs(n)) + "\n")
    for mode, pts, out in (("eval", "pts.txt", "m.bin"), ("evalx", "xsq.txt", "mx.bin")):
        subprocess.run([str(binary), mode, str(n), str(P1), str(tmp_path / pts), str(g), str(tmp_path / out)],
                       check=True, capture_output=True)
    assert np.array_equal(ll_rank.read_matrix(tmp_path / "m.bin"), ll_rank.read_matrix(tmp_path / "mx.bin"))


def _rank_mod_p(rows, p):
    rows = [list(r) for r in rows]
    rk, col = 0, 0
    ncol = len(rows[0])
    while rk < len(rows) and col < ncol:
        piv = next((i for i in range(rk, len(rows)) if rows[i][col] % p), None)
        if piv is None:
            col += 1
            continue
        rows[rk], rows[piv] = rows[piv], rows[rk]
        inv = pow(rows[rk][col], p - 2, p)
        rows[rk] = [x * inv % p for x in rows[rk]]
        for i in range(len(rows)):
            if i != rk and rows[i][col] % p:
                f = rows[i][col]
                rows[i] = [(x - f * y) % p for x, y in zip(rows[i], rows[rk])]
        rk += 1
        col += 1
    return rk


@pytest.mark.parametrize("D", [3, 4, 5, 6, 8, 11, 12])
def test_polygon_dimension(D):
    """A light-like 13-gon in D dimensions: the matrix of the x^2_ab (zero on the diagonal and on adjacent pairs) has
    rank min(D + 2, n), its rank in the (D+2)-dimensional embedding space; the Cayley-Menger matrix bordered by ones
    has rank min(D + 2, n + 1), so the raw x^2 are generic only from D = n - 1."""
    from n4ne.polygon import lightlike_xsq, pairs
    n = 13
    xs = lightlike_xsq(n, D, P1, seed=D)
    X = [[0] * n for _ in range(n)]
    for (a, b), v in zip(pairs(n), xs):
        X[a][b] = X[b][a] = v
    assert _rank_mod_p(X, P1) == min(D + 2, n)
    B = [[0] + [1] * n] + [[1] + row for row in X]
    assert _rank_mod_p(B, P1) == min(D + 2, n + 1)


def test_twistor_xsq_rank():
    """The momentum-twistor x^2 (D = 4) have the same rank, 6."""
    from n4ne.field import GF, random_twistors
    from n4ne.linalg import det
    from n4ne.polygon import pairs
    n = 13
    z = random_twistors(n, GF(P1), seed=4)
    X = [[0] * n for _ in range(n)]
    for a, b in pairs(n):
        X[a][b] = X[b][a] = det([z[a - 1], z[a], z[b - 1], z[b]]).v
    assert _rank_mod_p(X, P1) == 6


def _aut_count(n, edges, num):
    """|Aut G| of an f-graph: the permutations that preserve every pair's net exponent (numerators minus edges)."""
    import networkx as nx
    from networkx.algorithms.isomorphism import GraphMatcher
    ex = {}
    for u, w in edges:
        ex[(min(u, w), max(u, w))] = ex.get((min(u, w), max(u, w)), 0) - 1
    for (u, w), m in num.items():
        ex[(min(u, w), max(u, w))] = ex.get((min(u, w), max(u, w)), 0) + m
    G = nx.Graph()
    G.add_nodes_from(range(n))
    G.add_edges_from((u, w, {"e": e}) for (u, w), e in ex.items() if e)
    return sum(1 for _ in GraphMatcher(G, G, edge_match=lambda a, b: a["e"] == b["e"]).isomorphisms_iter())


def _run(binary, *args):
    subprocess.run([str(binary), *map(str, args)], check=True, capture_output=True)


def test_evalp_at_k_n_is_evalx(binary, tmp_path):
    """`llmat evalp` with k = n is `llmat evalx` (same pairs, same terms, same xi)."""
    from n4ne.polygon import lightlike_xsq
    L, n = 5, 9
    cands = ll_rank.candidates(L)
    g = tmp_path / "g.bin"
    ll_rank.write_graphs([(e, nm, c) for e, nm, c, *_ in cands], n, g)
    with open(tmp_path / "x.txt", "w") as f:
        for s in (1, 2, 3):
            f.write(" ".join(map(str, lightlike_xsq(n, 4, P1, seed=s))) + "\n")
    _run(binary, "evalx", n, P1, tmp_path / "x.txt", g, tmp_path / "mx.bin")
    _run(binary, "evalp", n, n, P1, tmp_path / "x.txt", g, tmp_path / "mp.bin")
    assert np.array_equal(ll_rank.read_matrix(tmp_path / "mx.bin"), ll_rank.read_matrix(tmp_path / "mp.bin"))


@pytest.mark.parametrize("L", [2, 3, 4])
def test_evalsym_equals_aut_times_evalp(binary, tmp_path, L):
    """The brute force over all n! labellings, restricted to the terms that survive the k-gon limit, is |Aut G| times
    `llmat evalp`, for k = n, n - 1, n - 2 at free (random) x^2. NEGATIVE control: against evalp at another k it
    fails."""
    import random
    from n4ne.polygon import all_pairs, pairs_partial
    n = L + 4
    graphs = [(e, nm, c) for e, nm, c, *_ in ll_rank.candidates(L)]
    g = tmp_path / "g.bin"
    ll_rank.write_graphs(graphs, n, g)
    rng = random.Random(L)
    X = [{ab: rng.randrange(1, P1) for ab in all_pairs(n)} for _ in range(3)]
    with open(tmp_path / "all.txt", "w") as f:
        for x in X:
            f.write(" ".join(str(x[ab]) for ab in all_pairs(n)) + "\n")
    aut = np.array([_aut_count(n, e, nm) for e, nm, _ in graphs], dtype=object)
    res = {}
    for k in (n, n - 1, n - 2):
        with open(tmp_path / f"p{k}.txt", "w") as f:
            for x in X:
                f.write(" ".join(str(x[ab]) for ab in pairs_partial(n, k)) + "\n")
        _run(binary, "evalp", n, k, P1, tmp_path / f"p{k}.txt", g, tmp_path / f"mp{k}.bin")
        _run(binary, "evalsym", n, P1, tmp_path / "all.txt", g, tmp_path / f"ms{k}.bin", 1, k)
        res[k] = (ll_rank.read_matrix(tmp_path / f"mp{k}.bin").astype(object),
                  ll_rank.read_matrix(tmp_path / f"ms{k}.bin").astype(object))
    for k, (mp, ms) in res.items():
        assert ms.any() and ((mp * aut) % P1 == ms).all(), k
    assert not ((res[n - 1][0] * aut) % P1 == res[n][1]).all()


def test_evalsym_is_the_symmetrised_fgraph(binary, tmp_path):
    """Without a limit, evalsym is |Aut G| times the sum over the distinct labelled graphs (computed here in Python,
    n = 7), and it is unchanged when the points are relabelled. NEGATIVE control: the relabelled value of a single
    labelled term changes."""
    import itertools
    import random
    from n4ne.polygon import all_pairs
    L, n = 3, 7
    graphs = [(e, nm, c) for e, nm, c, *_ in ll_rank.candidates(L)]
    g = tmp_path / "g.bin"
    ll_rank.write_graphs(graphs, n, g)
    rng = random.Random(3)
    x = {ab: rng.randrange(1, P1) for ab in all_pairs(n)}
    pi = list(range(n))
    rng.shuffle(pi)
    xpi = {(a, b): x[tuple(sorted((pi[a], pi[b])))] for a, b in all_pairs(n)}
    with open(tmp_path / "pts.txt", "w") as f:
        for y in (x, xpi):
            f.write(" ".join(str(y[ab]) for ab in all_pairs(n)) + "\n")
    _run(binary, "evalsym", n, P1, tmp_path / "pts.txt", g, tmp_path / "m.bin")
    M = ll_rank.read_matrix(tmp_path / "m.bin").astype(object)
    assert (M[0] == M[1]).all()

    def term(lab, edges, num, y):
        v = 1
        for u, w in edges:
            v = v * pow(y[tuple(sorted((lab[u], lab[w])))], P1 - 2, P1) % P1
        for (u, w), m in num.items():
            v = v * pow(y[tuple(sorted((lab[u], lab[w])))], m, P1) % P1
        return v
    for i, (e, nm, _) in enumerate(graphs):
        seen, tot = set(), 0
        for lab in itertools.permutations(range(n)):
            key = (frozenset(frozenset((lab[u], lab[w])) for u, w in e),
                   frozenset((frozenset((lab[u], lab[w])), m) for (u, w), m in nm.items()))
            if key not in seen:
                seen.add(key)
                tot = (tot + term(lab, e, nm, x)) % P1
        assert M[0, i] == tot * _aut_count(n, e, nm) % P1
    e, nm, _ = graphs[0]
    assert term(list(range(n)), e, nm, x) != term(list(range(n)), e, nm, xpi)


@pytest.mark.parametrize("D", [4, 5])
def test_partial_and_generic_points_dimension(D):
    """partial_xsq (12-gon + 1 point) and generic_xsq (13 points) live in D dimensions: their x^2 matrix (zeros on the
    diagonal and on the 12-gon's edges) has rank D + 2."""
    from n4ne.polygon import all_pairs, generic_xsq, pairs_partial, partial_xsq
    n = 13
    for prs, xs in ((pairs_partial(n, 12), partial_xsq(n, 12, D, P1, seed=D)), (all_pairs(n), generic_xsq(n, D, P1, seed=D))):
        X = [[0] * n for _ in range(n)]
        for (a, b), v in zip(prs, xs):
            X[a][b] = X[b][a] = v
        assert _rank_mod_p(X, P1) == D + 2


@pytest.mark.parametrize("L", [2, 3, 4, 5, 6])
def test_evalsymdp_equals_evalsym(binary, tmp_path, L):
    """The frontier dynamic programme gives the brute force's values exactly, for every candidate at L = 2-6 (free
    x^2), and the same values for two different numbers of order tries (different vertex orders)."""
    import random
    from n4ne.polygon import all_pairs
    n = L + 4
    graphs = [(e, nm, c) for e, nm, c, *_ in ll_rank.candidates(L)]
    g = tmp_path / "g.bin"
    ll_rank.write_graphs(graphs, n, g)
    rng = random.Random(10 + L)
    with open(tmp_path / "x.txt", "w") as f:
        for _ in range(3):
            f.write(" ".join(str(rng.randrange(1, P1)) for _ in all_pairs(n)) + "\n")
    _run(binary, "evalsym", n, P1, tmp_path / "x.txt", g, tmp_path / "a.bin", 4)
    _run(binary, "evalsymdp", n, P1, tmp_path / "x.txt", g, tmp_path / "b.bin", 4)
    _run(binary, "evalsymdp", n, P1, tmp_path / "x.txt", g, tmp_path / "c.bin", 4, 1)
    A = ll_rank.read_matrix(tmp_path / "a.bin")
    assert A.all()
    assert np.array_equal(A, ll_rank.read_matrix(tmp_path / "b.bin"))
    assert np.array_equal(A, ll_rank.read_matrix(tmp_path / "c.bin"))
