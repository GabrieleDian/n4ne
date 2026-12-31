"""The n-gon light-like limit of the four-point correlator's f-graph integrand.

Conventions (Heslop, Tran, arXiv:1803.11491, section 2):
- F^(l) = sum_i c_i f_i, where f_i is the sum over the INEQUIVALENT labellings of f-graph i (equivalently, all S_{4+l}
  labellings divided by |Aut|); a solid edge (a b) is 1/x_ab^2, a dashed one x_ab^2.
- xi^(n) = prod_{a=1}^n x_{a,a+1}^2 x_{a,a+2}^2, and the limit sets x_{a,a+1}^2 -> 0 cyclically.
- In momentum twistors x_a <-> the line (z_{a-1} z_a), and x_ab^2 -> <a-1 a b-1 b> (the infinity-twistor factors
  cancel because the limit has weight 0 in every point).

A labelled term survives the limit iff the n-cycle 1 -> 2 -> ... -> n -> 1 runs along solid edges that no numerator
factor cancels. So the limit is a sum over the Hamiltonian n-cycles of each f-graph, and over distinct labelled
graphs: two cycle traversals that differ by an automorphism give the same labelled graph and are counted once, which
is the division by |Aut|.
"""
import hashlib
import os
from pathlib import Path

from .fgraphs import DATA, read_fgraphs


def x2_table(zs, field):
    """X[a][b] = <z_{a-1} z_a z_{b-1} z_b> for 0-based labels a, b (z indices mod n)."""
    from .linalg import det
    n = len(zs)
    X = [[None] * n for _ in range(n)]
    for a in range(n):
        for b in range(a + 1, n):
            v = det([zs[(a - 1) % n], zs[a], zs[(b - 1) % n], zs[b]])
            X[a][b] = X[b][a] = v
    return X


def hamiltonian_cycles(nv, adj):
    """Undirected Hamiltonian cycles of a graph on 0..nv-1 (adjacency sets), each once: start at 0, and second
    vertex < last vertex."""
    out = []
    path = [0]
    seen = [False] * nv
    seen[0] = True

    def dfs(v):
        if len(path) == nv:
            if 0 in adj[v] and path[1] < path[-1]:
                out.append(tuple(path))
            return
        for w in adj[v]:
            if not seen[w]:
                seen[w] = True
                path.append(w)
                dfs(w)
                path.pop()
                seen[w] = False

    dfs(0)
    return out


def labelled_terms(nv, den_edges, num):
    """The distinct labelled f-graphs (as exponent maps {(a, b): num - den}) that survive the n-gon limit,
    with the number of Hamiltonian cycles of the f-graph that the limit sees."""
    allowed = [set() for _ in range(nv)]
    for (u, w) in den_edges:
        if (u, w) not in num:
            allowed[u].add(w)
            allowed[w].add(u)
    cycles = hamiltonian_cycles(nv, allowed)
    seen = {}
    for cyc in cycles:
        for start in range(nv):
            for direction in (1, -1):
                seq = [cyc[(start + direction * i) % nv] for i in range(nv)]
                lab = [0] * nv
                for i, v in enumerate(seq):
                    lab[v] = i
                den_l = tuple(sorted(tuple(sorted((lab[u], lab[w]))) for (u, w) in den_edges))
                num_l = tuple(sorted((tuple(sorted((lab[u], lab[w]))), m) for (u, w), m in num.items()))
                key = (den_l, num_l)
                if key in seen:
                    continue
                expo = {}
                for ab in den_l:
                    expo[ab] = expo.get(ab, 0) - 1
                for ab, mlt in num_l:
                    expo[ab] = expo.get(ab, 0) + mlt
                seen[key] = expo
    return list(seen.values()), len(cycles)


def term_value(expo, X, n, field):
    """xi^(n) * (labelled f-graph term) in the limit, given the labelled exponent map."""
    e = dict(expo)
    for a in range(n):
        for d in (1, 2):
            b = (a + d) % n
            key = (min(a, b), max(a, b))
            e[key] = e.get(key, 0) + 1
    v = field(1)
    for a in range(n):
        key = (a, (a + 1) % n) if a + 1 < n else (0, n - 1)
        if e.get(key, 0) != 0:
            raise AssertionError(f"cycle edge {key} has net exponent {e.get(key)} (should cancel)")
    for (a, b), p in e.items():
        if p:
            v = v * X[a][b] ** p
    return v


def load_fgraphs(loop, path_fmt=None, override=None):
    """The nonzero f-graphs of a loop order, as n4ne.fgraphs.read_fgraphs, from fgraphs_path(loop, path_fmt). The order of the graphs is
    that of the file, and it is not the same in the files of the package and in the published ones: use fingerprint() for saved indices."""
    return read_fgraphs(fgraphs_path(loop, path_fmt), override)


def fgraphs_path(loop, path_fmt=None):
    """The file of a loop order: path_fmt with {L} replaced; without it, f_graph_<L>.parquet in the directory N4_FGRAPHS if that is set;
    otherwise in data/f_graphs if it is there, and up to eight loops the file shipped with the package if it is not."""
    if path_fmt or "N4_FGRAPHS" in os.environ:
        return Path((path_fmt or os.path.join(os.environ["N4_FGRAPHS"], "f_graph_{L}.parquet")).format(L=loop))
    path = Path("data") / "f_graphs" / f"f_graph_{loop}.parquet"
    return DATA / f"f_graph_{loop}.tsv" if loop <= 8 and not path.exists() else path


def fingerprint(fgraphs):
    """sha256 of a list of f-graphs with their coefficients, in order."""
    rows = [(sorted(map(tuple, e)), sorted(num.items()), str(c)) for e, num, c, *_ in fgraphs]
    return hashlib.sha256(repr(rows).encode()).hexdigest()


def duality_lhs(zs, field, fgraphs, X=None, stats=None):
    """lim xi^(n) F^(n-4) at the twistor point zs."""
    n = len(zs)
    if X is None:
        X = x2_table(zs, field)
    tot = field(0)
    for edges, num, c, *_ in fgraphs:
        terms, ncyc = labelled_terms(n, edges, num)
        if stats is not None:
            stats.append((ncyc, len(terms)))
        if not terms:
            continue
        s = field(0)
        for expo in terms:
            s = s + term_value(expo, X, n, field)
        tot = tot + field(c.numerator) / field(c.denominator) * s
    return tot
