"""The f-graph candidates at loop L with no light-like term, against plantri's non-Hamiltonian embeddings.

At L = 9 (n = 13) the light-like rank has 4 trivial free directions: candidates whose solid graph has no Hamiltonian
13-cycle (paper, section 5). Every 3-connected planar graph with minimum degree >= 4 and n <= 18 is
Hamiltonian, and at n = 13 no graph of connectivity 2 is non-Hamiltonian (scripts/hamiltonicity). So each of them must
have connectivity 1, and its solid graph must be one of plantri's numerator-admissible connectivity-1 embeddings.

    python scripts/ll_trivial_plantri.py 9 --stats RUN/work/L9/matrix_p2147483647.bin.stats --json out.json

Checks, for every Dial row of the published parquet:
- its own Hamiltonian-cycle test (a DFS here, independent of llmat) against llmat's cycle count in the stats file;
- its vertex connectivity;
- the rows with no Hamiltonian cycle are exactly the rows of connectivity 1;
- each of them is isomorphic to a numerator-admissible embedding in results/hamiltonicity/nonhamiltonian/
  c1x_<n>.pc, and the script reports which admissible graphs are not f-graph denominators.
"""
import argparse
import json
import sys
from pathlib import Path

import networkx as nx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "hamiltonicity"))

from ll_rank import candidates, provenance  # noqa: E402
from readpc import read  # noqa: E402


def admissible(adj):
    """fadm.py's test: the excess deg(v) - 4 can be paired off by lines between distinct non-adjacent vertices."""
    from functools import lru_cache
    n = len(adj)
    A = [set(a) for a in adj]
    allowed = [[u for u in range(n) if u != v and u not in A[v]] for v in range(n)]

    @lru_cache(maxsize=None)
    def rec(e):
        if not any(e):
            return True
        v = max(range(n), key=lambda i: e[i])
        if sum(e) % 2 or e[v] > sum(e[u] for u in allowed[v]):
            return False
        for u in allowed[v]:
            if e[u] > 0:
                l = list(e)
                l[v] -= 1
                l[u] -= 1
                if rec(tuple(l)):
                    return True
        return False
    return rec(tuple(len(a) - 4 for a in adj))


def hamiltonian(G):
    """Does G have a Hamiltonian cycle? Bitmask DFS from vertex 0."""
    n = G.number_of_nodes()
    nb = [0] * n
    for u, w in G.edges():
        nb[u] |= 1 << w
        nb[w] |= 1 << u
    full = (1 << n) - 1

    def dfs(v, seen):
        if seen == full:
            return bool(nb[v] & 1)
        m = nb[v] & ~seen
        while m:
            b = m & -m
            m ^= b
            if dfs(b.bit_length() - 1, seen | b):
                return True
        return False
    return dfs(0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("L", type=int)
    ap.add_argument("--stats", required=True, help="llmat's per-candidate (index, cycles, terms) file")
    ap.add_argument("--json")
    a = ap.parse_args()
    n = a.L + 4
    cands = candidates(a.L)
    stats = [tuple(map(int, ln.split())) for ln in Path(a.stats).read_text().splitlines()]
    assert len(stats) == len(cands)
    rows = {}
    for i, (edges, num, c, row, nm) in enumerate(cands):
        r = rows.setdefault(row, dict(edges=edges, cols=[], cycles=set()))
        assert r["edges"] == edges
        r["cols"].append(dict(column=i, numerator=nm, coefficient=str(c), cycles=stats[i][1], terms=stats[i][2]))
        r["cycles"].add(stats[i][1] > 0)
    out = dict(L=a.L, n=n, provenance=provenance(), command=" ".join(sys.argv), rows=len(rows))
    conn_hist, mismatch, nonham = {}, [], []
    for row, r in rows.items():
        G = nx.Graph(r["edges"])
        assert G.number_of_nodes() == n and nx.check_planarity(G)[0]
        k = nx.node_connectivity(G)
        conn_hist[k] = conn_hist.get(k, 0) + 1
        ham = hamiltonian(G)
        # llmat counts only cycles that avoid numerator pairs; numerators are never on solid edges, so every
        # numerator of a Hamiltonian row has cycles > 0, and every numerator of a non-Hamiltonian row has 0
        if r["cycles"] != {ham}:
            mismatch.append(row)
        if not ham:
            nonham.append(dict(row=row, connectivity=k, degrees=sorted(d for _, d in G.degree()), graph=G,
                               candidates=r["cols"]))
    out["connectivity_histogram"] = {str(k): v for k, v in sorted(conn_hist.items())}
    out["hamiltonicity_matches_llmat"] = not mismatch
    out["mismatched_rows"] = mismatch[:20]
    out["rows_without_hamiltonian_cycle"] = len(nonham)
    out["nonhamiltonian_rows_all_connectivity_1"] = all(x["connectivity"] == 1 for x in nonham)
    out["connectivity_1_rows_all_nonhamiltonian"] = sum(1 for x in nonham if x["connectivity"] == 1) == conn_hist.get(1, 0)

    pc = ROOT / "results" / "hamiltonicity" / "nonhamiltonian" / f"c1x_{n}.pc"
    embs = read(pc)
    adm = [adj for adj in embs if admissible(adj)]
    classes = []                      # isomorphism classes of the admissible embeddings
    for adj in adm:
        H = nx.Graph([(v, u) for v, nbrs in enumerate(adj) for u in nbrs])
        for cl in classes:
            if nx.is_isomorphic(H, cl["graph"]):
                cl["embeddings"] += 1
                break
        else:
            classes.append(dict(graph=H, embeddings=1, rows=[]))
    for x in nonham:
        hits = [j for j, cl in enumerate(classes) if nx.is_isomorphic(x["graph"], cl["graph"])]
        x["plantri_class"] = hits[0] if len(hits) == 1 else None
        if len(hits) == 1:
            classes[hits[0]]["rows"].append(x["row"])
    out["plantri"] = dict(file=str(pc.relative_to(ROOT)), connectivity_1_embeddings=len(embs),
                          numerator_admissible_embeddings=len(adm), admissible_graph_classes=len(classes))
    out["nonhamiltonian_rows"] = [
        dict(row=x["row"], connectivity=x["connectivity"], degrees=x["degrees"], plantri_class=x["plantri_class"],
             edges=sorted(map(list, x["graph"].edges())), candidates=x["candidates"]) for x in nonham]
    out["admissible_classes"] = [
        dict(index=j, embeddings=cl["embeddings"], degrees=sorted(d for _, d in cl["graph"].degree()),
             fgraph_rows=cl["rows"]) for j, cl in enumerate(classes)]
    out["every_nonhamiltonian_row_is_a_plantri_class"] = all(x["plantri_class"] is not None for x in nonham)
    print(json.dumps({k: v for k, v in out.items() if k not in ("nonhamiltonian_rows",)}, indent=1))
    for x in out["nonhamiltonian_rows"]:
        print(f"row {x['row']}: connectivity {x['connectivity']}, degrees {x['degrees']}, plantri class "
              f"{x['plantri_class']}, candidates {[(c['numerator'], c['coefficient'], c['cycles']) for c in x['candidates']]}")
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
