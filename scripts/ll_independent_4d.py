"""Do the light-like relations among the f-graphs at loop L hold before the limit, in four dimensions?

A linear relation sum_G c_G f_G = 0 among the symmetrised f-graphs on four-dimensional kinematics survives every
limit: it lies in the kernel of the maximal light-like limit (scripts/ll_rank.py, ll_kernel.py: the R relations
k_1..k_R) and of every partial limit. Conversely a relation that fails in some limit fails before it.

    python scripts/ll_independent_4d.py 9 --vectors results/lightlike_rank/L9_kernel_vectors.json.gz \\
        --rank-work RUN/work/L9 --ks 12,11,10 --dims 4,5 --full 1 --threads 128 --work WORK --json out.json

Part A, partial limits: the light-like k-gon x_0..x_{k-1} with the other n - k points free (native/llmat evalp,
src/n4ne/polygon.py partial_xsq), in D dimensions. With W the P x R matrix of sum_G k_rG T_G at P random points, the
relations that survive are the null space of W. The vectors are first checked to BE the mod-p kernel of the rank run
(reduced mod p they equal what `llmat rank` printed in rank_p<p>.txt). Then, if only the zero columns of W survive
(relations supported on graphs with no k-cycle term), the stacked matrix [light-like; k-gon] has rank
K - (their number) mod p, hence over Q, and the relations before the limit lie in their span.

Part B, the graphs of those zero columns (at L = 9: the graphs with no Hamiltonian cycle): their symmetrised
f-graphs by brute force over all n! labellings (llmat evalsym) at random four-dimensional points; full rank means no
relation among them. With Part A this would PROVE independence on four-dimensional kinematics.

Part C, without any limit: the --full non-trivial relations of smallest support, sum_G k_G f_G evaluated by brute
force (llmat evalsym) at random points in D = 4 and D = 5. Vanishing at the D = 4 points is a VERIFIED relation before
the limit (Schwartz-Zippel: times prod_{a<b} x^2_ab the relation is a polynomial of degree 2 (n(n-1)/2 - 2n) in the
coordinates); a nonzero value in D = 5 proves that it fails there.

Part D, all relations without any limit: every graph in the supports by the frontier dynamic programme (llmat
evalsymdp, exact, ~80x faster than the brute force at n = 13) at the Part C points; every relation's value at the
D = 4 points, and at the D = 5 point. The dynamic programme is cross-checked against the brute force on --crosscheck
random graphs at the same points.

Controls:
- Part A: the same pipeline at k = n (light-like n-gons) gives W = 0; at D = 4 each non-trivial relation with one
  entry shifted by one must not vanish; a planted dependence (column W_0 + 3 W_j) is detected;
- Parts B and C: every D = 4 point is four-dimensional (its n x n matrix of x^2 has rank D + 2 = 6); a point that
  relabels the first gives the same values (the sum is symmetrised); in Part C the shifted relation does not vanish;
  in Part B a planted column is detected;
- everything at two primes; the surviving relations as rational vectors, equal at both.
"""
import argparse
import gzip
import json
import random
import subprocess
import sys
import time
from fractions import Fraction
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from ll_dimension import null_space, rref_mod_p  # noqa: E402
from ll_rank import LLMAT, candidates, frac_mod, provenance, rat_recon, read_matrix  # noqa: E402
from n4ne.native import write_graphs  # noqa: E402
from n4ne.polygon import all_pairs, generic_xsq, partial_xsq  # noqa: E402


def mod_p_kernel_check(rank_txt, V, p):
    """Do the rational vectors, reduced mod p, equal the kernel vectors printed by `llmat rank` at p?"""
    lines = Path(rank_txt).read_text().splitlines()
    hdr = lines[0].split()
    rk, nul, K = int(hdr[hdr.index("rank") + 1]), int(hdr[hdr.index("nullity") + 1]), int(hdr[hdr.index("K") + 1])
    free = [int(x) for x in lines[1].split()[1:]]
    raw = [{int(a): int(b) for a, b in (x.split(":") for x in ln.split(":", 1)[1].split())}
           for ln in lines[2:] if ln.startswith("kernel")]
    ok = (nul == len(V["kernel"]) == len(raw) and free == [kv["free"] for kv in V["kernel"]]
          and all({int(j): frac_mod(Fraction(v), p) for j, v in kv["entries"].items()} == r
                  for kv, r in zip(V["kernel"], raw)))
    return dict(light_like_rank=rk, nullity=nul, candidates=K, vectors_are_the_mod_p_kernel=bool(ok))


def relation_matrix(M, rels, p):
    """W[:, r] = sum_G k_rG M[:, G] mod p (k with denominators 1 or 2)."""
    inv2 = pow(2, p - 2, p)
    W = np.zeros((M.shape[0], len(rels)), dtype=np.int64)
    for r, kv in enumerate(rels):
        assert all(v.denominator in (1, 2) for v in kv.values())
        ii = np.array(list(kv), dtype=np.int64)
        k2 = np.array([int(2 * v) for v in kv.values()], dtype=np.int64)
        W[:, r] = (M[:, ii] @ k2) % p * inv2 % p
    return W


def run_llmat(args, out):
    t = time.time()
    res = subprocess.run([str(LLMAT), *map(str, args)], check=True, stdout=subprocess.PIPE, text=True)
    M = read_matrix(out).astype(np.int64)
    st = Path(str(out) + ".stats")
    stats = np.loadtxt(st, dtype=np.int64).reshape(-1, 3) if st.exists() else None
    out.unlink(missing_ok=True)
    st.unlink(missing_ok=True)
    return M, stats, res.stdout.strip(), round(time.time() - t, 1)


def xsq_rank(n, x, p):
    X = [[0] * n for _ in range(n)]
    for (u, w), v in zip(all_pairs(n), x):
        X[u][w] = X[w][u] = v
    return len(rref_mod_p(X, p)[0])


def generic_points(n, p, n4, seed):
    """n4 random D = 4 points, one that relabels the first, and one D = 5 point (all pairs' x^2)."""
    xs = [generic_xsq(n, 4, p, seed=seed + s) for s in range(n4)]
    pi = list(range(n))
    random.Random(seed).shuffle(pi)
    x0 = dict(zip(all_pairs(n), xs[0]))
    xs.append([x0[tuple(sorted((pi[u], pi[w])))] for u, w in all_pairs(n)])
    xs.append(generic_xsq(n, 5, p, seed=seed + 500))
    return xs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("L", type=int)
    ap.add_argument("--vectors", required=True, help="the rational light-like relations (ll_kernel.py --vectors)")
    ap.add_argument("--rank-work", required=True, help="the ll_rank.py work directory L<L> holding rank_p<p>.txt")
    ap.add_argument("--ks", default=None, help="the k-gons of the partial limits (default n - 1)")
    ap.add_argument("--dims", default="4,5")
    ap.add_argument("--margin", type=int, default=20, help="points per (k, D) in part A: relations + margin")
    ap.add_argument("--points-b", type=int, default=8, help="D = 4 points in parts B and C (plus a relabelled one)")
    ap.add_argument("--points-c", type=int, default=2)
    ap.add_argument("--full", type=int, default=1, help="part C: how many relations (smallest supports)")
    ap.add_argument("--primes", default="2147483647,2147483629")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--work", default=str(ROOT / "work" / "llind"))
    ap.add_argument("--parts", default="A,B,C", help="which of A, B, C, D to run")
    ap.add_argument("--crosscheck", type=int, default=8, help="part D: graphs also evaluated by the brute force")
    ap.add_argument("--points-d", type=int, default=6, help="part D: D = 4 points (plus a relabelled and a D = 5 one)")
    ap.add_argument("--mem-gb", type=float, default=450, help="part D: memory budget of the dynamic programme")
    ap.add_argument("--only", default=None, help="restrict to these relations (indices into the vectors file)")
    ap.add_argument("--json")
    a = ap.parse_args()
    parts = set(a.parts.split(","))
    L, n = a.L, a.L + 4
    ks = [int(x) for x in a.ks.split(",")] if a.ks else [n - 1]
    dims = [int(x) for x in a.dims.split(",")]
    work = Path(a.work) / f"L{L}"
    work.mkdir(parents=True, exist_ok=True)
    with gzip.open(a.vectors, "rt") as f:
        V = json.load(f)
    assert V["L"] == L
    cands = candidates(L)
    cols = sorted(int(j) for j in V["columns"])
    for j in cols:
        c = V["columns"][str(j)]
        assert (c["row"], c["numerator"], c["coefficient"]) == (cands[j][3], cands[j][4], str(cands[j][2]))
    idx = {j: i for i, j in enumerate(cols)}
    if a.only:                                   # a subset of the relations: only their supports are evaluated
        keep = [int(x) for x in a.only.split(",")]
        V = dict(V, kernel=[V["kernel"][r] for r in keep])
        cols = sorted({int(j) for kv in V["kernel"] for j in kv["entries"]})
        idx = {j: i for i, j in enumerate(cols)}
    rels = [{idx[int(j)]: Fraction(v) for j, v in kv["entries"].items()} for kv in V["kernel"]]
    R = len(rels)
    names = [int(x) for x in a.only.split(",")] if a.only else list(range(R))
    gpath = work / "graphs.bin"
    write_graphs([(cands[j][0], cands[j][1], cands[j][2]) for j in cols], n, gpath)
    primes = [int(x) for x in a.primes.split(",")]
    P = R + a.margin
    rec = dict(L=L, n=n, ks=ks, dims=dims, candidates=len(cands), relations=R, graphs=len(cols), points_a=P,
               primes=primes, provenance=provenance(), command=" ".join(sys.argv), part_a=[], part_b=[], part_c=[],
               part_d=[])

    trivial_by_k = {}
    for p in (primes if "A" in parts else []):
        chk = (mod_p_kernel_check(Path(a.rank_work) / f"rank_p{p}.txt", V, p) if not a.only else
               dict(light_like_rank=None, nullity=None, candidates=None, vectors_are_the_mod_p_kernel=None))
        rec["part_a"].append(dict(prime=p, **chk, by_k=[]))
        lane = rec["part_a"][-1]
        (work / "pn.txt").write_text("".join(" ".join(map(str, partial_xsq(n, n, 4, p, seed=80_000 + s))) + "\n"
                                             for s in range(5)))
        Mn, _, _, _ = run_llmat(["evalp", n, n, p, work / "pn.txt", gpath, work / "pn.bin", a.threads], work / "pn.bin")
        lane["control_k_equals_n_all_vanish"] = bool((relation_matrix(Mn, rels, p) == 0).all())
        print(f"p={p}: vectors are the mod-p kernel {chk['vectors_are_the_mod_p_kernel']} (light-like rank "
              f"{chk['light_like_rank']}); k=n control: all vanish {lane['control_k_equals_n_all_vanish']}", flush=True)
        for k in ks:
            for D in dims:
                pts = work / f"partial_k{k}_D{D}_p{p}.txt"
                pts.write_text("".join(" ".join(map(str, partial_xsq(n, k, D, p, seed=70_000 + 1000 * D + s))) + "\n"
                                       for s in range(P)))
                out = work / f"partial_k{k}_D{D}_p{p}.bin"
                M, stats, so, dt = run_llmat(["evalp", n, k, p, pts, gpath, out, a.threads], out)
                W = relation_matrix(M, rels, p)
                no_terms = [i for i in range(len(cols)) if stats[i, 2] == 0]
                trivial = [r for r, kv in enumerate(rels) if set(kv) <= set(no_terms)]   # zero columns of W
                trivial_by_k.setdefault(k, trivial)
                assert trivial_by_k[k] == trivial
                piv, ns = null_space(W.tolist(), R, p)
                surv = [{r: rat_recon(y[r], p) for r in range(R) if y[r]} for y in ns]
                d = dict(k=k, D=D, eval_s=dt, eval_stdout=so, terms_total=int(stats[:, 2].sum()),
                         k_cycles_total=int(stats[:, 1].sum()), relations_without_terms=trivial,
                         graphs_of_those=sorted({cols[i] for r in trivial for i in rels[r]}),
                         rank=len(piv), surviving=len(ns), surviving_nontrivial=len(ns) - len(trivial),
                         surviving_basis=[{str(r): str(v) for r, v in sorted(kv.items())} for kv in surv
                                          if not set(kv) <= set(trivial)])
                if D == 4:
                    ctl = 0
                    for r, kv in enumerate(rels):
                        if r not in trivial:
                            j0 = min(kv, key=lambda i: cols[i])
                            ctl += bool((((W[:, r] + M[:, j0]) % p) == 0).all())
                    d["control_shifted_vanishing"] = ctl
                    j = next((r for r in range(R) if r not in trivial and r != 0), None)
                    if j is not None:
                        Wc = np.hstack([W, ((W[:, 0] + 3 * W[:, j]) % p)[:, None]])
                        d["control_planted_detected"] = len(rref_mod_p(Wc.tolist(), p)[0]) == len(piv)
                    d["stacked_rank_lower_bound"] = (chk["light_like_rank"] + len(piv)
                                                     if chk["vectors_are_the_mod_p_kernel"] else None)
                lane["by_k"].append(d)
                print(f"p={p} k={k} D={D}: rank {len(piv)} of {R}, surviving {len(ns)} "
                      f"({d['surviving_nontrivial']} non-trivial); terms {d['terms_total']}"
                      + (f"; shifted vanishing {d['control_shifted_vanishing']}, planted {d.get('control_planted_detected')}"
                         if D == 4 else "") + f"; {dt:.0f}s", flush=True)

    # Part B: the graphs of the relations no partial limit sees (without part A: the single-graph relations, whose
    # graphs have no light-like term)
    k0 = ks[0]
    if k0 not in trivial_by_k:
        trivial_by_k[k0] = [r for r, kv in enumerate(rels) if len(kv) == 1 and names[r] in (0, 1, 2, 3)]
    b_graphs = sorted({cols[i] for r in trivial_by_k[k0] for i in rels[r]})
    if b_graphs and "B" in parts:
        gb = work / "graphs_b.bin"
        write_graphs([(cands[j][0], cands[j][1], cands[j][2]) for j in b_graphs], n, gb)
        for p in primes:
            xs = generic_points(n, p, a.points_b, 90_000)
            pts = work / f"generic_b_p{p}.txt"
            pts.write_text("".join(" ".join(map(str, x)) + "\n" for x in xs))
            S, _, so, dt = run_llmat(["evalsym", n, p, pts, gb, work / "sb.bin", a.threads], work / "sb.bin")
            m = a.points_b
            rk = len(rref_mod_p(S[:m].tolist(), p)[0])
            planted = None
            if S.shape[1] >= 2:
                Sc = np.hstack([S[:m], ((S[:m, 0] + 3 * S[:m, 1]) % p)[:, None]])
                planted = len(rref_mod_p(Sc.tolist(), p)[0]) == rk
            lane = dict(prime=p, graphs=b_graphs, points=m, rank=rk,
                        xsq_ranks_D4=sorted({xsq_rank(n, x, p) for x in xs[:m + 1]}), xsq_rank_D5=xsq_rank(n, xs[-1], p),
                        control_relabelled_point_equal=bool((S[m] == S[0]).all()), control_planted_detected=planted,
                        eval_s=dt, eval_stdout=so)
            rec["part_b"].append(lane)
            print(f"p={p} part B: rank {rk} of {len(b_graphs)} at {m} four-dimensional points (x^2 ranks "
                  f"{lane['xsq_ranks_D4']}); relabelled equal {lane['control_relabelled_point_equal']}, planted "
                  f"{planted}; {dt:.0f}s", flush=True)

    # Part C: the smallest non-trivial relations, without any limit
    nontriv = [r for r in range(R) if r not in trivial_by_k[k0]]
    chosen = sorted(nontriv, key=lambda r: (len(rels[r]), r))[:a.full]
    for r in (chosen if "C" in parts else []):
        kv = rels[r]
        sub = sorted(kv, key=lambda i: cols[i])
        gc = work / f"graphs_c{r}.bin"
        write_graphs([(cands[cols[i]][0], cands[cols[i]][1], cands[cols[i]][2]) for i in sub], n, gc)
        for p in primes:
            xs = generic_points(n, p, a.points_c, 95_000)
            pts = work / f"generic_c_p{p}.txt"
            pts.write_text("".join(" ".join(map(str, x)) + "\n" for x in xs))
            S, _, so, dt = run_llmat(["evalsym", n, p, pts, gc, work / "sc.bin", a.threads], work / "sc.bin")
            # evalsym gives |Aut G| f_G; the relation is in terms of f_G, so divide column by column
            aut = [aut_count(n, cands[cols[i]][0], cands[cols[i]][1]) for i in sub]
            coef = [frac_mod(kv[i], p) * pow(au, p - 2, p) % p for i, au in zip(sub, aut)]
            val = [int(sum(int(S[s, c]) * coef[c] for c in range(len(sub))) % p) for s in range(S.shape[0])]
            shifted = [(val[s] + int(S[s, 0]) * pow(aut[0], p - 2, p)) % p for s in range(S.shape[0])]
            m = a.points_c
            lane = dict(prime=p, relation=r, free_column=V["kernel"][r]["free"], support=len(sub), points_D4=m,
                        vanishes_D4=all(v == 0 for v in val[:m]), relabelled_equal=val[m] == val[0],
                        value_D5_nonzero=val[m + 1] != 0, control_shifted_vanishing=all(v == 0 for v in shifted[:m]),
                        xsq_ranks_D4=sorted({xsq_rank(n, x, p) for x in xs[:m + 1]}), xsq_rank_D5=xsq_rank(n, xs[-1], p),
                        aut_orders=sorted(set(aut)), eval_s=dt, eval_stdout=so)
            rec["part_c"].append(lane)
            print(f"p={p} part C relation {r} (support {len(sub)}): vanishes at the {m} D=4 points "
                  f"{lane['vanishes_D4']}, relabelled equal {lane['relabelled_equal']}, D=5 nonzero "
                  f"{lane['value_D5_nonzero']}; shifted vanishing {lane['control_shifted_vanishing']}; {dt:.0f}s",
                  flush=True)

    # Part D: every relation without a limit, by the dynamic programme
    if "D" in parts:
        from multiprocessing import Pool
        with Pool(max(1, min(a.threads, 64))) as pool:
            aut = pool.starmap(aut_count, [(n, cands[j][0], cands[j][1]) for j in cols])
        rec["aut_orders"] = {str(k): v for k, v in sorted(collections_counter(aut).items())}
        rng = random.Random(4)
        xc = sorted(rng.sample(range(len(cols)), min(a.crosscheck, len(cols))))
        gx = work / "graphs_x.bin"
        write_graphs([(cands[cols[i]][0], cands[cols[i]][1], cands[cols[i]][2]) for i in xc], n, gx)
        m = a.points_d
        for p in primes:
            xs = generic_points(n, p, m, 95_000)
            pts = work / f"generic_d_p{p}.txt"
            pts.write_text("".join(" ".join(map(str, x)) + "\n" for x in xs))
            S, st, so, dt = run_llmat(["evalsymdp", n, p, pts, gpath, work / "sd.bin", a.threads, 64, a.mem_gb],
                                      work / "sd.bin")
            Sx, _, _, dtx = run_llmat(["evalsym", n, p, pts, gx, work / "sx.bin", a.threads], work / "sx.bin")
            Fv = np.array([[int(S[s2, i]) * pow(aut[i], p - 2, p) % p for i in range(len(cols))]
                           for s2 in range(S.shape[0])], dtype=np.int64)
            W = relation_matrix(Fv, rels, p)
            np.save(work / f"partD_dp_values_p{p}.npy", S)          # |Aut G| f_G at the points, columns = cols
            np.save(work / f"partD_relation_values_p{p}.npy", W)
            triv = set(trivial_by_k[k0])
            piv, ns = null_space(W[:m].tolist(), R, p)               # the combinations that vanish at every D = 4 point
            hold = [{names[r]: rat_recon(y[r], p) for r in range(R) if y[r]} for y in ns]
            fail = [r for r in range(R) if r not in triv and not (W[:m, r] == 0).all()]
            nt = [r for r in range(R) if r not in triv]
            shifted = 0
            for r in nt:
                j0 = min(rels[r], key=lambda i: cols[i])
                shifted += bool((((W[:m, r] + Fv[:m, j0]) % p) == 0).all())
            lane = dict(prime=p, graphs=len(cols), points_D4=m, eval_s=dt, eval_stdout=so,
                        nontrivial=len(nt), nontrivial_vanishing_D4=int(sum((W[:m, r] == 0).all() for r in nt)),
                        trivial_vanishing_D4=int(sum((W[:m, r] == 0).all() for r in triv)),
                        nontrivial_nonzero_D5=int(sum(W[m + 1, r] != 0 for r in nt)),
                        rank_D4_values=len(piv), holding_in_D4=len(ns),
                        holding_basis=[{str(r): str(v) for r, v in sorted(kv.items())} for kv in hold],
                        nontrivial_not_vanishing=[dict(relation=names[r], free=V["kernel"][r]["free"],
                                                       support=len(rels[r]), values=[int(x) for x in W[:m + 2, r]])
                                                  for r in fail],
                        control_relabelled_equal=bool((S[m] == S[0]).all()),
                        control_shifted_vanishing=shifted,
                        crosscheck_graphs=[cols[i] for i in xc], crosscheck_s=dtx,
                        crosscheck_equal=bool(np.array_equal(Sx, S[:, xc])),
                        xsq_ranks_D4=sorted({xsq_rank(n, x, p) for x in xs[:m + 1]}), xsq_rank_D5=xsq_rank(n, xs[-1], p),
                        dp_transitions=float(st[:, 1].sum()), dp_peak_states=float(st[:, 2].max()))
            rec["part_d"].append(lane)
            print(f"p={p} part D: {lane['nontrivial_vanishing_D4']} of {len(nt)} non-trivial relations vanish at the "
                  f"{m} D=4 points, {lane['trivial_vanishing_D4']} of {len(triv)} trivial ones; nonzero at the D=5 "
                  f"point {lane['nontrivial_nonzero_D5']}; relabelled equal {lane['control_relabelled_equal']}, shifted "
                  f"vanishing {shifted}; brute force = DP on {len(xc)} graphs {lane['crosscheck_equal']}; {dt:.0f}s",
                  flush=True)
            print(f"p={p} part D: rank {len(piv)} of {R} at the {m} D=4 points, so {len(ns)} combinations hold; "
                  f"not vanishing: {[(x['relation'], x['free'], x['support']) for x in lane['nontrivial_not_vanishing']]}",
                  flush=True)

    A = rec["part_a"] or [dict(by_k=[])]
    rec["surviving_equal_at_all_primes"] = all(
        [(d["k"], d["D"], d["rank"], d["surviving_basis"]) for d in x["by_k"]]
        == [(d["k"], d["D"], d["rank"], d["surviving_basis"]) for d in A[0]["by_k"]] for x in A)
    rec["summary"] = [dict(k=d["k"], D=d["D"], surviving_nontrivial=d["surviving_nontrivial"]) for d in A[0]["by_k"]]
    print(json.dumps({key: rec[key] for key in ("summary", "surviving_equal_at_all_primes")}))
    if a.json:
        Path(a.json).write_text(json.dumps(rec, indent=1) + "\n")


def collections_counter(xs):
    import collections
    return collections.Counter(xs)


def aut_count(n, edges, num):
    """|Aut G|: the permutations that preserve every pair's net exponent (numerators minus solid edges)."""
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
    return sum(1 for _ in GraphMatcher(G, G, edge_match=lambda x, y: x["e"] == y["e"]).isomorphisms_iter())


if __name__ == "__main__":
    main()
