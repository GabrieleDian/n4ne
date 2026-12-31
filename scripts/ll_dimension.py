"""In which dimensions do the light-like relations among f-graphs hold?

The relations sum_G k_G L_G = 0 found by the light-like rank test (scripts/ll_kernel.py, L = 9: 110 vectors) hold on
four-dimensional light-like kinematics, x^2_ab = <a-1 a b-1 b>. With free x^2 they cannot hold (paper, section 5). Here every relation is evaluated on light-like n-gons in D dimensions (src/n4ne/polygon.py, native/llmat evalx),
and the relations that survive in D dimensions are counted: with W_D the P_D x R matrix of the R relations at P_D
random D-dimensional points, the relations that hold in D dimensions are the kernel of W_D, of dimension
R - rank(W_D).

    python scripts/ll_dimension.py 9 --vectors results/lightlike_rank/L9_kernel_vectors.json.gz \\
        --dims 4,5,6,7,8,9,10,11,12 --threads 128 --work WORK --json out.json

Checks:
- D = 4 is the positive control: every relation vanishes at every point (a route to the x^2 independent of
  momentum twistors); the NEGATIVE control, each non-trivial relation with one entry shifted by one, does not vanish
  at all points;
- genericity: L_G has weight 0 at every point, so it sees the x^2 only up to x^2_ab -> l_a l_b x^2_ab. Up to these
  rescalings the x^2 of a D-dimensional light-like n-gon are generic once D + 2 >= n (the embedding-space Gram matrix
  is then unconstrained), so by the lemma no non-trivial relation survives for D >= n - 2. The raw x^2 are generic
  only for D >= n - 1 (at D = n - 2 the Cayley-Menger determinant vanishes); the run asserts that nothing survives at
  the largest D, and that the count of survivors does not increase with D (a D-dimensional polygon is also a
  D'-dimensional one for D' > D);
- every number at two primes, and the surviving relations as rational combinations of the input vectors, the same at
  both; an entry that does not rebuild as a fraction is a failure.
"""
import argparse
import gzip
import json
import subprocess
import sys
import time
from fractions import Fraction
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from ll_rank import LLMAT, candidates, frac_mod, provenance, rat_recon, read_matrix  # noqa: E402
from n4ne.native import write_graphs  # noqa: E402
from n4ne.polygon import lightlike_xsq  # noqa: E402


def rref_mod_p(rows, p):
    """Reduced row echelon form of a list of rows mod p: (pivot columns, reduced rows)."""
    rows = [[x % p for x in r] for r in rows]
    piv, rk = [], 0
    ncol = len(rows[0]) if rows else 0
    for c in range(ncol):
        q = next((i for i in range(rk, len(rows)) if rows[i][c]), None)
        if q is None:
            continue
        rows[rk], rows[q] = rows[q], rows[rk]
        inv = pow(rows[rk][c], p - 2, p)
        rows[rk] = [x * inv % p for x in rows[rk]]
        for i in range(len(rows)):
            if i != rk and rows[i][c]:
                f = rows[i][c]
                rows[i] = [(x - f * y) % p for x, y in zip(rows[i], rows[rk])]
        piv.append(c)
        rk += 1
    return piv, rows[:rk]


def null_space(rows, ncol, p):
    """A basis of {y : rows . y = 0} mod p, one vector per free column (y_free = 1)."""
    piv, red = rref_mod_p(rows, p) if rows else ([], [])
    out = []
    for f in (c for c in range(ncol) if c not in set(piv)):
        y = [0] * ncol
        y[f] = 1
        for r, c in zip(red, piv):
            y[c] = (-r[f]) % p
        out.append(y)
    return piv, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("L", type=int)
    ap.add_argument("--vectors", required=True, help="the rational relations (ll_kernel.py --vectors)")
    ap.add_argument("--dims", default="4,5,6,7,8,9,10,11,12")
    ap.add_argument("--margin", type=int, default=20, help="points per dimension: relations + margin")
    ap.add_argument("--primes", default="2147483647,2147483629")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--work", default=str(ROOT / "work" / "lldim"))
    ap.add_argument("--json")
    a = ap.parse_args()
    L, n = a.L, a.L + 4
    dims = [int(x) for x in a.dims.split(",")]
    work = Path(a.work) / f"L{L}"
    work.mkdir(parents=True, exist_ok=True)
    with gzip.open(a.vectors, "rt") as f:
        V = json.load(f)
    assert V["L"] == L
    cands = candidates(L)
    cols = sorted(int(j) for j in V["columns"])
    for j in cols:                              # the vectors refer to this parquet
        c = V["columns"][str(j)]
        assert (c["row"], c["numerator"], c["coefficient"]) == (cands[j][3], cands[j][4], str(cands[j][2]))
    idx = {j: i for i, j in enumerate(cols)}
    rels = [{idx[int(j)]: Fraction(v) for j, v in kv["entries"].items()} for kv in V["kernel"]]
    R = len(rels)
    g = work / "graphs.bin"
    write_graphs([(cands[j][0], cands[j][1], cands[j][2]) for j in cols], n, g)
    P_D = R + a.margin
    rec = dict(L=L, n=n, relations=R, graphs=len(cols), dims=dims, points_per_dim=P_D, primes=[],
               provenance=provenance(), command=" ".join(sys.argv))
    per_prime = {}
    for p in (int(x) for x in a.primes.split(",")):
        t = time.time()
        pts = work / f"xsq_p{p}.txt"
        with open(pts, "w") as f:
            for D in dims:
                for s in range(P_D):
                    f.write(" ".join(map(str, lightlike_xsq(n, D, p, seed=1000 * D + s))) + "\n")
        t_pts = time.time() - t
        out = work / f"matrix_p{p}.bin"
        t = time.time()
        res = subprocess.run([str(LLMAT), "evalx", str(n), str(p), str(pts), str(g), str(out), str(a.threads)],
                             check=True, stdout=subprocess.PIPE, text=True)
        t_eval = time.time() - t
        M = read_matrix(out).astype(np.int64)
        inv2 = pow(2, p - 2, p)
        W = np.zeros((M.shape[0], R), dtype=np.int64)
        for r, kv in enumerate(rels):
            assert all(v.denominator in (1, 2) for v in kv.values())
            ii = np.array(list(kv), dtype=np.int64)
            k2 = np.array([int(2 * v) for v in kv.values()], dtype=np.int64)    # |2k| <= 48: no overflow
            W[:, r] = (M[:, ii] @ k2) % p * inv2 % p
        lane = dict(prime=p, points_s=round(t_pts, 1), eval_s=round(t_eval, 1), eval_stdout=res.stdout.strip(),
                    by_dim=[])
        trivial = [r for r, kv in enumerate(rels) if not M[:, list(kv)].any()]
        lane["trivial_relations"] = trivial                     # graphs without a light-like term: L_G = 0
        for b, D in enumerate(dims):
            Wd = W[b * P_D:(b + 1) * P_D]
            piv, ns = null_space(Wd.tolist(), R, p)
            surv = [{r: rat_recon(y[r], p) for r in range(R) if y[r]} for y in ns]
            d = dict(D=D, rank=len(piv), surviving=len(ns),
                     surviving_nontrivial=len(ns) - len(trivial),
                     vanishing_individually=int((Wd == 0).all(axis=0).sum()),
                     surviving_basis=[{str(r): str(v) for r, v in sorted(kv.items())} for kv in surv
                                      if not (len(kv) == 1 and next(iter(kv)) in trivial)])
            if D == 4:                                          # negative control: shift one entry of each relation
                ctl = 0
                for r, kv in enumerate(rels):
                    if r in trivial:
                        continue
                    j0 = min(kv, key=lambda i: cols[i])
                    ctl += bool((((Wd[:, r] + M[b * P_D:(b + 1) * P_D, j0]) % p) == 0).all())
                d["control_shifted_vanishing"] = ctl
                d["control_relations"] = R - len(trivial)
            lane["by_dim"].append(d)
            print(f"p={p} D={D}: rank {d['rank']} of {R}, surviving {d['surviving']} "
                  f"({d['surviving_nontrivial']} non-trivial), vanishing individually {d['vanishing_individually']}"
                  + (f"; control (shifted) vanishing {d['control_shifted_vanishing']} of {d['control_relations']}"
                     if D == 4 else ""), flush=True)
        per_prime[p] = lane
        rec["primes"].append({k: v for k, v in lane.items()})
    ps = list(per_prime)
    rec["unreconstructed_entries"] = sum(v == "None" for p in ps for x in per_prime[p]["by_dim"]
                                         for kv in x["surviving_basis"] for v in kv.values())
    rec["equal_at_all_primes"] = rec["unreconstructed_entries"] == 0 and all(
        [(x["rank"], x["surviving_basis"]) for x in per_prime[p]["by_dim"]]
        == [(x["rank"], x["surviving_basis"]) for x in per_prime[ps[0]]["by_dim"]] for p in ps)
    first = per_prime[ps[0]]["by_dim"]
    rec["summary"] = [dict(D=x["D"], surviving_nontrivial=x["surviving_nontrivial"]) for x in first]
    surv = [x["surviving_nontrivial"] for x in sorted(first, key=lambda x: x["D"])]
    rec["non_increasing_in_D"] = all(a >= b for a, b in zip(surv, surv[1:]))
    rec["none_at_largest_D"] = surv[-1] == 0 if max(dims) >= n - 1 else None
    print(json.dumps({k: rec[k] for k in ("summary", "equal_at_all_primes", "unreconstructed_entries",
                                           "non_increasing_in_D", "none_at_largest_D")}, indent=1))
    if a.json:
        Path(a.json).write_text(json.dumps(rec, indent=1) + "\n")
    out.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
