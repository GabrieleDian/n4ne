"""The kernel left by the light-like rank test (scripts/ll_rank.py) as rational vectors: the same at every prime, and
zero at fresh points.

    python scripts/ll_kernel.py 9 RUN/work/L9 --json L9_kernel.json --vectors L9_kernel_vectors.json.gz --fresh 3

RUN/work/L9 is the work directory of an ll_rank.py run; it must still hold rank_p<p>.txt and matrix_p<p>.bin.stats for
every prime (the matrices themselves are not needed).

Checks:
- every kernel entry rebuilds as a fraction at every prime, the free columns are the same, and every kernel vector is the
  same vector of fractions at every prime;
- --fresh N: the f-graphs in the supports are evaluated with native/llmat at N new points at a further prime, and every
  kernel vector sum_G k_G L_G vanishes there; a NEGATIVE control (one entry of each non-trivial vector shifted by one)
  must not vanish.

Statistics of the kernel: the graphs without a light-like term, the support sizes, the values, the coefficients fixed
individually (those outside every support), and the number of d-graphs (parquet rows) each relation involves.
"""
import argparse
import collections
import gzip
import json
import statistics
import subprocess
import sys
import time
from fractions import Fraction
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from ll_rank import LLMAT, candidates, frac_mod, provenance, rat_recon, read_matrix, write_points  # noqa: E402
from n4ne.native import write_graphs  # noqa: E402


def load_kernel(path, p):
    """(free columns, [{column: Fraction or None}]) from the output of `llmat rank`."""
    lines = Path(path).read_text().splitlines()
    free = [int(x) for x in lines[1].split()[1:]]
    kern = []
    for ln in lines[2:]:
        if ln.startswith("kernel"):
            kern.append({int(a): rat_recon(int(b), p) for a, b in (x.split(":") for x in ln.split(":", 1)[1].split())})
    return free, kern


def fresh_check(n, graphs, kern, p, seeds, work, threads=1):
    """Evaluate the graphs in the supports of `kern` at the points `seeds` mod p. Returns, per kernel vector, whether
    sum_G k_G L_G vanishes at every point, and for the control (first entry + 1) whether it vanishes too."""
    cols = sorted(set().union(*kern))
    idx = {j: i for i, j in enumerate(cols)}
    g, pts, out = work / f"fresh_graphs.bin", work / f"fresh_points_p{p}.txt", work / f"fresh_p{p}.bin"
    write_graphs([graphs[j] for j in cols], n, g)
    write_points(n, p, seeds, pts)
    subprocess.run([str(LLMAT), "eval", str(n), str(p), str(pts), str(g), str(out), str(threads)],
                   check=True, stdout=subprocess.PIPE)
    M = read_matrix(out).astype(np.int64)
    vanish, control = [], []
    for kv in kern:
        tot = np.zeros(M.shape[0], dtype=np.int64)
        for j, c in kv.items():
            tot = (tot + M[:, idx[j]] * frac_mod(c, p)) % p
        vanish.append(bool((tot == 0).all()))
        j0 = min(kv)
        control.append(bool(((tot + M[:, idx[j0]]) % p == 0).all()))
    for f in (g, pts, out, Path(str(out) + ".stats")):
        f.unlink(missing_ok=True)
    return vanish, control


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("L", type=int)
    ap.add_argument("work", help="the work directory L<L> of an ll_rank.py run")
    ap.add_argument("--primes", default="2147483647,2147483629")
    ap.add_argument("--fresh", type=int, default=0, help="number of fresh points for the evaluation check")
    ap.add_argument("--fresh-prime", type=int, default=2147483587)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--json")
    ap.add_argument("--vectors", help="write the rational kernel vectors here (.json.gz)")
    a = ap.parse_args()
    L, n, work = a.L, a.L + 4, Path(a.work)
    primes = [int(x) for x in a.primes.split(",")]
    cands = candidates(L)
    K = len(cands)
    nonzero = np.array([c[2] != 0 for c in cands])
    rows = np.array([c[3] for c in cands])
    rec = dict(L=L, n=n, candidates=K, nonzero=int(nonzero.sum()), primes=primes, provenance=provenance(),
               command=" ".join(sys.argv))

    loaded = {p: load_kernel(work / f"rank_p{p}.txt", p) for p in primes}
    stats = {p: np.loadtxt(work / f"matrix_p{p}.bin.stats", dtype=np.int64).reshape(-1, 3) for p in primes}
    free, kern = loaded[primes[0]]
    rec["nullity"] = len(kern)
    rec["unreconstructed_entries"] = sum(v is None for p in primes for kv in loaded[p][1] for v in kv.values())
    rec["free_columns_equal"] = all(loaded[p][0] == free for p in primes)
    rec["kernel_equal_at_all_primes"] = all(loaded[p][1] == kern for p in primes)
    rec["stats_equal_at_all_primes"] = all((stats[p] == stats[primes[0]]).all() for p in primes)
    st = stats[primes[0]]

    trivial = [i for i, kv in enumerate(kern) if len(kv) == 1 and st[next(iter(kv)), 2] == 0]
    rec["graphs_without_terms"] = [dict(column=int(j), row=int(cands[j][3]), numerator=cands[j][4],
                                        coefficient=str(cands[j][2]), cycles=int(st[j, 1]))
                                   for j in range(K) if st[j, 2] == 0]
    nontriv = [kv for i, kv in enumerate(kern) if i not in set(trivial)]
    rec["kernel_trivial"], rec["kernel_nontrivial"] = len(trivial), len(nontriv)
    sizes = sorted(len(kv) for kv in nontriv)
    drows = sorted(len(set(rows[list(kv)].tolist())) for kv in nontriv)
    if nontriv:
        rec["support_size"] = dict(min=sizes[0], median=statistics.median(sizes), max=sizes[-1])
        rec["dgraphs_per_relation"] = dict(min=drows[0], median=statistics.median(drows), max=drows[-1])
        vals = collections.Counter(abs(v) for kv in nontriv for v in kv.values())
        rec["abs_values"] = {str(k): v for k, v in sorted(vals.items())}
        rec["denominators"] = sorted({v.denominator for kv in nontriv for v in kv.values()})
    supp = set().union(*kern) if kern else set()
    rec["coefficients_in_some_support"] = len(supp)
    rec["coefficients_fixed_individually"] = K - len(supp)
    rec["nonzero_fixed_individually"] = int(nonzero.sum()) - int(nonzero[list(supp)].sum()) if supp else int(nonzero.sum())
    rec["relations_touching_nonzero"] = sum(1 for kv in nontriv if nonzero[list(kv)].any())

    if a.fresh and kern:
        t = time.time()
        seeds = [900_000 + s for s in range(a.fresh)]
        graphs = [(e, num, c) for e, num, c, *_ in cands]
        vanish, control = fresh_check(n, graphs, kern, a.fresh_prime, seeds, work, a.threads)
        rec["fresh"] = dict(prime=a.fresh_prime, seeds=seeds, vectors_vanishing=sum(vanish), vectors=len(vanish),
                            control_vanishing=sum(c for i, c in enumerate(control) if i not in set(trivial)),
                            control_vectors=len(nontriv), seconds=round(time.time() - t, 1))
    if a.vectors:
        cols = sorted(supp)
        out = dict(L=L, n=n, note="column: index in parquet order (Dial row, numerator); entries are k_G with "
                                  "sum_G k_G L_G = 0 on light-like kinematics",
                   columns={str(j): dict(row=int(cands[j][3]), numerator=cands[j][4], coefficient=str(cands[j][2]))
                            for j in cols},
                   kernel=[dict(free=int(f), entries={str(j): str(v) for j, v in sorted(kv.items())})
                           for f, kv in zip(free, kern)])
        with gzip.open(a.vectors, "wt") as f:
            json.dump(out, f)
    print(json.dumps({k: v for k, v in rec.items() if k not in ("graphs_without_terms", "abs_values")}, indent=1))
    if a.json:
        Path(a.json).write_text(json.dumps(rec, indent=1) + "\n")
    ok = (rec["unreconstructed_entries"] == 0 and rec["free_columns_equal"] and rec["kernel_equal_at_all_primes"]
          and (not a.fresh or not kern or (rec["fresh"]["vectors_vanishing"] == len(kern)
                                           and rec["fresh"]["control_vanishing"] == 0)))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
