"""One rung of the validation ladder: both sides of the tree-level n-gon duality at random points.

    lim_{n-gon} xi^(n) F^(n-4)  ==  (1/2) sum_k A_{n,k} A_{n,n-4-k} / A_{n,n-4}

The left side is the published f-graph data at loop n-4 (data/f_graphs); the right side is the
stacked BCFW on-shell diagrams (n4ne.topsector). Writes a JSON record with counts and timings.

    python scripts/ladder.py 10 --primes 2305843009213693951,2147483647 --seeds 1,2 --json out.json
    python scripts/ladder.py 8 --rational --seeds 1,2
"""
import argparse
import json
import platform
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from n4ne.field import QQ, GF, random_twistors  # noqa: E402
from n4ne.lightlike import load_fgraphs, duality_lhs  # noqa: E402
from n4ne.topsector import amplitudes, duality_rhs  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("n", type=int)
    ap.add_argument("--primes", default="2305843009213693951,2147483647")
    ap.add_argument("--rational", action="store_true", help="also run over the rationals")
    ap.add_argument("--seeds", default="1,2")
    ap.add_argument("--json")
    a = ap.parse_args()
    n = a.n
    t = time.time()
    fg = load_fgraphs(n - 4)
    t_load = time.time() - t
    fields = [("QQ", QQ)] if a.rational else []
    fields += [(f"p={p}", GF(int(p))) for p in a.primes.split(",") if p]
    runs = []
    for name, F in fields:
        for seed in (int(s) for s in a.seeds.split(",")):
            zs = random_twistors(n, F, seed=seed)
            t = time.time()
            A = amplitudes(zs, F)
            rhs = duality_rhs(zs, F, A)
            t_rhs = time.time() - t
            st = []
            t = time.time()
            lhs = duality_lhs(zs, F, fg, stats=st)
            t_lhs = time.time() - t
            r = r0 = n - 4
            pairs = sum(len(A[k]) * len(A[r - k]) for k in range(r0 + 1))
            rec = dict(field=name, seed=seed, agree=bool(lhs == rhs),
                       fgraphs=len(fg), fgraphs_with_cycle=sum(1 for c, m in st if c),
                       hamiltonian_cycles=sum(c for c, m in st), labelled_terms=sum(m for c, m in st),
                       bcfw_terms={k: len(v) for k, v in A.items()}, pairs=pairs,
                       t_rhs_s=round(t_rhs, 2), t_lhs_s=round(t_lhs, 2))
            runs.append(rec)
            print(f"n={n} {name} seed={seed}: {'AGREE' if rec['agree'] else 'DIFFER'}  fgraphs={len(fg)} "
                  f"cycles={rec['hamiltonian_cycles']} terms={rec['labelled_terms']} pairs={pairs} "
                  f"rhs {t_rhs:.1f}s lhs {t_lhs:.1f}s", flush=True)
    out = dict(n=n, loop=n - 4, runs=runs, all_agree=all(r["agree"] for r in runs), t_load_s=round(t_load, 2),
               host=platform.node(), python=platform.python_version())
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1) + "\n")
    print("ALL AGREE" if out["all_agree"] else "SOME DIFFER")
    return 0 if out["all_agree"] else 1


if __name__ == "__main__":
    sys.exit(main())
