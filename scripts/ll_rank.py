"""How many f-graph coefficients does the maximal light-like limit fix at loop L (n = L + 4 points)?

Every f-graph candidate G at loop L (all entries of the published parquet, INCLUDING those with coefficient 0) has a
light-like function L_G = sum of xi^(n) times its distinct labelled Hamiltonian terms. The match
sum_G c_G L_G = (A^2)_{n,n-4} fixes rank{L_G} coefficients; the kernel of the P x K matrix L_G(point) is the space of
directions it leaves free. The matrix and its rank come from native/llmat (eval, rank); the points are random momentum
twistors mod p, P = K + margin of them.

    python scripts/ll_rank.py 7 --work work/llrank --threads 8 --json out.json
    python scripts/ll_rank.py 6 --work work/llrank --rhs            # also the RHS column: the solution vs the published vector
    python scripts/ll_rank.py 8 --work work/llrank --rhs-native --threads 128   # the RHS from native/n4ne (any n)

Checks in every run:
- the published vector, the number of candidates, and the light-like statistics (cycles, distinct terms) of each graph;
- a NEGATIVE control: the matrix with one nonzero column duplicated must have nullity + 1 (the rank test sees a
  dependence);
- with --rhs (n <= 10, Python RHS) or --rhs-native (the compiled on-shell kernel, one process per point): the RHS
  column is in the span, and the solution equals the published vector when the rank is full. NEGATIVE control: the
  RHS with one value shifted by one is not in the span.
The exit status is 1 if one of them fails.
"""
import argparse
import json
import platform
import subprocess
import sys
import time
from fractions import Fraction
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from n4ne.field import GF, random_twistors  # noqa: E402
from n4ne.native import write_graphs  # noqa: E402

SRC = str(Path(__import__("os").environ.get("N4_FGRAPHS", ROOT / "data" / "f_graphs")) / "f_graph_{L}.parquet")   # README, "Data"
LLMAT = Path(__import__("os").environ.get("N4NE_BIN_DIR", ROOT / "native")) / "llmat"


def provenance():
    def git(*a):
        return subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True, text=True).stdout.strip()
    return dict(commit=git("rev-parse", "HEAD"), dirty=bool(git("status", "--porcelain", "--", "native", "scripts", "src")),
                host=platform.node())


def candidates(L):
    """[(edges, num, coefficient, row, numerator string)] of every entry, in parquet order."""
    import pyarrow.parquet as pq
    from n4ne.fgraphs import COEFFICIENTS, parse_dial, parse_numerator
    t = pq.read_table(SRC.format(L=L), columns=["Dial", "Coefficients", "Numerators"]).to_pydict()
    out = []
    for row, (dial, cs, ns) in enumerate(zip(t["Dial"], t["Coefficients"], t["Numerators"])):
        edges = parse_dial(dial)
        for nm, c in zip(ns.split(";"), [COEFFICIENTS[c] for c in cs]):
            num = parse_numerator(nm)
            out.append((edges, num, Fraction(c), row, nm))
    return out


def write_points(n, p, seeds, path):
    with open(path, "w") as f:
        for s in seeds:
            zs = random_twistors(n, GF(p), seed=s)
            f.write(" ".join(str(x.v) for z in zs for x in z) + "\n")


def read_matrix(path):
    with open(path, "rb") as f:
        P, K = np.frombuffer(f.read(16), dtype=np.int64)
        return np.frombuffer(f.read(), dtype=np.uint32).reshape(P, K)


def write_matrix(M, path):
    M = np.ascontiguousarray(M, dtype=np.uint32)
    with open(path, "wb") as f:
        f.write(np.array(M.shape, dtype=np.int64).tobytes())
        f.write(M.tobytes())


def native_rhs(n, p, seeds, zdir, threads):
    """(A^2)_{n,n-4} at the points random_twistors(n, GF(p), seed), one `n4ne rhs` process per point."""
    from concurrent.futures import ThreadPoolExecutor
    from n4ne import native
    zdir.mkdir(parents=True, exist_ok=True)

    def one(s):
        zp = zdir / f"s{s}.txt"
        native.write_twistors(random_twistors(n, GF(p), seed=s), zp)
        v, _ = native.rhs(n, p, zp, 1)
        if v is None:
            raise RuntimeError(f"n4ne rhs gave no value at seed {s}")
        return v
    with ThreadPoolExecutor(max(1, threads)) as ex:
        return list(ex.map(one, seeds))


def run_rank(p, mpath, opath, threads, extra=None):
    cmd = [str(LLMAT), "rank", str(p), str(mpath), str(opath), str(threads)] + ([str(extra)] if extra else [])
    subprocess.run(cmd, check=True, stdout=subprocess.PIPE, text=True)
    lines = Path(opath).read_text().splitlines()
    hdr = lines[0].split()
    rk, nul = int(hdr[hdr.index("rank") + 1]), int(hdr[hdr.index("nullity") + 1])
    free = [int(x) for x in lines[1].split()[1:]]
    kern = []
    extra_in, sols = [], []
    for ln in lines[2:]:
        if ln.startswith("kernel"):
            kern.append({int(a): int(b) for a, b in (x.split(":") for x in ln.split(":", 1)[1].split())})
        elif ln.startswith("extra"):
            extra_in.append(ln.split()[-1] == "1")
        elif ln.startswith("solution"):
            sols.append([int(x) for x in ln.split(":", 1)[1].split()])
    return rk, nul, free, kern, extra_in, sols


def rat_recon(a, p):
    import math
    a %= p
    r0, r1, s0, s1 = p, a, 0, 1
    bound = math.isqrt(p // 2)
    while r1 > bound:
        q = r0 // r1
        r0, r1 = r1, r0 - q * r1
        s0, s1 = s1, s0 - q * s1
    if s1 == 0 or abs(s1) > bound:
        return None
    return Fraction(r1, s1)


def frac_mod(c, p):
    c = Fraction(c)
    return c.numerator % p * pow(c.denominator % p, p - 2, p) % p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("L", type=int)
    ap.add_argument("--primes", default="2147483647,2147483629")
    ap.add_argument("--margin", type=int, default=40)
    ap.add_argument("--work", default=str(ROOT / "work" / "llrank"))
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--rhs", action="store_true", help="also the RHS (Python; n <= 10)")
    ap.add_argument("--rhs-native", action="store_true", help="also the RHS, from native/n4ne rhs (any n)")
    ap.add_argument("--json")
    a = ap.parse_args()
    L, n = a.L, a.L + 4
    work = Path(a.work) / f"L{L}"
    work.mkdir(parents=True, exist_ok=True)
    t = time.time()
    cands = candidates(L)
    K = len(cands)
    gpath = work / "graphs.bin"
    write_graphs([(e, nm, c) for e, nm, c, *_ in cands], n, gpath)
    rec = dict(L=L, n=n, candidates=K, nonzero=sum(1 for c in cands if c[2] != 0), provenance=provenance(),
               command=" ".join(sys.argv), lanes=[])
    print(f"L={L} n={n}: {K} candidates ({rec['nonzero']} nonzero), export {time.time()-t:.1f}s", flush=True)
    for p in (int(x) for x in a.primes.split(",")):
        P = K + a.margin
        seeds = [100_000 + s for s in range(P)]
        ppath = work / f"points_p{p}.txt"
        write_points(n, p, seeds, ppath)
        mpath = work / f"matrix_p{p}.bin"
        t = time.time()
        res = subprocess.run([str(LLMAT), "eval", str(n), str(p), str(ppath), str(gpath), str(mpath), str(a.threads)],
                             check=True, stdout=subprocess.PIPE, text=True)      # stderr (progress) to the log
        t_eval = time.time() - t
        stats = np.loadtxt(str(mpath) + ".stats", dtype=np.int64).reshape(-1, 3)
        no_term = int((stats[:, 2] == 0).sum())
        M = read_matrix(mpath)
        extra = None
        t = time.time()
        if a.rhs:
            from fast_rhs import total_rhs
            rhs = [total_rhs(n, s, p) for s in seeds]
        elif a.rhs_native:
            rhs = native_rhs(n, p, seeds, work / f"twistors_p{p}", a.threads)
        if a.rhs or a.rhs_native:
            t_rhs = time.time() - t
            (work / f"rhs_p{p}.txt").write_text("".join(f"{s} {v}\n" for s, v in zip(seeds, rhs)))
            shifted = list(rhs)
            shifted[0] = (shifted[0] + 1) % p                     # the negative control
            extra = work / f"rhs_p{p}.bin"
            write_matrix(np.array([rhs, shifted], dtype=np.uint32).T, extra)
        t = time.time()
        rk, nul, free, kern, ein, sols = run_rank(p, mpath, work / f"rank_p{p}.txt", a.threads, extra)
        t_rank = time.time() - t
        lane = dict(prime=p, points=P, eval_s=round(t_eval, 1), rank_s=round(t_rank, 1),
                    eval_stdout=res.stdout.strip(), cycles=int(stats[:, 1].sum()), terms=int(stats[:, 2].sum()),
                    graphs_without_terms=no_term, rank=rk, nullity=nul, free_columns=free[:200],
                    kernel=[{str(k): str(rat_recon(v, p)) for k, v in kv.items()} for kv in kern[:50]])
        # every graph without a light-like term is a trivial free direction
        trivial = sum(1 for kv in kern if len(kv) == 1 and stats[next(iter(kv)), 2] == 0)
        lane["kernel_trivial"] = trivial
        lane["kernel_nontrivial"] = nul - trivial
        if extra is not None:
            lane["rhs"] = "native" if a.rhs_native else "python"
            lane["rhs_s"] = round(t_rhs, 1)
            lane["rhs_in_span"] = bool(ein[0])
            lane["control_shifted_rhs_rejected"] = not ein[1]
            if nul == 0 and ein[0]:
                sol = [rat_recon(x, p) for x in sols[0]]
                lane["solution_equals_published"] = all(sol[i] == cands[i][2] for i in range(K))
                lane["solution_nonzero"] = sum(1 for x in sol if x != 0)
        # negative controls on the same matrix: duplicate one column (nullity must rise by one)
        j = next((i for i in range(K) if stats[i, 2] > 0), None)
        if j is not None:
            dup = work / f"control_dup_p{p}.bin"
            write_matrix(np.hstack([M, M[:, j:j + 1]]), dup)
            rk2, nul2, *_ = run_rank(p, dup, work / f"control_dup_rank_p{p}.txt", a.threads)
            lane["control_duplicate_column"] = dict(rank=rk2, nullity=nul2, detected=bool(nul2 == nul + 1 and rk2 == rk))
        rec["lanes"].append(lane)
        print(f"  p={p}: P={P}, {lane['cycles']} cycles, {lane['terms']} distinct terms, eval {t_eval:.1f}s; "
              f"rank {rk} of {K}, nullity {nul} ({trivial} graphs without a light-like term, "
              f"{nul - trivial} non-trivial), rank {t_rank:.1f}s"
              + (f"; RHS ({lane['rhs']}, {lane['rhs_s']}s) in span {lane.get('rhs_in_span')}, solution = published "
                 f"{lane.get('solution_equals_published')}, shifted RHS rejected {lane.get('control_shifted_rhs_rejected')}"
                 if extra is not None else "")
              + f"; control (duplicated column) detected: {lane.get('control_duplicate_column', {}).get('detected')}",
              flush=True)
    if a.json:
        Path(a.json).write_text(json.dumps(rec, indent=1) + "\n")
    ok = all(x.get("control_duplicate_column", {}).get("detected", True) and x.get("rhs_in_span", True)
             and x.get("control_shifted_rhs_rejected", True) and x.get("solution_equals_published", True) for x in rec["lanes"])
    print("CHECKS:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
