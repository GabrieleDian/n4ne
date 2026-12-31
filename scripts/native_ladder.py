"""One rung of the ladder with the compiled kernel (native/n4ne): both sides mod p at random points.

    python scripts/native_ladder.py 14 --points 2305843009213693951:1,2147483647:2 --threads 32 --json out.json

The f-graphs of loop n-4 are read from data/f_graphs (published loops <= 12; loop 13 is this
programme's own file) and cached as work/graphs_L<loop>_<sha256 of the file>.bin. The twistor points are n4ne.field.random_twistors(n,
GF(p), seed), the same as the Python prototype's.
"""
import argparse
import hashlib
import json
import platform
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from n4ne import native  # noqa: E402
from n4ne.field import GF, random_twistors  # noqa: E402
from n4ne.lightlike import fgraphs_path, load_fgraphs  # noqa: E402


def stats(out):
    d = {}
    for key in ("graphs", "cycles", "traversals", "pairs"):
        m = re.search(rf"^{key} ([0-9.e+]+)", out, re.M)
        if m:
            d[key] = float(m.group(1))
    return d


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("n", type=int)
    ap.add_argument("--points", default="2305843009213693951:1,2147483647:2", help="prime:seed,...")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--side", choices=["both", "lhs", "rhs"], default="both")
    ap.add_argument("--json")
    a = ap.parse_args()
    n = a.n
    work = ROOT / "work"
    work.mkdir(exist_ok=True)
    gpath = None if a.side == "rhs" else work / f"graphs_L{n - 4}_{file_sha256(fgraphs_path(n - 4))[:16]}.bin"
    t_load = 0.0
    if a.side != "rhs" and not gpath.exists():
        t = time.time()
        fg = load_fgraphs(n - 4)
        native.write_graphs(fg, n, str(gpath) + ".tmp")
        Path(str(gpath) + ".tmp").rename(gpath)
        t_load = time.time() - t
    runs = []
    for spec in a.points.split(","):
        p, seed = (int(x) for x in spec.split(":"))
        zs = random_twistors(n, GF(p), seed=seed)
        zp = work / f"twistors_n{n}_p{p}_s{seed}.txt"
        native.write_twistors(zs, zp)
        rec = dict(prime=p, seed=seed)
        for side in ("rhs", "lhs"):
            if a.side not in ("both", side):
                continue
            t = time.time()
            v, out = native.rhs(n, p, zp, a.threads) if side == "rhs" else native.lhs(n, p, zp, gpath, a.threads)
            rec[side] = v
            rec[f"{side}_wall_s"] = round(time.time() - t, 2)
            rec[f"{side}_stats"] = stats(out)
            rec[f"{side}_log"] = out
            print(f"n={n} p={p} seed={seed} {side}={v} ({rec[f'{side}_wall_s']}s)", flush=True)
        if a.side == "both":
            rec["agree"] = rec["lhs"] == rec["rhs"]
            print(f"n={n} p={p} seed={seed}: {'AGREE' if rec['agree'] else 'DIFFER'}", flush=True)
        runs.append(rec)
    res = dict(n=n, loop=n - 4, threads=a.threads, runs=runs, t_graph_export_s=round(t_load, 1),
               host=platform.node())
    if a.side == "both":
        res["all_agree"] = all(r["agree"] for r in runs)
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1) + "\n")
    return 0 if res.get("all_agree", True) else 1


if __name__ == "__main__":
    sys.exit(main())
