"""M3: the 16-point light-like limit of the PUBLISHED 12-loop correlator, and of the corrected one, against the
16-point squared tree amplitude from stacked on-shell diagrams.

The published and corrected vectors differ in one f-graph only (published row 6, empty numerator: 57/8 published,
25/8 from the triangle rule). By linearity, with L6 the limit of that f-graph at coefficient 1:

    LHS_published = LHS(published file),   LHS_corrected = LHS_published + (25/8 - 57/8) L6.

PRE-REGISTERED EXPECTATION (frozen with this script): in every lane, LHS_corrected == RHS and LHS_published != RHS
(which also requires L6 != 0, i.e. the row-6 graph has Hamiltonian 16-cycles: 368 are expected).

    python scripts/m3_n16.py --work work --threads 64 --json out.json
"""
import argparse
import json
import platform
import subprocess
import sys
import time
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from n4ne import native  # noqa: E402
from n4ne.field import GF, random_twistors  # noqa: E402

N = 16
LANES = [(2147483647, 1), (2147483647, 2), (2147483629, 1), (2147483629, 2)]
PUBLISHED, CORRECTED = Fraction(57, 8), Fraction(25, 8)


def lanes_run(specs, files, threads):
    t = time.time()
    out = subprocess.run([str(native.BINARY), "lhsdl", str(N), "2147483647", *[f"{p}:{z}" for p, s, z in specs],
                          ",".join(map(str, files)), str(threads)], capture_output=True, text=True, check=True).stdout
    vals = [int(line.split()[3]) for line in out.splitlines() if line.startswith("value")]
    return vals, out, time.time() - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default=str(ROOT / "work"))
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--json")
    a = ap.parse_args()
    work = Path(a.work)
    t = time.time()
    subprocess.run([sys.executable, str(ROOT / "scripts/export_graphs.py"), "12", "--out", str(work / "L12"),
                    "--workers", str(a.workers)], check=True)
    subprocess.run([sys.executable, str(ROOT / "scripts/export_graphs.py"), "12", "--out", str(work / "L12_row6"),
                    "--only-row", "6", "--coefficient", "1"], check=True)
    t_export = time.time() - t
    specs = []
    for p, seed in LANES:
        zp = work / f"twistors_n{N}_p{p}_s{seed}.txt"
        native.write_twistors(random_twistors(N, GF(p), seed=seed), zp)
        specs.append((p, seed, zp))
    rhs, rhs_logs, rhs_wall = [], [], []
    for p, seed, zp in specs:
        t = time.time()
        v, log = native.rhs(N, p, zp, a.threads)
        rhs.append(v); rhs_logs.append(log); rhs_wall.append(round(time.time() - t, 1))
        print(f"rhs p={p} seed={seed}: {v} ({rhs_wall[-1]}s)", flush=True)
    shards = sorted((work / "L12").glob("rg*.bin"))
    pub, pub_log, pub_wall = lanes_run(specs, shards, a.threads)
    print(pub_log, flush=True)
    l6, l6_log, _ = lanes_run(specs, [work / "L12_row6" / "row.bin"], a.threads)
    print(l6_log, flush=True)
    if not len(rhs) == len(pub) == len(l6) == len(LANES) == 4:
        raise RuntimeError(f"four values expected from each program, found {len(rhs)}, {len(pub)}, {len(l6)}")
    lanes = []
    for (p, seed, zp), r, lp, x6 in zip(specs, rhs, pub, l6):
        d = CORRECTED - PUBLISHED
        corr = (lp + d.numerator * x6 * pow(d.denominator, -1, p)) % p
        lanes.append(dict(prime=p, seed=seed, rhs=r, lhs_published=lp, l6=x6, lhs_corrected=corr,
                          published_agrees=lp == r, corrected_agrees=corr == r))
        print(f"p={p} seed={seed}: published {'AGREE' if lp == r else 'DIFFER'}, "
              f"corrected {'AGREE' if corr == r else 'DIFFER'}, L6 {'nonzero' if x6 else 'ZERO'}", flush=True)
    verdict = all(x["corrected_agrees"] and not x["published_agrees"] and x["l6"] for x in lanes)
    print("M3 VERDICT:", "PASS (corrected 25/8 agrees, published 57/8 differs, in every lane)" if verdict else "FAIL")
    res = dict(n=N, loop=12, lanes=lanes, verdict_pass=verdict, rhs_wall_s=rhs_wall, lhs_wall_s=round(pub_wall, 1),
               export_wall_s=round(t_export, 1), threads=a.threads, host=platform.node(), shards=len(shards),
               lhs_log=pub_log, l6_log=l6_log, rhs_logs=rhs_logs)
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1) + "\n")
    return 0 if verdict else 1


if __name__ == "__main__":
    sys.exit(main())
