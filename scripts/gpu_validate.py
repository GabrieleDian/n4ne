"""Validation and throughput of the GPU correlator kernel (native/n4ne_gpu) against the CPU kernels.

    python scripts/gpu_validate.py --m3 $N4NE_RUNS/m3/m3_n16.json \
        --m3-work $N4NE_RUNS/work --threads 64 --json out.json

1. n = 11, 12, 13 (published loops 7-9): n4ne_gpu == n4ne lhsg in all four lanes.
2. n = 17: a uniform sample of 13-loop rows (300 rows, seed 5): n4ne_gpu == n4ne lhsg.
3. n = 16, the whole published 12-loop file and the row-6 graph, at M3's twistor points: n4ne_gpu reproduces
   M3's LHS lane values exactly, and so its verdict (the corrected 25/8 agrees with the RHS, the published 57/8
   does not).
"""
import argparse
import json
import platform
import re
import subprocess
import sys
import time
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from n4ne import native  # noqa: E402
from n4ne.field import GF, random_twistors  # noqa: E402
from n4ne.lightlike import load_fgraphs  # noqa: E402

GPU = native.GPU_BINARY
LANES = [(2147483647, 1), (2147483647, 2), (2147483629, 1), (2147483629, 2)]


def twistors(n, work):
    specs = []
    for p, s in LANES:
        zp = work / f"twistors_n{n}_p{p}_s{s}.txt"
        if not zp.exists():
            native.write_twistors(random_twistors(n, GF(p), seed=s), zp)
        specs.append(f"{p}:{zp}")
    return specs


def run(cmd):
    t = time.time()
    o = subprocess.run([str(c) for c in cmd], capture_output=True, text=True)
    if o.returncode:
        raise RuntimeError(f"{cmd[0]} failed ({o.returncode}): {o.stderr[-2000:]}")
    vals = [int(x.split()[3]) for x in o.stdout.splitlines() if x.startswith("value")]
    stats = [x for x in o.stdout.splitlines() if x.startswith(("groups", "device"))]
    return dict(values=vals, stats=stats, wall_s=round(time.time() - t, 2))


def cpu(n, specs, files, threads):
    return run([native.BINARY, "lhsg", n, "2147483647", *specs, ",".join(map(str, files)), threads])


def gpu(n, specs, files, threads):
    return run([GPU, n, *specs, ",".join(map(str, files)), threads])


def rate(r):
    m = re.search(r"evaluations (\d+) time ([0-9.]+)s", " ".join(r["stats"]))
    return int(m.group(1)) / float(m.group(2)) if m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--work", default=str(ROOT / "work" / "gpu_validate"))
    ap.add_argument("--m3", help="M3's m3_n16.json (its lane values and RHS)")
    ap.add_argument("--m3-work", help="M3's work dir (L12/ shards, L12_row6/row.bin, the n = 16 twistors)")
    ap.add_argument("--sample-rows", type=int, default=300)
    ap.add_argument("--json")
    a = ap.parse_args()
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    res = dict(host=platform.node(), checks=[])
    ok = True
    for n in (11, 12, 13):
        gp = work / f"graphs_n{n}.bin"
        if not gp.exists():
            native.write_graphs(load_fgraphs(n - 4), n, gp)
        specs = twistors(n, work)
        c, g = cpu(n, specs, [gp], a.threads), gpu(n, specs, [gp], a.threads)
        eq = c["values"] == g["values"] and len(g["values"]) == 4
        ok &= eq
        res["checks"].append(dict(n=n, what=f"published loop {n - 4}", equal=eq, cpu=c, gpu=g))
        print(f"n={n}: {'EQUAL' if eq else 'DIFFER'} cpu {c['values']} gpu {g['values']} ({c['wall_s']}s / {g['wall_s']}s)",
              flush=True)
    from sample_cycles import write_sample
    sp = work / f"sample_L13_r{a.sample_rows}_s5.bin"
    if not sp.exists():
        write_sample(13, a.sample_rows, 5, sp)
    specs = twistors(17, work)
    c, g = cpu(17, specs, [sp], a.threads), gpu(17, specs, [sp], a.threads)
    eq = c["values"] == g["values"] and len(g["values"]) == 4
    ok &= eq
    res["checks"].append(dict(n=17, what=f"13-loop uniform sample, {a.sample_rows} rows, seed 5", equal=eq, cpu=c, gpu=g,
                              cpu_rate=rate(c), gpu_rate=rate(g)))
    print(f"n=17 sample: {'EQUAL' if eq else 'DIFFER'} cpu {c['values']} gpu {g['values']} "
          f"(cpu {rate(c):.3g}/s, gpu {rate(g):.3g}/s)", flush=True)
    if a.m3:
        m3 = json.loads(Path(a.m3).read_text())
        mw = Path(a.m3_work)
        specs = [f"{p}:{mw / f'twistors_n16_p{p}_s{s}.txt'}" for p, s in LANES]
        shards = sorted((mw / "L12").glob("rg*.bin"))
        g = gpu(16, specs, shards, a.threads)
        g6 = gpu(16, specs, [mw / "L12_row6" / "row.bin"], a.threads)
        lanes = []
        d = Fraction(25, 8) - Fraction(57, 8)
        for i, x in enumerate(m3["lanes"]):
            p = x["prime"]
            pub, l6 = g["values"][i], g6["values"][i]
            corr = (pub + d.numerator * l6 * pow(d.denominator, -1, p)) % p
            lanes.append(dict(prime=p, seed=x["seed"], gpu_published=pub, m3_published=x["lhs_published"],
                              gpu_l6=l6, m3_l6=x["l6"], gpu_corrected=corr, rhs=x["rhs"],
                              reproduces_m3=pub == x["lhs_published"] and l6 == x["l6"],
                              corrected_agrees=corr == x["rhs"], published_agrees=pub == x["rhs"]))
        eq = all(x["reproduces_m3"] and x["corrected_agrees"] and not x["published_agrees"] for x in lanes)
        ok &= eq
        res["checks"].append(dict(n=16, what="the published 12-loop file and row 6, M3's points", equal=eq, gpu=g,
                                  gpu_l6=g6, lanes=lanes, gpu_rate=rate(g)))
        print(f"n=16 (M3): {'REPRODUCED' if eq else 'MISMATCH'} {[(x['gpu_published'], x['m3_published']) for x in lanes]} "
              f"({g['wall_s']}s, {rate(g):.3g}/s)", flush=True)
    res["all_pass"] = ok
    print("GPU VALIDATION:", "PASS" if ok else "FAIL")
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1) + "\n")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
