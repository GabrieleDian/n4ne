"""M4: the 17-point light-like limit of the 13-loop correlator against the 17-point squared tree amplitude from
stacked on-shell diagrams, in four lanes (2 primes x 2 points).

    python scripts/m4_n17.py rhs --work W --threads 256 --json rhs.json
    python scripts/m4_n17.py lhs --work W --backend gpu|cpu --threads 96 --json lhs.json
    python scripts/m4_n17.py verdict rhs.json lhs.json --json verdict.json

The sides run as separate jobs (the RHS on a CPU node, the LHS on a GPU or CPU node); `verdict` judges them.

- The LHS sums every nonzero entry of the completed 13-loop vector (data/f_graphs/f_graph_13.parquet,
  exported to W/L13/rg*.bin by scripts/export_graphs.py 13). It also computes the CONTROL, the limit of the entries
  of row CONTROL_ROW at coefficient 1 (W/L13_control/row.bin).
- By linearity, changing that row's coefficients by d changes the LHS by d * control. So a nonzero control in every
  lane shows that the test can see a change in that row: a perturbed vector would fail.

PRE-REGISTERED EXPECTATION (frozen with this script): in every lane, LHS == RHS, and the control is nonzero.
"""
import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from n4ne import native  # noqa: E402
from n4ne.field import GF, random_twistors  # noqa: E402

N = 17
LANES = [(2147483647, 1), (2147483647, 2), (2147483629, 1), (2147483629, 2)]
CONTROL_ROW = 0


def specs(work):
    out = []
    for p, s in LANES:
        zp = work / f"twistors_n{N}_p{p}_s{s}.txt"
        if not zp.exists():
            native.write_twistors(random_twistors(N, GF(p), seed=s), zp)
        out.append((p, s, zp))
    return out


def lanes_run(backend, sp, files, threads):
    t = time.time()
    lane_args = [f"{p}:{z}" for p, s, z in sp]
    if backend == "gpu":
        cmd = [str(native.GPU_BINARY), str(N), *lane_args, ",".join(map(str, files)), str(threads)]
    else:
        cmd = [str(native.BINARY), "lhsg", str(N), "2147483647", *lane_args, ",".join(map(str, files)), str(threads)]
    o = subprocess.run(cmd, capture_output=True, text=True)
    if o.returncode:
        raise RuntimeError(f"{cmd[0]} failed ({o.returncode}): {o.stderr[-3000:]}")
    vals = [int(x.split()[3]) for x in o.stdout.splitlines() if x.startswith("value")]
    return vals, o.stdout, o.stderr[-20000:], time.time() - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["rhs", "lhs", "verdict"])
    ap.add_argument("inputs", nargs="*")
    ap.add_argument("--work", default=str(ROOT / "work"))
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--backend", choices=["gpu", "cpu"], default="gpu")
    ap.add_argument("--json")
    a = ap.parse_args()
    work = Path(a.work)
    res = dict(n=N, loop=13, part=a.part, host=platform.node())
    if a.part == "rhs":
        sp = specs(work)
        res["lanes"] = []
        for p, s, z in sp:
            t = time.time()
            v, log = native.rhs(N, p, z, a.threads)
            res["lanes"].append(dict(prime=p, seed=s, rhs=v, wall_s=round(time.time() - t, 1), log=log))
            print(f"rhs p={p} seed={s}: {v} ({time.time() - t:.0f}s)", flush=True)
    elif a.part == "lhs":
        sp = specs(work)
        shards = sorted((work / "L13").glob("rg*.bin"))
        if len(shards) != 98:
            raise RuntimeError(f"expected 98 shards in {work / 'L13'}, found {len(shards)}")
        sys.path.insert(0, str(ROOT / "scripts"))
        from export_graphs import check_source
        check_source(work / "L13", 13)
        ctrl = work / "L13_control" / "row.bin"
        subprocess.run([sys.executable, str(ROOT / "scripts/export_graphs.py"), "13", "--out", str(ctrl.parent),
                        "--only-row", str(CONTROL_ROW), "--coefficient", "1"], check=True)
        cv, clog, _, _ = lanes_run(a.backend, sp, [ctrl], a.threads)
        print(clog, flush=True)
        v, log, err, wall = lanes_run(a.backend, sp, shards, a.threads)
        print(log, flush=True)
        res.update(backend=a.backend, shards=len(shards), lhs_wall_s=round(wall, 1), lhs_log=log, lhs_stderr_tail=err,
                   control_row=CONTROL_ROW, control_log=clog,
                   lanes=[dict(prime=p, seed=s, lhs=x, control=c) for (p, s, z), x, c in zip(sp, v, cv)])
    else:
        rhs = json.loads(Path(a.inputs[0]).read_text())
        lhs = json.loads(Path(a.inputs[1]).read_text())
        lanes = []
        for r, l in zip(rhs["lanes"], lhs["lanes"]):
            if (r["prime"], r["seed"]) != (l["prime"], l["seed"]):
                raise RuntimeError("lane mismatch between the two inputs")
            lanes.append(dict(prime=r["prime"], seed=r["seed"], rhs=r["rhs"], lhs=l["lhs"], control=l["control"],
                              agree=r["rhs"] == l["lhs"], control_nonzero=l["control"] != 0))
            print(f"p={r['prime']} seed={r['seed']}: rhs {r['rhs']} lhs {l['lhs']} "
                  f"{'AGREE' if r['rhs'] == l['lhs'] else 'DIFFER'}, control {'nonzero' if l['control'] else 'ZERO'}")
        ok = len(lanes) == 4 and all(x["agree"] and x["control_nonzero"] for x in lanes)
        res.update(lanes=lanes, verdict_pass=ok, rhs_json=a.inputs[0], lhs_json=a.inputs[1], backend=lhs.get("backend"))
        print("M4 VERDICT:", "PASS (LHS == RHS in every lane, control nonzero)" if ok else "FAIL")
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1) + "\n")
    return 0 if a.part != "verdict" or res["verdict_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
