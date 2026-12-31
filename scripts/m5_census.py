"""M5: the Hamiltonian-sector census of the 13-loop vector, per entry, with n4ne_gpu's census mode.

    python scripts/m5_census.py validate --work W --threads 64 --json validate.json
    python scripts/m5_census.py run --work W --threads 64 --json run.json
    python scripts/m5_census.py analyze --work W --json census.json

- `validate`: the per-entry outputs (Hamiltonian cycles, value in each lane) against `n4ne lhsg` run on each entry
  alone, at n = 10 (published loop 6, plus the Petersen graph, which has no Hamiltonian cycle: the control for a
  zero count), n = 11, 12 (published loops 7, 8) and n = 17 (the fishnet row and 150 entries of the 13-loop sample);
  and, at n = 13 and on the n = 17 sample, the census total against the ordinary GPU total.
- `run`: the census of all 98 shards of W/L13 into --census-dir (default W/census: rgXXX.bin.cyc, rgXXX.bin.val).
- `analyze`: the counts, the map of the entries without a cycle (and of those whose value vanishes in all lanes) to
  their parquet rows, and the checks below.

PRE-REGISTERED (frozen with this script):
- the per-entry values sum to M4's LHS in every lane (M4_LHS), and sum_e 2n cycles(e) is M4's evaluation count;
- the fishnet entry (row group 11, row 22,413, numerator `no,q,p`, coefficient 3) has 988 Hamiltonian cycles and a
  nonzero value in every lane, so that M4 sees its coefficient.
The census numbers themselves are the result (a number, with no expectation).
"""
import argparse
import json
import platform
import re
import struct
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from n4ne import native  # noqa: E402
from n4ne.field import GF, random_twistors  # noqa: E402

LANES = [(2147483647, 1), (2147483647, 2), (2147483629, 1), (2147483629, 2)]
N = 17
M4_LHS = [2008391042, 980237097, 906403765, 1076035184]
M4_EVALUATIONS = 223193613979276
FISHNET = dict(row_group=11, row=22413, numerator="no,q,p", coefficient=Fraction(3), cycles=988)
PETERSEN = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 4), (0, 5), (1, 6), (2, 7), (3, 8), (4, 9),
            (5, 7), (7, 9), (6, 9), (6, 8), (5, 8)]


def specs(n, work):
    out = []
    for p, s in LANES:
        zp = work / f"twistors_n{n}_p{p}_s{s}.txt"
        if not zp.exists():
            native.write_twistors(random_twistors(n, GF(p), seed=s), zp)
        out.append(f"{p}:{zp}")
    return out


def entries(path):
    """The raw entry records of a graph file (native.write_graphs's format)."""
    b = Path(path).read_bytes()
    n, cnt = struct.unpack_from("<ii", b, 0)
    o, out = 8, []
    for _ in range(cnt):
        s = o
        ne = struct.unpack_from("<qqi", b, o)[2]
        o += 20 + 2 * ne
        nm = struct.unpack_from("<i", b, o)[0]
        o += 4 + 3 * nm
        out.append(b[s:o])
    if o != len(b):
        raise ValueError(f"{path}: {len(b) - o} trailing bytes")
    return n, out


def write_entries(n, recs, path):
    Path(path).write_bytes(struct.pack("<ii", n, len(recs)) + b"".join(recs))


def values(stdout):
    return [int(x.split()[3]) for x in stdout.splitlines() if x.startswith("value")]


def stat(stdout, key):
    m = re.search(rf"\b{key} (\d+)", stdout)
    return int(m.group(1)) if m else None


def run(cmd):
    o = subprocess.run([str(c) for c in cmd], capture_output=True, text=True)
    if o.returncode:
        raise RuntimeError(f"{cmd[0]} failed ({o.returncode}): {o.stderr[-2000:]}")
    return o.stdout


def gpu_census(n, sp, files, threads, cdir):
    cdir.mkdir(parents=True, exist_ok=True)
    out = run([native.GPU_BINARY, n, *sp, ",".join(map(str, files)), threads, cdir])
    per = [(np.fromfile(cdir / (Path(f).name + ".cyc"), dtype="<u4"),
            np.fromfile(cdir / (Path(f).name + ".val"), dtype="<u4").reshape(-1, 4)) for f in files]
    return out, per


def cpu_one(n, sp, path):
    out = run([native.BINARY, "lhsg", n, "2147483647", *sp, path, 1])
    return stat(out, "cycles"), values(out)


def per_entry_check(n, sp, gfile, work, threads, limit=None):
    """GPU census of gfile against lhsg on each entry alone; returns (all equal, rows of the comparison)."""
    nn, recs = entries(gfile)
    assert nn == n
    _, [(cyc, val)] = gpu_census(n, sp, [gfile], threads, work / "census")
    idx = range(len(recs)) if limit is None else range(min(limit, len(recs)))
    single = work / "single"
    single.mkdir(exist_ok=True)

    def one(i):
        f = single / f"n{n}_{gfile.stem}_{i}.bin"
        write_entries(n, [recs[i]], f)
        c, v = cpu_one(n, sp, f)
        f.unlink()
        return i, c, v

    rows = []
    with ThreadPoolExecutor(threads) as ex:
        for i, c, v in ex.map(one, idx):
            rows.append(dict(entry=i, gpu_cycles=int(cyc[i]), cpu_cycles=c, gpu=[int(x) for x in val[i]], cpu=v,
                             equal=int(cyc[i]) == c and [int(x) for x in val[i]] == v))
    return all(r["equal"] for r in rows) and len(rows) == len(idx), rows


def cmd_validate(a):
    from n4ne.lightlike import load_fgraphs
    from sample_cycles import write_sample
    from export_graphs import rows_to_graphs, SRC
    import pyarrow.parquet as pq
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    res, ok = dict(host=platform.node(), checks=[]), True

    def record(name, eq, **kw):
        nonlocal ok
        ok &= eq
        res["checks"].append(dict(what=name, pass_=eq, **kw))
        print(f"{name}: {'PASS' if eq else 'FAIL'}", flush=True)

    # n = 10: published loop 6 and the Petersen graph (no Hamiltonian cycle)
    g = load_fgraphs(6) + [(PETERSEN, {}, Fraction(1))]
    gp = work / "n10_loop6_petersen.bin"
    native.write_graphs(g, 10, gp)
    eq, rows = per_entry_check(10, specs(10, work), gp, work, a.threads)
    pet = rows[-1]
    record("n=10 loop 6 + Petersen, per entry", eq and pet["gpu_cycles"] == 0 and pet["gpu"] == [0] * 4,
           petersen=pet, entries=len(rows), mismatches=[r for r in rows if not r["equal"]][:20])
    for n in (11, 12):
        gp = work / f"n{n}_loop{n - 4}.bin"
        native.write_graphs(load_fgraphs(n - 4), n, gp)
        eq, rows = per_entry_check(n, specs(n, work), gp, work, a.threads)
        record(f"n={n} loop {n - 4}, per entry", eq, entries=len(rows),
               zero_cycle_entries=sum(r["gpu_cycles"] == 0 for r in rows), mismatches=[r for r in rows if not r["equal"]][:20])
    # n = 17: the fishnet row (both of its numerators), and 150 entries of the 13-loop sample
    pf = pq.ParquetFile(SRC.format(L=13))
    t = pf.read_row_group(FISHNET["row_group"], columns=["Dial", "Coefficients", "Numerators"]).to_pydict()
    fg = rows_to_graphs(t, [FISHNET["row"]])
    nums = t["Numerators"][FISHNET["row"]].split(";")
    fp = work / "n17_fishnet_row.bin"
    native.write_graphs(fg, 17, fp)
    sp17 = specs(17, work)
    eq, rows = per_entry_check(17, sp17, fp, work, a.threads)
    k = nums.index(FISHNET["numerator"])
    fish = rows[k]
    record("n=17 fishnet row, per entry", eq and fg[k][2] == FISHNET["coefficient"], numerators=nums, rows=rows)
    record("n=17 fishnet entry: 988 cycles, nonzero in every lane",
           fish["gpu_cycles"] == FISHNET["cycles"] and all(fish["gpu"]), fishnet=fish)
    sp = work / "sample_L13_r300_s5.bin"
    if not sp.exists():
        write_sample(13, 300, 5, sp)
    eq, rows = per_entry_check(17, sp17, sp, work, a.threads, limit=150)
    record("n=17 sample, 150 entries, per entry", eq, entries=len(rows), mismatches=[r for r in rows if not r["equal"]][:20])
    # totals: census (one entry per item) against the ordinary GPU run
    gp13 = work / "n13_loop9.bin"
    native.write_graphs(load_fgraphs(9), 13, gp13)
    for n, f in ((13, gp13), (17, sp)):
        s = specs(n, work)
        normal = run([native.GPU_BINARY, n, *s, f, a.threads])
        cout, [(cyc, val)] = gpu_census(n, s, [f], a.threads, work / "census")
        tot = [int(val[:, l].astype(np.uint64).sum() % LANES[l][0]) for l in range(4)]
        eq = values(cout) == values(normal) == tot and 2 * n * int(cyc.astype(np.uint64).sum()) == stat(normal, "evaluations")
        record(f"n={n} {f.name}: census total == ordinary total", eq, census=values(cout), normal=values(normal),
               summed=tot, census_stats=[x for x in cout.splitlines() if x.startswith("groups")],
               normal_stats=[x for x in normal.splitlines() if x.startswith("groups")])
    res["all_pass"] = ok
    print("M5 VALIDATION:", "PASS" if ok else "FAIL")
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1, default=str) + "\n")
    return 0 if ok else 1


def cmd_run(a):
    work = Path(a.work)
    shards = sorted((work / "L13").glob("rg*.bin"))
    if len(shards) != 98:
        raise RuntimeError(f"expected 98 shards in {work / 'L13'}, found {len(shards)}")
    from export_graphs import check_source
    check_source(work / "L13", 13)
    cdir = Path(a.census_dir or work / "census")
    cdir.mkdir(parents=True, exist_ok=True)
    t = time.time()
    o = subprocess.run([str(native.GPU_BINARY), str(N), *specs(N, work), ",".join(map(str, shards)), str(a.threads),
                        str(cdir)], capture_output=True, text=True)
    print(o.stdout, flush=True)
    if o.returncode:
        raise RuntimeError(f"n4ne_gpu failed ({o.returncode}): {o.stderr[-3000:]}")
    v = values(o.stdout)
    res = dict(host=platform.node(), wall_s=round(time.time() - t, 1), log=o.stdout, stderr_tail=o.stderr[-20000:],
               values=v, equals_m4=v == M4_LHS)
    print("census total == M4 LHS:", v == M4_LHS)
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1) + "\n")
    return 0 if v == M4_LHS else 1


def row_map(pf, rg, entry_idx):
    """Parquet (row, numerator, coefficient, dial) of the given entry indices of shard rg (nonzero entries in order)."""
    from n4ne.fgraphs import COEFFICIENTS
    t = pf.read_row_group(rg, columns=["Dial", "Coefficients", "Numerators"]).to_pydict()
    want, out, e = sorted(set(int(i) for i in entry_idx)), {}, 0
    j = 0
    for r, (cs, ns) in enumerate(zip(t["Coefficients"], t["Numerators"])):
        if j == len(want):
            break
        for nm, c in zip(ns.split(";"), [COEFFICIENTS[c] for c in cs]):
            if c == 0:
                continue
            while j < len(want) and want[j] == e:
                out[e] = dict(row_group=rg, row=r, numerator=nm, coefficient=str(c), dial=t["Dial"][r])
                j += 1
            e += 1
    return out


def entry_index(pf, rg, row, numerator):
    from n4ne.fgraphs import COEFFICIENTS
    t = pf.read_row_group(rg, columns=["Coefficients", "Numerators"]).to_pydict()
    e = 0
    for r, (cs, ns) in enumerate(zip(t["Coefficients"], t["Numerators"])):
        for nm, c in zip(ns.split(";"), [COEFFICIENTS[c] for c in cs]):
            if c == 0:
                continue
            if r == row and nm == numerator:
                return e
            e += 1
    raise KeyError((rg, row, numerator))


def cmd_analyze(a):
    import pyarrow.parquet as pq
    from export_graphs import SRC
    work = Path(a.work)
    cdir = Path(a.census_dir or work / "census")
    pf = pq.ParquetFile(SRC.format(L=13))
    nrg = pf.metadata.num_row_groups
    sums = [0] * 4
    tot_e = tot_cyc = 0
    zero_cyc, zero_all, zero_some = {}, {}, {}
    zero_lanes = np.zeros(4, dtype=np.int64)         # vanishing values of the entries with a cycle, by lane
    hist = np.zeros(40, dtype=np.int64)              # entries by floor(log2(cycles)) + 1 (bin 0: no cycle)
    cmax, cmin = 0, None
    for rg in range(nrg):
        cyc = np.fromfile(cdir / f"rg{rg:03d}.bin.cyc", dtype="<u4")
        val = np.fromfile(cdir / f"rg{rg:03d}.bin.val", dtype="<u4").reshape(-1, 4)
        if len(val) != len(cyc):
            raise RuntimeError(f"rg {rg}: {len(cyc)} cycle counts, {len(val)} values")
        for l in range(4):
            sums[l] = (sums[l] + int(val[:, l].astype(np.uint64).sum())) % LANES[l][0]
        tot_e += len(cyc)
        tot_cyc += int(cyc.astype(np.uint64).sum())
        b = np.zeros(len(cyc), dtype=np.int64)
        nz = cyc > 0
        b[nz] = np.floor(np.log2(cyc[nz])).astype(np.int64) + 1
        hist += np.bincount(b, minlength=40)[:40]
        cmax = max(cmax, int(cyc.max()))
        cmin = int(cyc.min()) if cmin is None else min(cmin, int(cyc.min()))
        z = val == 0
        zero_lanes += z[nz].sum(0)
        for d, mask in ((zero_cyc, cyc == 0), (zero_all, nz & z.all(1)), (zero_some, nz & z.any(1))):
            idx = np.nonzero(mask)[0]
            if len(idx):
                d[rg] = idx
    def mapped(d, cap):
        out = []
        for rg, idx in d.items():
            m = row_map(pf, rg, idx[:cap])
            out += [dict(entry=int(i), **m[int(i)]) for i in idx[:cap]]
        return out
    zc = mapped(zero_cyc, 10 ** 6)
    res = dict(
        entries=tot_e, cycles_entry_sum=tot_cyc, evaluations=2 * N * tot_cyc,
        sums=sums, sums_equal_m4=sums == M4_LHS, evaluations_equal_m4=2 * N * tot_cyc == M4_EVALUATIONS,
        cycles_min=cmin, cycles_max=cmax,
        cycles_log2_histogram={("0" if i == 0 else f"[2^{i - 1}, 2^{i})"): int(h) for i, h in enumerate(hist) if h},
        entries_without_cycle=sum(len(v) for v in zero_cyc.values()),
        rows_without_cycle=len({(x["row_group"], x["row"]) for x in zc}),
        entries_without_cycle_list=zc[:2000],
        zero_values_by_lane=[int(x) for x in zero_lanes],
        entries_with_cycles_zero_all_lanes=sum(len(v) for v in zero_all.values()),
        entries_with_cycles_zero_all_lanes_list=mapped(zero_all, 2000),
        entries_with_cycles_zero_some_lane=sum(len(v) for v in zero_some.values()),
        entries_with_cycles_zero_some_lane_list=mapped(zero_some, 200),
    )
    for x in res["entries_with_cycles_zero_some_lane_list"]:          # the four values, in the order of LANES
        val = np.fromfile(cdir / f"rg{x['row_group']:03d}.bin.val", dtype="<u4").reshape(-1, 4)
        x["values"] = [int(v) for v in val[x["entry"]]]
    fe = entry_index(pf, FISHNET["row_group"], FISHNET["row"], FISHNET["numerator"])
    fc = int(np.fromfile(cdir / f"rg{FISHNET['row_group']:03d}.bin.cyc", dtype="<u4")[fe])
    fv = [int(x) for x in np.fromfile(cdir / f"rg{FISHNET['row_group']:03d}.bin.val", dtype="<u4").reshape(-1, 4)[fe]]
    res["fishnet"] = dict(entry=fe, cycles=fc, values=fv, cycles_ok=fc == FISHNET["cycles"], nonzero=all(fv))
    ok = res["sums_equal_m4"] and res["evaluations_equal_m4"] and fc == FISHNET["cycles"] and all(fv)
    res["checks_pass"] = ok
    for k in ("entries", "evaluations", "sums", "sums_equal_m4", "evaluations_equal_m4", "cycles_min", "cycles_max",
              "entries_without_cycle", "rows_without_cycle", "entries_with_cycles_zero_all_lanes",
              "entries_with_cycles_zero_some_lane", "zero_values_by_lane", "fishnet", "cycles_log2_histogram"):
        print(k, res[k], flush=True)
    print("M5 CENSUS CHECKS:", "PASS" if ok else "FAIL")
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1) + "\n")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["validate", "run", "analyze"])
    ap.add_argument("--work", default=str(ROOT / "work"))
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--census-dir", help="run/analyze: the per-entry outputs (default W/census)")
    ap.add_argument("--json")
    a = ap.parse_args()
    return dict(validate=cmd_validate, run=cmd_run, analyze=cmd_analyze)[a.part](a)


if __name__ == "__main__":
    sys.exit(main())
