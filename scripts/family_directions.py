"""The 17-point light-like limit of the kernel directions of the two 13-loop free families (correlator paper, sec. 5).

At 13 loops the 13 -> 12 rules leave two families of f-graphs, each a line x = x0 + s v (section 5 of that
paper; docs/REPRODUCE.md, section 4, of n4-sym-correlator-13-loops); local 14 -> 13 cusp equations fix s. M4 compares the light-like
limit of the completed vector with the amplitude side. A change of a family's s by ds changes M4's LHS by
ds * S, S = sum_u v_u L_u over ALL members u (including the 30,144 large-family members whose final coefficient is 0,
which are not in the parquet and so not in M5's census). So M4 tests s iff S != 0. This script computes S per family
in M4's four lanes.

    python scripts/family_directions.py extract --late <copy of late.bin> --family <family.npz> --work W --procs P
    python scripts/family_directions.py run --work W --threads T --json out.json

extract (no network, read-only on its inputs):
  - late.bin (GR-11's injection file, PLINJ001): one 192-byte record + int32 V = 2^16 v per member; its sha256 is
    checked against GR-11's record (prefix e2efe900);
  - every record decoded with production's decoders (harness/residue.py) and its production digest recomputed,
    cert_digest(graph_key(fg)[0]); each member of family.npz must appear exactly once;
  - V must equal 2^16 (x0 + s n) for every member, with s = -1/2 (large) and -7/4 (small) (GR-10 / GR-10b);
  - writes W/fam_large_nz.bin, W/fam_large_zero.bin, W/fam_small.bin (coefficient = the kernel component v_u = n_u),
    and W/fishnet_G.bin (the control: the fishnet entry of the parquet with its coefficient 3).
run: `n4ne lhsg` on each file at M4's points (the twistor files of M4's work dir), 4 lanes.

PRE-REGISTERED (frozen with this script): the control file's lane values equal M5's census values of the fishnet
entry, 1837028849, 1285215996, 609699203, 655719357; the negative control (the same entry at coefficient 4) differs
from them in every lane. The S values are the result (a number, with no expectation); M4 tests a
family's s iff its S is nonzero in some lane.
"""
import argparse
import hashlib
import json
import mmap
import os
import platform
import struct
import subprocess
import sys
import time
from collections import Counter
from fractions import Fraction
from multiprocessing import get_context
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BR = Path(os.environ.get("N4_CORRELATOR_REPO", ROOT.parent / "n4-sym-correlator-13-loops"))
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(BR / "src"), str(BR / "scripts"),
                str(BR / "harness")]

from n4ne import native  # noqa: E402

N = 17
LANES = [(2147483647, 1), (2147483647, 2), (2147483629, 1), (2147483629, 2)]
M4_WORK = Path(os.environ.get("N4NE_RUNS", ROOT / "runs")) / "work"
REC, ENTRY = 192, 196
N_MEMBERS = 1_238_225
LATE_SHA_PREFIX = "e2efe900"
S_FAMILY = {0: Fraction(-1, 2), 1: Fraction(-7, 4)}          # 0 = large, 1 = small
FISHNET = dict(row_group=11, row=22413, numerator="no,q,p", coefficient=Fraction(3))
FISHNET_CENSUS = [1837028849, 1285215996, 609699203, 655719357]
t0 = time.time()


def log(s):
    print(f"[{time.time() - t0:8.1f}s] {s}", flush=True)


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def _decode(task):
    path, lo, hi = task
    from bootstrap_rules.canonical import cert_digest
    from bootstrap_rules.symmetry import graph_key
    from residue import nonmap_fg, rec_to_fg
    out = []
    with open(path, "rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        for i in range(lo, hi):
            r = bytes(mm[16 + i * ENTRY:16 + i * ENTRY + REC])          # bytes, never a numpy slice
            V = struct.unpack_from("<i", mm, 16 + i * ENTRY + REC)[0]
            fg = nonmap_fg(r) if r[0] == 0 and r[1] == 0xFE else rec_to_fg(r)
            d = cert_digest(graph_key(fg)[0])
            edges = [(a - 1, b - 1) for (a, b), m in sorted(fg.adj.items()) if m > 0 for _ in range(m)]
            num = {(a - 1, b - 1): -m for (a, b), m in sorted(fg.adj.items()) if m < 0}
            out.append((d, V, fg.n, edges, num))
        mm.close()
    return lo, out


def cmd_extract(a):
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    res = dict(host=platform.node(), late=a.late, family=a.family)
    sha = sha256_file(a.late)
    res["late_sha256"] = sha
    if not sha.startswith(LATE_SHA_PREFIX):
        raise SystemExit(f"refusal: late.bin sha256 {sha} is not GR-11's ({LATE_SHA_PREFIX}...)")
    with open(a.late, "rb") as f:
        head = f.read(16)
    if head[:8] != b"PLINJ001":
        raise SystemExit("refusal: not PLINJ001")
    n = struct.unpack("<q", head[8:16])[0]
    if n != N_MEMBERS or os.path.getsize(a.late) != 16 + n * ENTRY:
        raise SystemExit(f"refusal: {n} entries / {os.path.getsize(a.late)} bytes")
    with np.load(a.family) as zf:                                        # load every array once (NpzFile re-reads
        z = {k: zf[k] for k in zf.files}                                   # an array on every access)
    res["family_sha256"] = sha256_file(a.family)
    dig = [bytes(x) for x in z["digest"]]                                 # bytes: never numpy S16 (trailing NULs)
    idx = {d: i for i, d in enumerate(dig)}
    if len(idx) != n:
        raise SystemExit("refusal: family.npz digests not distinct or wrong count")
    if os.environ.get("BOOTSTRAP_RULES_ENGINE") != "nauty":
        raise SystemExit("refusal: production digests need BOOTSTRAP_RULES_ENGINE=nauty")
    _, head_out = _decode((a.late, 0, min(n, 200)))                       # fail fast: the first records' digests
    miss = sum(1 for d, *_ in head_out if bytes(d) not in idx)
    if miss:
        raise SystemExit(f"refusal: {miss} of the first {len(head_out)} records' digests are not in family.npz")
    log(f"late.bin {n:,} entries, sha256 {sha}; the first {len(head_out)} digests found; decoding with {a.procs} processes")
    step = (n + 4 * a.procs - 1) // (4 * a.procs)
    tasks = [(a.late, lo, min(n, lo + step)) for lo in range(0, n, step)]
    member = [None] * n
    seen = Counter()
    with get_context("fork").Pool(a.procs) as pool:
        for lo, out in pool.imap_unordered(_decode, tasks):
            for d, V, nv, edges, num in out:
                if nv != N:
                    raise SystemExit(f"refusal: a record with {nv} vertices")
                j = idx.get(bytes(d))
                if j is None:
                    raise SystemExit(f"refusal: digest {bytes(d).hex()} not in family.npz")
                seen[j] += 1
                member[j] = (V, edges, num)
    if len(seen) != n or max(seen.values()) != 1:
        raise SystemExit("refusal: the records do not cover family.npz exactly once")
    log("every member found exactly once; checking V = 2^16 (x0 + s n)")
    files = {"large_nz": [], "large_zero": [], "small": []}
    vals = Counter()
    for j in range(n):
        V, edges, num = member[j]
        f = int(z["fam"][j])
        x = Fraction(int(z["x0n"][j]), int(z["x0d"][j])) + S_FAMILY[f] * Fraction(int(z["nn"][j]), int(z["nd"][j]))
        if x * 65536 != V:
            raise SystemExit(f"refusal: member {j}: V {V} != 2^16 * {x}")
        v = Fraction(int(z["nn"][j]), int(z["nd"][j]))
        if v == 0:
            raise SystemExit(f"refusal: member {j} has v = 0")
        key = "small" if f == 1 else ("large_zero" if x == 0 else "large_nz")
        files[key].append((edges, num, v))
        vals[(key, str(v))] += 1
    res["counts"] = {k: len(v) for k, v in files.items()}
    res["v_histogram"] = {f"{k}:{v}": c for (k, v), c in sorted(vals.items())}
    for k, g in files.items():
        native.write_graphs(g, N, work / f"fam_{k}.bin")
    # the control: the fishnet entry of the 13-loop parquet, as M5 wrote it
    import pyarrow.parquet as pq
    from export_graphs import rows_to_graphs, SRC
    t = pq.ParquetFile(SRC.format(L=13)).read_row_group(FISHNET["row_group"],
                                                         columns=["Dial", "Coefficients", "Numerators"]).to_pydict()
    fg = rows_to_graphs(t, [FISHNET["row"]])
    k = t["Numerators"][FISHNET["row"]].split(";").index(FISHNET["numerator"])
    if fg[k][2] != FISHNET["coefficient"]:
        raise SystemExit("refusal: the fishnet entry's coefficient")
    native.write_graphs([fg[k]], N, work / "fishnet_G.bin")
    native.write_graphs([(fg[k][0], fg[k][1], Fraction(4))], N, work / "fishnet_G4.bin")
    res["extract_s"] = round(time.time() - t0, 1)
    (work / "extract.json").write_text(json.dumps(res, indent=1) + "\n")
    log(f"extract done: {res['counts']}")
    return 0


def lanes(threads, path):
    lane_args = []
    for p, s in LANES:
        zp = M4_WORK / f"twistors_n{N}_p{p}_s{s}.txt"
        if not zp.exists():
            raise SystemExit(f"refusal: M4's twistor file {zp} is missing")
        lane_args.append(f"{p}:{zp}")
    cmd = [str(native.BINARY), "lhsg", str(N), "2147483647", *lane_args, str(path), str(threads)]
    t = time.time()
    o = subprocess.run(cmd, capture_output=True, text=True)
    if o.returncode:
        raise RuntimeError(f"lhsg failed ({o.returncode}): {o.stderr[-3000:]}")
    vals = [int(x.split()[3]) for x in o.stdout.splitlines() if x.startswith("value")]
    return vals, [x for x in o.stdout.splitlines() if not x.startswith("value")][-6:], round(time.time() - t, 1)


def cmd_run(a):
    work = Path(a.work)
    res = dict(host=platform.node(), lanes=LANES, twistors=str(M4_WORK), extract=json.loads((work / "extract.json").read_text()))
    ok = True
    vals, tail, wall = lanes(a.threads, work / "fishnet_G.bin")
    ctl = vals == FISHNET_CENSUS
    ok &= ctl
    res["control_fishnet"] = dict(values=vals, expected=FISHNET_CENSUS, equal=ctl, wall_s=wall)
    log(f"control (fishnet G, c = 3): {vals} {'== M5' if ctl else '!= M5 ' + str(FISHNET_CENSUS)}")
    neg, _, _ = lanes(a.threads, work / "fishnet_G4.bin")                # negative control: c = 4 must differ
    nctl = all(x != y for x, y in zip(neg, FISHNET_CENSUS))
    ok &= nctl
    res["negative_control_fishnet_c4"] = dict(values=neg, all_lanes_differ=nctl)
    log(f"negative control (fishnet G at c = 4): {neg} {'differs in every lane' if nctl else 'DOES NOT DIFFER'}")
    S = {}
    for k in ("large_nz", "large_zero", "small"):
        vals, tail, wall = lanes(a.threads, work / f"fam_{k}.bin")
        S[k] = vals
        res[k] = dict(values=vals, stats=tail, wall_s=wall)
        log(f"{k}: sum v L = {vals} ({wall} s)")
    large = [(x + y) % p for x, y, (p, _) in zip(S["large_nz"], S["large_zero"], LANES)]
    res["S_large"] = large
    res["S_small"] = S["small"]
    res["S_large_nonzero_lanes"] = sum(1 for x in large if x)
    res["S_small_nonzero_lanes"] = sum(1 for x in S["small"] if x)
    res["control_pass"] = ok
    print(f"S_large = {large}  S_small = {S['small']}")
    print("FAMILY DIRECTIONS:", "control PASS" if ok else "control FAIL",
          f"| large nonzero in {res['S_large_nonzero_lanes']}/4 lanes, small in {res['S_small_nonzero_lanes']}/4")
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1) + "\n")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("--late", required=True)
    e.add_argument("--family", required=True)
    e.add_argument("--work", required=True)
    e.add_argument("--procs", type=int, default=8)
    r = sub.add_parser("run")
    r.add_argument("--work", required=True)
    r.add_argument("--threads", type=int, default=8)
    r.add_argument("--json")
    a = ap.parse_args()
    return cmd_extract(a) if a.cmd == "extract" else cmd_run(a)


if __name__ == "__main__":
    sys.exit(main())
