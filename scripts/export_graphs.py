"""Export the nonzero f-graphs of one loop order to the kernel's binary format, one shard per parquet row group.

    python scripts/export_graphs.py 12 --out work/L12 --workers 16
    python scripts/export_graphs.py 12 --out work/L12_row6 --only-row 6 --coefficient 1

Shards are written as <out>/rg<k>.bin (tmp then rename), so an interrupted export resumes by skipping finished
shards. <out>/SOURCE holds the sha256 of the input file: a directory with the shards of another input is refused. --only-row exports a single published row (its nonzero numerators), optionally with every coefficient
replaced, for the linear decomposition of a coefficient change.
"""
import argparse
import hashlib
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

SRC = str(Path(os.environ.get("N4_FGRAPHS", ROOT / "data" / "f_graphs")) / "f_graph_{L}.parquet")   # README, "Data"


def rows_to_graphs(t, rows=None, coefficient=None):
    from n4ne.fgraphs import COEFFICIENTS, parse_dial, parse_numerator
    out = []
    idx = range(len(t["Dial"])) if rows is None else rows
    for i in idx:
        dial, cs, ns = t["Dial"][i], t["Coefficients"][i], t["Numerators"][i]
        coeffs = [COEFFICIENTS[c] for c in cs]
        nums = ns.split(";")
        if len(nums) != len(coeffs):
            raise ValueError(f"row {i}: {len(nums)} numerators, {len(coeffs)} coefficients")
        edges = None
        for nm, c in zip(nums, coeffs):
            if c == 0:
                continue
            if edges is None:
                edges = parse_dial(dial)
            num = parse_numerator(nm)
            out.append((edges, num, Fraction(coefficient) if coefficient is not None else Fraction(c)))
    return out


def source_sha256(L):
    h = hashlib.sha256()
    with open(SRC.format(L=L), "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def check_source(out, L):
    """Refuse shards that were not made from the present input file."""
    f = Path(out) / "SOURCE"
    if not f.exists() or f.read_text().strip() != source_sha256(L):
        raise SystemExit(f"{out}: its shards were not exported from {SRC.format(L=L)} as it is now; export to an empty directory")


def export_rg(args):
    L, rg, out = args
    import pyarrow.parquet as pq
    from n4ne.native import write_graphs
    dst = Path(out) / f"rg{rg:03d}.bin"
    if dst.exists():
        return rg, -1
    t = pq.ParquetFile(SRC.format(L=L)).read_row_group(rg, columns=["Dial", "Coefficients", "Numerators"]).to_pydict()
    g = rows_to_graphs(t)
    tmp = str(dst) + f".tmp{os.getpid()}"
    write_graphs(g, L + 4, tmp)
    os.rename(tmp, dst)
    return rg, len(g)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("L", type=int)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--only-row", type=int)
    ap.add_argument("--coefficient")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(SRC.format(L=a.L))
    if a.only_row is not None:
        from n4ne.native import write_graphs
        rg, off = 0, a.only_row
        while off >= pf.metadata.row_group(rg).num_rows:
            off -= pf.metadata.row_group(rg).num_rows
            rg += 1
        t = pf.read_row_group(rg, columns=["Dial", "Coefficients", "Numerators"]).to_pydict()
        print("row", a.only_row, t["Dial"][off], t["Coefficients"][off], repr(t["Numerators"][off]))
        g = rows_to_graphs(t, [off], a.coefficient)
        write_graphs(g, a.L + 4, out / "row.bin")
        print("graphs", len(g))
        return 0
    if not list(out.glob("rg*.bin")) and not (out / "SOURCE").exists():
        tmp = out / f".SOURCE.{os.uname().nodename}.{os.getpid()}"
        tmp.write_text(source_sha256(a.L) + "\n")
        try:
            os.link(tmp, out / "SOURCE")                 # the first of several exporters; the others compare below
        except FileExistsError:
            pass
        tmp.unlink()
    check_source(out, a.L)
    jobs = [(a.L, rg, str(out)) for rg in range(pf.metadata.num_row_groups)]
    total = 0
    with ProcessPoolExecutor(a.workers) as ex:
        for rg, cnt in ex.map(export_rg, jobs):
            total += max(cnt, 0)
            print(f"rg {rg}: {'skipped (exists)' if cnt < 0 else cnt}", flush=True)
    check_source(out, a.L)                               # the input did not change meanwhile
    print("graphs written", total)
    return 0


if __name__ == "__main__":
    sys.exit(main())
