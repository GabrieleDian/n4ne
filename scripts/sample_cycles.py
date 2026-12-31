"""Estimate the number of Hamiltonian n-cycles of one loop order from a uniform random sample of parquet rows.

    python scripts/sample_cycles.py 13 --rows 40000 --seed 11 --threads 32 --json out.json

Each sampled row contributes all its nonzero (f-graph, numerator) entries. The total is the ratio estimator
(cycles per sampled entry) x (number of nonzero entries, --entries); the per-row estimator is reported too, but
the number of entries per row is heavy-tailed. Check: at loop 12, 40,000 rows give 4,856 cycles per entry, so
1.72 x 10^11 cycles in total, against the exact 1.761 x 10^11 of M3.
"""
import argparse
import json
import random
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from export_graphs import SRC, rows_to_graphs  # noqa: E402
from n4ne import native  # noqa: E402


def write_sample(L, rows, seed, path):
    """Write all nonzero entries of `rows` uniformly drawn parquet rows of loop L to the kernel's binary format;
    return the number of rows of the file."""
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(SRC.format(L=L))
    sizes = [pf.metadata.row_group(i).num_rows for i in range(pf.metadata.num_row_groups)]
    total_rows = sum(sizes)
    pick = sorted(random.Random(seed).sample(range(total_rows), rows))
    by_rg, off, j = {}, 0, 0
    for rg, s in enumerate(sizes):
        while j < len(pick) and pick[j] < off + s:
            by_rg.setdefault(rg, []).append(pick[j] - off)
            j += 1
        off += s
    g = []
    for rg, rr in by_rg.items():
        g += rows_to_graphs(pf.read_row_group(rg, columns=["Dial", "Coefficients", "Numerators"]).to_pydict(), rr)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    native.write_graphs(g, L + 4, path)
    return total_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("L", type=int)
    ap.add_argument("--rows", type=int, default=40000)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--entries", type=int, help="the number of nonzero entries of the loop order, if known")
    ap.add_argument("--work", default=str(ROOT / "work"))
    ap.add_argument("--json")
    a = ap.parse_args()
    gp = Path(a.work) / f"sample_L{a.L}_r{a.rows}_s{a.seed}.bin"
    total_rows = write_sample(a.L, a.rows, a.seed, gp)
    out = subprocess.run([str(native.BINARY), "count", str(a.L + 4), "2147483647", str(gp), str(a.threads)],
                         capture_output=True, text=True, check=True).stdout
    c = [int(x.split()[1]) for x in out.splitlines() if x.startswith("c ")]
    res = dict(loop=a.L, n=a.L + 4, rows_total=total_rows, rows_sampled=a.rows, seed=a.seed, entries_sampled=len(c),
               cycles_sampled=sum(c), cycles_per_entry=sum(c) / len(c), median=statistics.median(c), max=max(c),
               without_cycle=sum(1 for x in c if x == 0), per_row_estimate=sum(c) / a.rows * total_rows,
               count_log=out.splitlines()[0])
    if a.entries:
        res["entries"] = a.entries
        res["ratio_estimate"] = sum(c) / len(c) * a.entries
    print(json.dumps(res, indent=1))
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
