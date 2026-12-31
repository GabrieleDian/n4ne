# The calculations of the paper

Run from the root of the repository, after `make -C native cpu`. `N4_FGRAPHS` is described in the README. The jobs are those used
on DESY's Maxwell cluster: they write to `$N4NE_RUNS`, and expect the Python environment to be active and a directory `logs/`.

| section | calculation | entry point |
|---|---|---|
| 4 | checks against AmplituhedronLG, the one-loop identities | `pytest`; `scripts/export_amplituhedronlg.wl`; `scripts/oneloop_identity.py` |
| 4 | comparison with the package of arXiv:1303.4734 | `scripts/compare_loop_amplitudes.py`, `scripts/compare_loop_amplitudes.wl` |
| 4 | timings | `scripts/bench_generic.py`, `scripts/bench_correlator.py` |
| 5.1 | how many coefficients the square of the tree fixes | `scripts/ll_rank.py`, `scripts/ll_kernel.py` (`jobs/ll_rank.sh`) |
| 5.1 | the relations among f-graphs in four dimensions | `scripts/ll_dimension.py`, `scripts/ll_independent_4d.py` and their jobs, `scripts/ll_trivial_plantri.py`; see below |
| 4 | the duality at tree level up to fifteen points | `scripts/ladder.py`, `scripts/native_ladder.py` (`jobs/ladder_native.sh`) |
| 5.2 | sixteen points | `scripts/m3_n16.py` (`jobs/m3_n16.sh`) |
| 5.2 | seventeen points | `scripts/export_graphs.py`, then `scripts/m4_n17.py` (`jobs/m4_lhs.sh`, `jobs/m4_rhs.sh`); see below |
| 5.2 | the contribution of every f-graph, the two families | `scripts/m5_census.py`, `scripts/family_directions.py` and their jobs; see below |
| 5.3 | the five-point correlator | `scripts/fivepoint_limits.py`, with the ancillary files of arXiv:2612.17527 |
| 6 | the extraction at eight points | `scripts/heslop_tran/run_n8.sh <prime> <processes> <directory>` |
| 6 | trees at nine points | `scripts/heslop_tran/cyc.py`, `cyc_control.py`, `cyc_compare.py`, `lin9.py` |
| 6 | one loop at nine points | `scripts/heslop_tran/oneloop9.py`, `cuts9.py`, `fix_large.py` |
| 6 | ten points | see below |
| 6 | two loops at eight points | `scripts/heslop_tran/fix_oneloop.py`, `twofree.py`, `twoloop_ls.py` |
| C | the bounds on the number of invariants | `scripts/heslop_tran/support.py`, then `boundary.py`; at ten points `rank10.py` |
| 7 | the counterexamples to complete monotonicity | `scripts/positivity/counterexample.py`, `growth.py` |
| 7 | the minima (seeds 101 to 108 for the table) and the figure | `scripts/positivity/minimum.py`, `figure.py` |
| 7 | the derivatives: their cost, and the comparison with derivatives in rational arithmetic (exact ones, or central differences with a step of 2^-94) | `scripts/positivity/gradient_cost.py`; `survey.py`, `products.py` and `prodspur.py` in `scripts/positivity/gradient_stress/` |

The usage of each script is in its docstring. The names of some scripts (M3, M4, M5) are those of the stages of the project.

## Thirteen loops (section 5.2)

`scripts/export_graphs.py` needs the thirteen-loop file in the three-column format of the published data, with 98 row groups. The
released dataset has one f-graph per row instead, and cannot be used here. The three-column file is produced in the first step of
section 7 of `docs/REPRODUCE.md` in n4-sym-correlator-13-loops (`f_graph_13.parquet`, 5.0 GB, sha256
`e102bbe5898dcfba31761fff46869b3ba7cd5d1e8398fb9d14e0b384f8829b1b`), and goes to `$N4_FGRAPHS`. Then

    python scripts/export_graphs.py 13 --out $N4NE_RUNS/work/L13 --workers 16
    sbatch jobs/m4_rhs.sh; sbatch jobs/m4_lhs.sh
    python scripts/m4_n17.py verdict $N4NE_RUNS/<job of m4_rhs.sh>/m4_rhs.json $N4NE_RUNS/<job of m4_lhs.sh>/m4_lhs.json

`jobs/family_directions.sh` needs moreover `late.bin` and `family.npz` of the thirteen-loop run (sections 3 and 4 of the same document),
which it looks for in `$N4_L13_RUN` and `$N4_WORK/gr8k`.

## The relations in four dimensions (section 5.1, appendix D)

`jobs/ll_rank.sh` with L=9 comes first, and the other steps read its directory `work/L9`. That the 106 relations hold before the limit, and
the value -16, are the result of part D, about an hour for each prime on one node with 512 GB:

    PARTS=D PRIMES=2147483647 sbatch --export=ALL,L=9,RANKWORK=$N4NE_RUNS/<job>/work/L9 jobs/ll_independent_4d.sh
    PARTS=D PRIMES=2147483629 sbatch --export=ALL,L=9,RANKWORK=$N4NE_RUNS/<job>/work/L9 jobs/ll_independent_4d.sh

## Ten points (section 6)

In one directory, with S = `scripts/heslop_tran`, p a prime below 2^31 and equal to 3 mod 4, and N the number of processes:

    python S/support.py 10 3 N cells10_3.pkl          # the cells
    python S/glue.py N                                 # the invariants: glue10_3.pkl
    python S/rank10.py p 4200 N                        # their number (any number of points above 3,781)
    python S/tree10.py dims p N; python S/tree10.py fit p N save; python S/tree10.py bcfw p
    python S/tree10rot.py dims p N; python S/tree10rot.py fit p N       # cyclic only
    python S/relations10.py p                          # the four relations and the uniqueness
    python S/annihilator10.py p N 240                  # the same relations at new points
    python S/oneloop10.py basis p N; python S/oneloop10.py four p N; python S/oneloop10.py fit p N
    python S/fourmass10.py check p N; python S/cuts10.py p <points> N
    python S/fix_large.py terms 10 N; python S/fix_large.py fit 10 p <points> N; python S/fix_large.py compare 10 p <points> N

`annihilator10.py` reads the output of `tree10rot.py` at p = 2147483587. `fix_large.py terms` and `fit` must read the same file of
f-graphs, which is checked.
