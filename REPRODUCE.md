# The calculations of the paper

Run from the root of the repository, after `make -C native cpu`. `N4_FGRAPHS` is described in the README. The jobs are those used
on DESY's Maxwell cluster: they write to `$N4NE_RUNS`, and expect the Python environment to be active and a directory `logs/`.

| section | calculation | entry point |
|---|---|---|
| 4 | checks against AmplituhedronLG, the one-loop identities | `pytest`; `scripts/export_amplituhedronlg.wl`; `scripts/oneloop_identity.py` |
| 4 | comparison with the package of arXiv:1303.4734 | `scripts/compare_loop_amplitudes.py`, `scripts/compare_loop_amplitudes.wl` |
| 4 | timings | `scripts/bench_generic.py`, `scripts/bench_correlator.py` |
| 5.1 | how many coefficients the square of the tree fixes | `scripts/ll_rank.py`, `scripts/ll_kernel.py` (`jobs/ll_rank.sh`) |
| 5.1 | the relations among f-graphs in four dimensions | `scripts/ll_dimension.py`, `scripts/ll_independent_4d.py` and their jobs, `scripts/ll_trivial_plantri.py` |
| 4 | the duality at tree level up to fifteen points | `scripts/ladder.py`, `scripts/native_ladder.py` (`jobs/ladder_native.sh`) |
| 5.2 | sixteen points | `scripts/m3_n16.py` (`jobs/m3_n16.sh`) |
| 5.2 | seventeen points | `scripts/m4_n17.py` (`jobs/m4_lhs.sh`, `jobs/m4_rhs.sh`), after `scripts/export_graphs.py` |
| 5.2 | the contribution of every f-graph, the two families | `scripts/m5_census.py`, `scripts/family_directions.py` and their jobs |
| 5.3 | the five-point correlator | `scripts/fivepoint_limits.py`, with the ancillary files of arXiv:2612.17527 |
| 6 | the extraction at eight points | `scripts/heslop_tran/run_n8.sh <prime> <processes> <directory>` |
| 6 | trees at nine points | `scripts/heslop_tran/cyc.py`, `cyc_control.py`, `cyc_compare.py`, `lin9.py` |
| 6 | one loop at nine points | `scripts/heslop_tran/oneloop9.py`, `cuts9.py`, `fix_large.py` |
| 6 | ten points | `scripts/heslop_tran/tree10.py`, `tree10rot.py`, `oneloop10.py`, `fourmass10.py`, `cuts10.py`, `fix_large.py` |
| 6 | two loops at eight points | `scripts/heslop_tran/fix_oneloop.py`, `twofree.py`, `twoloop_ls.py` |
| 7 | the counterexamples to complete monotonicity | `scripts/positivity/counterexample.py`, `growth.py` |
| 7 | the minima, the figure, the cost of the derivatives | `scripts/positivity/minimum.py`, `figure.py`, `gradient_cost.py` |

The usage of each script is in its docstring. The names of some scripts (M3, M4, M5) are those of the stages of the project.
