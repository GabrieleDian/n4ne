"""Extraction of single tree amplitudes from the polygon limit of the four-point correlator (section 6 of the paper): n = 6, 7 without
symmetry assumptions, n = 8 in the cyclic ansatz, with a changed correlator coefficient as negative control."""
import os
import shutil
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
S = os.path.join(HERE, "..", "scripts", "heslop_tran")
P = "2147483647"


def run(cwd, script, *args):
    r = subprocess.run([sys.executable, os.path.join(S, script), *map(str, args)], cwd=cwd, text=True, capture_output=True,
                       env={**os.environ, "OMP_NUM_THREADS": "2"}, timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    return r.stdout


@pytest.mark.parametrize("n,rank", [(6, "rank 9 kernel"), (7, "rank 169 kernel")])
def test_unrestricted(tmp_path, n, rank):
    assert rank in run(tmp_path, "products.py", n, P, 4)
    run(tmp_path, "fit_amplitudes.py", n, P)
    out = run(tmp_path, "corr.py", n, P, 4)
    assert "correlator in the span of the products: True" in out
    assert "products of BCFW amplitudes: True" in out
    out = run(tmp_path, "global_solve.py", n, P)
    assert "1 solution(s)" in out and " 0 solution(s)" not in out and "True" in out and "False" not in out


def test_cyclic_eight(tmp_path):
    out = run(tmp_path, "cyc.py", 8, P, 4)
    assert "{1: 5, 2: 14, 3: 5} products 130" in out
    assert "rank of the products 130 of 130 ; correlator in their span: True" in out
    assert "5x5, rank 1 " in out and "14x14, rank 1 " in out
    out = run(tmp_path, "cyc_control.py", 8, P)
    assert "saved run: True" in out and out.count("still in the span: False") == 3 and "span: True" not in out


@pytest.mark.parametrize("n,free", [(6, 23), (7, 128)])
def test_one_loop(tmp_path, n, free):
    """The number of free coefficients of Heslop-Tran; a changed f-graph coefficient is rejected. (n = 8 is
    run_n8.sh: REPRODUCE.md.)"""
    run(tmp_path, "products.py", n, P, 4)
    run(tmp_path, "fit_amplitudes.py", n, P)
    run(tmp_path, "corr.py", n, P, 4)
    run(tmp_path, "global_solve.py", n, P)
    out = run(tmp_path, "oneloop.py", n, P, 2)
    assert f"no solution for: [] ; total free coefficients {free} ; expected {free}" in out
    bad = run(tmp_path, "oneloop.py", n, P, 2, "control=0")
    if n == 6:      # F^(3) is a single f-graph: twice the data has twice the solution, and only the infrared limit rejects it
        assert "[True, True, True, True, True, True]" in out and "[False, False, False, False, False, False]" in bad
    else:
        assert "no solution for: [(" in bad


def test_quadruple_cuts(tmp_path):
    """The stored one-loop L_2 at n = 8 against products of four trees, at one external point: 70 boxes, two solutions each."""
    for f in ("amplitudes8", "recovered8", "oneloop8"):
        shutil.copy(os.path.join(HERE, "..", "results", "heslop_tran", "coefficients", f"{f}_{P}.npz"), tmp_path)
    out = run(tmp_path, "cuts.py", P, 1)
    assert "ALL AGREE" in out and "L_2: boxes compared 70; mean over the two solutions agrees for 70, difference for 70" in out
    assert "difference for 65" in out and "agrees for 69" in out      # the two controls


@pytest.mark.parametrize("n,k,cells,supported", [(8, 2, 266, 178), (8, 3, 120, 56), (9, 2, 1554, 960), (9, 3, 2598, 960)])
def test_supported_cells(tmp_path, n, k, cells, supported):
    """The local test of kinematic support against the classification found by solving C z = 0 (n = 9: k = 2 and 3 are parity images)."""
    assert f"dimension {4 * k}: {cells}, supported {supported}," in run(tmp_path, "support.py", n, k, 4)


def test_four_mass_elements(tmp_path):
    """The invariants of the four-mass boxes at n = 10: C z = 0, cell of dimension 4k, residue +- 1 (asserted in the script), independent ones."""
    out = run(tmp_path, "fourmass10.py", "check", P, 1)
    assert [int(x.split()[-1]) for x in out.splitlines() if "independent odd ones" in x] == [1, 5, 1, 1, 2, 1, 1, 2, 1]
    assert {abs(int(w)) for x in out.splitlines() if x.startswith("    ") for w in x.split()[-2:]} == {1}


def test_two_free_points(tmp_path):
    """F^(n-2) with two free points at n = 6: crossing cuts against products of trees, the one-loop freedom, the two-loop leading singularities."""
    out = run(tmp_path, "twofree.py", 7, P, 1, 4)
    assert "crossing differs" not in out and "crossing agrees nonzero 1848" in out and "planar differs nonzero 112" in out
    run(tmp_path, "products.py", 6, P, 4)
    run(tmp_path, "fit_amplitudes.py", 6, P)
    run(tmp_path, "corr.py", 6, P, 4)
    run(tmp_path, "global_solve.py", 6, P)
    run(tmp_path, "oneloop.py", 6, P, 2)
    out = run(tmp_path, "fix_oneloop.py", 6, P, 40, 4)
    assert "False)" not in out and "O: pentagons rank 5 of 5, solvable True" in out and "all original equations: 17520 True" in out
    out = run(tmp_path, "fix_oneloop.py", 6, P, 4, 4, "compare")
    assert "k = 1 True 120" in out and "with O \n" not in out and ("with O +" in out) and not ("with O + " in out and "with O - " in out)
    out = run(tmp_path, "twoloop_ls.py", 6, P, 60, 4)
    assert "solvable: {('A', True): 12, ('B', True): 168}" in out
    assert "False)" in run(tmp_path, "fix_oneloop.py", 6, P, 40, 4, "control=0")      # seen by the crossing pairs only
    assert "('B', False)" in run(tmp_path, "twoloop_ls.py", 6, P, 60, 4, "control=1")


@pytest.mark.parametrize("n", [6, 7, 8])
def test_terms_with_two_free_points(tmp_path, n):
    """The generator used at n = 9 and 10 against the one of twofree.py."""
    run(tmp_path, "fix_large.py", "terms", n, 4)
    assert "the same as in twofree.py: True" in run(tmp_path, "fix_large.py", "check", n)
