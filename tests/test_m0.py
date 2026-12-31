"""M0/M1 tests: the stacked on-shell diagrams against the f-graph light-like limit and against AmplituhedronLG."""
import sys
from fractions import Fraction
from itertools import combinations
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from n4ne import bosonised as bz  # noqa: E402
from n4ne.bcfw import amplitude, narayana, originals  # noqa: E402
from n4ne.field import GF, QQ, random_twistors  # noqa: E402
from n4ne.lightlike import duality_lhs, load_fgraphs, x2_table  # noqa: E402
from n4ne.linalg import det  # noqa: E402
from n4ne.topsector import amplitudes, duality_rhs  # noqa: E402

P1, P2 = 2**61 - 1, 2**31 - 1
EXPRS = dict(line.rstrip("\n").split("\t")
             for line in open(Path(__file__).parent / "data" / "amplituhedronlg_exprs.tsv"))


@pytest.mark.parametrize("n", [5, 6, 7, 8, 9])
def test_bcfw_counts_and_localisation(n):
    zs = random_twistors(n, QQ, seed=3)
    A = amplitudes(zs, QQ)
    assert [len(A[k]) for k in A] == [narayana(n, k) for k in A]
    for k, terms in A.items():
        for s, C in terms:
            assert len(C) == k
            for row in C:
                assert all(sum(row[i] * zs[i][a] for i in range(n)) == 0 for a in range(4))


def test_six_point_four_ways():
    """2106.09372 eq. (2.21) and 1803.11491 eq. (3.3) against both sides."""
    zs = random_twistors(6, QQ, seed=1)
    rhs = duality_rhs(zs, QQ)
    lhs = duality_lhs(zs, QQ, load_fgraphs(2))
    X = x2_table(zs, QQ)

    def x(a, b):
        return X[a - 1][b - 1]

    ht = (1 + x(1, 5) * x(2, 4) / (x(1, 4) * x(2, 5)) + x(2, 6) * x(3, 5) / (x(2, 5) * x(3, 6))
          + x(1, 3) * x(4, 6) / (x(1, 4) * x(3, 6)))

    def b(*ix):
        return det([zs[i - 1] for i in ix])

    dh = 2 * (b(1, 2, 4, 5) * b(2, 3, 6, 1) * b(3, 4, 5, 6) + b(2, 3, 5, 6) * b(3, 4, 1, 2) * b(4, 5, 6, 1)
              + b(3, 4, 6, 1) * b(4, 5, 2, 3) * b(5, 6, 1, 2)) / (b(1, 2, 4, 5) * b(2, 3, 5, 6) * b(3, 4, 6, 1))
    assert lhs == rhs == ht == 1 + dh / 2


def test_octahedron_cycles():
    st = []
    duality_lhs(random_twistors(6, QQ, seed=1), QQ, load_fgraphs(2), stats=st)
    assert st == [(16, 4)]          # 16 Hamiltonian cycles, 16 * 12 / |Aut| = 16 * 12 / 48 = 4 labelled terms


@pytest.mark.parametrize("n,field,seed", [(7, QQ, 1), (8, QQ, 2), (9, GF(P1), 1), (9, GF(P2), 2)])
def test_duality(n, field, seed):
    zs = random_twistors(n, field, seed=seed)
    assert duality_lhs(zs, field, load_fgraphs(n - 4)) == duality_rhs(zs, field)


@pytest.mark.parametrize("n", [6, 8])
def test_negative_controls(n):
    F = GF(P1)
    zs = random_twistors(n, F, seed=3)
    fg = load_fgraphs(n - 4)
    A = amplitudes(zs, F)
    lhs = duality_lhs(zs, F, fg)
    assert lhs == duality_rhs(zs, F, A)
    flipped = {k: list(v) for k, v in A.items()}
    s, C = flipped[1][0]
    flipped[1][0] = (-s, C)
    assert lhs != duality_rhs(zs, F, flipped)
    dropped = {k: list(v) for k, v in A.items()}
    dropped[1] = dropped[1][1:]
    assert lhs != duality_rhs(zs, F, dropped)
    for i in range(len(fg)):
        g = list(fg[i])
        g[2] = g[2] + Fraction(1, 8)
        assert duality_lhs(zs, F, fg[:i] + [tuple(g)] + fg[i + 1:]) != duality_rhs(zs, F, A)


def _ratios(name, terms, k, zs, F):
    out = set()
    for S in combinations(range(1, len(zs) + 1), k):
        th = bz.component(EXPRS[name], zs, S, F)
        ou = sum((s * det([[r[i - 1] for i in S] for r in C]) ** 4 for s, C in terms), F(0))
        if th == 0 and ou == 0:
            continue
        out.add("zero-mismatch" if th == 0 or ou == 0 else (ou / th).v)
    return out


@pytest.mark.parametrize("n", [5, 6, 7, 8])
def test_amplituhedronlg_components(n):
    """Every single-set component of NMHVR[n], NMHVmaximal[n], N2MHV7BCFW and NMHVSQ[n] (the star product) equals
    the stacked C* matrices', with ratio exactly 1."""
    F = GF(P1)
    for seed in (1, 2):
        zs = random_twistors(n, F, seed=seed)
        A = {k: amplitude(originals(zs, F), k, F) for k in range(0, n - 3)}
        checks = [(f"NMHVR{n}", A[1], 1), (f"NMHVmaximal{n}", A[n - 4], n - 4)]
        if n == 7:
            checks.append(("N2MHV7BCFW", A[2], 2))
        if n in (6, 7, 8):
            checks.append((f"NMHVSQ{n}", [(s1 * s2, c1 + c2) for s1, c1 in A[1] for s2, c2 in A[1]], 2))
        for name, terms, k in checks:
            assert _ratios(name, terms, k, zs, F) == {1}, name


def test_amplituhedronlg_negative_control():
    F = GF(P1)
    zs = random_twistors(7, F, seed=1)
    terms = amplitude(originals(zs, F), 2, F)
    s, C = terms[0]
    assert _ratios("N2MHV7BCFW", [(-s, C)] + terms[1:], 2, zs, F) != {1}


def test_parser_refuses_unknown_tokens():
    with pytest.raises(ValueError):
        bz.compile_expr("br[{1, 2, 3, 4}]^4/Sqrt[2]")
    src, brs = bz.compile_expr("(2*br[{1, 2, 3, 5}]^2*br[{1, 2, 3, 4, 5, 6}]^4)/(br[{1, 2, 3, 4}])^(-1)")
    assert brs == [(1, 2, 3, 5), (1, 2, 3, 4, 5, 6), (1, 2, 3, 4)]


@pytest.mark.slow
def test_duality_n10():
    for F in (GF(P1), GF(P2)):
        zs = random_twistors(10, F, seed=1)
        assert duality_lhs(zs, F, load_fgraphs(6)) == duality_rhs(zs, F)
