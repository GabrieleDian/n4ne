"""n4ne.positroid: the permutations of the BCFW cells, and the vanishing criteria for products against the numerics."""
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from n4ne import positroid as pz  # noqa: E402
from product_positroids import LANES, lane_terms, zero_flags  # noqa: E402


@pytest.fixture(scope="module")
def n8():
    n = 8
    lanes = [lane_terms(n, p, s, 0) for p, s in LANES]
    perms = {(k, i): pz.perm_of_matrix(C.tolist(), n, LANES[0][0]) for k in lanes[0] for i, C in enumerate(lanes[0][k])}
    return n, lanes, perms


def test_cells(n8):
    """Every BCFW cell: same permutation in both lanes, dimension 4k, Oh's bases = the nonzero minors, and the
    interval-rank formula = the column ranks."""
    n, lanes, perms = n8
    p = LANES[0][0]
    for (k, i), f in perms.items():
        assert pz.perm_of_matrix(lanes[1][k][i].tolist(), n, LANES[1][0]) == f
        assert pz.k_of(f) == k and pz.cell_dim(f) == 4 * k
        C = lanes[0][k][i].tolist()
        assert pz.bases_of_perm(f) == pz.bases_of_matrix(C, n, p)
        for a in range(n):
            for L in range(1, n + 1):
                assert pz.interval_rank(f, a, L) == pz.column_rank(C, [(a + t) % n for t in range(L)], p)


def test_known_permutations():
    """The R-invariant [1 2 3 4 5] at n = 7 (0-based support 0..4, loops at 5, 6) and the top cell of Gr(3, 7)."""
    assert pz.cell_dim((1, 2, 3, 4, 7, 5, 6)) == 4
    assert pz.necklace((1, 2, 3, 4, 7, 5, 6))[0] == frozenset({0})
    top = tuple(a + 4 for a in range(7))
    assert pz.k_of(top) == 4 and pz.cell_dim(top) == 12 and len(pz.bases_of_perm(top)) == 35


def _pairs(n, lanes, perms, k1, k2):
    for i in range(len(lanes[0][k1])):
        flags = [zero_flags(lanes[li][k1][i], lanes[li][k2], p, np.random.default_rng(7 + li).integers(0, p, (n, k1 + k2)))
                 for li, (p, _) in enumerate(LANES)]
        assert (flags[0] == flags[1]).all()
        for j in range(len(lanes[0][k2])):
            yield perms[k1, i], perms[k2, j], bool(flags[0][j])


def test_top_sector_intervals(n8):
    """k1 + k2 = n - 4: zero iff an interval |I| <= n - 5 has nullity_s(I) + nullity_t(I) > |I|; with a shifted
    negative control that must disagree."""
    n, lanes, perms = n8
    seen = mismatch_control = 0
    for k1 in range(0, n - 3):
        k2 = n - 4 - k1
        pairs = list(_pairs(n, lanes, perms, k1, k2))
        for idx, (f, g, z) in enumerate(pairs):
            assert pz.vanishes_top(pz.interval_nullities(f), pz.interval_nullities(g)) == z, (f, g)
            g2 = pairs[(idx + 1) % len(pairs)][1]
            mismatch_control += pz.vanishes_top(pz.interval_nullities(f), pz.interval_nullities(g2)) != z
            seen += 1
    assert seen == 602 and mismatch_control > 0


def test_all_sectors_subsets(n8):
    """k1 + k2 <= n - 4: zero iff r_s(A) + r_t(A) < min(k, k + 4 + |A| - n) for some subset A."""
    n, lanes, perms = n8
    rt = {key: pz.rank_table(pz.bases_of_perm(f), n, key[0]) for key, f in perms.items()}
    inv = {f: key for key, f in perms.items()}
    zeros = 0
    for k1 in range(1, n - 4):
        for k2 in range(1, n - 3 - k1):
            for f, g, z in _pairs(n, lanes, perms, k1, k2):
                assert pz.vanishes_subsets(rt[inv[f]], rt[inv[g]], n, k1 + k2) == z, (f, g)
                zeros += z
    assert zeros > 0


def test_union_of_two_r_invariants():
    """n = 7, NMHV x NMHV (k = 2, not top): [1 2 3 4 5] [1 2 3 4 6] != 0, [1 2 3 4 5]^2 = 0; and the union of two
    rank-1 positroids with supports {0..4} and {0,1,2,3,5} is a rank-2 matroid."""
    n = 7
    f = (1, 2, 3, 4, 7, 5, 6)          # support 0..4
    g = (1, 2, 3, 5, 4, 7, 6)          # support 0, 1, 2, 3, 5
    assert pz.bases_of_perm(g) == {frozenset({x}) for x in (0, 1, 2, 3, 5)}
    rf = pz.rank_table(pz.bases_of_perm(f), n, 1)
    rg = pz.rank_table(pz.bases_of_perm(g), n, 1)
    assert pz.vanishes_subsets(rf, rf, n, 2)
    assert not pz.vanishes_subsets(rf, rg, n, 2)
    ru = pz.union_rank(rf, rg, n)
    assert ru[-1] == 2 and ru[(1 << 4) | (1 << 5)] == 2 and ru[(1 << 6)] == 0
