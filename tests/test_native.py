"""The compiled kernel (native/n4ne) against the Python prototype, and its lane kernels against its scalar one."""
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from n4ne import native  # noqa: E402
from n4ne.field import GF, random_twistors  # noqa: E402
from n4ne.lightlike import duality_lhs, load_fgraphs  # noqa: E402
from n4ne.topsector import duality_rhs  # noqa: E402

LANE_PRIMES = [2147483647, 2147483629]


@pytest.fixture(scope="module", autouse=True)
def binary():
    r = subprocess.run(["make", "-C", str(ROOT / "native")], capture_output=True, text=True)
    if r.returncode or not native.BINARY.exists():
        pytest.skip("cannot build native/n4ne: " + r.stderr[-300:])


@pytest.mark.parametrize("n", [6, 7, 8, 9, 10])
def test_scalar_kernel_equals_python(n, tmp_path):
    fg = load_fgraphs(n - 4)
    gp = tmp_path / "g.bin"
    native.write_graphs(fg, n, gp)
    for p in (2**61 - 1, 2147483647):
        F = GF(p)
        zs = random_twistors(n, F, seed=5)
        zp = tmp_path / f"z{p}.txt"
        native.write_twistors(zs, zp)
        assert native.rhs(n, p, zp)[0] == duality_rhs(zs, F).v
        assert native.lhs(n, p, zp, gp)[0] == duality_lhs(zs, F, fg).v


def _lanes(mode, n, specs, gp):
    out = subprocess.run([str(native.BINARY), mode, str(n), "2147483647", *[f"{p}:{z}" for p, s, z in specs],
                          str(gp), "2"], capture_output=True, text=True, check=True).stdout
    return [int(line.split()[3]) for line in out.splitlines() if line.startswith("value")]


@pytest.mark.parametrize("n", [7, 9, 11])
def test_lane_kernels_equal_scalar(n, tmp_path):
    fg = load_fgraphs(n - 4)
    gp = tmp_path / "g.bin"
    native.write_graphs(fg, n, gp)
    specs = []
    for p in LANE_PRIMES:
        for seed in (1, 2):
            zp = tmp_path / f"z{p}_{seed}.txt"
            native.write_twistors(random_twistors(n, GF(p), seed=seed), zp)
            specs.append((p, seed, zp))
    scalar = [native.lhs(n, p, z, gp)[0] for p, s, z in specs]
    rhs = [native.rhs(n, p, z)[0] for p, s, z in specs]
    assert scalar == rhs
    assert _lanes("lhs4", n, specs, gp) == scalar
    assert _lanes("lhsdl", n, specs, gp) == scalar
    assert _lanes("lhsg", n, specs, gp) == scalar
    assert _lanes("lhsgcheck", n, specs, gp) == scalar     # also |Aut| per entry == the per-traversal count


def test_lane_kernel_negative_control(tmp_path):
    n = 9
    fg = load_fgraphs(n - 4)
    fg[0] = (fg[0][0], fg[0][1], fg[0][2] + 1, *fg[0][3:])
    gp = tmp_path / "g.bin"
    native.write_graphs(fg, n, gp)
    specs = []
    for p in LANE_PRIMES:
        for seed in (1, 2):
            zp = tmp_path / f"z{p}_{seed}.txt"
            native.write_twistors(random_twistors(n, GF(p), seed=seed), zp)
            specs.append((p, seed, zp))
    rhs = [native.rhs(n, p, z)[0] for p, s, z in specs]
    assert all(a != b for a, b in zip(_lanes("lhsdl", n, specs, gp), rhs))
    assert all(a != b for a, b in zip(_lanes("lhsg", n, specs, gp), rhs))


def test_lane_kernels_large_exponents(tmp_path):
    """A synthetic graph whose log sums E exceed 2^36 (many numerator factors), so the top power table needs more
    than 512 entries; at n = 17 the 13-loop data reach (17 + 2N)(p - 1) with N = 11."""
    from fractions import Fraction
    n = 9
    num = {(0, 4): 15, (1, 6): 15, (2, 7): 15}
    drop = set(num) | {(0, 2), (3, 5), (4, 8), (1, 3), (5, 7), (6, 8)}
    edges = [(u, w) for u in range(n) for w in range(u + 1, n) if (u, w) not in drop]
    gp = tmp_path / "g.bin"
    native.write_graphs([(edges, num, Fraction(3, 7))], n, gp)
    specs = []
    for p in LANE_PRIMES:
        for seed in (1, 2):
            zp = tmp_path / f"z{p}_{seed}.txt"
            native.write_twistors(random_twistors(n, GF(p), seed=seed), zp)
            specs.append((p, seed, zp))
    scalar = [native.lhs(n, p, z, gp)[0] for p, s, z in specs]
    assert _lanes("lhs4", n, specs, gp) == scalar
    assert _lanes("lhsdl", n, specs, gp) == scalar
    assert _lanes("lhsg", n, specs, gp) == scalar
