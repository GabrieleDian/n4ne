"""The counterexample to complete monotonicity at K = 2 (scripts/positivity/counterexample.py) runs, and the K = 1 control is concave."""
import random
import subprocess
import sys
from fractions import Fraction as F
from pathlib import Path

HERE = Path(__file__).resolve().parents[1] / "scripts" / "positivity"
sys.path.insert(0, str(HERE))
import counterexample as ce


def test_counterexample():
    out = subprocess.run([sys.executable, str(HERE / "counterexample.py")], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert out.stdout.count("concavity") == 1 + len(ce.CASES)


def test_control_polytope():
    """K = 1: the volume of the dual polytope, for which the concavity is a theorem"""
    rng = random.Random(1)
    for _ in range(10):
        ts = sorted(rng.sample(range(1, 60), 7))
        Z = [[t ** a for a in range(5)] for t in ts]
        C, v = [[rng.randint(1, 20) for _ in ts]], [rng.randint(-9, 9) for _ in ts]
        assert ce.concavity(ce.three_points(7, 1, 0, Z, C, v)[0], 1) >= 0


def test_growth_towards_a_vertex_and_linear_face_limit():
    import growth
    Z, Y = growth.example_m2()
    w = [growth.omega(Z, Y(t)) for t in (2, 4, 10**3, 10**6)]
    assert all(growth.inside(Z, Y(t)) for t in (0, 2, 4, 10**3, 10**6)) and 0 < w[0] < w[1] < w[2] < w[3]
    lo, mid, hi = (growth.limit_m4(t, growth.F(1, 10**6)) for t in (growth.F(-1, 5), 0, growth.F(1, 5)))
    assert abs(lo - growth.F(3, 5)) < 1e-4 and abs(mid - 1) < 1e-4 and abs(hi - growth.F(7, 5)) < 1e-4 and mid**2 > lo * hi


def test_example_of_the_paper():
    """section 7: the segment lies in the amplituhedron and A_{7,2} is not log-convex on it"""
    from n4ne import over_Q, tree
    e, t0 = F(1, 100), F(1, 5)
    Z = [[int(i == j) for j in range(6)] for i in range(6)] + [[-1, 1, -1, 1, -1, 1]]
    Y = lambda t: [[1, 0, -e**2, -1, -3 * e**2, -2], [0, 1, e, 1 + t, 2 * e**2, 1]]
    assert ce.positive([list(c) for c in zip(*Z)]) and ce.positive(Y(-t0)) and ce.positive(Y(t0))
    a, b, c = (over_Q(lambda p: tree(Z, Y(t), p)) for t in (-t0, F(0), t0))
    assert min(a, b, c) > 0 and abs(float(b * b / (a * c)) - 1.156) < 1e-3
    u = (F(-1, 10**6), F(1, 10**7))                                      # Y(t) = C(t) Z with C(t) = (Y(t) - u Z_7 | u) positive
    for t in (-t0, t0):
        C = [[y - x * z for y, z in zip(r, Z[6])] + [x] for r, x in zip(Y(t), u)]
        assert ce.positive(C) and [[sum(c * z[a] for c, z in zip(r, Z)) for a in range(6)] for r in C] == Y(t)
