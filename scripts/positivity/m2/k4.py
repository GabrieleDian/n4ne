"""m=2, k=4, n=9: exponent of Omega along a line into the vertex (2,4,6,8); expected (k-1)(m-1)-1 = 2"""
import math, random, sys
from fractions import Fraction as F
from vert import inside
from gkx import omega
from ex import det
rng = random.Random(int(sys.argv[1])); k, n, I = 4, 9, (1, 3, 5, 7)
for t in range(9000):
    xs = sorted(rng.sample(range(1, 25), n)); Z = [[F(x)**j for j in range(k + 2)] for x in xs]
    c = [[rng.randint(-9, 9) for _ in I] for _ in range(k)]
    if det(c) == 0: continue
    if det(c) < 0: c[0] = [-a for a in c[0]]
    R = [[sum(F(a) * Z[i][j] for a, i in zip(q, I)) for j in range(k + 2)] for q in c]
    Y1 = [sum(F(rng.randint(-9, 9)) * Z[i][j] for i in range(n)) for j in range(k + 2)]
    for s in (1, -1):
        at = lambda u: [[s * a + u * b for a, b in zip(Y1, R[0])]] + R[1:]
        if inside(Z, at(0)) and inside(Z, at(10**12)):
            print("k=4 n=9 exponent %.6f" % math.log10(float(omega(Z, at(10**13)) / omega(Z, at(10**12)))))
