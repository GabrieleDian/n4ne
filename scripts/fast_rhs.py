"""(A^2)_{n,n-4} = (1/2) sum_k A_k A_{n-4-k} / A_{n-4} at one random point mod p, with the pairs vectorised (numpy):
the same value as n4ne.topsector.duality_rhs, faster for n <= 11."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from n4ne.field import GF, random_twistors  # noqa: E402
from n4ne.linalg import det  # noqa: E402
from n4ne.topsector import amplitudes  # noqa: E402
from product_positroids import batched_det  # noqa: E402


def sectors(n, seed, p):
    """[Q_0, ..., Q_floor((n-4)/2)] with Q_k = (A_k A_{n-4-k} + A_{n-4-k} A_k) / (2 A_{n-4}) (one term at the middle)."""
    F = GF(p)
    A = amplitudes(random_twistors(n, F, seed=seed), F)
    r = n - 4
    S = list(range(4, n))
    (s0, c0), = A[r]
    norm = (s0 * det([[x[i] for i in S] for x in c0]) ** 4).v
    out = []
    for k in range(0, r // 2 + 1):
        s1 = np.array([s.v for s, _ in A[k]], dtype=np.int64)
        s2 = np.array([s.v for s, _ in A[r - k]], dtype=np.int64)
        C1 = np.array([[[x.v for x in row] for row in c] for _, c in A[k]], dtype=np.int64).reshape(len(s1), k, n)[:, :, S]
        C2 = np.array([[[x.v for x in row] for row in c] for _, c in A[r - k]], dtype=np.int64).reshape(len(s2), r - k, n)[:, :, S]
        tot = 0
        for i in range(len(s1)):             # one sigma at a time keeps the memory at N2 matrices
            W = np.concatenate([np.repeat(C1[i:i + 1], len(s2), axis=0), C2], axis=1)
            d = batched_det(W, p)
            d4 = d * d % p
            d4 = d4 * d4 % p
            tot = (tot + int((s1[i] * s2 % p * d4 % p).sum() % p)) % p
        out.append(tot * (1 if 2 * k == r else 2) % p * pow(2 * norm % p, p - 2, p) % p)
    return out


def total_rhs(n, seed, p):
    return sum(sectors(n, seed, p)) % p
