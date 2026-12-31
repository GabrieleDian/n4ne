"""When does the product of two localised on-shell diagrams vanish, and what is the dimension of the stacked region?

For every pair (sigma, tau) of BCFW terms, sigma from A_{n,k1} and tau from A_{n,k2} (tau optionally from the
recursion with the twistors rotated by `rot`, which gives other cells), this compares the numerics with predictions
made from the two decorated permutations alone (n4ne.positroid).

- **Zero, numerically:** the stack [C*_sigma; C*_tau] (same kinematic point) has rank < k = k1 + k2, tested as
  det([C*_sigma; C*_tau] R) == 0 for a random n x k matrix R, in every lane (lane = prime, kinematic seed). The
  lanes must agree.
- **Zero, predicted:** in the top sector, from the interval nullities (vanishes_top); in any sector, from the rank
  tables (vanishes_subsets).
- **Negative controls** (each must produce mismatches): the prediction for tau taken from the NEXT term of the same
  k2 ("shifted"), and the top-sector criterion restricted to intervals with |I| <= n - 6 ("weakened").
- **--dims:** the dimension of the stacked region, as the rank of the Jacobian of (C, D) -> rowspan [C; D] at
  independent generic points of the two cells (forward-mode derivatives through the BCFW recursion), against the
  positroid envelope of the matroid union M_sigma v M_tau computed from the permutations (Edmonds).

    python scripts/product_positroids.py 9 --rots 0,4 --sectors all --dims --json out.json
"""
import argparse
import json
import platform
import random
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from n4ne import positroid as pz  # noqa: E402
from n4ne.bcfw import Tw, amplitude, originals  # noqa: E402
from n4ne.field import GF, random_twistors  # noqa: E402

LANES = [(2**31 - 1, 1), (2**31 - 19, 2)]    # (prime, kinematic seed); p < 2^31 so products fit in int64


# ------------------------------------------------------------------------------------------------------ numerics

def lane_terms(n, p, seed, rot):
    """{k: [C as an int64 array k x n]} for the BCFW recursion on the twistors rotated by rot (columns keep their
    original labels)."""
    F = GF(p)
    tw = originals(random_twistors(n, F, seed=seed), F)
    tw = tw[rot:] + tw[:rot]
    return {k: [np.array([[x.v for x in r] for r in c], dtype=np.int64).reshape(len(c), n)
                for _, c in amplitude(tw, k, F)] for k in range(0, n - 3)}


def _inv(x, p):
    """Elementwise inverse mod p of an int64 array (nonzero entries), by square-and-multiply."""
    r = np.ones_like(x)
    b, e = x % p, p - 2
    while e:
        if e & 1:
            r = r * b % p
        b = b * b % p
        e >>= 1
    return r


def batched_det(M, p):
    """det mod p of each matrix in the stack M (N x m x m, entries in [0, p))."""
    M = M.copy() % p
    N, m, _ = M.shape
    det = np.ones(N, dtype=np.int64)
    idx = np.arange(N)
    for c in range(m):
        nz = M[:, c:, c] != 0
        has = nz.any(axis=1)
        piv = nz.argmax(axis=1) + c
        det[~has] = 0
        swap = piv != c
        rc, rp = M[idx, c].copy(), M[idx, piv].copy()
        M[idx, c], M[idx, piv] = rp, rc
        det[swap] = (p - det[swap]) % p
        pv = M[:, c, c].copy()
        pv[pv == 0] = 1
        det = det * pv % p
        f = M[:, c + 1:, c] * _inv(pv, p)[:, None] % p
        M[:, c + 1:, :] = (M[:, c + 1:, :] - f[:, :, None] * M[:, c, None, :] % p) % p
    return det


def zero_flags(Cs, Ds, p, R):
    """For one sigma (C, k1 x n) against all tau (Ds, list of k2 x n): rank([C; D]) < k, via det([C; D] R)."""
    C = Cs
    if not Ds:
        return np.zeros(0, dtype=bool)
    W = np.stack([np.vstack([C, D]) for D in Ds])                     # N x k x n
    return batched_det(matmul_mod(W, R, p), p) == 0


def matmul_mod(W, R, p):
    """W @ R mod p for int64 entries in [0, p), p < 2^31, n <= 2^15 terms: R is split in 16-bit halves so that no
    partial sum overflows."""
    lo, hi = R & 0xFFFF, R >> 16
    return ((W @ hi) % p * 65536 + (W @ lo) % p) % p


# ------------------------------------------------------------------------------------------ dual numbers (dims)

class Dual:
    """a + g . eps over Z/p with eps_i eps_j = 0: forward-mode derivatives through the BCFW recursion."""
    __slots__ = ("a", "g", "p")

    def __init__(self, a, g, p):
        self.p = p
        self.a = int(a) % p
        self.g = g % p

    def _c(self, o):
        return o if isinstance(o, Dual) else Dual(int(o), np.zeros(len(self.g), dtype=np.int64), self.p)

    def __add__(self, o):
        o = self._c(o)
        return Dual(self.a + o.a, self.g + o.g, self.p)
    __radd__ = __add__

    def __sub__(self, o):
        o = self._c(o)
        return Dual(self.a - o.a, self.g - o.g, self.p)

    def __rsub__(self, o):
        return self._c(o) - self

    def __mul__(self, o):
        o = self._c(o)
        return Dual(self.a * o.a, (self.g * o.a % self.p + o.g * self.a % self.p), self.p)
    __rmul__ = __mul__

    def __neg__(self):
        return Dual(-self.a, -self.g, self.p)

    def inv(self):
        if self.a == 0:
            raise ZeroDivisionError("dual pivot with zero value")
        ia = pow(self.a, self.p - 2, self.p)
        return Dual(ia, -self.g * (ia * ia % self.p), self.p)

    def __truediv__(self, o):
        return self * self._c(o).inv()

    def __rtruediv__(self, o):
        return self._c(o) * self.inv()

    def __eq__(self, o):
        o = self._c(o)
        return self.a == o.a and not ((self.g - o.g) % self.p).any()

    def __ne__(self, o):
        return not self == o
    __hash__ = None


def dual_terms(n, p, seed, rot):
    """{k: [(C, dC)]}: C (k x n) at a random point and its derivatives dC (4n x k x n) along every z_i^a."""
    rng = random.Random(seed)
    m = 4 * n
    zs = []
    for i in range(n):
        row = []
        for a in range(4):
            g = np.zeros(m, dtype=np.int64)
            g[4 * i + a] = 1
            row.append(Dual(rng.randrange(p), g, p))
        zs.append(row)

    def F(x):
        return Dual(int(x), np.zeros(m, dtype=np.int64), p)
    F.p = p
    one, zero = F(1), F(0)
    tw = [Tw([one if i == j else zero for j in range(n)], list(zs[i])) for i in range(n)]
    tw = tw[rot:] + tw[:rot]
    out = {}
    for k in range(0, n - 3):
        lst = []
        for _, c in amplitude(tw, k, F):
            C = np.array([[x.a for x in r] for r in c], dtype=np.int64).reshape(len(c), n)
            dC = (np.array([[x.g for x in r] for r in c], dtype=np.int64).reshape(len(c), n, m).transpose(2, 0, 1)
                  if c else np.zeros((m, 0, n), dtype=np.int64))
            lst.append((C, dC))
        out[k] = lst
    return out


def _solve_left(A, B, p):
    k = A.shape[0]
    M = np.hstack([A % p, B % p]).astype(object)
    for c in range(k):
        piv = next(i for i in range(c, k) if M[i, c] % p)
        M[[c, piv]] = M[[piv, c]]
        M[c] = M[c] * pow(int(M[c, c]), p - 2, p) % p
        for i in range(k):
            if i != c and M[i, c] % p:
                M[i] = (M[i] - M[i, c] * M[c]) % p
    return M[:, k:]


def _rank_obj(V, p):
    return pz._rank([[int(x) for x in row] for row in V], p) if len(V) else 0


def stacked_dim(C, dC, D, dD, p):
    """rank of the Jacobian of (C, D) -> rowspan [C; D] in Gr(k, n), in the chart of a pivot set J."""
    W = np.vstack([C, D]).astype(object)
    k, n = W.shape
    J = []
    for c in range(n):
        if pz._rank([[int(W[a, i]) for a in range(k)] for i in J + [c]], p) == len(J) + 1:
            J.append(c)
        if len(J) == k:
            break
    if len(J) < k:
        return None
    nonJ = [c for c in range(n) if c not in J]
    WJ = W[:, J]
    Wt = _solve_left(WJ, W, p)
    vecs = []
    zC, zD = np.zeros_like(C).astype(object), np.zeros_like(D).astype(object)
    dWs = [np.vstack([dC[t].astype(object), zD]) for t in range(dC.shape[0])] + \
          [np.vstack([zC, dD[t].astype(object)]) for t in range(dD.shape[0])]
    for dW in dWs:
        T = (dW - dW[:, J].dot(Wt)) % p
        vecs.append(list(_solve_left(WJ, T, p)[:, nonJ].reshape(-1)))
    return _rank_obj(vecs, p)


# ------------------------------------------------------------------------------------------------------ the run

def provenance():
    def git(*a):
        return subprocess.run(["git", "-C", str(ROOT)] + list(a), capture_output=True, text=True).stdout.strip()
    return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain", "--", "src", "scripts")),
            "host": platform.node(), "start": time.strftime("%Y-%m-%dT%H:%M:%S%z")}


def run(n, rots, sectors, dims, subsets_max_n):
    t0 = time.time()
    rec = {"n": n, "lanes": [list(x) for x in LANES], "rots": {}}
    base = [lane_terms(n, p, s, 0) for p, s in LANES]
    perms0 = {(k, i): pz.perm_of_matrix(C.tolist(), n, LANES[0][0]) for k in base[0] for i, C in enumerate(base[0][k])}
    for li, (p, _) in enumerate(LANES[1:], 1):
        assert all(pz.perm_of_matrix(base[li][k][i].tolist(), n, p) == f for (k, i), f in perms0.items()), \
            "the permutations depend on the lane: a non-generic point"
    cell_ok = all(pz.cell_dim(f) == 4 * k for (k, i), f in perms0.items())
    oh_ok = None
    if n <= 9:
        oh_ok = all(pz.bases_of_perm(f) == pz.bases_of_matrix(base[0][k][i].tolist(), n, LANES[0][0])
                    for (k, i), f in perms0.items())
    rec["cells"] = {"terms": len(perms0), "distinct_perms": len(set(perms0.values())),
                    "cell_dim_is_4k": cell_ok, "oh_bases_equal_numeric_bases": oh_ok}
    rng = np.random.default_rng(12345)
    use_subsets = n <= subsets_max_n
    for rot in rots:
        fam = base if rot == 0 else [lane_terms(n, p, s, rot) for p, s in LANES]
        pt = {(k, i): pz.perm_of_matrix(C.tolist(), n, LANES[0][0]) for k in fam[0] for i, C in enumerate(fam[0][k])}
        Na = {key: np.array(pz.interval_nullities(f)) for key, f in perms0.items()}
        Nb = {key: np.array(pz.interval_nullities(f)) for key, f in pt.items()}
        ra = rb = None
        if use_subsets:
            ra = {key: pz.rank_table(pz.bases_of_perm(f), n, key[0]) for key, f in perms0.items()}
            rb = {key: pz.rank_table(pz.bases_of_perm(f), n, key[0]) for key, f in pt.items()}
            pop = np.array([bin(x).count("1") for x in range(1 << n)], dtype=np.int32)
        Lg = np.arange(n + 1)
        stat = Counter()
        examples = []
        for k1 in range(0, n - 3):
            for k2 in range(0, n - 3):
                k = k1 + k2
                top = k == n - 4
                if k > n - 4 or (sectors == "top" and not top) or (not top and min(k1, k2) == 0):
                    continue
                Rs = [rng.integers(0, p, size=(n, k)) for p, _ in LANES]
                nb = len(fam[0][k2])
                NB = np.stack([Nb[k2, j] for j in range(nb)])                    # nb x n x (n+1)
                NBs = np.roll(NB, -1, axis=0)                                     # the shifted control
                if use_subsets:
                    RB = np.stack([rb[k2, j] for j in range(nb)])
                    RBs = np.roll(RB, -1, axis=0)
                    need = np.minimum(k, k + 4 + pop - n)
                for i in range(len(base[0][k1])):
                    flags = np.array([zero_flags(base[li][k1][i], fam[li][k2], p, Rs[li])
                                      for li, (p, _) in enumerate(LANES)])
                    agree = (flags == flags[0]).all(axis=0)
                    stat["lane_disagreement"] += int((~agree).sum())
                    z = flags[0][agree]
                    stat["pairs"] += int(agree.sum())
                    stat["zero"] += int(z.sum())
                    if top:
                        def crit(M, Lmax):
                            return (Na[k1, i][None] + M > Lg[None, None, :])[:, :, 1:Lmax + 1].any(axis=(1, 2))[agree]
                        pt_ = crit(NB, n - 5)
                        stat["top_pairs"] += int(agree.sum())
                        stat["top_interval_mismatch"] += int((pt_ != z).sum())
                        stat["control_shifted_interval_mismatch"] += int((crit(NBs, n - 5) != z).sum())
                        stat["control_weakened_interval_mismatch"] += int((crit(NB, n - 6) != z).sum())
                        for j in np.nonzero(pt_ != z)[0][:max(0, 5 - len(examples))]:
                            jj = np.nonzero(agree)[0][j]
                            examples.append(["interval", k1, k2, perms0[k1, i], pt[k2, jj], bool(z[j])])
                    if not top:
                        # the interval form of the general criterion, which is NOT enough off the top sector
                        rs = 2 * Lg[None, None, :] - Na[k1, i][None] - NB              # r_s(I) + r_t(I)
                        ni = np.minimum(k, k + 4 + Lg - n)[None, None, :]
                        pint = (rs < ni)[:, :, 1:].any(axis=(1, 2))[agree]
                        stat["nontop_pairs"] += int(agree.sum())
                        stat["nontop_zero"] += int(z.sum())
                        stat["nontop_interval_form_misses_zero"] += int((z & ~pint).sum())
                        stat["nontop_interval_form_false_zero"] += int((~z & pint).sum())
                    if use_subsets:
                        ps = (ra[k1, i][None] + RB < need[None]).any(axis=1)[agree]
                        stat["subsets_mismatch"] += int((ps != z).sum())
                        stat["control_shifted_subsets_mismatch"] += int(((ra[k1, i][None] + RBs < need[None]).any(axis=1)[agree] != z).sum())
                        for j in np.nonzero(ps != z)[0][:max(0, 5 - len(examples))]:
                            jj = np.nonzero(agree)[0][j]
                            examples.append(["subsets", k1, k2, perms0[k1, i], pt[k2, jj], bool(z[j])])
        out = {"counts": dict(stat), "examples": examples}
        if dims:
            out["dims"] = dims_census(n, rot, sectors, perms0, pt, ra, rb)
        rec["rots"][rot] = out
        print(f"n={n} rot={rot} [{time.time() - t0:.0f}s]", json.dumps(out["counts"]), flush=True)
        if dims:
            print("   dims:", json.dumps(out["dims"]["summary"]), flush=True)
    rec["wall_s"] = round(time.time() - t0, 1)
    return rec


def dims_census(n, rot, sectors, perms0, pt, ra, rb):
    """dim of the stacked region at independent generic points vs the positroid envelope of the union."""
    p = LANES[0][0]
    A = dual_terms(n, p, 11, 0)
    B = dual_terms(n, p, 12, rot)
    hist = Counter()
    summ = Counter()
    exceptions = []
    for k1 in range(1, n - 3):
        for k2 in range(1, n - 3):
            k = k1 + k2
            if k > n - 4 or (sectors == "top" and k != n - 4):
                continue
            for i, (C, dC) in enumerate(A[k1]):
                for j, (D, dD) in enumerate(B[k2]):
                    ru = pz.union_rank(ra[k1, i], rb[k2, j], n)
                    if ru[-1] < k:
                        summ["union_rank_deficient"] += 1
                        continue
                    fu = pz.perm_of_rank(ru, n)
                    is_pos = bool(np.array_equal(ru, pz.rank_table(pz.bases_of_perm(fu), n, k)))
                    denv = pz.cell_dim(fu)
                    d = stacked_dim(C, dC, D, dD, p)
                    fW = pz.perm_of_matrix(np.vstack([C, D]).tolist(), n, p)
                    zero_pred = pz.vanishes_subsets(ra[k1, i], rb[k2, j], n, k)
                    top = k == n - 4
                    hist[f"top={top} zero={zero_pred} union_positroid={is_pos} dim={d} envelope={denv} 4k={4 * k}"] += 1
                    summ["pairs"] += 1
                    summ["perm_of_stack_equals_union_perm"] += fW == fu
                    summ["dim_le_min(4k,envelope)"] += d <= min(4 * k, denv)
                    if d != min(4 * k, denv):
                        exceptions.append({"k1": k1, "k2": k2, "i": i, "j": j, "sigma": perms0[k1, i],
                                           "tau": pt[k2, j], "dim": d, "envelope": denv, "union_positroid": is_pos})
                    if is_pos:
                        summ["positroid_union"] += 1
                        summ["positroid_union_dim_equals_min(4k,envelope)"] += d == min(4 * k, denv)
                    else:
                        summ["non_positroid_union"] += 1
                        summ["non_positroid_union_dim_below_envelope"] += d < denv
                    if top:
                        summ["top_zero_iff_dim<4k"] += zero_pred == (d < 4 * k)
                    else:
                        summ["nontop_pairs"] += 1
                        summ["nontop_zero_with_dim_4k"] += zero_pred and d == 4 * k
                        summ["nontop_nonzero_with_dim_below_4k"] += (not zero_pred) and d < 4 * k
    # every pair below the expected min(4k, envelope) again, in the second lane's prime at two other points
    p2 = LANES[1][0]
    if exceptions:
        A2, B2 = dual_terms(n, p2, 21, 0), dual_terms(n, p2, 22, rot)
        for e in exceptions:
            C, dC = A2[e["k1"]][e["i"]]
            D, dD = B2[e["k2"]][e["j"]]
            assert pz.perm_of_matrix(C.tolist(), n, p2) == e["sigma"] and pz.perm_of_matrix(D.tolist(), n, p2) == e["tau"]
            e["dim_recheck"] = stacked_dim(C, dC, D, dD, p2)
        summ["exceptions"] = len(exceptions)
        summ["exceptions_reproduced"] = sum(e["dim_recheck"] == e["dim"] for e in exceptions)
    return {"summary": dict(summ), "histogram": dict(sorted(hist.items())), "exceptions": exceptions}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("n", type=int)
    ap.add_argument("--rots", default="0")
    ap.add_argument("--sectors", choices=["top", "all"], default="top")
    ap.add_argument("--dims", action="store_true")
    ap.add_argument("--subsets-max-n", type=int, default=11, help="the all-subsets criterion up to this n")
    ap.add_argument("--json")
    a = ap.parse_args()
    rots = list(range(a.n)) if a.rots == "all" else [int(x) for x in a.rots.split(",")]
    if a.dims and a.n > a.subsets_max_n:
        ap.error("--dims needs the rank tables (n <= --subsets-max-n)")
    rec = {"provenance": provenance(), "command": " ".join(sys.argv), "sectors": a.sectors}
    rec.update(run(a.n, rots, a.sectors, a.dims, a.subsets_max_n))
    if a.json:
        Path(a.json).write_text(json.dumps(rec, indent=1, default=str) + "\n")


if __name__ == "__main__":
    main()
