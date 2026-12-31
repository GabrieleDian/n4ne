"""Grassmann-free evaluation of the next-to-maximally-nilpotent superinvariants of arXiv:2612.17527: any component of the full
superfunction, not only the integrand component that the evaluation of that paper's ancillary files returns.

Definition (arXiv:2612.17527, in analytic superspace):
  I_{p1p2p3p4}^{a1..a4, c1..c4} = int d^16 Xi  d/d rho^_{p1 a1 c1} .. d/d rho^_{p4 a4 c4}  prod_{j=1}^n rho^_j^4,
  rho^_{j,ac} = rho_{j,ac} + x_{j,a}^A Xi_{AB} y_{j,c}^B,
with x_{j,a} the 2x4 x-twistor (2612.17527's z[j,a,A]) and y_{j,c} the 2x4 y-twistor (2612.17527's ub[j,c,A]).
Rows r = (j, a, c), r = 4 j + 2 a + c (0-based). Each rho^_r is linear in the odd variables, so the coefficient of
Xi^16 * mu (mu = a monomial of 4n - 20 rho's) in the product of the 4n - 4 undifferentiated rho^'s is one determinant
(comp_exact; global constants from the Xi measure, the order inside rho^4 and the order of mu are dropped).
Equivalently (duality of maximal minors), with W the 4n x 4 left null space of the rows x_{ja} (x) y_{jc} restricted to
the rows not in mu (W_r = 0 for r in mu):
  I^{D}|_mu = kappa_mu det_4(W_{d1}, W_{d2}, W_{d3}, W_{d4})        (checked in comp_exact vs comp_null),
the analytic-superspace analogue of EHM's big brackets. Contraction with 2612.17527's y four-tensor
byeps^{c1..c4} = eps_{ABCD} y_{p1c1}^A .. y_{p4c4}^D gives Omega_{p a}^{iA} = sum_c W_{(p a c), i} y_{p c}^A and
  T[(p1a1),..,(p4a4)] = kappa_mu eps^{ijkl} eps_{ABCD} Omega_1^{iA} Omega_2^{jB} Omega_3^{kC} Omega_4^{lD}.
2612.17527's scalars: Inv[x[i,m,j], x[k,n,l]] = sum_a T[(i a1),(j a2),(k a3),(l a4)] X_{imj}^{a1a2} X_{knl}^{a3a4} with X
2612.17527's two-tensor bext (or bex, variant), Inv[x[i,j,k,l]] = sum_a T bxeps^{a1..a4}.
Index conventions (upper/lower sl(2) indices) are variants (lower_c, lower_a), fixed against the ancillary files' evaluation.

Chiral potential (EHM's G = potential, correlator = prod_i D_i^4 G): with 4 rows per point, ub[j] = a basis
b_{j0..j3} of C^4, the same code computes components of
  P^{s1..s4} = int d^16 Xi eps^{B1B2B3B4} d/d theta^_{s1 B1} .. d/d theta^_{s4 B4} prod_{s,B} theta^_{sB},
  theta^_{sB} = theta_{sB} + x_s^A Xi_{AB},
in the variables t_{sc} = theta_{sB} b_c^B (rows (s, c)). With b = (y_{j1}, y_{j2}, w_{j1}, w_{j2}), D_j^4 takes the top
coefficient in t_{s2}, t_{s3}, which kills every derivative along w and leaves the analytic invariant contracted with
byeps: prod D^4 P = sum_c I^{..c..} byeps_c (2612.17527's scalar). So the chiral potential of 2612.17527's Inv is the same
contraction with 4 basis rows per point; the plain chiral components are b = identity.
"""
import itertools

import numpy as np

EPS2 = ((0, 1), (-1, 0))
PLUCKER = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))


def perm_sign(seq):
    s = 1
    seq = list(seq)
    for a in range(len(seq)):
        for b in range(a + 1, len(seq)):
            if seq[a] == seq[b]:
                return 0
            if seq[a] > seq[b]:
                s = -s
    return s


S4 = [(q, perm_sign(q)) for q in itertools.permutations(range(4))]


def det_mod(rows, p):
    m = [[v % p for v in r] for r in rows]
    n = len(m)
    d = 1
    for c in range(n):
        piv = next((r for r in range(c, n) if m[r][c]), None)
        if piv is None:
            return 0
        if piv != c:
            m[c], m[piv] = m[piv], m[c]
            d = -d
        d = d * m[c][c] % p
        inv = pow(m[c][c], -1, p)
        for r in range(c + 1, n):
            f = m[r][c] * inv % p
            if f:
                m[r] = [(a - f * b) % p for a, b in zip(m[r], m[c])]
    return d % p


def left_null(rows, p):
    """Basis of {w : sum_r w_r rows[r] = 0} mod p, as a list of vectors (length len(rows))."""
    R, C = len(rows), len(rows[0])
    # solve A w = 0 with A = rows^T (C x R)
    A = [[rows[r][c] % p for r in range(R)] for c in range(C)]
    piv_cols, r0 = [], 0
    for c in range(R):
        piv = next((i for i in range(r0, C) if A[i][c]), None)
        if piv is None:
            continue
        A[r0], A[piv] = A[piv], A[r0]
        inv = pow(A[r0][c], -1, p)
        A[r0] = [v * inv % p for v in A[r0]]
        for i in range(C):
            if i != r0 and A[i][c]:
                f = A[i][c]
                A[i] = [(a - f * b) % p for a, b in zip(A[i], A[r0])]
        piv_cols.append(c)
        r0 += 1
        if r0 == C:
            break
    free = [c for c in range(R) if c not in piv_cols]
    basis = []
    for fc in free:
        w = [0] * R
        w[fc] = 1
        for i, pc in enumerate(piv_cols):
            w[pc] = (-A[i][fc]) % p
        basis.append(w)
    return basis


def till_frame(zx, zy, n, y_extra=None):
    """x- and y-twistors z[j][a][A], ub[j][c][A] (0-based j) in the frame of invPackage.wl (x1 = 1, x2 = inf, x3 = 0,
    x4 diagonal; same for y; y at points >= 6 is zero in the ancillary files). zx[j][a][b], zy[j][a][b]: integers (0-based).
    y_extra: {j: 2x4} y-twistors for points j >= 5 (0-based), needed for components beyond the integrand one."""
    z = []
    for j in range(n):
        r1 = [1, 0, zx[j][0][0], zx[j][0][1]]
        r2 = [0, 1, zx[j][1][0], zx[j][1][1]]
        if j == 0:
            r1, r2 = [1, 0, 1, 0], [0, 1, 0, 1]
        elif j == 1:
            r1, r2 = [0, 0, 1, 0], [0, 0, 0, 1]
        elif j == 2:
            r1, r2 = [1, 0, 0, 0], [0, 1, 0, 0]
        elif j == 3:
            r1, r2 = [1, 0, zx[3][0][0], 0], [0, 1, 0, zx[3][1][1]]
        z.append([r1, r2])
    ub = [[[1, 0, 1, 0], [0, 1, 0, 1]], [[0, 0, 1, 0], [0, 0, 0, 1]], [[1, 0, 0, 0], [0, 1, 0, 0]],
          [[1, 0, zy[3][0][0], 0], [0, 1, 0, zy[3][1][1]]],
          [[1, 0, zy[4][0][0], zy[4][0][1]], [0, 1, zy[4][1][0], zy[4][1][1]]]]
    for j in range(5, n):
        ub.append([list(r) for r in y_extra[j]] if y_extra and j in y_extra else [[0] * 4, [0] * 4])
    return z, ub[:n]


class Oracle:
    def __init__(self, z, ub, p, lower_c=False, lower_a=False):
        self.p, self.n = p, len(z)
        self.z, self.ub = z, ub
        self.lower_c, self.lower_a = lower_c, lower_a
        n = self.n
        self.nc = nc = len(ub[0])          # 2: analytic rho_{j,ac}; 4: chiral theta_{j,aB} in the basis ub[j] (see below)
        self.N = 2 * n * nc
        self.M = []
        for j in range(n):
            for a in range(2):
                for c in range(nc):
                    self.M.append([z[j][a][A] * ub[j][c][B] % p for A in range(4) for B in range(4)])

    # ---------------------------------------------------------------- the definition (one determinant)
    def comp_exact(self, D, mu):
        """I^{d1..d4} coefficient of Xi^16 mu (D = (d1..d4) rows, mu = sorted rows), up to global constants."""
        p = self.p
        lst = list(range(self.N))
        sign = 1
        for d in reversed(D):           # d/d rho^_{d4} acts first
            if d not in lst:
                return 0
            pos = lst.index(d)
            sign = -sign if pos % 2 else sign
            lst.remove(d)
        C = [self.M[r] + [1 if r == m else 0 for m in mu] for r in lst]
        return sign * det_mod(C, p) % p

    # ---------------------------------------------------------------- null-space form
    def null(self, mu):
        p, N = self.p, self.N
        keep = [r for r in range(N) if r not in set(mu)]
        basis = left_null([self.M[r] for r in keep], p)
        assert len(basis) == 4, len(basis)
        W = [[0] * 4 for _ in range(N)]
        for i, w in enumerate(basis):
            for r, v in zip(keep, w):
                W[r][i] = v
        return W

    def comp_null(self, D, W):
        return det_mod([W[d] for d in D], self.p)

    def kappa(self, mu, W, rnd):
        """kappa_mu from comp_exact at a random D with nonzero det_4(W_D)."""
        p, N = self.p, self.N
        free = [r for r in range(N) if r not in set(mu)]
        while True:
            D = tuple(rnd.sample(free, 4))
            w = self.comp_null(D, W)
            if w:
                return self.comp_exact(D, mu) * pow(w, -1, p) % p

    # ---------------------------------------------------------------- tables
    def omega(self, W):
        """Omega[(p a)][i][A] = sum_c W_{(p a c), i} y_{p c}^A (y lowered with eps if lower_c)."""
        p, n, nc = self.p, self.n, self.nc
        Om = np.zeros((2 * n, 4, 4), dtype=object)
        for j in range(n):
            y = self.ub[j]
            if self.lower_c:
                assert nc == 2
                y = [[sum(EPS2[c][d] * y[d][A] for d in range(2)) for A in range(4)] for c in range(2)]
            for a in range(2):
                for i in range(4):
                    for A in range(4):
                        Om[2 * j + a, i, A] = sum(W[(2 * j + a) * nc + c][i] * y[c][A] for c in range(nc)) % p
        return Om

    def T_table(self, W, kap):
        """T[r1, r2, r3, r4] (r = 2 j + a) as int64 array (2n)^4 mod p."""
        p = self.p
        Om = np.array(self.omega(W) % p, dtype=np.int64)
        m = Om.shape[0]
        T = np.zeros((m, m, m, m), dtype=np.int64)
        for s, ss in S4:
            for t, st in S4:
                g0 = Om[:, s[0], t[0]][:, None, None, None]
                g1 = Om[:, s[1], t[1]][None, :, None, None]
                g2 = Om[:, s[2], t[2]][None, None, :, None]
                g3 = Om[:, s[3], t[3]][None, None, None, :]
                v = g0 * g1 % p * g2 % p * g3 % p
                T = (T + ss * st * v) % p
        return T * (kap % p) % p

    # ---------------------------------------------------------------- 2612.17527's bosonic building blocks
    def xx(self, i, j):
        return det_mod([self.z[i][0], self.z[i][1], self.z[j][0], self.z[j][1]], self.p)

    def xxt(self, m):
        """xxt[m]_{AB} = eps_{ABCD} xx[m]^{CD}, xx^{CD} = z1^C z2^D - z2^C z1^D."""
        z1, z2 = self.z[m]
        xx = [[z1[C] * z2[D] - z2[C] * z1[D] for D in range(4)] for C in range(4)]
        out = [[0] * 4 for _ in range(4)]
        for q, s in S4:
            out[q[0]][q[1]] += s * xx[q[2]][q[3]]
        return out

    def bex(self, i, m, j):
        """2612.17527's bbex[{i,m,j}] = eps . z_i . xxt_m . z_j^T . eps (lower indices); bext = eps . bex . eps^T."""
        p = self.p
        xt = self.xxt(m)
        core = [[sum(self.z[i][a][A] * xt[A][B] * self.z[j][b][B] for A in range(4) for B in range(4))
                 for b in range(2)] for a in range(2)]
        e = EPS2
        bex = [[sum(e[a][c] * core[c][d] * e[d][b] for c in range(2) for d in range(2)) for b in range(2)]
               for a in range(2)]
        if self.lower_a:
            return [[v % p for v in r] for r in bex]
        bext = [[sum(e[a][c] * e[b][d] * bex[c][d] for c in range(2) for d in range(2)) for b in range(2)]
                for a in range(2)]
        return [[v % p for v in r] for r in bext]

    def bxeps(self, pts):
        p = self.p
        t = np.zeros((2, 2, 2, 2), dtype=object)
        for a in itertools.product(range(2), repeat=4):
            t[a] = det_mod([self.z[pt][aa] for pt, aa in zip(pts, a)], p)
        if self.lower_a:
            t2 = np.zeros((2, 2, 2, 2), dtype=object)
            for a in itertools.product(range(2), repeat=4):
                t2[a] = sum(EPS2[a[0]][b[0]] * EPS2[a[1]][b[1]] * EPS2[a[2]][b[2]] * EPS2[a[3]][b[3]] * t[b]
                            for b in itertools.product(range(2), repeat=4)) % p
            t = t2
        return t

    def eps6(self, six):
        rows = []
        for i in six:
            z1, z2 = self.z[i]
            rows.append([z1[A] * z2[B] - z2[A] * z1[B] for A, B in PLUCKER])
        return det_mod(rows, self.p)

    # ---------------------------------------------------------------- single invariants (0-based labels)
    def inv2(self, T, c1, c2):
        p = self.p
        (i, m, j), (k, n_, l) = c1, c2
        X1, X2 = self.bex(i, m, j), self.bex(k, n_, l)
        tot = 0
        for a in itertools.product(range(2), repeat=4):
            tot += int(T[2 * i + a[0], 2 * j + a[1], 2 * k + a[2], 2 * l + a[3]]) * X1[a[0]][a[1]] * X2[a[2]][a[3]]
        return tot % p

    def inv4(self, T, pts):
        p = self.p
        X = self.bxeps(pts)
        tot = 0
        for a in itertools.product(range(2), repeat=4):
            tot += int(T[tuple(2 * q + aa for q, aa in zip(pts, a))]) * int(X[a])
        return tot % p


# -------------------------------------------------------------------- vectorised tables and S_n sums (p < 2^31)
class OracleTables:
    """Tables of 2612.17527's scalars for one component mu at one kinematic point, for the S_n sums:
    I2[i,m,j,k,n,l] (two-chains of length 1), I4[i,j,k,l], xx[i,j], eps6[...]; all 0-based, int64 mod p."""

    def __init__(self, O, mu, rnd):
        assert O.p < 2**31
        self.O, self.p, self.n = O, O.p, O.n
        p, n = O.p, O.n
        W = O.null(mu)
        kap = O.kappa(mu, W, rnd)
        T = O.T_table(W, kap).reshape((n, 2) * 4)          # T5[i,a1,j,a2,k,a3,l,a4]
        self.T5 = T
        X = np.zeros((n, n, n, 2, 2), dtype=np.int64)
        for i, m, j in itertools.product(range(n), repeat=3):
            if m not in (i, j):
                X[i, m, j] = np.array(O.bex(i, m, j), dtype=np.int64)
        U = np.zeros((n, n, n, n, 2, n, 2), dtype=np.int64)   # U[i,m,j,k,a3,l,a4]
        for a1, a2 in itertools.product(range(2), repeat=2):
            t = T[:, a1, :, a2]                                # [i,j,k,a3,l,a4]
            U = (U + t[:, None, :, :, :, :, :] * X[:, :, :, a1, a2][:, :, :, None, None, None, None] % p) % p
        I2 = np.zeros((n,) * 6, dtype=np.int64)
        for a3, a4 in itertools.product(range(2), repeat=2):
            u = U[:, :, :, :, a3, :, a4]                       # [i,m,j,k,l]
            I2 = (I2 + u[:, :, :, :, None, :] * X[:, :, :, a3, a4][None, None, None, :, :, :] % p) % p
        self.I2 = I2
        zz = np.array(O.z, dtype=np.int64) % p                 # (n,2,4)
        BX = np.zeros((n, 2, n, 2, n, 2, n, 2), dtype=np.int64)
        for q, s in S4:
            v = np.einsum("ia,jb->iajb", zz[:, :, q[0]], zz[:, :, q[1]]) % p          # reduce after every product
            v = np.einsum("iajb,kc->iajbkc", v, zz[:, :, q[2]]) % p
            BX = (BX + s * (np.einsum("iajbkc,ld->iajbkcld", v, zz[:, :, q[3]]) % p)) % p
        I4 = np.zeros((n,) * 4, dtype=np.int64)
        for a in itertools.product(range(2), repeat=4):
            I4 = (I4 + T[:, a[0], :, a[1], :, a[2], :, a[3]] * BX[:, a[0], :, a[1], :, a[2], :, a[3]] % p) % p
        self.I4 = I4
        self.xx = np.array([[O.xx(i, j) for j in range(n)] for i in range(n)], dtype=np.int64)
        E = np.zeros((n,) * 6, dtype=np.int64)
        for six in itertools.combinations(range(n), 6):
            v = O.eps6(six)
            for q in itertools.permutations(six):
                E[q] = (perm_sign(q) * v) % p
        self.eps = E

    def chain_table(self, r):
        """X_r[i, m1..mr, j, a, b]: 2612.17527's bext (bex if lower_a) for chains of odd length r, antisymmetrised over the
        inner labels (bbex: (1/r!) Signature[{a}] sum_perms Signature[perm] brepsxmat[perm])."""
        key = ("X", r)
        if key in self.__dict__.setdefault("_tabs", {}):
            return self._tabs[key]
        O, p, n = self.O, self.p, self.n
        z = np.array(O.z, dtype=np.int64) % p                       # (n,2,4)
        xx = np.zeros((n, 4, 4), dtype=np.int64)
        xxt = np.zeros((n, 4, 4), dtype=np.int64)
        for m in range(n):
            xx[m] = (np.outer(z[m, 0], z[m, 1]) - np.outer(z[m, 1], z[m, 0])) % p
            xxt[m] = np.array(O.xxt(m), dtype=np.int64) % p
        fact = 1
        for q in range(2, r + 1):
            fact *= q
        ifact = pow(fact, -1, p)
        E = np.array(EPS2, dtype=np.int64)
        X = np.zeros((n,) * (r + 2) + (2, 2), dtype=np.int64)
        for S in itertools.combinations(range(n), r):
            K = np.zeros((4, 4), dtype=object)                       # exact ints: int64 matmul would overflow
            for perm in itertools.permutations(S):
                M = np.eye(4, dtype=object)
                for pos, q in enumerate(perm):
                    M = M.dot((xxt[q] if pos % 2 == 0 else xx[q]).astype(object)) % p
                K = (K + perm_sign(perm) * M) % p
            K = np.array(K * ifact % p, dtype=np.int64)
            # core[i, j] = z_i K z_j^T (2x2); reduce mod p after every product (p < 2^31)
            zK = np.zeros((n, 2, 4), dtype=np.int64)
            for A in range(4):
                zK = (zK + z[:, :, A, None] * K[None, None, A, :] % p) % p
            core = np.zeros((n, n, 2, 2), dtype=np.int64)
            for B in range(4):
                core = (core + zK[:, None, :, None, B] * z[None, :, None, :, B] % p) % p
            bex = np.einsum("ac,ijcd,db->ijab", E, core, E)         # +-1 entries: no overflow
            out = bex % p if O.lower_a else np.einsum("ac,bd,ijcd->ijab", E, E, bex) % p
            for perm in itertools.permutations(S):
                sg = perm_sign(perm)
                idx = (slice(None),) + perm + (slice(None),)
                X[idx] = (sg * out) % p
        self._tabs[key] = X
        return X

    def symmetrised(self, terms, perms, general=False):
        """Per-term totals sum_{perms} (term without coefficient); perms: int array (N!, n), label q -> perms[:, q].
        Chains of any odd length (general=True: also length 1 through the chain tables, for checks)."""
        p = self.p
        n = self.n
        T5 = self.__dict__.get("_T5")
        out = []
        for _, inv, xx, eps in terms:
            if inv[0] == "2" and len(inv[1]) == 3 and len(inv[2]) == 3 and not general:
                v = self.I2[tuple(perms[:, q - 1] for q in inv[1] + inv[2])]
            elif inv[0] == "2":
                c1, c2 = inv[1], inv[2]
                o = [perms[:, q - 1] for q in (c1[0], c1[-1], c2[0], c2[-1])]
                Tg = self.T5[o[0], :, o[1], :, o[2], :, o[3], :]               # (N, 2, 2, 2, 2)
                X1 = self.chain_table(len(c1) - 2)[tuple(perms[:, q - 1] for q in c1)]   # (N, 2, 2)
                X2 = self.chain_table(len(c2) - 2)[tuple(perms[:, q - 1] for q in c2)]
                v = np.zeros(perms.shape[0], dtype=np.int64)
                for a in itertools.product(range(2), repeat=4):
                    v = (v + Tg[:, a[0], a[1], a[2], a[3]] * X1[:, a[0], a[1]] % p * X2[:, a[2], a[3]]) % p
            else:
                v = self.I4[tuple(perms[:, q - 1] for q in inv[1])]
            for (a, b), pw in xx:
                g = self.xx[perms[:, a - 1], perms[:, b - 1]]
                for _ in range(pw):
                    v = v * g % p
            if eps is not None:
                v = v * self.eps[tuple(perms[:, q - 1] for q in eps)] % p
            out.append(int(v.sum() % p))
        return out

    def single(self, term, general=False):
        """One term without coefficient at the identity labelling."""
        ident = np.arange(self.n, dtype=np.int64)[None, :]
        return self.symmetrised([term], ident, general)[0]


def combine(terms, totals, p):
    tot = 0
    for t, T in zip(terms, totals):
        c = t[0]
        tot += c.numerator % p * pow(c.denominator, -1, p) * T
    return tot % p
