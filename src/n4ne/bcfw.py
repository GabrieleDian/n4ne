"""Tree-level N^kMHV superamplitudes (divided by the MHV tree) as sums of localised on-shell diagrams.

Each BCFW term is returned as a pair (s, C):
- C is a k x n matrix over the field whose rows are written in the ORIGINAL super-twistors, so the term is
  s * delta^{4k}(C . chi), with delta^{4k}(C . chi) = prod_{A=1..4} prod_{rows a} (sum_i C[a][i] chi_i^A);
- every row of C annihilates the bosonic twistors (C . z = 0): the diagram has localised.

This is the "common parametrisation" of the plan: all diagrams, of every k, are expressed through C* in the columns
of the n external particles, so products of diagrams are row-stackings with no change of variables.

The recursion is the momentum-twistor BCFW recursion (Arkani-Hamed, Bourjaily, Cachazo, Caron-Huot, Trnka,
arXiv:1008.2958, tree part; Drummond, Henn arXiv:0808.2475):

    A(1..n; k) = A(1..n-1; k)
               + sum_{j=2}^{n-3} sum_{kL+kR=k-1} [j, j+1, n-1, n, 1] A(1..j, I_j; kL) A(I_j, j+1..n-1, nhat_j; kR),

    I_j = (j j+1) cap (n-1 n 1),   nhat_j = (n n-1) cap (j j+1 1),

with (a b) cap (c d e) = Z_a <b c d e> - Z_b <a c d e> applied to the super-twistors.
"""
from .linalg import det


class Tw:
    """A super-twistor that is a linear combination of the original ones: coef[i] multiplies Z_i (and chi_i)."""
    __slots__ = ("coef", "z")

    def __init__(self, coef, z):
        self.coef = coef
        self.z = z


def originals(zs, field):
    n = len(zs)
    one, zero = field(1), field(0)
    return [Tw([one if i == j else zero for j in range(n)], list(zs[i])) for i in range(n)]


def br(a, b, c, d):
    """The four-bracket <a b c d> of the bosonic parts."""
    return det([a.z, b.z, c.z, d.z])


def lin(x, a, y, b):
    """x * a + y * b for Tw a, b and scalars x, y."""
    return Tw([x * u + y * v for u, v in zip(a.coef, b.coef)], [x * u + y * v for u, v in zip(a.z, b.z)])


def cap(a, b, c, d, e):
    """(a b) cap (c d e) = a <b c d e> - b <a c d e>."""
    return lin(br(b, c, d, e), a, -br(a, c, d, e), b)


def rinv(a, b, c, d, e):
    """The R-invariant [a b c d e] = delta^4(chi_a<bcde> + chi_b<cdea> + chi_c<deab> + chi_d<eabc> + chi_e<abcd>)
    / (<abcd><bcde><cdea><deab><eabc>), returned as (s, row)."""
    b1, b2, b3, b4, b5 = br(b, c, d, e), br(c, d, e, a), br(d, e, a, b), br(e, a, b, c), br(a, b, c, d)
    den = b1 * b2 * b3 * b4 * b5
    if den == 0:
        raise ZeroDivisionError("degenerate R-invariant (non-generic kinematics)")
    row = [b1 * ca + b2 * cb + b3 * cc + b4 * cd + b5 * ce
           for ca, cb, cc, cd, ce in zip(a.coef, b.coef, c.coef, d.coef, e.coef)]
    return 1 / den, row


def amplitude(tw, k, field):
    """The BCFW terms of A(tw; k) as a list of (s, C) with C a list of rows over the original columns."""
    m = len(tw)
    if k == 0:
        return [(field(1), [])]
    if k < 0 or k > m - 4:
        return []
    out = amplitude(tw[:-1], k, field)
    z1, zn1, zn = tw[0], tw[m - 2], tw[m - 1]
    for j in range(2, m - 2):                      # j = 2 .. m-3, 1-based
        zj, zj1 = tw[j - 1], tw[j]
        s0, r0 = rinv(zj, zj1, zn1, zn, z1)
        ij = cap(zj, zj1, zn1, zn, z1)
        nhat = cap(zn, zn1, zj, zj1, z1)
        left = tw[:j] + [ij]                       # 1..j, I_j
        right = [ij] + tw[j:m - 1] + [nhat]        # I_j, j+1..n-1, nhat_j
        for kl in range(0, k):
            kr = k - 1 - kl
            ls = amplitude(left, kl, field)
            if not ls:
                continue
            rs = amplitude(right, kr, field)
            for sl, cl in ls:
                for sr, cr in rs:
                    out.append((s0 * sl * sr, [r0] + cl + cr))
    return out


def narayana(n, k):
    """The number of BCFW terms of A_{n,k}: N(n-3, k+1)."""
    from math import comb
    a, b = n - 3, k + 1
    return comb(a, b) * comb(a, b - 1) // a


def component(terms, cols, field):
    """The coefficient of the chi monomial prod_{A=1..4} prod_{i in cols[A]} chi_i^A (each cols[A] an ordered k-tuple,
    the chi's ordered A-major, i.e. all A=1 first) in sum_terms s * delta^{4k}(C chi):
    sum_terms s * prod_A det(C[:, cols[A]])."""
    tot = field(0)
    for s, c in terms:
        v = s
        for ca in cols:
            v = v * det([[row[i] for i in ca] for row in c])
        tot = tot + v
    return tot
