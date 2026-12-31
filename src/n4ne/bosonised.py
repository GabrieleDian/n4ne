"""Components of bosonised (amplituhedron-space) expressions, for comparison with AmplituhedronLG.

A bosonised N^kMHV object is a function of (4+k)-brackets of Z_i = (z_i; chi_i.phi_1, ..., chi_i.phi_k) and of
4-brackets <Y_0 a b c d> = <a b c d>. Its component along prod_{A=1..4} prod_{i in S} chi_i^A (one k-set S for all
four R-symmetry indices) is obtained, up to a normalisation that depends only on k (N(k, 4) of arXiv:2106.09372),
by keeping only the fermionic entries of the columns in S: a (4+k)-bracket <I> becomes

    <I> -> (-1)^{sum of the positions of S in I} <I minus S>   if S is contained in I, else 0,

times det(phi-part restricted to S), which is common to every bracket (Heslop, Tran, arXiv:1803.11491, around
eq. 2.17: "placing the points adjacent and removing them"). The matching component of sum_t s_t delta^{4k}(C_t chi)
is sum_t s_t det(C_t[:, S])^4.
"""
import re

from itertools import combinations

from .linalg import det, solve_rows

_BR = re.compile(r"br\[\{([0-9, ]+)\}\]")
_INT = re.compile(r"(?<![A-Za-z_])\d+")


def _name(j):
    return "_b" + "".join("m" if c == "-" else chr(ord("a") + int(c)) for c in str(j)) + "_"


def _exponents(src):
    return {m.group(0): int("".join("-" if c == "m" else str(ord(c) - ord("a")) for c in m.group(1)))
            for m in re.finditer(r"_e([a-jm]+)_", src)}


def compile_expr(text):
    """A Mathematica InputForm string in br[{...}], integers, + - * / ^ and parentheses -> (python source, list of
    bracket tuples). Anything else is refused."""
    brs = []

    def sub(m):
        brs.append(tuple(int(x) for x in m.group(1).split(",")))
        return _name(len(brs) - 1)

    src = _BR.sub(sub, text)
    # integer exponents stay Python ints; every other integer becomes a field element
    src = re.sub(r"\^(?:\((-?\d+)\)|(\d+))",
                 lambda m: "**" + _name(m.group(1) or m.group(2)).replace("_b", "_e"), src)
    src = _INT.sub(lambda m: f"F({m.group(0)})", src)
    if re.search(r"[^A-Za-z_0-9()+\-*/ ]", src) or re.search(r"[A-Za-z]", re.sub(r"_[be][a-jm]+_|F", "", src)):
        raise ValueError("unexpected token in expression")
    return src, brs


def component(text, zs, S, field):
    """The S-component (S a sorted tuple of 1-based labels, |S| = k) of a bosonised expression at twistors zs."""
    src, brs = compile_expr(text)
    k = len(S)
    sset = set(S)
    env = {"F": field, **_exponents(src)}
    for j, I in enumerate(brs):
        if len(I) == 4:
            v = det([zs[i - 1] for i in I])
        elif len(I) == 4 + k:
            if not sset <= set(I):
                v = field(0)
            else:
                pos = sum(p for p, i in enumerate(I, 1) if i in sset)
                rest = [i for i in I if i not in sset]
                v = det([zs[i - 1] for i in rest])
                if pos % 2:
                    v = -v
        else:
            raise ValueError(f"bracket {I} is neither a 4- nor a {4 + k}-bracket")
        env[_name(j)] = v
    return eval(src, {"__builtins__": {}}, env)


def value(text, Z, Y, field):
    """A bosonised expression at a generic point of amplituhedron space: Z the n columns Z_i (each of length 4 + k),
    Y the k rows of Y (each of length 4 + k). A 4-bracket is <Y a b c d> = det(Y_1, .., Y_k, Z_a, .., Z_d), a
    (4+k)-bracket is det(Z_I)."""
    src, brs = compile_expr(text)
    env = {"F": field, **_exponents(src)}
    for j, I in enumerate(brs):
        env[_name(j)] = det(list(Y) + [Z[i - 1] for i in I]) if len(I) == 4 else det([Z[i - 1] for i in I])
    return eval(src, {"__builtins__": {}}, env)


def frame(Z, Y, field):
    """Split each Z_i along a basis (Y_1, .., Y_k, E_1, .., E_4) of determinant 1 (E from the unit vectors, the first
    one rescaled): Z_i = sum_a w[a][i] Y_a + sum_b zhat[i][b] E_b. Then <Y a b c d> = <zhat_a .. zhat_d>, and a
    (4+k)-bracket is det of the columns (w; zhat). Returns (zhat: n lists of 4, w: k rows of length n)."""
    k, m = len(Y), len(Z[0])
    unit = [[field(int(i == j)) for i in range(m)] for j in range(m)]
    for cols in combinations(range(m), 4):
        B = [list(r) for r in Y] + [unit[c] for c in cols]
        d = det(B)
        if d != 0:
            break
    else:
        raise ZeroDivisionError("Y has rank < k")
    B[k] = [x / d for x in B[k]]
    c = [solve_rows(B, z) for z in Z]
    return [x[k:] for x in c], [[x[a] for x in c] for a in range(k)]


def stacked_value(terms, w):
    """sum_t s_t det(C_t w^T)^4: the bosonised value of sum_t s_t delta^{4K}(C_t chi), C_t K x n, w K x n."""
    tot = None
    for s, C in terms:
        d = det([[sum((a * b for a, b in zip(r, wr)), r[0] * 0) for wr in w] for r in C])
        t = s * d ** 4
        tot = t if tot is None else tot + t
    return tot
