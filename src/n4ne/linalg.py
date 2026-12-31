"""Exact linear algebra over any field (Fraction or ModP)."""


def det(rows):
    """Determinant of a square matrix given as a list of rows, by Gaussian elimination (no pivoting heuristics:
    any nonzero pivot is exact)."""
    m = [list(r) for r in rows]
    n = len(m)
    if n == 0:
        return 1
    sign = 1
    d = None
    for c in range(n):
        piv = next((r for r in range(c, n) if m[r][c] != 0), None)
        if piv is None:
            return m[0][0] * 0
        if piv != c:
            m[c], m[piv] = m[piv], m[c]
            sign = -sign
        pc = m[c][c]
        d = pc if d is None else d * pc
        for r in range(c + 1, n):
            f = m[r][c]
            if f != 0:
                f = f / pc
                mr, mc = m[r], m[c]
                for j in range(c + 1, n):
                    mr[j] = mr[j] - f * mc[j]
    return d if sign == 1 else -d


def solve_rows(B, v):
    """The coordinates c of the row vector v in the basis given by the rows of the square matrix B (c B = v), by
    Gaussian elimination on B^T."""
    n = len(B)
    m = [[B[j][i] for j in range(n)] + [v[i]] for i in range(n)]
    for c in range(n):
        piv = next((r for r in range(c, n) if m[r][c] != 0), None)
        if piv is None:
            raise ZeroDivisionError("singular basis")
        m[c], m[piv] = m[piv], m[c]
        pc = m[c][c]
        m[c] = [x / pc for x in m[c]]
        for r in range(n):
            if r != c and m[r][c] != 0:
                f = m[r][c]
                m[r] = [a - f * b for a, b in zip(m[r], m[c])]
    return [m[i][n] for i in range(n)]
