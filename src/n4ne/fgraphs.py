"""Reading f-graphs.

An f-graph is a tuple (edges, numerator, coefficient, dial, numerator string): edges the list of the pairs (i, j) with 1/x_ij^2, numerator
a dict {(i, j): power of x_ij^2}, coefficient a Fraction; i < j are 0-based. Only the first three entries are used by the library, so a
graph of one's own is just (edges, numerator, coefficient).

    published_fgraphs(L)    the f-graphs with nonzero coefficient at L <= 8 loops (4 + L points), shipped with the package
    read_fgraphs(path)      a file f_graph_<L>.parquet (needs pyarrow) or .tsv, in either of the two published formats:
                              Dial, Numerator, coeff_num, coeff_den        one graph per row
                              Dial, Numerators, Coefficients               one denominator per row (arXiv:2503.15593)

Dial: one field per vertex, its neighbours clockwise in the plane, as letters (a = vertex 0). Numerator: field 0 lists the distinct first
arguments and field i the partners of the i-th one, a repeated letter meaning a power: "ab,c,d" is x_ac^2 x_bd^2.
"""
from fractions import Fraction
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"

# coefficient characters of arXiv:2503.15593; an upper-case letter is minus the lower-case one
_POSITIVE = dict(a="1", b="2", c="1/2", d="3/2", e="5", f="1/4", g="3/4", h="5/4", i="7/4", j="5/2", k="9/4", l="14", m="4", n="3",
                 o="11/4", p="1/8", q="3/8", r="5/8", s="7/8", t="9/8", u="11/8", v="13/8", w="17/8", x="15/8", y="19/8", z="21/8")
COEFFICIENTS = {**{c: Fraction(v) for c, v in _POSITIVE.items()}, **{c.upper(): -Fraction(v) for c, v in _POSITIVE.items()}}
for _plus, _minus, _v in (("(", ")", "17/4"), ("[", "]", "7/2"), ("!", "'", "13/4"), ("+", "-", "15/4"), ("$", "*", "27/8")):
    COEFFICIENTS[_plus], COEFFICIENTS[_minus] = Fraction(_v), -Fraction(_v)
COEFFICIENTS.update({c: Fraction(v) for c, v in {"0": "0", "1": "25/8", "2": "23/8", "3": "33/8", "4": "-9/2", "5": "57/8", "6": "-10",
                                                 "7": "-42"}.items()})
# further values of a 13-loop file in the same format (n4-sym-correlator-13-loops)
COEFFICIENTS.update({c: Fraction(v) for c, v in {"#": "-6", "&": "-19/4", ".": "-35/8", "/": "-33/8", ":": "-29/8", "<": "-25/8", "=": "-23/8",
                                                 ">": "29/8", "?": "31/8", "@": "35/8", "^": "9/2", "_": "19/4", "{": "11/2", "}": "6"}.items()})


def parse_dial(dial):
    """The edges of a Dial string, 0-based and sorted."""
    half = [(v, ord(c) - 97) for v, field in enumerate(dial.split(",")) for c in field]
    n, both = dial.count(",") + 1, set(half)
    if len(both) != len(half) or any(a == b or not 0 <= b < n or (b, a) not in both for a, b in half):
        raise ValueError(f"malformed dial {dial!r}")
    return sorted(e for e in both if e[0] < e[1])


def parse_numerator(num):
    """{(i, j): power} of a Numerator string, 0-based."""
    num = (num or "").strip()
    if not num:
        return {}
    first, *rest = num.split(",")
    if len(rest) != len(first):
        raise ValueError(f"malformed numerator {num!r}")
    out = {}
    for a, partners in zip(first, rest):
        for b in partners:
            e = tuple(sorted((ord(a) - 97, ord(b) - 97)))
            if e[0] == e[1]:
                raise ValueError(f"malformed numerator {num!r}")
            out[e] = out.get(e, 0) + 1
    return out


def _table(path):
    path = Path(path)
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq
        return pq.read_table(path).to_pydict()
    head, *rows = [line.split("\t") for line in path.read_text().splitlines()]
    return dict(zip(head, map(list, zip(*rows))))


def read_fgraphs(path, override=None, zeros=False):
    """override: {(dial, numerator string): Fraction} replaces coefficients. zeros=True keeps the graphs with coefficient 0."""
    t = _table(path)
    if "Coefficients" in t:
        rows = []
        for dial, cs, ns in zip(t["Dial"], t["Coefficients"], t["Numerators"]):
            ns = ns.split(";")
            if len(ns) != len(cs):
                raise ValueError(f"row {dial}: {len(ns)} numerators, {len(cs)} coefficients")
            rows += [(dial, nm, COEFFICIENTS[c]) for nm, c in zip(ns, cs)]
    else:
        rows = [(d, nm or "", Fraction(int(a), int(b))) for d, nm, a, b in zip(t["Dial"], t["Numerator"], t["coeff_num"], t["coeff_den"])]
    unknown = set(override or {}) - {(dial, nm) for dial, nm, _ in rows}
    if unknown:
        raise ValueError(f"override: not in {path}: {sorted(unknown)[:3]}")
    out, edges = [], {}
    for dial, nm, c in rows:
        c = (override or {}).get((dial, nm), c)
        if c or zeros:
            if dial not in edges:
                edges = {dial: parse_dial(dial)}
            num = parse_numerator(nm)
            if any(i < 0 or j > dial.count(",") for i, j in num):
                raise ValueError(f"malformed numerator {nm!r} for the dial {dial!r}")
            out.append((list(edges[dial]), num, c, dial, nm))
    return out


def published_fgraphs(L):
    path = DATA / f"f_graph_{L}.tsv"
    if not path.exists():
        raise ValueError(f"loop order {L}: the package contains L = 1, .., 8; use read_fgraphs for a downloaded file")
    return read_fgraphs(path)
