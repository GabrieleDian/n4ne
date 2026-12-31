"""Exact scalar fields: the rationals (``fractions.Fraction``) and the prime fields Z/p.

Every routine in this package is written against the field operations + - * / and ==, so the same code runs over
the rationals (prototypes, small n) and over Z/p (production). A field is passed around as a callable that turns a
Python int into an element: ``QQ`` or ``GF(p)``.
"""
from fractions import Fraction
from math import gcd
from operator import index
import random


class ModP:
    """An element of Z/p. Mixed arithmetic with Python ints is allowed; with another prime is refused."""
    __slots__ = ("v", "p")

    def __init__(self, v, p):
        self.p = p
        self.v = index(v) % p                                           # index: a numpy integer would overflow

    def _c(self, o):
        if isinstance(o, ModP):
            if o.p != self.p:
                raise ValueError(f"mixed primes {self.p} and {o.p}")
            return o.v
        if isinstance(o, int):
            return o
        return NotImplemented

    def __add__(self, o):
        o = self._c(o)
        return NotImplemented if o is NotImplemented else ModP(self.v + o, self.p)
    __radd__ = __add__

    def __sub__(self, o):
        o = self._c(o)
        return NotImplemented if o is NotImplemented else ModP(self.v - o, self.p)

    def __rsub__(self, o):
        o = self._c(o)
        return NotImplemented if o is NotImplemented else ModP(o - self.v, self.p)

    def __mul__(self, o):
        o = self._c(o)
        return NotImplemented if o is NotImplemented else ModP(self.v * o, self.p)
    __rmul__ = __mul__

    def __neg__(self):
        return ModP(-self.v, self.p)

    def __truediv__(self, o):
        o = self._c(o)
        if o is NotImplemented:
            return NotImplemented
        if o % self.p == 0:
            raise ZeroDivisionError(f"division by 0 mod {self.p}")
        return ModP(self.v * pow(o, -1, self.p), self.p)

    def __rtruediv__(self, o):
        o = self._c(o)
        if o is NotImplemented:
            return NotImplemented
        return ModP(o, self.p) / self

    def __pow__(self, e):
        if e < 0:
            return ModP(1, self.p) / ModP(pow(self.v, -e, self.p), self.p)
        return ModP(pow(self.v, e, self.p), self.p)

    def __eq__(self, o):
        o = self._c(o)
        return NotImplemented if o is NotImplemented else (self.v - o) % self.p == 0

    def __hash__(self):
        return hash((self.v, self.p))

    def __bool__(self):
        return self.v != 0

    def __repr__(self):
        return f"{self.v} (mod {self.p})"


def QQ(x):
    """The rationals."""
    return Fraction(x)


def GF(p):
    """The prime field Z/p, as a constructor from ints."""
    def make(x):
        return ModP(x, p)
    make.p = p
    return make


def is_zero(x):
    return x == 0


def random_twistors(n, field, seed, lo=-30, hi=30):
    """n random momentum twistors in field^4 (integer entries in [lo, hi], or uniform mod p for a prime field)."""
    rng = random.Random(seed)
    p = getattr(field, "p", None)
    if p is None:
        return [[field(rng.randint(lo, hi)) for _ in range(4)] for _ in range(n)]
    return [[field(rng.randrange(p)) for _ in range(4)] for _ in range(n)]


def residue(x, p):
    """An integer, a fraction or an element of Z/p as an integer in [0, p)."""
    if isinstance(x, ModP):
        if x.p != p:
            raise ValueError(f"an element of Z/{x.p} used mod {p}")
        return x.v
    if isinstance(x, Fraction):
        if x.denominator % p == 0:
            raise ZeroDivisionError(f"the denominator of {x} vanishes mod {p}")
        return x.numerator * pow(x.denominator, -1, p) % p
    if isinstance(x, float) or int(x) != x:
        raise TypeError(f"{x!r}: exact numbers only")
    return int(x) % p


def _is_prime(m):
    """Miller-Rabin with the bases that decide every m < 3.3e24."""
    small = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41)
    if m < 2 or any(m % q == 0 for q in small):
        return m in small
    d, s = m - 1, 0
    while d % 2 == 0:
        d, s = d // 2, s + 1
    for a in small:
        x = pow(a, d, m)
        if x in (1, m - 1):
            continue
        for _ in range(s - 1):
            x = x * x % m
            if x == m - 1:
                break
        else:
            return False
    return True


def primes(below):
    """The primes smaller than `below`, in decreasing order."""
    m = below - 1
    while m > 1:
        if _is_prime(m):
            yield m
        m -= 1


def over_Q(f, below=2**62, max_primes=1000):
    """The rational number whose residue mod p is f(p): f is evaluated at successive primes smaller than `below` and the fraction is
    reconstructed. It is accepted when it also agrees with f at two further primes. This is a very strong check but not a proof, which would
    need a bound on the numerator and the denominator. A prime at which f raises ZeroDivisionError is skipped. Use below=2**31 for the
    correlator."""
    x, m, guess, agreed = 0, 1, None, []
    for used, p in enumerate(primes(below)):
        if used >= max_primes:
            break
        try:
            v = index(f(p)) % p
        except ZeroDivisionError:
            continue
        agreed.append((p, v))
        if guess is not None and guess.denominator % p and residue(guess, p) == v:
            if len(agreed) == 2:
                return guess
            continue
        for q, u in agreed:                                             # a wrong guess: all its test primes join the data
            x += m * ((u - x) * pow(m, -1, q) % q)
            m *= q
        agreed = []
        a, b, r, t = m, x, 0, 1                                         # Wang's reconstruction: x = b / t mod m
        while 2 * b * b > m:
            q = a // b
            a, b, r, t = b, a - q * b, t, r - q * t
        guess = Fraction(b, t) if 2 * t * t <= m and gcd(t, m) == 1 else None
    raise ArithmeticError(f"no rational number found with {max_primes} primes")
