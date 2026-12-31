"""The compiled code: the shared library libn4ne.so, and the program native/n4ne (both sides of the duality mod p)."""
import ctypes
import os
import struct
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# Where the binaries are: N4NE_BIN_DIR (a cluster job builds its own copy there; see native/Makefile), or bin/ in an installed package,
# or native/ in the source tree
_installed = Path(__file__).resolve().parent / "bin"
BIN_DIR = Path(os.environ.get("N4NE_BIN_DIR", _installed if (_installed / "libn4ne.so").exists() else ROOT / "native"))
BINARY = BIN_DIR / "n4ne"
GPU_BINARY = BIN_DIR / "n4ne_gpu"


_lib = None


def library():
    """libn4ne.so with the argument types of its functions."""
    global _lib
    if _lib is None:
        path = BIN_DIR / "libn4ne.so"
        if not path.exists():
            raise FileNotFoundError(f"{path}: run `make -C native cpu`")
        lib = ctypes.CDLL(str(path))
        i, u, ptr = ctypes.c_int, ctypes.c_uint64, ctypes.c_void_p
        lib.n4ne_product.argtypes = [i, i, i, u, ctypes.c_long, ptr, ptr, i, ptr, ptr]
        lib.n4ne_oneloop.argtypes = [i, i, i, u, ctypes.c_long, ptr, ptr, ptr, u, i, ptr, ptr]
        lib.n4ne_graphs.argtypes = [i, i, ctypes.c_uint32, ctypes.c_long, ptr, ctypes.c_char_p, ctypes.c_long, ctypes.c_long, i, ptr,
                                    ctypes.c_char_p]
        lib.n4ne_gradient.argtypes = [i, i, i, ptr, ptr, ptr, ptr]
        for f in (lib.n4ne_product, lib.n4ne_oneloop, lib.n4ne_graphs, lib.n4ne_gradient):
            f.restype = i
        _lib = lib
    return _lib


def write_twistors(zs, path):
    """zs: n lists of 4 ModP elements."""
    Path(path).write_text("".join(" ".join(str(x.v) for x in z) + "\n" for z in zs))


def graph_bytes(fgraphs, n):
    """The binary graph file read by `n4ne lhs` (0-based vertices; coefficient as a reduced fraction)."""
    out = [struct.pack("<ii", n, len(fgraphs))]
    for edges, num, c, *_ in fgraphs:
        pairs = [tuple(sorted(e)) for e in edges] + [tuple(sorted(e)) for e, m in num.items()]
        if (any(not 0 <= i < j < n for i, j in pairs) or len(set(pairs[:len(edges)])) != len(edges)
                or len(set(pairs[len(edges):])) != len(num) or any(not 0 < m < 256 for m in num.values())):
            raise ValueError(f"not an f-graph with {n} vertices: {edges}, {num}")
        out += [struct.pack("<qqi", c.numerator, c.denominator, len(edges)), bytes(x for e in edges for x in e),
                struct.pack("<i", len(num)), bytes(x for (u, w), m in num.items() for x in (u, w, m))]
    return b"".join(out)


def write_graphs(fgraphs, n, path):
    Path(path).write_bytes(graph_bytes(fgraphs, n))


def run(args, threads=1):
    out = subprocess.run([str(BINARY), *map(str, args), str(threads)], capture_output=True, text=True, check=True)
    value = None
    for line in out.stdout.splitlines():
        if line.startswith("value "):
            value = int(line.split()[1])
    return value, out.stdout


def lane_values(stdout, primes):
    """the lines `value <lane> <prime> <value>` of a program run at several points at once: one for each lane, in order, with its prime"""
    rows = [tuple(map(int, line.split()[1:])) for line in stdout.splitlines() if line.startswith("value")]
    if [r[:2] for r in rows] != list(enumerate(primes)):
        raise RuntimeError(f"expected one value for each of the primes {list(primes)}, found {rows}")
    return [v for _, _, v in rows]


def rhs(n, p, zpath, threads=1):
    return run(["rhs", n, p, zpath], threads)


def lhs(n, p, zpath, gpath, threads=1):
    return run(["lhs", n, p, zpath, gpath], threads)
