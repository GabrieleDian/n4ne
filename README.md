# n4ne: exact numerical evaluation in planar N = 4 SYM

A library for the numerical evaluation of superamplitudes and of the four-point correlator of planar N = 4 super Yang-Mills in
bosonised space, in exact arithmetic. It accompanies the paper *Fast numerical evaluation of bosonised superamplitudes and
their products from on-shell diagrams* (G. Dian, [arXiv:2612.50415](https://arxiv.org/abs/2612.50415)).

    pip install .            # Python >= 3.9, numpy and a C++ compiler with OpenMP
    python examples/tour.py

| function | value |
|---|---|
| `tree(Z, Y, p)` | the tree amplitude A_{n,K}, divided by the MHV one |
| `product(Z, Y, k1, p)` | the product A_{n,k1} * A_{n,K-k1} in one bosonised space |
| `squared(Z, Y, p)` | the sum of the products over k1 |
| the same with `loop=AB` | one-loop integrands and their products with trees |
| `correlator(X, Y, graphs, p)` | the integrand of the four-point correlator from its f-graphs |
| `fgraph_sum(x2, N, graphs, p)`, `polygon_limit(x2, N, graphs, p, k)` | the same from given distances, and its limit on a light-like k-gon |
| `polygon_distances(Z, Y, p)` | the distances of the light-like polygon of the amplitudes at (Z, Y) |
| `published_fgraphs(L)`, `read_fgraphs(path)` | the f-graphs with nonzero coefficient (L <= 8 are included), or those of a file |
| `gradient(Z, Y, k1)` | value and derivatives at a real point, in floating point, with an estimate of the error |
| `fivepoint.five_point_limit(Z, y, inserted, p)` | the light-like limits of the five-point correlator |
| `over_Q(f)` | the rational value of p -> f(p), reconstructed from several primes |

Values are integers modulo a prime p, except for `gradient`: odd p < 2^62 for the amplitudes, p < 2^31 for the correlator. A vanishing
denominator raises `ZeroDivisionError`; this also happens at spurious poles, for example at points with small integer
coordinates.

## Contents

- `src/n4ne/`: the library, with the Python reference implementation of its formulae;
- `native/`: the C++ code (`make -C native cpu`), and the GPU program used at seventeen points (`make -C native gpu`);
- `scripts/`, `jobs/`: the calculations of the paper, see [`REPRODUCE.md`](REPRODUCE.md);
- `results/`: results that the scripts and the tests read;
- `tests/`: `pip install ".[test]"`, then `pytest`, about a minute.

## Data

The f-graphs up to eight loops are in the package. The calculations at higher loops read the files `f_graph_<L>.parquet` of all the
candidate f-graphs, those with vanishing coefficient included, from the directory `N4_FGRAPHS` (default `data/f_graphs`). They are the
data of arXiv:2503.15593, which `scripts/fetch_published.sh` of
[n4-sym-correlator-13-loops](https://github.com/GabrieleDian/n4-sym-correlator-13-loops) downloads and converts, for one to
twelve loops. The tests that need them are skipped if they are missing. The file of thirteen loops in this format is described in
`REPRODUCE.md`. The nonzero coefficients up to thirteen loops are released as the dataset
[Gabriele-dian/n4-sym-correlator-13-loops](https://huggingface.co/datasets/Gabriele-dian/n4-sym-correlator-13-loops), which
`read_fgraphs` reads directly.

MIT licence.
