"""n4ne: exact numerical evaluation of superamplitudes, their products and the four-point correlator of planar N = 4 SYM at generic
points of bosonised space.

    tree, product, squared                      amplitudes at (Z, Y), at tree level or, with loop=AB, one-loop integrands    n4ne.generic
    correlator, fgraph_sum, polygon_limit       the four-point correlator from its f-graphs                                  n4ne.fourpoint
    polygon_distances, graph_values             its arguments from (Z, Y), and the values of the single f-graphs             n4ne.fourpoint
    published_fgraphs, read_fgraphs             f-graph data                                                                 n4ne.fgraphs
    gradient                                    value and derivatives of a tree or a product at a real point (floating point)        n4ne.gradient
    over_Q                                      rational values from values mod p                                            n4ne.field

Values are integers mod a prime p, except for gradient. The other modules are the Python reference implementation and tools of the paper's calculations.
"""
from .field import over_Q
from .fgraphs import published_fgraphs, read_fgraphs
from .fourpoint import correlator, fgraph_sum, graph_values, polygon_distances, polygon_limit
from .generic import product, squared, tree
from .gradient import gradient
