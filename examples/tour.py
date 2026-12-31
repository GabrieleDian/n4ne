"""A tour of n4ne: a tree, a product, a one-loop integrand, the correlator, and the relation between them. Runs in a few seconds."""
import random

from n4ne import correlator, over_Q, polygon_distances, polygon_limit, product, published_fgraphs, squared, tree

p = 2147483647                                                          # exact arithmetic mod p (odd, below 2^62; below 2^31 for the correlator)
rng = random.Random(1)
matrix = lambda rows, cols: [[rng.randrange(-20, 21) for _ in range(cols)] for _ in range(rows)]

# 1. Trees: A_{n,K} at a point of bosonised space, Z with n rows and Y with K rows of length K + 4, divided by the MHV tree
n, K = 8, 2
Z, Y = matrix(n, K + 4), matrix(K, K + 4)
print("A_{8,2}             =", tree(Z, Y, p), "mod p")
print("                    =", over_Q(lambda q: tree(Z, Y, q)))

# 2. Products: A_{8,1} * A_{8,1} lives in the same space as A_{8,2}. It is not the product of two numbers A_{8,1}
print("A_{8,1} * A_{8,1}   =", product(Z, Y, 1, p), "mod p")
print("(A^2)_{8,2}         =", squared(Z, Y, p), "mod p")

# 3. One loop: the same functions with the loop line (A B)
AB = matrix(2, K + 4)
print("L_{8,2}(A B)        =", tree(Z, Y, p, loop=AB), "mod p")

# 4. The four-point correlator at four loops, at a generic point: 8 points X_i, each a pair of vectors of length 16
graphs = published_fgraphs(4)
X, Yc = [matrix(2, 16) for _ in range(8)], matrix(12, 16)
print("correlator, 4 loops =", correlator(X, Yc, graphs, p), "mod p")

# 5. The light-like limit of the correlator is the squared amplitude of degree n - 4 over twice the anti-MHV tree
K = n - 4
Z, Y, AB = matrix(n, n), matrix(K, n), matrix(2, n)
trees = squared(Z, Y, p) * pow(2 * tree(Z, Y, p), -1, p) % p
limit = polygon_limit(polygon_distances(Z, Y, p), n, graphs, p)        # x_i is the line (i-1 i), projected through Y
print("tree level:", trees, "=", limit)
assert trees == limit

# 6. The same with one free point, the loop line (A B): the one-loop integrand squared, from the five-loop correlator
loops = squared(Z, Y, p, loop=AB) * pow(2 * tree(Z, Y, p), -1, p) % p
limit = polygon_limit(polygon_distances(Z, Y, p, loop=AB), n + 1, published_fgraphs(5), p, k=n)
print("one loop:  ", loops, "=", limit)
assert loops == limit
