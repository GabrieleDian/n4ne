// Value and gradient (reverse mode) of A_{n,k1} * A_{n,K-k1} at real points, in extended precision (called by src/n4ne/gradient.py).
// The recursion is the one of bcfw_body.hpp: every operation is recorded on a tape, which is then run backwards.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <deque>
#include <memory>
#include <vector>
#include <cstdint>
#include <stdexcept>
#include <omp.h>
// a namespace of its own: bcfw_body.hpp is also compiled with the elements of Z/p in the same library
namespace grad_tape {
using std::vector;
typedef uint64_t u64; typedef long double R;
static double now() { return 0; }
struct elem { R v; int id; elem(int x = 0) : v(x), id(-1) {} elem(R v_, int id_) : v(v_), id(id_) {} explicit operator bool() const { return v != 0; } };
struct Node { int a, b; R da, db; };
struct TapeF {
    vector<Node> t;
    elem put(R v, const elem& a, R da, const elem& b, R db) { t.push_back({a.id, b.id, da, db}); return elem(v, (int)t.size() - 1); }
    elem var(R v) { t.push_back({-1, -1, 0, 0}); return elem(v, (int)t.size() - 1); }
    elem one() const { return elem((R)1, -1); }
    elem add(const elem& a, const elem& b) { return put(a.v + b.v, a, 1, b, 1); }
    elem sub(const elem& a, const elem& b) { return put(a.v - b.v, a, 1, b, -1); }
    elem mul(const elem& a, const elem& b) { return put(a.v * b.v, a, b.v, b, a.v); }
    elem neg(const elem& a) { return put(-a.v, a, -1, elem(), 0); }
    elem inv(const elem& a) { R i = 1 / a.v; return put(i, a, -i * i, elem(), 0); }
};
static thread_local TapeF* F;
// The degree of the shifted twistors in the original ones grows geometrically with the depth, and at K = 8 they leave the range of the
// floating point numbers. They are multiplied by a constant power of two, which brings the largest component of z between 1/2 and 1.
template <class T> static void rescale(T& t) {
    R a = 0; int e;
    for (int j = 0; j < 4; j++) a = std::max(a, fabsl(t.z[j].v));
    if (a == 0 || !std::isfinite(a)) return;
    frexpl(a, &e); R c = ldexpl(1, -e);
    for (int j = 0; j < 4; j++) t.z[j] = F->put(t.z[j].v * c, t.z[j], c, elem(), 0);
    for (auto& x : t.coef) x = F->put(x.v * c, x, c, elem(), 0);
}
#define BCFW_RESCALE rescale
#include "bcfw_body.hpp"
#undef BCFW_RESCALE
// det of a K x K matrix and its inverse; false if singular
static bool detinv(const R* M, int K, R& d, R* I) {
    R a[8][16]; d = 1;
    for (int i = 0; i < K; i++) for (int j = 0; j < K; j++) { a[i][j] = M[i * K + j]; a[i][K + j] = i == j; }
    for (int c = 0; c < K; c++) {
        int p = c; for (int i = c; i < K; i++) if (fabsl(a[i][c]) > fabsl(a[p][c])) p = i;
        if (a[p][c] == 0) return false;
        if (p != c) { std::swap_ranges(a[p], a[p] + 2 * K, a[c]); d = -d; }
        d *= a[c][c]; R iv = 1 / a[c][c];
        for (int j = 0; j < 2 * K; j++) a[c][j] *= iv;
        for (int i = 0; i < K; i++) if (i != c && a[i][c] != 0) { R f = a[i][c]; for (int j = 0; j < 2 * K; j++) a[i][j] -= f * a[c][j]; }
    }
    for (int i = 0; i < K; i++) for (int j = 0; j < K; j++) I[i * K + j] = a[i][K + j];
    return true;
}
}
using namespace grad_tape;
// zw: n x (4 + K), the coordinates (zhat_i, w_i). grad: the same shape. mag: the sum of |terms|, to judge cancellations
extern "C" int n4ne_gradient(int n, int K, int k1, const R* zw, R* val, R* grad, R* mag) {
    if (n < 4 || K < 0 || K > 8 || K > n - 4 || k1 < 0 || k1 > K) return -1;
    TapeF fp; grad_tape::F = &fp;
    vector<Tw> tw(n);
    for (int i = 0; i < n; i++) { for (int c = 0; c < 4; c++) tw[i].z[c] = fp.var(zw[i * (4 + K) + c]); for (int c = 0; c < K; c++) tw[i].coef.push_back(fp.var(zw[i * (4 + K) + 4 + c])); }
    int k2 = K - k1;
    std::unique_ptr<Tree> T1(new_tree(0, K)), T2(new_tree(0, K));
    TermSet *A = T1->amp(tw, k1), *B = T2->amp(tw, k2);
    *val = 0; *mag = 0; std::fill(grad, grad + n * (4 + K), (R)0);
    if (!A || !B) return 0;
    Collect a(*T1, k1), b(*T2, k2);
    { vector<TermSet*> st{A}; walk(st, a); } { vector<TermSet*> st{B}; walk(st, b); }
    vector<R> adj(fp.t.size(), 0), M(K * K), I(K * K);
    auto acc = [&](const elem& e, R g) { if (e.id >= 0) adj[e.id] += g; };
    for (auto& s : a.out) for (auto& t : b.out) {
        for (int i = 0; i < k1 * K; i++) M[i] = s.second[i].v;
        for (int i = 0; i < k2 * K; i++) M[k1 * K + i] = t.second[i].v;
        R d; if (!detinv(M.data(), K, d, I.data())) continue;
        R d4 = d * d * d * d, c = s.first.v * t.first.v, v = c * d4;
        *val += v; *mag += fabsl(v);
        acc(s.first, t.first.v * d4); acc(t.first, s.first.v * d4);
        for (int i = 0; i < K; i++) for (int j = 0; j < K; j++) acc(i < k1 ? s.second[i * K + j] : t.second[(i - k1) * K + j], 4 * v * I[j * K + i]);
    }
    for (int i = (int)fp.t.size() - 1; i >= 0; i--) if (adj[i] != 0) { const Node& q = fp.t[i]; if (q.a >= 0) adj[q.a] += adj[i] * q.da; if (q.b >= 0) adj[q.b] += adj[i] * q.db; }
    for (int i = 0; i < n * (4 + K); i++) grad[i] = adj[i];
    return (int)fp.t.size();
}
