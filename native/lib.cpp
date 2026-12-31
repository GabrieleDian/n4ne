// libn4ne: tree superamplitudes, one-loop integrands and their products at generic points of bosonised space, mod p (called by src/n4ne/generic.py).
//
// Z_i = sum_a w_{ai} Y_a + sum_b zhat_{ib} E_b in a frame of determinant 1. The recursion runs on the 4 + K numbers (zhat_i, w_i), so
// each row of a diagram comes out as its K components C w^T, and the value is sum s det(C w^T)^4 (paper, section 2).
#include <mutex>
#include "oneloop.hpp"

static std::mutex one_call;                             // the field F is global: overlapping calls wait

// (zhat, w) of one point. Z: n x m, Y: K x m, m = K + 4 (Montgomery form).
static vector<Tw> project(const u64* Z, const u64* Y, int n, int K) {
    int m = K + 4;
    // reduce Y to pivot columns; the complement is spanned by the unit vectors of the free columns, one rescaled by 1/det
    vector<u64> A(Y, Y + (size_t)K * m), G((size_t)K * K, 0);          // A = G Y in reduced form
    for (int i = 0; i < K; i++) G[i * K + i] = F->one();
    vector<int> piv; vector<char> isp(m, 0);
    u64 d = F->one();
    int row = 0;
    for (int c = 0; c < m && row < K; c++) {
        int q = -1;
        for (int i = row; i < K; i++) if (A[i * m + c]) { q = i; break; }
        if (q < 0) continue;
        if (q != row) {
            for (int j = 0; j < m; j++) std::swap(A[q * m + j], A[row * m + j]);
            for (int j = 0; j < K; j++) std::swap(G[q * K + j], G[row * K + j]);
            d = F->neg(d);
        }
        u64 pv = A[row * m + c], iv = F->inv(pv);
        d = F->mul(d, pv);
        for (int j = 0; j < m; j++) A[row * m + j] = F->mul(A[row * m + j], iv);
        for (int j = 0; j < K; j++) G[row * K + j] = F->mul(G[row * K + j], iv);
        for (int i = 0; i < K; i++) if (i != row && A[i * m + c]) {
            u64 f = A[i * m + c];
            for (int j = 0; j < m; j++) A[i * m + j] = F->sub(A[i * m + j], F->mul(f, A[row * m + j]));
            for (int j = 0; j < K; j++) G[i * K + j] = F->sub(G[i * K + j], F->mul(f, G[row * K + j]));
        }
        piv.push_back(c); isp[c] = 1; row++;
    }
    if (row < K) throw std::runtime_error("Y has rank < K");
    vector<int> fr;
    for (int c = 0; c < m; c++) if (!isp[c]) fr.push_back(c);
    // det(Y; e_fr0, .., e_fr3) = d * sign(piv, fr); zhat_0 is multiplied by that determinant (E_0 = e_fr0 / det)
    int inv = 0;
    for (int c : piv) for (int f : fr) if (c > f) inv ^= 1;
    if (inv) d = F->neg(d);
    vector<Tw> tw(n);
    for (int i = 0; i < n; i++) {
        const u64* z = Z + (size_t)i * m;
        for (int b = 0; b < 4; b++) {
            u64 v = z[fr[b]];
            for (int a = 0; a < K; a++) v = F->sub(v, F->mul(z[piv[a]], A[a * m + fr[b]]));
            tw[i].z[b] = b ? v : F->mul(v, d);
        }
        tw[i].coef.assign(K, 0);                                        // w = z_piv G (coordinates along the given Y)
        for (int j = 0; j < K; j++) for (int a = 0; a < K; a++)
            tw[i].coef[j] = F->add(tw[i].coef[j], F->mul(z[piv[a]], G[a * K + j]));
    }
    return tw;
}

// The loop line l = (A B) of a one-loop integrand is given by two more vectors of the (K+4)-dimensional space.
// out[q] = (A_{n,k1} * A_{n,K-k1})(Z_q, Y_q) mod p, with A_{n,0} = 1, so k1 = 0 gives A_{n,K} itself.
// Z: npts x n x (K+4), Y: npts x K x (K+4), integers in [0, p). bad[q] = 1: a denominator vanishes at that point.
// Returns 0, or -1 for bad arguments.
extern "C" int n4ne_product(int n, int K, int k1, u64 p, long npts, const u64* Z, const u64* Y, int threads, u64* out,
                            unsigned char* bad) {
    if (n < 4 || K < 0 || K > n - 4 || k1 < 0 || k1 > K || threads < 1) return -1;
    std::lock_guard<std::mutex> lock(one_call);
    try {
        Fp fp(p);
        F = &fp;
        if (2 * k1 > K) k1 = K - k1;                                     // the product is commutative; collect the smaller sector
        size_t nz = (size_t)n * (K + 4), ny = (size_t)K * (K + 4);
        int inner = npts >= threads ? 1 : threads, outer = npts >= threads ? threads : 1;
        #pragma omp parallel for schedule(dynamic, 1) num_threads(outer)
        for (long q = 0; q < npts; q++) {
            bad[q] = 0; out[q] = 0;
            try {
                vector<u64> z(nz), y(ny);
                for (size_t i = 0; i < nz; i++) z[i] = F->from_u64(Z[q * nz + i]);
                for (size_t i = 0; i < ny; i++) y[i] = F->from_u64(Y[q * ny + i]);
                out[q] = F->to_int(pair_sum(project(z.data(), y.data(), n, K), 0, K, k1, inner).val);
            } catch (std::exception&) { bad[q] = 1; }
        }
    } catch (std::exception&) { return -1; }
    return 0;
}

// out[q] = (L_{n,k1}(A B) * A_{n,K-k1})(Z_q, Y_q) mod p, with L_{n,k1} the one-loop integrand divided by the MHV tree (oneloop.hpp).
// AB: npts x 2 x (K+4). xseed selects the auxiliary line X, of which the result does not depend. The rest as in n4ne_product.
extern "C" int n4ne_oneloop(int n, int K, int k1, u64 p, long npts, const u64* Z, const u64* Y, const u64* AB, u64 xseed, int threads,
                            u64* out, unsigned char* bad) {
    if (n < 4 || K < 0 || K > n - 4 || k1 < 0 || k1 > K || threads < 1) return -1;
    std::lock_guard<std::mutex> lock(one_call);
    try {
        Fp fp(p);
        F = &fp;
        const int m = K + 4;
        size_t nz = (size_t)n * m, ny = (size_t)K * m;
        int inner = npts >= threads ? 1 : threads, outer = npts >= threads ? threads : 1;
        #pragma omp parallel for schedule(dynamic, 1) num_threads(outer)
        for (long q = 0; q < npts; q++) {
            bad[q] = 0; out[q] = 0;
            try {
                vector<u64> z(nz + 2 * m), y(ny);
                for (size_t i = 0; i < nz; i++) z[i] = F->from_u64(Z[q * nz + i]);
                for (int i = 0; i < 2 * m; i++) z[nz + i] = F->from_u64(AB[q * 2 * m + i]);
                for (size_t i = 0; i < ny; i++) y[i] = F->from_u64(Y[q * ny + i]);
                vector<Tw> tw = project(z.data(), y.data(), n + 2, K);
                rat::Line ab = rat::line(tw[n].z, tw[n + 1].z), X;
                u64 st = xseed * 0x9E3779B97F4A7C15ULL + 1, v[2][4];
                for (auto& r : v) for (u64& x : r) { st ^= st << 13; st ^= st >> 7; st ^= st << 17; x = F->from_u64(st); }
                X = rat::line(v[0], v[1]);
                tw.resize(n);
                out[q] = F->to_int(loop_tree_sum(tw, ab, X, K, k1, inner));
            } catch (std::exception&) { bad[q] = 1; }
        }
    } catch (std::exception&) { return -1; }
    return 0;
}
