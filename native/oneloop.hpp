// One-loop integrands from their quadruple cuts (src/n4ne/oneloop.py is the reference and explains the formula):
//   L_{n,k}(l) = sum_boxes sum_{i=1,2} R_{b,i} (J_b(l_i) - e_b(l)) / (2 prod <l a>),   e_b(l) = eps(X, b, l) / <X l>.
// A four-mass box whose two cut lines are not rational mod p is evaluated over F_{p^2}, and enters as a trace.
#pragma once
#include <array>
#include "bcfw.hpp"

namespace quad {                                        // F_{p^2} = F_p(w), w^2 = d a non-square
struct elem {
    u64 a, b;
    elem(int x = 0) : a(0), b(0) { if (x) throw std::logic_error("elem(int) is for 0"); }
    elem(u64 a_, u64 b_) : a(a_), b(b_) {}
    explicit operator bool() const { return a || b; }
};
struct Fp2 {
    const Fp& f; u64 d;
    Fp2(const Fp& f_, u64 d_) : f(f_), d(d_) {}
    elem one() const { return elem(f.one(), 0); }
    elem add(const elem& x, const elem& y) const { return elem(f.add(x.a, y.a), f.add(x.b, y.b)); }
    elem sub(const elem& x, const elem& y) const { return elem(f.sub(x.a, y.a), f.sub(x.b, y.b)); }
    elem neg(const elem& x) const { return elem(f.neg(x.a), f.neg(x.b)); }
    elem mul(const elem& x, const elem& y) const {
        u64 aa = f.mul(x.a, y.a), bb = f.mul(x.b, y.b);
        u64 ab = f.sub(f.mul(f.add(x.a, x.b), f.add(y.a, y.b)), f.add(aa, bb));
        return elem(f.add(aa, f.mul(bb, d)), ab);
    }
    elem inv(const elem& x) const {
        u64 i = f.inv(f.sub(f.mul(x.a, x.a), f.mul(d, f.mul(x.b, x.b))));
        return elem(f.mul(x.a, i), f.neg(f.mul(x.b, i)));
    }
    u64 trace(const elem& x) const { return f.add(x.a, x.a); }
};
static thread_local Fp2* F;
#include "bcfw_body.hpp"
#include "oneloop_body.hpp"
}  // namespace quad

namespace rat {
#include "oneloop_body.hpp"
}

// a square root of a (Montgomery form) mod p; false if a is a non-square
static bool fp_sqrt(u64 a, u64& r) {
    const u64 p = F->p;
    if (!a) { r = 0; return true; }
    if (F->pow(a, (p - 1) / 2) != F->one()) return false;
    u64 q = p - 1; int s = 0;
    while (!(q & 1)) { q >>= 1; s++; }
    u64 z = F->from_u64(2);
    while (F->pow(z, (p - 1) / 2) == F->one()) z = F->add(z, F->one());
    u64 c = F->pow(z, q), t = F->pow(a, q);
    r = F->pow(a, (q + 1) / 2);
    int m = s;
    while (t != F->one()) {
        int i = 0;
        for (u64 u = t; u != F->one(); u = F->mul(u, u)) i++;
        u64 b = c;
        for (int j = 0; j < m - i - 1; j++) b = F->mul(b, b);
        m = i; c = F->mul(b, b); t = F->mul(t, c); r = F->mul(r, b);
    }
    return true;
}

// two vectors u, w spanning the lines l with <l L_i> = 0
static void cut_span(const rat::Line L[4], rat::Line& u, rat::Line& w) {
    u64 M[4][6];
    for (int i = 0; i < 4; i++) {
        const rat::Line& r = L[i];
        u64 v[6] = {r[5], F->neg(r[4]), r[3], r[2], F->neg(r[1]), r[0]};
        std::copy(v, v + 6, M[i]);
    }
    int piv[4], row = 0;
    bool isp[6] = {0};
    for (int c = 0; c < 6 && row < 4; c++) {
        int q = row;
        while (q < 4 && !M[q][c]) q++;
        if (q == 4) continue;
        std::swap_ranges(M[q], M[q] + 6, M[row]);
        u64 iv = F->inv(M[row][c]);
        for (int j = 0; j < 6; j++) M[row][j] = F->mul(M[row][j], iv);
        for (int i = 0; i < 4; i++) if (i != row && M[i][c]) {
            u64 f = M[i][c];
            for (int j = 0; j < 6; j++) M[i][j] = F->sub(M[i][j], F->mul(f, M[row][j]));
        }
        piv[row++] = c; isp[c] = true;
    }
    if (row < 4) throw std::runtime_error("the lines of a box are dependent");
    rat::Line* out[2] = {&u, &w};
    int k = 0;
    for (int c = 0; c < 6; c++) if (!isp[c]) {
        out[k]->fill(0);
        (*out[k])[c] = F->one();
        for (int i = 0; i < 4; i++) (*out[k])[piv[i]] = F->neg(M[i][c]);
        k++;
    }
}

// (one-loop A_{n,k1}) * (tree A_{n,K-k1}) at the loop line ab; tw: the projected external twistors, X: the auxiliary line
static u64 loop_tree_sum(const vector<Tw>& tw, const rat::Line& ab, const rat::Line& X, int K, int k1, int threads) {
    const int n = tw.size();
    vector<rat::Line> L(n);
    vector<u64> d(n);
    for (int i = 0; i < n; i++) { L[i] = rat::line(tw[(i + n - 1) % n].z, tw[i].z); d[i] = rat::dot(ab, L[i]); }
    const u64 dx = rat::dot(ab, X), half = F->inv(F->from_u64(2));
    rat::CutTree R(tw, K);
    std::unique_ptr<Tree> own(R.T);
    std::unique_ptr<quad::Fp2> f2;
    std::unique_ptr<quad::CutTree> Q;
    std::unique_ptr<quad::Tree> ownq;
    u64 ns = 0;                                         // the non-square that defines F_{p^2}
    auto lift = [](u64 x) { return quad::elem(x, 0); };
    auto lift_tw = [&]() {
        vector<quad::Tw> t(n);
        for (int i = 0; i < n; i++) { for (int c = 0; c < 4; c++) t[i].z[c] = lift(tw[i].z[c]); for (u64 x : tw[i].coef) t[i].coef.push_back(lift(x)); }
        return t;
    };
    int b[4];
    for (b[0] = 0; b[0] < n; b[0]++) for (b[1] = b[0] + 1; b[1] < n; b[1]++) for (b[2] = b[1] + 1; b[2] < n; b[2]++) for (b[3] = b[2] + 1; b[3] < n; b[3]++) {
        rat::Line B[4] = {L[b[0]], L[b[1]], L[b[2]], L[b[3]]}, u, w;
        u64 den = F->mul(half, F->inv(F->mul(F->mul(d[b[0]], d[b[1]]), F->mul(d[b[2]], d[b[3]]))));
        cut_span(B, u, w);
        const rat::Line* E[6] = {&X, &B[0], &B[1], &B[2], &B[3], &ab};
        const u64 e0 = F->mul(rat::det6(E), F->inv(dx));
        u64 a = rat::dot(w, w), h = rat::dot(u, w), c = rat::dot(u, u);           // <u + t w, u + t w> = a t^2 + 2 h t + c
        if (!a) { std::swap(u, w); std::swap(a, c); }
        if (!a) { for (int q = 0; q < 6; q++) w[q] = F->add(w[q], u[q]); a = F->add(h, h); }     // c = 0 as well: <u,u> = 0
        u64 D = F->sub(F->mul(h, h), F->mul(a, c)), r;
        if (!D) throw std::runtime_error("the two cut lines coincide");
        if (fp_sqrt(D, r)) {
            for (int sg = 0; sg < 2; sg++) {
                rat::Line l;
                u64 t = F->sub(sg ? F->neg(r) : r, h);
                for (int q = 0; q < 6; q++) l[q] = F->add(F->mul(u[q], a), F->mul(w[q], t));
                R.add_residue(b, l, B, den, e0, k1);
            }
        } else {
            if (!Q) {
                ns = D;
                f2.reset(new quad::Fp2(*F, ns)); quad::F = f2.get();
                Q.reset(new quad::CutTree(lift_tw(), K)); ownq.reset(Q->T);
            }
            u64 q0;                                     // sqrt(D) = q0 w with q0^2 = D / ns
            if (!fp_sqrt(F->mul(D, F->inv(ns)), q0)) throw std::logic_error("ratio of two non-squares");
            quad::Line l, BB[4];
            for (int q = 0; q < 6; q++) {
                l[q] = quad::elem(F->sub(F->mul(u[q], a), F->mul(w[q], h)), F->mul(w[q], q0));
                for (int t = 0; t < 4; t++) BB[t][q] = lift(B[t][q]);
            }
            Q->add_residue(b, l, BB, lift(den), lift(e0), k1);
        }
    }
    const int k2 = K - k1;
    u64 val = 0;
    Built A = R.built();
    if (A.A) {
        Built C = build(tw, 0, K, k2);
        std::unique_ptr<Tree> ownc(C.T);
        if (C.A) val = (A.A->count <= C.A->count ? pair_sum(A, C, K, k1, threads) : pair_sum(C, A, K, k2, threads)).val;
    }
    if (Q) {
        quad::Built A2 = Q->built();
        if (A2.A) {
            quad::Built C = quad::build(Q->tw, 0, K, k2);
            std::unique_ptr<quad::Tree> ownc(C.T);
            if (C.A) val = F->add(val, f2->trace((A2.A->count <= C.A->count ? quad::pair_sum(A2, C, K, k1, 1) : quad::pair_sum(C, A2, K, k2, 1)).val));
        }
    }
    return val;
}
