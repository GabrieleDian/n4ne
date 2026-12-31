// Body of bcfw.hpp: see there. Needs the element type `elem` and the arithmetic object F.
// ---------------------------------------------------------------- twistors and BCFW tree
struct Tw { vector<elem> coef; elem z[4]; };

// <a b c d> by Laplace expansion in 2 x 2 minors (30 products, no inverse)
static elem det4(const Tw& a, const Tw& b, const Tw& c, const Tw& d) {
    auto m = [](const Tw& x, const Tw& y, int i, int j) { return F->sub(F->mul(x.z[i], y.z[j]), F->mul(x.z[j], y.z[i])); };
    elem v = F->mul(m(a, b, 0, 1), m(c, d, 2, 3));
    v = F->sub(v, F->mul(m(a, b, 0, 2), m(c, d, 1, 3)));
    v = F->add(v, F->mul(m(a, b, 0, 3), m(c, d, 1, 2)));
    v = F->add(v, F->mul(m(a, b, 1, 2), m(c, d, 0, 3)));
    v = F->sub(v, F->mul(m(a, b, 1, 3), m(c, d, 0, 2)));
    return F->add(v, F->mul(m(a, b, 2, 3), m(c, d, 0, 1)));
}
static Tw lin(const elem& x, const Tw& a, const elem& y, const Tw& b) {
    Tw t; t.coef.resize(a.coef.size());
    for (size_t i = 0; i < a.coef.size(); i++) t.coef[i] = F->add(F->mul(x, a.coef[i]), F->mul(y, b.coef[i]));
    for (int j = 0; j < 4; j++) t.z[j] = F->add(F->mul(x, a.z[j]), F->mul(y, b.z[j]));
    return t;
}
// (a b) cap (c d e) = a <b c d e> - b <a c d e>
static Tw cap(const Tw& a, const Tw& b, const Tw& c, const Tw& d, const Tw& e) {
    return lin(det4(b, c, d, e), a, F->neg(det4(a, c, d, e)), b);
}

struct TermSet;
struct Alt {
    int kind;          // 0 = MHV (no rows), 1 = SUB (all of `sub`), 2 = PROD (row, then L terms, then R terms), 3 = CUT (oneloop.hpp)
    elem s;            // PROD: the R-invariant's scalar; CUT: the scalar of the residue
    int row;           // PROD: index into Tree::rows
    TermSet *sub, *L, *R;
    vector<int> rs;                 // CUT: its rows
    vector<TermSet*> sets;          // CUT: the trees at the corners
};
struct TermSet { vector<Alt> alts; u64 count = 0; };

struct Tree {
    int off, r;                     // a row keeps the entries off .. off+r-1 of Tw::coef
    vector<elem> rows;              // row i: r entries
    std::deque<TermSet> sets;
    TermSet* mhv;
    long calls = 0;

    TermSet* amp(const vector<Tw>& tw, int k) {
        int m = tw.size();
        if (k == 0) return mhv;
        if (k < 0 || k > m - 4) return nullptr;
        calls++;
        sets.emplace_back();
        TermSet* out = &sets.back();
        vector<Tw> head(tw.begin(), tw.end() - 1);
        if (TermSet* sub = amp(head, k)) out->alts.push_back({1, 0, -1, sub, nullptr, nullptr, {}, {}});
        const Tw &z1 = tw[0], &zn1 = tw[m - 2], &zn = tw[m - 1];
        for (int j = 2; j <= m - 3; j++) {
            const Tw &zj = tw[j - 1], &zj1 = tw[j];
            // R-invariant [zj zj1 zn1 zn z1]
            const Tw* q[5] = {&zj, &zj1, &zn1, &zn, &z1};
            elem b[5];
            for (int a = 0; a < 5; a++) b[a] = det4(*q[(a + 1) % 5], *q[(a + 2) % 5], *q[(a + 3) % 5], *q[(a + 4) % 5]);
            elem den = F->one();
            for (int a = 0; a < 5; a++) den = F->mul(den, b[a]);
            elem s = F->inv(den);
            int rid = -1;
            Tw ij = cap(zj, zj1, zn1, zn, z1), nhat = cap(zn, zn1, zj, zj1, z1);
#ifdef BCFW_RESCALE
            BCFW_RESCALE(ij); BCFW_RESCALE(nhat);              // floating point only (grad.cpp); the terms have weight zero in every twistor
#endif
            vector<Tw> left(tw.begin(), tw.begin() + j); left.push_back(ij);
            vector<Tw> right; right.push_back(ij);
            for (int i = j; i < m - 1; i++) right.push_back(tw[i]);
            right.push_back(nhat);
            for (int kl = 0; kl < k; kl++) {
                TermSet* L = amp(left, kl);
                if (!L) continue;
                TermSet* R = amp(right, k - 1 - kl);
                if (!R) continue;
                if (rid < 0) {
                    rid = rows.size() / r;
                    for (int c = off; c < off + r; c++) {
                        elem v = 0;
                        for (int a = 0; a < 5; a++) v = F->add(v, F->mul(b[a], q[a]->coef[c]));
                        rows.push_back(v);
                    }
                }
                out->alts.push_back({2, s, rid, nullptr, L, R, {}, {}});
            }
        }
        if (out->alts.empty()) return nullptr;
        return out;
    }
    u64 count(TermSet* t) {
        if (!t) return 0;
        if (t->count) return t->count;
        u64 c = 0;
        for (auto& a : t->alts) {
            u64 m = a.kind == 0 ? 1 : a.kind == 1 ? count(a.sub) : a.kind == 2 ? count(a.L) * count(a.R) : 1;
            for (TermSet* q : a.sets) m *= count(q);
            c += m;
        }
        return t->count = c;
    }
};

// Enumerate every term of a TermSet as its sequence of rows (DFS with an explicit stack of pending sets).
// Visitor: push(row_id, s) -> bool (false = prune the subtree), pop(), factor(s), unfactor(), leaf().
template <class V>
static void walk(vector<TermSet*>& stack, V& vis) {
    if (stack.empty()) { vis.leaf(); return; }
    TermSet* t = stack.back();
    stack.pop_back();
    for (auto& a : t->alts) {
        if (a.kind == 0) {
            walk(stack, vis);
        } else if (a.kind == 1) {
            stack.push_back(a.sub);
            walk(stack, vis);
            stack.pop_back();
        } else if (a.kind == 3) {
            size_t q = 0;
            vis.factor(a.s);
            while (q < a.rs.size() && vis.push(a.rs[q], F->one())) q++;
            if (q == a.rs.size()) {
                stack.insert(stack.end(), a.sets.begin(), a.sets.end());
                walk(stack, vis);
                stack.resize(stack.size() - a.sets.size());
            }
            while (q--) vis.pop();
            vis.unfactor();
        } else {
            if (vis.push(a.row, a.s)) {
                stack.push_back(a.R);
                stack.push_back(a.L);
                walk(stack, vis);
                stack.pop_back();
                stack.pop_back();
                vis.pop();
            }
        }
    }
    stack.push_back(t);
}

// Collect the sigma terms (scalar, k1 x r matrix).
struct Collect {
    const Tree& T; int k;
    vector<elem> cur; vector<elem> sc{0};
    vector<std::pair<elem, vector<elem>>> out;
    Collect(const Tree& t, int k_) : T(t), k(k_) { sc[0] = F->one(); }
    void factor(const elem& s) { sc.push_back(F->mul(sc.back(), s)); }
    void unfactor() { sc.pop_back(); }
    bool push(int row, const elem& s) {
        cur.insert(cur.end(), T.rows.begin() + (size_t)row * T.r, T.rows.begin() + (size_t)(row + 1) * T.r);
        sc.push_back(F->mul(sc.back(), s));
        return true;
    }
    void pop() { cur.resize(cur.size() - T.r); sc.pop_back(); }
    void leaf() { out.push_back({sc.back(), cur}); }
};

// Sum over tau of s_tau det(M_tau H)^4 for a fixed k2 x ... projection; rows pre-projected into proj (k2 each).
struct Elim {
    int k2;
    const vector<elem>* proj;
    vector<elem> w;                 // reduced rows, k2 x k2
    vector<int> pc;                 // pivot column of each row
    vector<char> used;              // column used as a pivot
    vector<elem> num, den, sc;      // per depth: det numerator, denominator (scale factors), scalar product
    elem SN, SD;                    // the running sum, as a fraction
    u64 leaves = 0;
    Elim(int k2_, const vector<elem>* pr) : k2(k2_), proj(pr), w(k2_ * k2_), pc(k2_), used(k2_, 0) {
        num.push_back(F->one()); den.push_back(F->one()); sc.push_back(F->one());
        SN = 0; SD = F->one();
    }
    // lazy projection: proj row q = rows[q] . H, computed on first use for the current sigma (stamp)
    const vector<elem>* rows = nullptr; const vector<elem>* H = nullptr; int r = 0;
    vector<elem>* cache = nullptr; vector<int>* stamp = nullptr; int cur = 0;
    u64 projected = 0;
    const elem* project(int q) {
        elem* dst = &(*cache)[(size_t)q * k2];
        if ((*stamp)[q] != cur) {
            const elem* row = &(*rows)[(size_t)q * r];
            for (int f = 0; f < k2; f++) {
                elem v = 0;
                for (int a = 0; a < r; a++) v = F->add(v, F->mul(row[a], (*H)[(size_t)a * k2 + f]));
                dst[f] = v;
            }
            (*stamp)[q] = cur;
            projected++;
        }
        return dst;
    }
    void factor(const elem& s) { sc.push_back(F->mul(sc.back(), s)); }
    void unfactor() { sc.pop_back(); }
    bool push(int row, const elem& s) {
        int t = num.size() - 1;
        elem* v = &w[t * k2];
        const elem* src = project(row);
        for (int j = 0; j < k2; j++) v[j] = src[j];
        elem scale = F->one();
        for (int i = 0; i < t; i++) {
            const elem* wi = &w[i * k2];
            elem b = v[pc[i]];
            if (!b) continue;
            elem a = wi[pc[i]];
            for (int j = 0; j < k2; j++) v[j] = F->sub(F->mul(a, v[j]), F->mul(b, wi[j]));
            scale = F->mul(scale, a);
        }
        int c = -1;
        for (int j = 0; j < k2; j++) if (!used[j] && v[j]) { c = j; break; }
        if (c < 0) return false;                       // det = 0 for the whole subtree
        pc[t] = c; used[c] = 1;
        num.push_back(F->mul(num.back(), v[c]));
        den.push_back(F->mul(den.back(), scale));
        sc.push_back(F->mul(sc.back(), s));
        return true;
    }
    void pop() { num.pop_back(); den.pop_back(); sc.pop_back(); used[pc[num.size() - 1]] = 0; }
    void leaf() {
        elem n2 = F->mul(num.back(), num.back()), d2 = F->mul(den.back(), den.back());
        elem n4 = F->mul(F->mul(n2, n2), sc.back()), d4 = F->mul(d2, d2);
        SN = F->add(F->mul(SN, d4), F->mul(n4, SD));
        SD = F->mul(SD, d4);
        leaves++;
    }
};

// H (r x k2, column-major per free column) with M H = 0 and lambda = det(M[:, pivots]), for a k1 x r matrix M.
static bool kernel(const vector<elem>& M0, int k1, int r, vector<elem>& H, elem& lambda) {
    vector<elem> M = M0;
    vector<int> piv;
    lambda = F->one();
    int row = 0;
    for (int c = 0; c < r && row < k1; c++) {
        int p = -1;
        for (int i = row; i < k1; i++) if (M[i * r + c]) { p = i; break; }
        if (p < 0) continue;
        if (p != row) for (int j = 0; j < r; j++) std::swap(M[row * r + j], M[p * r + j]);
        elem pv = M[row * r + c], ipv = F->inv(pv);
        lambda = F->mul(lambda, pv);
        for (int j = 0; j < r; j++) M[row * r + j] = F->mul(M[row * r + j], ipv);
        for (int i = 0; i < k1; i++) if (i != row && M[i * r + c]) {
            elem f = M[i * r + c];
            for (int j = 0; j < r; j++) M[i * r + j] = F->sub(M[i * r + j], F->mul(f, M[row * r + j]));
        }
        piv.push_back(c);
        row++;
    }
    if (row < k1) return false;
    vector<char> isp(r, 0);
    for (int c : piv) isp[c] = 1;
    int k2 = r - k1, f = 0;
    H.assign((size_t)r * k2, 0);       // H[a * k2 + f]
    for (int c = 0; c < r; c++) {
        if (isp[c]) continue;
        H[(size_t)c * k2 + f] = F->one();
        for (int i = 0; i < k1; i++) H[(size_t)piv[i] * k2 + f] = F->neg(M[i * r + c]);
        f++;
    }
    return true;
}

struct Built { Tree* T; TermSet* A; double secs; };
static Tree* new_tree(int off, int r) {
    Tree* T = new Tree;
    T->off = off; T->r = r;
    T->sets.emplace_back(); T->mhv = &T->sets.back(); T->mhv->alts.push_back({0, 0, -1, nullptr, nullptr, nullptr, {}, {}});
    return T;
}
static Built build(const vector<Tw>& tw, int off, int r, int k) {
    double t0 = now();
    std::unique_ptr<Tree> T(new_tree(off, r));       // amp throws at a point where a denominator vanishes
    TermSet* A = T->amp(tw, k);
    T->count(A);
    return {T.release(), A, now() - t0};
}

struct PairSum { elem val; u64 count1, count2, leaves, projected; size_t rows2, sigma; double build1, build2, walk; long calls1, calls2; };

// sum over sigma in B1 (k1 rows), tau in B2 (r - k1 rows) of s_sigma s_tau det([M_sigma; M_tau])^4 (r x r)
static PairSum pair_sum(const Built& B1, const Built& B2, int r, int k1, int threads) {
    int k2 = r - k1;
    PairSum P{};
    if (!B1.A || !B2.A) return P;                   // a sector that does not exist
    Tree &T1 = *B1.T, &T2 = *B2.T;
    size_t nrows2 = T2.rows.size() / std::max(r, 1);
    Collect col(T1, k1);
    vector<TermSet*> st{B1.A};
    walk(st, col);
    auto& sig = col.out;
    elem SN = 0, SD = F->one();
    u64 leaves = 0, projected = 0;
    double tw0 = now();
    #pragma omp parallel num_threads(threads)
    {
        elem sn = 0, sd = F->one();
        u64 lv = 0, pj = 0;
        vector<elem> H, cache(nrows2 * (size_t)k2);
        vector<int> stamp(nrows2, -1);
        #pragma omp for schedule(dynamic, 1)
        for (long si = 0; si < (long)sig.size(); si++) {
            elem lam;
            if (!kernel(sig[si].second, k1, r, H, lam)) continue;     // singular sigma: contributes 0
            Elim E(k2, nullptr);
            E.rows = &T2.rows; E.H = &H; E.r = r; E.cache = &cache; E.stamp = &stamp; E.cur = (int)si;
            vector<TermSet*> st2{B2.A};
            walk(st2, E);
            lv += E.leaves; pj += E.projected;
            elem l2 = F->mul(lam, lam);
            elem w = F->mul(sig[si].first, F->mul(l2, l2));
            elem a = F->mul(w, E.SN);
            sn = F->add(F->mul(sn, E.SD), F->mul(a, sd));
            sd = F->mul(sd, E.SD);
        }
        #pragma omp critical
        {
            SN = F->add(F->mul(SN, sd), F->mul(sn, SD));
            SD = F->mul(SD, sd);
            leaves += lv; projected += pj;
        }
    }
    P.walk = now() - tw0;
    P.val = F->mul(SN, F->inv(SD));
    P.count1 = B1.A->count; P.count2 = B2.A->count; P.leaves = leaves; P.projected = projected; P.rows2 = nrows2;
    P.sigma = sig.size(); P.build1 = B1.secs; P.build2 = B2.secs; P.calls1 = T1.calls; P.calls2 = T2.calls;
    return P;
}

// the same for A_{k1} and A_{r-k1} at the twistors tw, coordinates off .. off+r-1
static PairSum pair_sum(const vector<Tw>& tw, int off, int r, int k1, int threads) {
    Built B1 = build(tw, off, r, k1);
    std::unique_ptr<Tree> own1(B1.T);
    Built B2 = build(tw, off, r, r - k1);
    std::unique_ptr<Tree> own2(B2.T);
    return pair_sum(B1, B2, r, k1, threads);
}
