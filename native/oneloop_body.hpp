// Body of oneloop.hpp: the residues of the one-loop integrand on a quadruple cut, for elements `elem` with the arithmetic *F.
typedef std::array<elem, 6> Line;                       // Pluecker coordinates (01, 02, 03, 12, 13, 23)
typedef std::array<elem, 4> Vec;
static const int PA[6] = {0, 0, 0, 1, 1, 2}, PB[6] = {1, 2, 3, 2, 3, 3};

static elem add(const elem& a, const elem& b) { return F->add(a, b); }
static elem sub(const elem& a, const elem& b) { return F->sub(a, b); }
static elem mul(const elem& a, const elem& b) { return F->mul(a, b); }
template <class V> static Line line(const V& a, const V& b) {
    Line l;
    for (int q = 0; q < 6; q++) l[q] = sub(mul(a[PA[q]], b[PB[q]]), mul(a[PB[q]], b[PA[q]]));
    return l;
}
static elem dot(const Line& u, const Line& v) {
    elem s = add(add(mul(u[0], v[5]), mul(u[2], v[3])), add(mul(u[3], v[2]), mul(u[5], v[0])));
    return sub(s, add(mul(u[1], v[4]), mul(u[4], v[1])));
}
// fraction-free elimination would do; the matrices are at most 6 x 6
static elem detn(vector<elem> m, int k) {
    elem d = F->one();
    for (int c = 0; c < k; c++) {
        int q = c;
        while (q < k && !m[q * k + c]) q++;
        if (q == k) return 0;
        if (q != c) { for (int j = 0; j < k; j++) std::swap(m[c * k + j], m[q * k + j]); d = F->neg(d); }
        elem ip = F->inv(m[c * k + c]);
        d = mul(d, m[c * k + c]);
        for (int i = c + 1; i < k; i++) {
            elem f = mul(m[i * k + c], ip);
            if (!f) continue;
            for (int j = c + 1; j < k; j++) m[i * k + j] = sub(m[i * k + j], mul(f, m[c * k + j]));
        }
    }
    return d;
}
static elem det6(const Line* L[6]) {
    vector<elem> m;
    for (int i = 0; i < 6; i++) m.insert(m.end(), L[i]->begin(), L[i]->end());
    return detn(m, 6);
}
// l ^ z: zero iff z lies on l
static Vec wedge(const Line& l, const elem* z) {
    static const int T[4][6] = {{0, 2, 1, 1, 3, 0}, {0, 3, 2, 1, 4, 0}, {1, 3, 2, 2, 5, 0}, {3, 3, 4, 2, 5, 1}};     // q_ij z_k - q_ik z_j + q_jk z_i
    Vec w;
    for (int t = 0; t < 4; t++) w[t] = add(sub(mul(l[T[t][0]], z[T[t][1]]), mul(l[T[t][2]], z[T[t][3]])), mul(l[T[t][4]], z[T[t][5]]));
    return w;
}
// det of the four conditions <l L_i> = 0 with respect to l, measure <AB d^2A><AB d^2B>
static elem jacobian(const Line& l, const Line L[4]) {
    elem m[4][4];
    for (int i = 0; i < 4; i++) m[i][i] = 0;
    for (int q = 0; q < 6; q++) { m[PA[q]][PB[q]] = l[q]; m[PB[q]][PA[q]] = F->neg(l[q]); }
    int q = 0;
    while (!l[q]) q++;
    Vec a, b;                                           // two points with a ^ b = l
    elem iv = F->inv(l[q]);
    for (int i = 0; i < 4; i++) { a[i] = m[PA[q]][i]; b[i] = mul(m[PB[q]][i], iv); }
    // l_q = l_{PA PB} != 0, so the unit vectors of the other two coordinates complete the basis: V = det(a, b, e_c, e_d) = +- l_q
    int c = 0, d = 3;
    while (c == PA[q] || c == PB[q]) c++;
    while (d == PA[q] || d == PB[q]) d--;
    Vec e{0, 0, 0, 0}, f{0, 0, 0, 0};
    e[c] = F->one(); f[d] = F->one();
    Line t[4] = {line(e, b), line(f, b), line(a, e), line(a, f)};
    vector<elem> J;
    for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) J.push_back(dot(t[j], L[i]));
    return mul(detn(J, 4), mul(iv, iv));
}

struct CutTree {                                        // the integrand as one TermSet of a Tree
    Tree* T;
    vector<Tw> tw;
    int n;
    TermSet* top;
    CutTree(const vector<Tw>& tw_, int r) : T(new_tree(0, r)), tw(tw_), n(tw_.size()) { T->sets.emplace_back(); top = &T->sets.back(); }

    int new_row(const vector<elem>& c) { T->rows.insert(T->rows.end(), c.begin(), c.end()); return T->rows.size() / T->r - 1; }

    // four distinct collinear points on the lines (z_{i-1}, z_i): J R and the two rows (src/n4ne/oneloop.py, collinear)
    elem collinear(const Tw* pt, const elem (*P)[2], vector<int>& rs) {
        auto minor = [](const Tw& x, const Tw& y, int i) { return sub(mul(x.z[PA[i]], y.z[PB[i]]), mul(x.z[PB[i]], y.z[PA[i]])); };
        int i = 0;
        while (i < 5 && !minor(pt[0], pt[1], i)) i++;
        elem iD = F->inv(minor(pt[0], pt[1], i)), u[2], v[2];
        rs.clear();
        for (int t = 0; t < 2; t++) {                   // alpha_{3+t} = u alpha_1 + v alpha_2
            u[t] = mul(iD, minor(pt[2 + t], pt[1], i));
            v[t] = mul(iD, minor(pt[0], pt[2 + t], i));
            vector<elem> r(T->r);
            for (int c = 0; c < T->r; c++) r[c] = sub(add(mul(u[t], pt[0].coef[c]), mul(v[t], pt[1].coef[c])), pt[2 + t].coef[c]);
            rs.push_back(new_row(r));
        }
        elem den = mul(mul(u[0], v[1]), sub(mul(u[0], v[1]), mul(u[1], v[0])));
        for (int t = 0; t < 4; t++) den = mul(den, mul(P[t][0], P[t][1]));
        return F->neg(F->inv(den));
    }

    // the terms of degree k of weight * (J_b(l) - e) * R, R the leading singularity on the box b (0-based, increasing) at the cut line l
    void add_residue(const int b[4], const Line& l, const Line L[4], const elem& weight, const elem& e, int k) {
        elem P[4][2];
        bool bar[4];
        int m = 4, first = -1;
        for (int t = 0; t < 4; t++) {                   // alpha_t = P0 z_{b-1} + P1 z_b on l
            Vec lo = wedge(l, tw[(b[t] + n - 1) % n].z), hi = wedge(l, tw[b[t]].z);
            int c = 0;
            while (c < 4 && !lo[c] && !hi[c]) c++;
            if (c == 4) throw std::runtime_error("degenerate cut");
            P[t][0] = hi[c]; P[t][1] = F->neg(lo[c]);
        }
        for (int t = 0; t < 4; t++) {
            bar[t] = (b[(t + 1) % 4] - b[t] + n) % n == 1 && !P[t][0];
            if (bar[t]) { m--; if (first < 0) first = t; }
        }
        if (k < m - 2) return;
        const elem J = jacobian(l, L);
        elem s = mul(weight, sub(J, e));
        if (first >= 0 && first % 2) s = F->neg(s);
        Tw pt[4];
        for (int t = 0; t < 4; t++) pt[t] = lin(P[t][0], tw[(b[t] + n - 1) % n], P[t][1], tw[b[t]]);
        vector<int> rs;
        if (m == 4) s = mul(s, mul(collinear(pt, P, rs), F->inv(J)));
        else if (m == 3) {
            int c = b[(first + 2) % 4], d = b[(first + 3) % 4];
            const Tw* q[5] = {&tw[b[first]], &tw[(c + n - 1) % n], &tw[c], &tw[(d + n - 1) % n], &tw[d]};
            elem w[5], den = F->one();
            for (int a = 0; a < 5; a++) { w[a] = det4(*q[(a + 1) % 5], *q[(a + 2) % 5], *q[(a + 3) % 5], *q[(a + 4) % 5]); den = mul(den, w[a]); }
            vector<elem> r1(T->r, 0);
            for (int c2 = 0; c2 < T->r; c2++) for (int a = 0; a < 5; a++) r1[c2] = add(r1[c2], mul(w[a], q[a]->coef[c2]));
            s = mul(s, F->inv(den));
            rs = {new_row(r1)};
        }
        // the corners with three or more particles, all splittings of the remaining degree
        vector<vector<TermSet*>> C;
        int left = k - m + 2;
        for (int t = 0; t < 4; t++) {
            int size = (b[(t + 1) % 4] - b[t] + n) % n;
            if (size < 3 || !left) continue;
            vector<Tw> c{pt[t]};
            for (int i = 0; i < size; i++) c.push_back(tw[(b[t] + i) % n]);
            c.push_back(pt[(t + 1) % 4]);
            C.emplace_back();
            for (int q = 0; q <= std::min(left, size - 2); q++) C.back().push_back(T->amp(c, q));
        }
        vector<TermSet*> sel;
        split(C, 0, left, s, rs, sel);
    }
    void split(const vector<vector<TermSet*>>& C, size_t i, int left, const elem& s, const vector<int>& rs, vector<TermSet*>& sel) {
        if (i == C.size()) {
            if (!left) top->alts.push_back({3, s, -1, nullptr, nullptr, nullptr, rs, sel});
            return;
        }
        for (int q = 0; q < (int)C[i].size() && q <= left; q++) if (C[i][q]) {
            sel.push_back(C[i][q]);
            split(C, i + 1, left - q, s, rs, sel);
            sel.pop_back();
        }
    }
    Built built() { T->count(top); return {T, top->alts.empty() ? nullptr : top, 0}; }
};
