// n4ne: both sides of the tree-level n-gon duality over Z/p (paper, sections 2 and 3).
//
//   n4ne rhs <n> <p> <twistors.txt> [threads]       (1/2) sum_k A_k A_{n-4-k} / A_{n-4}  (stacked BCFW diagrams)
//   n4ne lhs <n> <p> <twistors.txt> <graphs.bin> [threads]   lim xi^(n) F^(n-4)  (f-graph Hamiltonian cycles)
//
// twistors.txt: n lines of 4 integers in [0, p). graphs.bin: see read_graphs(). Prints "value <int>" and stats.
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <atomic>
#include <deque>
#include <memory>
#include <fstream>
#include <string>
#include <vector>
#include <omp.h>
#include <immintrin.h>
#include "ff.hpp"
#include "bcfw.hpp"
#include "lhs4.hpp"
#include "grouped.hpp"

static vector<Tw> read_twistors(const char* path, int n) {
    std::ifstream in(path);
    vector<Tw> tw(n);
    for (int i = 0; i < n; i++) {
        tw[i].coef.assign(n, 0);
        tw[i].coef[i] = F->one();
        for (int j = 0; j < 4; j++) { u64 x; in >> x; tw[i].z[j] = F->from_u64(x); }
    }
    if (!in) throw std::runtime_error("bad twistor file");
    return tw;
}

static int cmd_rhs(int n, const char* zpath, int threads) {
    int r = n - 4;
    vector<Tw> tw = read_twistors(zpath, n);
    u64 totN = 0, Tr = 0;
    double pairs_all = 0, t1 = now();
    for (int k1 = 0; 2 * k1 <= r; k1++) {
        int k2 = r - k1;
        double tk = now();
        PairSum P = pair_sum(tw, n - r, r, k1, threads);
        double t_walk = P.walk;
        u64 val = P.val;
        if (k1 == 0) Tr = val;
        u64 mult = (2 * k1 == r) ? F->one() : F->add(F->one(), F->one());
        totN = F->add(totN, F->mul(mult, val));
        double pairs = (double)P.count1 * (double)P.count2;
        pairs_all += pairs;
        double dt = now() - tk;
        printf("k1 %d k2 %d terms %llu x %llu build %.2f+%.2fs calls %ld+%ld rows2 %zu | pairs %.4g leaves %llu "
               "projected/sigma %.0f | walk %.2fs %.1f ns/pair (x%d threads), total %.2fs\n",
               k1, k2, (unsigned long long)P.count1, (unsigned long long)P.count2, P.build1, P.build2,
               P.calls1, P.calls2, P.rows2, pairs, (unsigned long long)P.leaves,
               (double)P.projected / std::max<size_t>(1, P.sigma), t_walk,
               t_walk * threads * 1e9 / std::max(pairs, 1.0), threads, dt);
        fflush(stdout);
    }
    u64 rhs = F->mul(totN, F->inv(F->add(Tr, Tr)));
    printf("pairs %.6g (distinct computed), time %.2fs\n", pairs_all, now() - t1);
    printf("value %llu\n", (unsigned long long)F->to_int(rhs));
    return 0;
}

// ---------------------------------------------------------------- the correlator side
// graphs.bin: int32 n, int32 count, then per graph: int64 cnum, int64 cden, int32 ne, ne x (u8 u, u8 w),
//             int32 nn, nn x (u8 u, u8 w, u8 mult).   (0-based vertices)
struct Graph { int64_t cn, cd; vector<std::pair<int, int>> e; vector<std::array<int, 3>> num; };

static vector<Graph> read_graphs(const char* path, int n) {
    FILE* f = fopen(path, "rb");
    if (!f) throw std::runtime_error("cannot open graphs");
    int32_t nn, cnt;
    if (fread(&nn, 4, 1, f) != 1 || fread(&cnt, 4, 1, f) != 1 || nn != n) throw std::runtime_error("bad header");
    vector<Graph> g(cnt);
    for (auto& G : g) {
        int32_t ne, nm;
        if (fread(&G.cn, 8, 1, f) != 1 || fread(&G.cd, 8, 1, f) != 1 || fread(&ne, 4, 1, f) != 1) throw std::runtime_error("trunc");
        G.e.resize(ne);
        for (auto& e : G.e) { uint8_t b[2]; if (fread(b, 1, 2, f) != 2) throw std::runtime_error("trunc"); e = {b[0], b[1]}; }
        if (fread(&nm, 4, 1, f) != 1) throw std::runtime_error("trunc");
        G.num.resize(nm);
        for (auto& x : G.num) { uint8_t b[3]; if (fread(b, 1, 3, f) != 3) throw std::runtime_error("trunc"); x = {b[0], b[1], b[2]}; }
    }
    fclose(f);
    return g;
}

struct LhsStats { u64 cycles = 0, traversals = 0, aut = 0; };

struct CycleDFS {
    int n; const uint32_t* allowed; vector<int> path; vector<vector<int>>* out;
    void dfs(int v, uint32_t seen) {
        if ((int)path.size() == n) {
            if ((allowed[v] & 1u) && path[1] < path[n - 1]) out->push_back(path);
            return;
        }
        uint32_t m = allowed[v] & ~seen;
        while (m) {
            int w = __builtin_ctz(m); m &= m - 1;
            path.push_back(w); dfs(w, seen | (1u << w)); path.pop_back();
        }
    }
};

// lim xi^(n) * f for one f-graph (without the constant prod_a X(a, a+2) and without c), as vn / (vd * aut).
static void graph_value(const Graph& G, int n, const vector<u64>& X, u64& vn, u64& vd, u64& aut, LhsStats& st) {
    uint32_t adj[32] = {0}, allowed[32] = {0};
    static thread_local vector<int> nm;
    nm.assign(n * n, 0);
    for (auto& x : G.num) { nm[x[0] * n + x[1]] += x[2]; nm[x[1] * n + x[0]] += x[2]; }
    for (auto& e : G.e) {
        adj[e.first] |= 1u << e.second; adj[e.second] |= 1u << e.first;
        if (!nm[e.first * n + e.second]) { allowed[e.first] |= 1u << e.second; allowed[e.second] |= 1u << e.first; }
    }
    static thread_local vector<vector<int>> cyc;
    cyc.clear();
    CycleDFS D{n, allowed, {0}, &cyc};
    D.dfs(0, 1u);
    st.cycles += cyc.size();
    vn = 0; vd = F->one(); aut = 0;
    if (cyc.empty()) return;
    const int ne = G.e.size(), nn = G.num.size();
    int eu[64], ew[64], xu[16], xw[16], xm[16];
    for (int i = 0; i < ne; i++) { eu[i] = G.e[i].first; ew[i] = G.e[i].second; }
    for (int i = 0; i < nn; i++) { xu[i] = G.num[i][0]; xw[i] = G.num[i][1]; xm[i] = G.num[i][2]; }
    int lab[32], labinv[32], ref[32];
    bool have_ref = false;
    for (auto& c : cyc) for (int start = 0; start < n; start++) for (int dir = 1; dir >= -1; dir -= 2) {
        for (int i = 0; i < n; i++) { int v = c[((start + dir * i) % n + n) % n]; lab[v] = i; labinv[i] = v; }
        st.traversals++;
        if (!have_ref) { for (int v = 0; v < n; v++) ref[v] = lab[v]; have_ref = true; aut = 1; }
        else {
            // phi(v) = labinv[ref[v]] maps the reference labelled graph onto this one: an automorphism?
            bool ok = true;
            for (int v = 0; v < n && ok; v++) {
                uint32_t img = 0, m = adj[v];
                while (m) { int w = __builtin_ctz(m); m &= m - 1; img |= 1u << labinv[ref[w]]; }
                if (img != adj[labinv[ref[v]]]) ok = false;
            }
            for (int i = 0; i < nn && ok; i++)
                if (nm[labinv[ref[xu[i]]] * n + labinv[ref[xw[i]]]] != nm[xu[i] * n + xw[i]]) ok = false;
            if (ok) aut++;
        }
        u64 pd0 = F->one(), pd1 = F->one(), pn = F->one();
        for (int i = 0; i < ne; i++) {
            int a = lab[eu[i]], b = lab[ew[i]];
            int d = a > b ? a - b : b - a;
            if (d == 1 || d == n - 1) continue;          // a cycle edge: cancelled by xi
            if (i & 1) pd1 = F->mul(pd1, X[a * n + b]); else pd0 = F->mul(pd0, X[a * n + b]);
        }
        for (int i = 0; i < nn; i++) {
            u64 xv = X[lab[xu[i]] * n + lab[xw[i]]];
            for (int q = 0; q < xm[i]; q++) pn = F->mul(pn, xv);
        }
        u64 pd = F->mul(pd0, pd1);
        vn = F->add(F->mul(vn, pd), F->mul(pn, vd));
        vd = F->mul(vd, pd);
    }
    st.aut += aut;
}

static int cmd_lhs(int n, const char* zpath, const char* gpath, int threads) {
    vector<Tw> tw = read_twistors(zpath, n);
    vector<Graph> gs = read_graphs(gpath, n);
    vector<u64> X(n * n, 0);
    for (int a = 0; a < n; a++) for (int b = 0; b < n; b++) if (a != b)
        X[a * n + b] = det4(tw[(a - 1 + n) % n], tw[a], tw[(b - 1 + n) % n], tw[b]);
    u64 xi2 = F->one();
    for (int a = 0; a < n; a++) xi2 = F->mul(xi2, X[a * n + (a + 2) % n]);
    double t0 = now();
    u64 SN = 0, SD = F->one();
    LhsStats tot;
    #pragma omp parallel num_threads(threads)
    {
        u64 sn = 0, sd = F->one();
        LhsStats st;
        #pragma omp for schedule(dynamic, 16)
        for (long gi = 0; gi < (long)gs.size(); gi++) {
            u64 vn, vd, aut;
            graph_value(gs[gi], n, X, vn, vd, aut, st);
            if (!aut) continue;
            // c * vn / (vd * aut)
            u64 num = F->mul(F->from_int(gs[gi].cn), vn);
            u64 den = F->mul(F->mul(F->from_int(gs[gi].cd), vd), F->from_u64(aut));
            sn = F->add(F->mul(sn, den), F->mul(num, sd));
            sd = F->mul(sd, den);
        }
        #pragma omp critical
        {
            SN = F->add(F->mul(SN, sd), F->mul(sn, SD));
            SD = F->mul(SD, sd);
            tot.cycles += st.cycles; tot.traversals += st.traversals; tot.aut += st.aut;
        }
    }
    u64 val = F->mul(F->mul(SN, F->inv(SD)), xi2);
    double dt = now() - t0;
    printf("graphs %zu cycles %llu traversals %llu time %.2fs ns/traversal %.1f (x%d threads)\n", gs.size(),
           (unsigned long long)tot.cycles, (unsigned long long)tot.traversals, dt,
           dt * 1e9 / std::max<double>(1, tot.traversals), threads);
    printf("value %llu\n", (unsigned long long)F->to_int(val));
    return 0;
}

// ---------------------------------------------------------------- the correlator side, L lanes
static const int NL = 4;

// det4 over one lane's prime with plain u64 arithmetic (setup only)
static uint64_t det4_mod(const uint64_t* a, const uint64_t* b, const uint64_t* c, const uint64_t* d, uint64_t p) {
    uint64_t m[4][4];
    for (int j = 0; j < 4; j++) { m[0][j] = a[j] % p; m[1][j] = b[j] % p; m[2][j] = c[j] % p; m[3][j] = d[j] % p; }
    uint64_t det = 1;
    for (int col = 0; col < 4; col++) {
        int piv = -1;
        for (int r = col; r < 4; r++) if (m[r][col]) { piv = r; break; }
        if (piv < 0) return 0;
        if (piv != col) { for (int j = 0; j < 4; j++) std::swap(m[col][j], m[piv][j]); det = (p - det) % p; }
        det = (uint64_t)((u128)det * m[col][col] % p);
        uint64_t e = p - 2, base = m[col][col], inv = 1;
        while (e) { if (e & 1) inv = (uint64_t)((u128)inv * base % p); base = (uint64_t)((u128)base * base % p); e >>= 1; }
        for (int r = col + 1; r < 4; r++) {
            uint64_t f = (uint64_t)((u128)m[r][col] * inv % p);
            for (int j = col; j < 4; j++) m[r][j] = (m[r][j] + p - (uint64_t)((u128)f * m[col][j] % p)) % p;
        }
    }
    return det;
}

static int cmd_lhs4(int n, char** spec, const char* gpath, int threads) {
    // spec: NL entries "p:twistorfile"
    uint64_t primes[NL];
    vector<vector<uint64_t>> zs(NL);
    for (int l = 0; l < NL; l++) {
        std::string sp = spec[l];
        size_t c = sp.find(':');
        primes[l] = strtoull(sp.substr(0, c).c_str(), nullptr, 10);
        std::ifstream in(sp.substr(c + 1));
        zs[l].resize(4 * n);
        for (auto& x : zs[l]) in >> x;
        if (!in) throw std::runtime_error("bad twistor file " + sp);
    }
    Lanes<NL> LN(primes);
    vector<Graph> gs = read_graphs(gpath, n);
    // X[a][b] per lane (Montgomery), and xi2 = prod_a X(a, a+2)
    vector<uint32_t> X((size_t)n * n * NL, 0);
    uint32_t xi2[NL];
    for (int l = 0; l < NL; l++) {
        const uint64_t* z = zs[l].data();
        auto Z = [&](int i) { return z + 4 * (((i % n) + n) % n); };
        for (int a = 0; a < n; a++) for (int b = 0; b < n; b++) if (a != b)
            X[((size_t)a * n + b) * NL + l] = LN.to_mont(l, det4_mod(Z(a - 1), Z(a), Z(b - 1), Z(b), primes[l]));
        xi2[l] = LN.r1[l];
        for (int a = 0; a < n; a++) xi2[l] = LN.mul1(l, xi2[l], X[((size_t)a * n + (a + 2) % n) * NL + l]);
    }
    // XT[(d*n + s)][pu*n + pw] = X[lab(pu)][lab(pw)], lab(pos) = d*(pos - s) mod n  (traversal: start s, direction d)
    vector<uint32_t> XT((size_t)2 * n * n * n * NL);
    // the same table in 64-bit slots for the AVX2 path (one __m256i per entry)
    size_t nxt = (size_t)2 * n * n * n;
    uint64_t* XT64 = (uint64_t*)aligned_alloc(32, nxt * 4 * sizeof(uint64_t));
    for (int d = 0; d < 2; d++) for (int s0 = 0; s0 < n; s0++) for (int pu = 0; pu < n; pu++) for (int pw = 0; pw < n; pw++) {
        int dir = d ? -1 : 1;
        int a = ((dir * (pu - s0)) % n + n) % n, b = ((dir * (pw - s0)) % n + n) % n;
        for (int l = 0; l < NL; l++)
            XT[(((size_t)(d * n + s0) * n + pu) * n + pw) * NL + l] = a == b ? 0 : X[((size_t)a * n + b) * NL + l];
    }
    for (size_t q = 0; q < nxt; q++) for (int l = 0; l < 4; l++) XT64[q * 4 + l] = XT[q * NL + l];
    const __m256i VP = _mm256_setr_epi64x(LN.p[0], LN.p[1], LN.p[2], LN.p[3]);
    const __m256i VPI = _mm256_setr_epi64x(LN.pinv[0], LN.pinv[1], LN.pinv[2], LN.pinv[3]);
    const __m256i VPm1 = _mm256_sub_epi64(VP, _mm256_set1_epi64x(1));
    const __m256i VONE = _mm256_setr_epi64x(LN.r1[0], LN.r1[1], LN.r1[2], LN.r1[3]);
    auto vmul = [&](__m256i a, __m256i b) -> __m256i {
        __m256i t = _mm256_mul_epu32(a, b);
        __m256i m = _mm256_mul_epu32(t, VPI);
        __m256i u = _mm256_srli_epi64(_mm256_add_epi64(t, _mm256_mul_epu32(m, VP)), 32);
        return _mm256_sub_epi64(u, _mm256_and_si256(_mm256_cmpgt_epi64(u, VPm1), VP));
    };
    auto vadd = [&](__m256i a, __m256i b) -> __m256i {
        __m256i u = _mm256_add_epi64(a, b);
        return _mm256_sub_epi64(u, _mm256_and_si256(_mm256_cmpgt_epi64(u, VPm1), VP));
    };
    double t0 = now();
    uint32_t SN[NL], SD[NL];
    for (int l = 0; l < NL; l++) { SN[l] = 0; SD[l] = LN.r1[l]; }
    u64 tot_cyc = 0, tot_trav = 0;
    #pragma omp parallel num_threads(threads)
    {
        uint32_t sn[NL], sd[NL];
        for (int l = 0; l < NL; l++) { sn[l] = 0; sd[l] = LN.r1[l]; }
        u64 my_cyc = 0, my_trav = 0;
        vector<vector<int>> cyc;
        vector<int> nm;
        #pragma omp for schedule(dynamic, 16)
        for (long gi = 0; gi < (long)gs.size(); gi++) {
            const Graph& G = gs[gi];
            uint32_t adj[32] = {0}, allowed[32] = {0};
            nm.assign(n * n, 0);
            for (auto& x : G.num) { nm[x[0] * n + x[1]] += x[2]; nm[x[1] * n + x[0]] += x[2]; }
            for (auto& e : G.e) {
                adj[e.first] |= 1u << e.second; adj[e.second] |= 1u << e.first;
                if (!nm[e.first * n + e.second]) { allowed[e.first] |= 1u << e.second; allowed[e.second] |= 1u << e.first; }
            }
            cyc.clear();
            CycleDFS D{n, allowed, {0}, &cyc};
            D.dfs(0, 1u);
            if (cyc.empty()) continue;
            my_cyc += cyc.size();
            // vertex invariant for the automorphism filter: (degree, numerator degree)
            int inv[32];
            for (int v = 0; v < n; v++) {
                int nd = 0;
                for (int w = 0; w < n; w++) nd += nm[v * n + w];
                inv[v] = __builtin_popcount(adj[v]) * 64 + nd;
            }
            // graph sum: vn/vd over all traversals (lanes), and |Aut| (traversals equal to the reference)
            __m256i Vn = _mm256_setzero_si256(), Vd = VONE;
            u64 aut = 0;
            int ref[32], pos[32], labinv[32];
            bool have_ref = false;
            int idx_den[64], idx_num[64], nden, nnum;
            for (auto& c : cyc) {
                for (int i = 0; i < n; i++) pos[c[i]] = i;
                nden = 0;
                for (auto& e : G.e) {
                    int pu = pos[e.first], pw = pos[e.second];
                    int dd = pu > pw ? pu - pw : pw - pu;
                    if (dd == 1 || dd == n - 1) continue;
                    idx_den[nden++] = pu * n + pw;
                }
                nnum = 0;
                for (auto& x : G.num) for (int q = 0; q < x[2]; q++) {
                    if (nnum == 64) throw std::runtime_error("lhs4: more than 64 numerator factors");
                    idx_num[nnum++] = pos[x[0]] * n + pos[x[1]];
                }
                for (int d = 0; d < 2; d++) for (int s0 = 0; s0 < n; s0++) {
                    my_trav++;
                    // labels of this traversal: lab(v) = dir*(pos[v]-s0) mod n
                    int dir = d ? -1 : 1;
                    if (!have_ref) {
                        for (int v = 0; v < n; v++) ref[v] = ((dir * (pos[v] - s0)) % n + n) % n;
                        have_ref = true; aut = 1;
                    } else {
                        // phi(v) = the vertex whose label here is ref[v] = c[(s0 + dir*ref[v]) mod n], no division
                        auto phi = [&](int v) { int t = s0 + dir * ref[v]; t += t < 0 ? n : 0; t -= t >= n ? n : 0; return c[t]; };
                        bool ok = true;
                        for (int v = 0; v < n && ok; v++) if (inv[phi(v)] != inv[v]) ok = false;
                        if (ok) {
                            for (int v = 0; v < n; v++) labinv[v] = phi(v);
                            for (int v = 0; v < n && ok; v++) {
                                uint32_t img = 0, m = adj[v];
                                while (m) { int w = __builtin_ctz(m); m &= m - 1; img |= 1u << labinv[w]; }
                                if (img != adj[labinv[v]]) ok = false;
                            }
                            for (auto& x : G.num) if (ok && nm[labinv[x[0]] * n + labinv[x[1]]] != nm[x[0] * n + x[1]]) ok = false;
                        }
                        if (ok) aut++;
                    }
                    const __m256i* T = (const __m256i*)(XT64 + (size_t)(d * n + s0) * n * n * 4);
                    __m256i a0 = VONE, a1 = VONE, a2 = VONE, pn = VONE;
                    int i = 0;
                    for (; i + 2 < nden; i += 3) {
                        a0 = vmul(a0, _mm256_load_si256(T + idx_den[i]));
                        a1 = vmul(a1, _mm256_load_si256(T + idx_den[i + 1]));
                        a2 = vmul(a2, _mm256_load_si256(T + idx_den[i + 2]));
                    }
                    for (; i < nden; i++) a0 = vmul(a0, _mm256_load_si256(T + idx_den[i]));
                    for (int j = 0; j < nnum; j++) pn = vmul(pn, _mm256_load_si256(T + idx_num[j]));
                    __m256i pd = vmul(vmul(a0, a1), a2);
                    // vn/vd += pn/pd
                    Vn = vadd(vmul(Vn, pd), vmul(pn, Vd));
                    Vd = vmul(Vd, pd);
                }
            }
            // graph contribution c * vn / (vd * aut)
            uint64_t vn[4], vd[4];
            _mm256_storeu_si256((__m256i*)vn, Vn); _mm256_storeu_si256((__m256i*)vd, Vd);
            for (int l = 0; l < NL; l++) {
                int64_t cn = G.cn % (int64_t)LN.p[l]; if (cn < 0) cn += LN.p[l];
                int64_t cd = G.cd % (int64_t)LN.p[l]; if (cd < 0) cd += LN.p[l];
                uint32_t num = LN.mul1(l, LN.to_mont(l, cn), (uint32_t)vn[l]);
                uint32_t den = LN.mul1(l, LN.mul1(l, LN.to_mont(l, cd), (uint32_t)vd[l]), LN.to_mont(l, aut));
                sn[l] = LN.add1(l, LN.mul1(l, sn[l], den), LN.mul1(l, num, sd[l]));
                sd[l] = LN.mul1(l, sd[l], den);
            }
        }
        #pragma omp critical
        {
            for (int l = 0; l < NL; l++) {
                SN[l] = LN.add1(l, LN.mul1(l, SN[l], sd[l]), LN.mul1(l, sn[l], SD[l]));
                SD[l] = LN.mul1(l, SD[l], sd[l]);
            }
            tot_cyc += my_cyc; tot_trav += my_trav;
        }
    }
    free(XT64);
    double dt = now() - t0;
    printf("graphs %zu cycles %llu traversals %llu time %.2fs core-ns/traversal %.1f (%d lanes, x%d threads)\n",
           gs.size(), (unsigned long long)tot_cyc, (unsigned long long)tot_trav, dt,
           dt * threads * 1e9 / std::max<double>(1, tot_trav), NL, threads);
    for (int l = 0; l < NL; l++) {
        uint32_t v = LN.mul1(l, LN.mul1(l, SN[l], LN.inv1(l, SD[l])), xi2[l]);
        printf("value %d %llu %u\n", l, (unsigned long long)primes[l], LN.from_mont(l, v));
    }
    return 0;
}

// ---------------------------------------------------------------- the correlator side by discrete logarithms
// For a prime p < 2^31 with a primitive root g, every X value is g^{log X}. A traversal's value
// prod_num X / prod_den X = g^E with E = sum_num log - sum_den log + nden (p-1) >= 0, a sum of small integers
// (4 lanes in 64-bit slots, one AVX2 add per factor), and g^E = T0[E & 511] T1[(E >> 9) & 511] T2[(E >> 18) & 511]
// T3[E >> 27], with T3 of 1024 entries, so E < 2^37. Since E < (nden + nnum)(p - 1), this holds for nden + nnum < 64,
// which every entry is checked against (at n = 17 the 13-loop data reach 17 + 2N = 39 with N = 11 numerator factors,
// above the 2^36 of a 512-entry T3). So a traversal costs ~25 vector additions, 4 lookups and 3 multiplications per
// lane, and the sum over traversals needs no fractions.
static uint64_t mulmod64(uint64_t a, uint64_t b, uint64_t p) { return (uint64_t)((u128)a * b % p); }
static uint64_t powmod64(uint64_t a, uint64_t e, uint64_t p) {
    uint64_t r = 1; a %= p;
    while (e) { if (e & 1) r = mulmod64(r, a, p); a = mulmod64(a, a, p); e >>= 1; }
    return r;
}
static uint64_t primitive_root(uint64_t p) {
    vector<uint64_t> fac;
    uint64_t m = p - 1;
    for (uint64_t q = 2; q * q <= m; q++) if (m % q == 0) { fac.push_back(q); while (m % q == 0) m /= q; }
    if (m > 1) fac.push_back(m);
    for (uint64_t g = 2;; g++) {
        bool ok = true;
        for (uint64_t q : fac) if (powmod64(g, (p - 1) / q, p) == 1) { ok = false; break; }
        if (ok) return g;
    }
}
#include <unordered_map>
struct DLog {    // baby-step giant-step, p < 2^31
    uint64_t p, g, m, gm_inv;
    std::unordered_map<uint32_t, uint32_t> baby;
    DLog(uint64_t p_, uint64_t g_) : p(p_), g(g_) {
        m = 1; while (m * m < p - 1) m++;
        baby.reserve(m * 2);
        uint64_t x = 1;
        for (uint64_t j = 0; j < m; j++) { baby.emplace((uint32_t)x, (uint32_t)j); x = mulmod64(x, g, p); }
        gm_inv = powmod64(powmod64(g, m, p), p - 2, p);
    }
    uint64_t log(uint64_t y) const {
        y %= p;
        if (!y) throw std::runtime_error("log of 0 (non-generic point)");
        for (uint64_t i = 0; i < m; i++) {
            auto it = baby.find((uint32_t)y);
            if (it != baby.end()) return (i * m + it->second) % (p - 1);
            y = mulmod64(y, gm_inv, p);
        }
        throw std::runtime_error("no discrete log");
    }
};

static int cmd_lhsdl(int n, char** spec, const char* gpath, int threads) {
    uint64_t primes[NL];
    vector<vector<uint64_t>> zs(NL);
    for (int l = 0; l < NL; l++) {
        std::string sp = spec[l];
        size_t c = sp.find(':');
        primes[l] = strtoull(sp.substr(0, c).c_str(), nullptr, 10);
        std::ifstream in(sp.substr(c + 1));
        zs[l].resize(4 * n);
        for (auto& x : zs[l]) in >> x;
        if (!in) throw std::runtime_error("bad twistor file " + sp);
    }
    Lanes<NL> LN(primes);
    vector<std::string> files;
    {
        std::string all = gpath;
        size_t q = 0;
        while (q <= all.size()) {
            size_t c = all.find(',', q);
            if (c == std::string::npos) c = all.size();
            if (c > q) files.push_back(all.substr(q, c - q));
            q = c + 1;
        }
    }
    size_t ngraphs = 0;
    double ts = now();
    // logs of X[a][b] per lane; pow tables per lane (Montgomery)
    vector<uint64_t> LX((size_t)n * n * NL, 0);
    vector<uint32_t> TP(5 * 512 * NL);   // TP[(k*512 + i)*NL + l] = g^(i * 2^(9k)); k = 3 runs to i < 1024
    uint32_t xi2[NL];
    for (int l = 0; l < NL; l++) {
        uint64_t p = primes[l], g = primitive_root(p);
        DLog D(p, g);
        const uint64_t* z = zs[l].data();
        auto Z = [&](int i) { return z + 4 * (((i % n) + n) % n); };
        xi2[l] = LN.r1[l];
        for (int a = 0; a < n; a++) for (int b = 0; b < n; b++) if (a != b) {
            uint64_t x = det4_mod(Z(a - 1), Z(a), Z(b - 1), Z(b), p);
            int dd = (b - a + n) % n;
            if (dd == 1 || dd == n - 1) continue;            // cycle pairs: X = 0, never used
            LX[((size_t)a * n + b) * NL + l] = D.log(x);
            if (dd == 2 && a < n) xi2[l] = LN.mul1(l, xi2[l], LN.to_mont(l, x));
        }
        for (int k = 0; k < 4; k++) {
            uint64_t step = powmod64(g, 1ULL << (9 * k), p), x = 1;
            for (int i = 0; i < (k == 3 ? 1024 : 512); i++) { TP[((size_t)k * 512 + i) * NL + l] = LN.to_mont(l, x); x = mulmod64(x, step, p); }
        }
    }
    // LT[(d*n + s)][pu*n + pw] = log X[lab(pu)][lab(pw)], 4 lanes in 64-bit slots
    size_t nxt = (size_t)2 * n * n * n;
    uint64_t* LT = (uint64_t*)aligned_alloc(32, nxt * 4 * sizeof(uint64_t));
    for (int d = 0; d < 2; d++) for (int s0 = 0; s0 < n; s0++) for (int pu = 0; pu < n; pu++) for (int pw = 0; pw < n; pw++) {
        int dir = d ? -1 : 1;
        int a = ((dir * (pu - s0)) % n + n) % n, b = ((dir * (pw - s0)) % n + n) % n;
        for (int l = 0; l < 4; l++)
            LT[(((size_t)(d * n + s0) * n + pu) * n + pw) * 4 + l] = a == b ? 0 : LX[((size_t)a * n + b) * NL + l];
    }
    uint64_t maxp = *std::max_element(primes, primes + NL);
    __m256i PM1 = _mm256_setr_epi64x(primes[0] - 1, primes[1] - 1, primes[2] - 1, primes[3] - 1);
    double t0 = now();
    printf("setup %.2fs\n", t0 - ts);
    uint32_t SN[NL], SD[NL];
    for (int l = 0; l < NL; l++) { SN[l] = 0; SD[l] = LN.r1[l]; }
    u64 tot_cyc = 0, tot_trav = 0;
    for (const std::string& file : files) {
    vector<Graph> gs = read_graphs(file.c_str(), n);
    ngraphs += gs.size();
    #pragma omp parallel num_threads(threads)
    {
        uint32_t sn[NL], sd[NL];
        for (int l = 0; l < NL; l++) { sn[l] = 0; sd[l] = LN.r1[l]; }
        u64 my_cyc = 0, my_trav = 0;
        vector<vector<int>> cyc;
        vector<int> nm;
        #pragma omp for schedule(dynamic, 16)
        for (long gi = 0; gi < (long)gs.size(); gi++) {
            const Graph& G = gs[gi];
            uint32_t adj[32] = {0}, allowed[32] = {0};
            nm.assign(n * n, 0);
            for (auto& x : G.num) { nm[x[0] * n + x[1]] += x[2]; nm[x[1] * n + x[0]] += x[2]; }
            for (auto& e : G.e) {
                adj[e.first] |= 1u << e.second; adj[e.second] |= 1u << e.first;
                if (!nm[e.first * n + e.second]) { allowed[e.first] |= 1u << e.second; allowed[e.second] |= 1u << e.first; }
            }
            cyc.clear();
            CycleDFS D{n, allowed, {0}, &cyc};
            D.dfs(0, 1u);
            if (cyc.empty()) continue;
            my_cyc += cyc.size();
            int inv[32];
            for (int v = 0; v < n; v++) {
                int nd = 0;
                for (int w = 0; w < n; w++) nd += nm[v * n + w];
                inv[v] = __builtin_popcount(adj[v]) * 64 + nd;
            }
            uint32_t acc[NL];
            for (int l = 0; l < NL; l++) acc[l] = 0;
            u64 aut = 0;
            int ref[32], pos[32], labinv[32];
            bool have_ref = false;
            const int B = 64;
            const int stride = 64;                         // ints per cycle in the index arrays
            static thread_local vector<int> IDX, ND, NN;
            static thread_local vector<uint64_t> E0s;     // 4 lanes per cycle of the batch
            IDX.resize((size_t)B * stride); ND.resize(B); NN.resize(B); E0s.resize(4 * B);
            for (size_t c0 = 0; c0 < cyc.size(); c0 += B) {
                int nb = std::min<size_t>(B, cyc.size() - c0);
                for (int b = 0; b < nb; b++) {
                    const vector<int>& c = cyc[c0 + b];
                    for (int i = 0; i < n; i++) pos[c[i]] = i;
                    int* ix = &IDX[(size_t)b * stride];
                    int nd = 0;
                    for (auto& e : G.e) {
                        int pu = pos[e.first], pw = pos[e.second];
                        int dd = pu > pw ? pu - pw : pw - pu;
                        if (dd == 1 || dd == n - 1) continue;
                        ix[nd++] = pu * n + pw;
                    }
                    int nn2 = 0;
                    for (auto& x : G.num) for (int q = 0; q < x[2]; q++) ix[nd + nn2++] = pos[x[0]] * n + pos[x[1]];
                    if (nd + nn2 > stride) throw std::runtime_error("index overflow");
                    if ((uint64_t)(nd + nn2) * (maxp - 1) >= (1ULL << 37)) throw std::runtime_error("lhsdl: exponent >= 2^37");
                    ND[b] = nd; NN[b] = nn2;
                    __m256i e0 = _mm256_setzero_si256();
                    for (int i = 0; i < nd; i++) e0 = _mm256_add_epi64(e0, PM1);
                    _mm256_storeu_si256((__m256i*)&E0s[4 * b], e0);
                }
                for (int d = 0; d < 2; d++) for (int s0 = 0; s0 < n; s0++) {
                    const __m256i* T = (const __m256i*)(LT + (size_t)(d * n + s0) * n * n * 4);
                    int dir = d ? -1 : 1;
                    for (int b = 0; b < nb; b++) {
                        const vector<int>& c = cyc[c0 + b];
                        my_trav++;
                        if (!have_ref) {
                            for (int i = 0; i < n; i++) pos[c[i]] = i;
                            for (int v = 0; v < n; v++) ref[v] = ((dir * (pos[v] - s0)) % n + n) % n;
                            have_ref = true; aut = 1;
                        } else {
                            auto phi = [&](int v) { int t = s0 + dir * ref[v]; t += t < 0 ? n : 0; t -= t >= n ? n : 0; return c[t]; };
                            bool ok = true;
                            for (int v = 0; v < n && ok; v++) if (inv[phi(v)] != inv[v]) ok = false;
                            if (ok) {
                                for (int v = 0; v < n; v++) labinv[v] = phi(v);
                                for (int v = 0; v < n && ok; v++) {
                                    uint32_t img = 0, m = adj[v];
                                    while (m) { int w = __builtin_ctz(m); m &= m - 1; img |= 1u << labinv[w]; }
                                    if (img != adj[labinv[v]]) ok = false;
                                }
                                for (auto& x : G.num) if (ok && nm[labinv[x[0]] * n + labinv[x[1]]] != nm[x[0] * n + x[1]]) ok = false;
                            }
                            if (ok) aut++;
                        }
                        const int* ix = &IDX[(size_t)b * stride];
                        int nd = ND[b], nn2 = NN[b];
                        __m256i den0 = _mm256_setzero_si256(), den1 = _mm256_setzero_si256(), E = _mm256_loadu_si256((const __m256i*)&E0s[4 * b]);
                        int i = 0;
                        for (; i + 1 < nd; i += 2) {
                            den0 = _mm256_add_epi64(den0, _mm256_load_si256(T + ix[i]));
                            den1 = _mm256_add_epi64(den1, _mm256_load_si256(T + ix[i + 1]));
                        }
                        if (i < nd) den0 = _mm256_add_epi64(den0, _mm256_load_si256(T + ix[i]));
                        for (int j = 0; j < nn2; j++) E = _mm256_add_epi64(E, _mm256_load_si256(T + ix[nd + j]));
                        E = _mm256_sub_epi64(E, _mm256_add_epi64(den0, den1));
                        uint64_t e[4];
                        _mm256_storeu_si256((__m256i*)e, E);
                        for (int l = 0; l < NL; l++) {
                            uint64_t x = e[l];
                            uint32_t v = LN.mul1(l, LN.mul1(l, TP[(x & 511) * NL + l], TP[(512 + ((x >> 9) & 511)) * NL + l]),
                                                 LN.mul1(l, TP[(1024 + ((x >> 18) & 511)) * NL + l], TP[(1536 + (x >> 27)) * NL + l]));
                            acc[l] = LN.add1(l, acc[l], v);
                        }
                    }
                }
            }
            for (int l = 0; l < NL; l++) {
                int64_t cn = G.cn % (int64_t)LN.p[l]; if (cn < 0) cn += LN.p[l];
                int64_t cd = G.cd % (int64_t)LN.p[l]; if (cd < 0) cd += LN.p[l];
                uint32_t num = LN.mul1(l, LN.to_mont(l, cn), acc[l]);
                uint32_t den = LN.mul1(l, LN.to_mont(l, cd), LN.to_mont(l, aut));
                sn[l] = LN.add1(l, LN.mul1(l, sn[l], den), LN.mul1(l, num, sd[l]));
                sd[l] = LN.mul1(l, sd[l], den);
            }
        }
        #pragma omp critical
        {
            for (int l = 0; l < NL; l++) {
                SN[l] = LN.add1(l, LN.mul1(l, SN[l], sd[l]), LN.mul1(l, sn[l], SD[l]));
                SD[l] = LN.mul1(l, SD[l], sd[l]);
            }
            tot_cyc += my_cyc; tot_trav += my_trav;
        }
    }
    fprintf(stderr, "done %s (%zu graphs, %.0fs)\n", file.c_str(), gs.size(), now() - t0);
    }
    free(LT);
    double dt = now() - t0;
    printf("graphs %zu cycles %llu traversals %llu time %.2fs core-ns/traversal %.1f (%d lanes, x%d threads)\n",
           ngraphs, (unsigned long long)tot_cyc, (unsigned long long)tot_trav, dt,
           dt * threads * 1e9 / std::max<double>(1, tot_trav), NL, threads);
    for (int l = 0; l < NL; l++) {
        uint32_t v = LN.mul1(l, LN.mul1(l, SN[l], LN.inv1(l, SD[l])), xi2[l]);
        printf("value %d %llu %u\n", l, (unsigned long long)primes[l], LN.from_mont(l, v));
    }
    return 0;
}

static int cmd_count(int n, const char* gpath, int threads) {
    vector<Graph> gs = read_graphs(gpath, n);
    vector<u64> cnt(gs.size());
    double t0 = now();
    #pragma omp parallel for schedule(dynamic, 16) num_threads(threads)
    for (long gi = 0; gi < (long)gs.size(); gi++) {
        const Graph& G = gs[gi];
        uint32_t allowed[32] = {0};
        vector<int> nm(n * n, 0);
        for (auto& x : G.num) { nm[x[0] * n + x[1]] += x[2]; nm[x[1] * n + x[0]] += x[2]; }
        for (auto& e : G.e)
            if (!nm[e.first * n + e.second]) { allowed[e.first] |= 1u << e.second; allowed[e.second] |= 1u << e.first; }
        vector<vector<int>> cyc;
        CycleDFS D{n, allowed, {0}, &cyc};
        D.dfs(0, 1u);
        cnt[gi] = cyc.size();
    }
    double dt = now() - t0;
    u64 tot = 0, mx = 0, zero = 0;
    for (u64 c : cnt) { tot += c; mx = std::max(mx, c); zero += c == 0; }
    printf("graphs %zu cycles %llu max %llu without_cycle %llu time %.2fs\n", gs.size(), (unsigned long long)tot,
           (unsigned long long)mx, (unsigned long long)zero, dt);
    for (u64 c : cnt) printf("c %llu\n", (unsigned long long)c);
    return 0;
}

// ---------------------------------------------------------------- the correlator side, grouped (see grouped.hpp)
// Same sum as lhsdl. Per group (the entries of one f-graph): the cycles once, |Aut| once per entry, and per
// traversal the denominator's log sum once; each entry adds its numerator logs and one g^E.
// With autcheck, |Aut| per entry is also counted the lhsdl way (traversals reproducing a reference labelling).
static int cmd_lhsg(int n, char** spec, const char* gpath, int threads, bool autcheck) {
    double ts = now();
    gx::Setup S(n, spec);
    const Lanes<NL>& LN = S.LN;
    size_t nxt = (size_t)2 * n * n * n;
    uint64_t* LT = (uint64_t*)aligned_alloc(32, nxt * 4 * sizeof(uint64_t));
    for (int d = 0; d < 2; d++) for (int s0 = 0; s0 < n; s0++) for (int pu = 0; pu < n; pu++) for (int pw = 0; pw < n; pw++) {
        int dir = d ? -1 : 1;
        int a = ((dir * (pu - s0)) % n + n) % n, b = ((dir * (pw - s0)) % n + n) % n;
        for (int l = 0; l < 4; l++)
            LT[(((size_t)(d * n + s0) * n + pu) * n + pw) * 4 + l] = a == b ? 0 : S.LX[((size_t)a * n + b) * NL + l];
    }
    const uint64_t maxp = S.maxp();
    const uint32_t* TP = S.TP.data();
    const __m256i PM1 = _mm256_setr_epi64x(LN.p[0] - 1, LN.p[1] - 1, LN.p[2] - 1, LN.p[3] - 1);
    double t0 = now();
    printf("setup %.2fs\n", t0 - ts);
    uint32_t tot[NL] = {0, 0, 0, 0};
    u64 ngroups = 0, nentries = 0, tot_cyc = 0, tot_eval = 0, aut_bad = 0, aut_nontrivial = 0;
    for (const std::string& file : gx::split_files(gpath)) {
        size_t ne_file = 0;
        vector<gx::Group> gs = gx::read_groups(file.c_str(), n, &ne_file);
        ngroups += gs.size(); nentries += ne_file;
        // one task per group (cycles, |Aut|, weights), which spawns one task per chunk of cycles (the evaluations),
        // so that a large group does not serialise the tail; per-thread partial sums
        struct alignas(64) Part { uint32_t v[NL] = {0, 0, 0, 0}; };
        vector<Part> parts(threads);
        struct GW { const gx::Group* G; vector<vector<int>> cyc; vector<uint32_t> w; vector<int> off; int nd = 0, K = 0; };
        std::atomic<u64> a_cyc{0}, a_eval{0}, a_bad{0}, a_nt{0};
        #pragma omp parallel num_threads(threads)
        #pragma omp single
        for (long gi = 0; gi < (long)gs.size(); gi++) {
            #pragma omp task firstprivate(gi)
            {
                auto W = std::make_shared<GW>();
                const gx::Group& G = gs[gi];
                W->G = &G;
                CycleDFS D{n, G.allowed, {0}, &W->cyc};
                D.dfs(0, 1u);
                if (!W->cyc.empty()) {
                    const int K = W->K = (int)G.ent.size();
                    vector<uint64_t> aut = gx::entry_aut(G, n);
                    u64 nt = 0;
                    for (int k = 0; k < K; k++) nt += aut[k] > 1;
                    a_nt += nt;
                    if (autcheck) {
                        const auto& cyc = W->cyc;
                        for (int k = 0; k < K; k++) {
                            vector<int> nm(n * n, 0);
                            for (auto& x : G.ent[k].num) { nm[x[0] * n + x[1]] += x[2]; nm[x[1] * n + x[0]] += x[2]; }
                            int ref[32], lab[32], linv[32], sg[32];
                            for (int i = 0; i < n; i++) ref[cyc[0][i]] = i;
                            u64 cnt = 0;
                            for (auto& c : cyc) for (int d = 0; d < 2; d++) for (int s0 = 0; s0 < n; s0++) {
                                int dir = d ? -1 : 1;
                                for (int i = 0; i < n; i++) lab[c[i]] = ((dir * (i - s0)) % n + n) % n;
                                for (int v = 0; v < n; v++) linv[lab[v]] = v;
                                for (int v = 0; v < n; v++) sg[v] = linv[ref[v]];
                                bool ok = true;
                                for (int v = 0; v < n && ok; v++) {
                                    uint32_t img = 0;
                                    for (uint32_t m = G.adj[v]; m; m &= m - 1) img |= 1u << sg[__builtin_ctz(m)];
                                    if (img != G.adj[sg[v]]) ok = false;
                                }
                                for (auto& x : G.ent[k].num) if (ok && nm[sg[x[0]] * n + sg[x[1]]] != nm[x[0] * n + x[1]]) ok = false;
                                cnt += ok;
                            }
                            if (cnt != aut[k]) a_bad++;
                        }
                    }
                    W->w.resize((size_t)K * NL);
                    gx::entry_weights(G, aut, LN, W->w.data());
                    W->nd = (int)G.e.size() - n;
                    W->off.assign(K + 1, 0);
                    for (int k = 0; k < K; k++) {
                        int c = 0;
                        for (auto& x : G.ent[k].num) c += x[2];
                        W->off[k + 1] = W->off[k] + c;
                        if ((uint64_t)(W->nd + c) * (maxp - 1) >= (1ULL << 37)) throw std::runtime_error("lhsg: exponent >= 2^37");
                    }
                    a_cyc += W->cyc.size();
                    a_eval += (u64)W->cyc.size() * 2 * n * K;
                    const size_t CH = 256;
                    for (size_t c0 = 0; c0 < W->cyc.size(); c0 += CH) {
                        #pragma omp task firstprivate(W, c0)
                        {
                            const gx::Group& G = *W->G;
                            const int K = W->K, nd = W->nd;
                            const vector<int>& off = W->off;
                            const int stride = nd + off[K];
                            const __m256i E0 = _mm256_mul_epu32(PM1, _mm256_set1_epi64x(nd));
                            vector<uint32_t> acc((size_t)K * NL, 0);
                            const int B = 32;
                            vector<int> IDX((size_t)B * stride);
                            int pos[32];
                            size_t c1 = std::min(W->cyc.size(), c0 + CH);
                            for (size_t cb = c0; cb < c1; cb += B) {
                                int nb = (int)std::min<size_t>(B, c1 - cb);
                                for (int b = 0; b < nb; b++) {
                                    const vector<int>& c = W->cyc[cb + b];
                                    for (int i = 0; i < n; i++) pos[c[i]] = i;
                                    int* ix = &IDX[(size_t)b * stride];
                                    int q = 0;
                                    for (auto& e : G.e) {
                                        int pu = pos[e.first], pw = pos[e.second];
                                        int dd = pu > pw ? pu - pw : pw - pu;
                                        if (dd == 1 || dd == n - 1) continue;
                                        ix[q++] = pu * n + pw;
                                    }
                                    if (q != nd) throw std::runtime_error("lhsg: cycle edge not in the graph");
                                    for (int k = 0; k < K; k++)
                                        for (auto& x : G.ent[k].num) for (int r = 0; r < x[2]; r++) ix[q++] = pos[x[0]] * n + pos[x[1]];
                                }
                                for (int d = 0; d < 2; d++) for (int s0 = 0; s0 < n; s0++) {
                                    const __m256i* T = (const __m256i*)(LT + (size_t)(d * n + s0) * n * n * 4);
                                    for (int b = 0; b < nb; b++) {
                                        const int* ix = &IDX[(size_t)b * stride];
                                        __m256i den0 = _mm256_setzero_si256(), den1 = _mm256_setzero_si256();
                                        int i = 0;
                                        for (; i + 1 < nd; i += 2) {
                                            den0 = _mm256_add_epi64(den0, _mm256_load_si256(T + ix[i]));
                                            den1 = _mm256_add_epi64(den1, _mm256_load_si256(T + ix[i + 1]));
                                        }
                                        if (i < nd) den0 = _mm256_add_epi64(den0, _mm256_load_si256(T + ix[i]));
                                        const __m256i base = _mm256_sub_epi64(E0, _mm256_add_epi64(den0, den1));
                                        const int* nx = ix + nd;
                                        for (int k = 0; k < K; k++) {
                                            __m256i E = base;
                                            for (int j = off[k]; j < off[k + 1]; j++) E = _mm256_add_epi64(E, _mm256_load_si256(T + nx[j]));
                                            uint64_t e[4];
                                            _mm256_storeu_si256((__m256i*)e, E);
                                            uint32_t* a = &acc[(size_t)k * NL];
                                            for (int l = 0; l < NL; l++) {
                                                uint64_t x = e[l];
                                                uint32_t v = LN.mul1(l, LN.mul1(l, TP[(x & 511) * NL + l], TP[(512 + ((x >> 9) & 511)) * NL + l]),
                                                                     LN.mul1(l, TP[(1024 + ((x >> 18) & 511)) * NL + l], TP[(1536 + (x >> 27)) * NL + l]));
                                                a[l] = LN.add1(l, a[l], v);
                                            }
                                        }
                                    }
                                }
                            }
                            uint32_t* pt = parts[omp_get_thread_num()].v;
                            for (int k = 0; k < K; k++)
                                for (int l = 0; l < NL; l++) pt[l] = LN.add1(l, pt[l], LN.mul1(l, W->w[(size_t)k * NL + l], acc[(size_t)k * NL + l]));
                        }
                    }
                }
            }
        }
        for (auto& P : parts) for (int l = 0; l < NL; l++) tot[l] = LN.add1(l, tot[l], P.v[l]);
        tot_cyc += a_cyc; tot_eval += a_eval; aut_bad += a_bad; aut_nontrivial += a_nt;
        fprintf(stderr, "done %s (%zu groups, %.0fs)\n", file.c_str(), gs.size(), now() - t0);
    }
    free(LT);
    double dt = now() - t0;
    printf("groups %llu entries %llu cycles %llu evaluations %llu time %.2fs core-ns/evaluation %.1f (%d lanes, x%d threads)\n",
           (unsigned long long)ngroups, (unsigned long long)nentries, (unsigned long long)tot_cyc,
           (unsigned long long)tot_eval, dt, dt * threads * 1e9 / std::max<double>(1, tot_eval), NL, threads);
    printf("aut nontrivial %llu", (unsigned long long)aut_nontrivial);
    if (autcheck) printf(" autcheck mismatches %llu", (unsigned long long)aut_bad);
    printf("\n");
    for (int l = 0; l < NL; l++)
        printf("value %d %llu %u\n", l, (unsigned long long)S.primes[l], LN.from_mont(l, LN.mul1(l, tot[l], S.xi2[l])));
    return autcheck && aut_bad ? 1 : 0;
}

int main(int argc, char** argv) {
    if (argc < 5) { fprintf(stderr, "usage: n4ne rhs|lhs <n> <p> <twistors> [graphs] [threads]\n"); return 2; }
    std::string cmd = argv[1];
    int n = atoi(argv[2]);
    Fp fp(strtoull(argv[3], nullptr, 10));
    F = &fp;
    try {
        if (cmd == "rhs") return cmd_rhs(n, argv[4], argc > 5 ? atoi(argv[5]) : 1);
        if (cmd == "lhs4") return cmd_lhs4(n, argv + 4, argv[4 + NL], argc > 5 + NL ? atoi(argv[5 + NL]) : 1);
        if (cmd == "lhsdl") return cmd_lhsdl(n, argv + 4, argv[4 + NL], argc > 5 + NL ? atoi(argv[5 + NL]) : 1);
        if (cmd == "lhsg" || cmd == "lhsgcheck")
            return cmd_lhsg(n, argv + 4, argv[4 + NL], argc > 5 + NL ? atoi(argv[5 + NL]) : 1, cmd == "lhsgcheck");
        if (cmd == "count") return cmd_count(n, argv[4], argc > 5 ? atoi(argv[5]) : 1);
        if (cmd == "lhs") return cmd_lhs(n, argv[4], argv[5], argc > 6 ? atoi(argv[6]) : 1);
    } catch (std::exception& e) { fprintf(stderr, "error: %s\n", e.what()); return 1; }
    return 2;
}
