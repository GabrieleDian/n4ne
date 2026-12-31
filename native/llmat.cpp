// llmat: how many f-graph coefficients does the maximal light-like limit fix?
//
//   llmat eval <n> <p> <points.txt> <graphs.bin[,graphs2.bin...]> <out.bin> [threads] [block]
//       For every f-graph G (in file order, all entries including coefficient 0) its light-like function
//       L_G = sum over its distinct labelled Hamiltonian terms of xi * (term), at each of the P points of
//       points.txt (P lines of 4n integers: the momentum twistors z_0..z_{n-1} of one point). Writes the P x K matrix
//       (uint32, row = point, normal form mod p) with a 16-byte header (P, K as int64), and per-graph statistics
//       (cycles, distinct terms) to <out.bin>.stats.
//   llmat evalx <n> <p> <points.txt> <graphs.bin[,graphs2.bin...]> <out.bin> [threads] [block]
//       The same, with each point given by its x^2_ab instead of twistors: one line of n(n-3)/2 integers, the
//       non-adjacent pairs a < b in lexicographic order (0-based, (0, n-1) adjacent). Any light-like n-gon, in any
//       dimension, gives such a point; L_G depends on the x^2 only.
//   llmat evalp <n> <k> <p> <points.txt> <graphs.bin[,graphs2.bin...]> <out.bin> [threads] [block]
//       A partial light-like limit: x_0..x_{k-1} a light-like k-gon (x^2_{a,a+1} = 0 cyclically mod k) and
//       x_k..x_{n-1} free. The function is the coefficient of the divergence prod_{a<k} 1/x^2_{a,a+1}: the sum over the
//       distinct labelled copies of G that contain the k-cycle edges (0 1)..(k-1 0), with those edges cancelled, times
//       prod_{a<k} X(a, a+2 mod k). Points as in evalx, over the pairs a < b that are not k-gon edges. evalp with k = n
//       is evalx.
//   llmat evalsym <n> <p> <points.txt> <graphs.bin[,graphs2.bin...]> <out.bin> [threads] [k]
//       Brute force over all n! labellings: sum over the bijections sigma of the labelled f-graph (no limit), at points
//       given by all n(n-1)/2 values x^2_ab, a < b lexicographic. This is |Aut G| times the symmetrised f-graph. With
//       k >= 4: only the labellings whose k-gon pairs carry solid edges, cancelled, times prod_{a<k} X(a, a+2 mod k),
//       i.e. |Aut G| times evalp (the k-gon pairs' values are then not used). Cost ~ e n! per graph and point.
//   llmat evalsymdp <n> <p> <points.txt> <graphs.bin[,graphs2.bin...]> <out.bin> [threads] [tries] [budget_GB]
//       The same sum as evalsym (no limit), by a dynamic programme over a vertex order: a state after placing
//       v_0..v_i is (the set of labels used, the labels of the placed vertices that still have unplaced neighbours),
//       and its value is the sum over the partial labellings that reach it (dense tables, pulled set by set). Cost ~ sum_i C(n,i) i!/(i-f_i)! (n-i) for
//       the frontier sizes f_i of the order (the best of [tries] randomised greedy orders), instead of e n!. With
//       budget_GB > 0 a graph starts only when its two tables fit in what the running ones leave of the budget.
//   llmat rank <p> <matrix.bin> <out.txt> [threads] [extra.bin]
//       Forward elimination mod p of the P x K matrix (optionally with extra columns appended: a P x E matrix in the
//       same format); prints rank, the free (non-pivot) columns, a basis of the kernel (sparse), and for each extra
//       column whether it lies in the column span.
//
// The light-like term of one Hamiltonian traversal (positions = labels, x^2_ab -> <a-1 a b-1 b>): xi^(n) times the
// labelled f-graph, with the cycle edges cancelled by xi's x^2_{a,a+1}; what is left is prod_a X(a,a+2) (one global
// factor per point) times prod_{solid non-cycle edges} X^-1 times prod_{numerators} X. Two traversals that give the same
// labelled graph give the same factor list, so the distinct terms are the distinct sorted factor lists (this is the
// division by |Aut|).
//
// Arithmetic: p < 2^31, Montgomery form with R = 2^32 in the evaluation loops (vectorised over points).
#include <algorithm>
#include <array>
#include <atomic>
#include <thread>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>
#include <omp.h>

using std::vector;
typedef uint32_t u32;
typedef uint64_t u64;

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

struct Mont {
    u32 p, pinv, r2;     // pinv = -p^-1 mod 2^32, r2 = R^2 mod p
    explicit Mont(u32 p_) : p(p_) {
        if (p_ >= (1u << 31) || !(p_ & 1)) throw std::runtime_error("need an odd p < 2^31");
        u32 x = 1;
        for (int i = 0; i < 5; i++) x *= 2 - p * x;     // x = p^-1 mod 2^32
        pinv = (u32)(0u - x);
        r2 = (u32)(((unsigned __int128)1 << 64) % p);
    }
    inline u32 mul(u32 a, u32 b) const {             // a b R^-1 mod p, inputs < p
        u64 t = (u64)a * b;
        u32 m = (u32)t * pinv;
        u32 u = (u32)((t + (u64)m * p) >> 32);
        return u >= p ? u - p : u;
    }
    u32 to(u32 a) const { return mul(a % p, r2); }
    u32 from(u32 a) const { return mul(a, 1); }
    u32 one() const { return to(1); }
};

static u64 powmod(u64 a, u64 e, u64 p) {
    u64 r = 1; a %= p;
    while (e) { if (e & 1) r = r * a % p; a = a * a % p; e >>= 1; }
    return r;
}

static u32 det4(const u64* a, const u64* b, const u64* c, const u64* d, u64 p) {
    // Laplace along the first two rows; entries < p < 2^31
    const u64* M[4] = {a, b, c, d};
    u64 m[4][4];
    for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) m[i][j] = M[i][j] % p;
    auto d2 = [&](int r0, int r1, int c0, int c1) { return (m[r0][c0] * m[r1][c1] % p + p * p - m[r0][c1] * m[r1][c0] % p) % p; };
    int pairs[6][2] = {{0, 1}, {0, 2}, {0, 3}, {1, 2}, {1, 3}, {2, 3}};
    int sgn[6] = {1, -1, 1, 1, -1, 1};
    u64 s = 0;
    for (int k = 0; k < 6; k++) {
        int c0 = pairs[k][0], c1 = pairs[k][1], o0 = pairs[5 - k][0], o1 = pairs[5 - k][1];
        u64 v = d2(0, 1, c0, c1) * d2(2, 3, o0, o1) % p;
        s = sgn[k] > 0 ? (s + v) % p : (s + p - v) % p;
    }
    return (u32)s;
}

struct Graph { int64_t cn, cd; vector<std::pair<int, int>> e; vector<std::array<int, 3>> num; };

static vector<Graph> read_graphs(FILE* f, int n) {     // closes f
    int32_t nn, cnt;
    if (fread(&nn, 4, 1, f) != 1 || fread(&cnt, 4, 1, f) != 1 || nn != n) throw std::runtime_error("bad header");
    vector<Graph> g(cnt);
    for (auto& G : g) {
        int32_t ne, nm;
        if (fread(&G.cn, 8, 1, f) != 1 || fread(&G.cd, 8, 1, f) != 1 || fread(&ne, 4, 1, f) != 1) throw std::runtime_error("trunc");
        G.e.resize(ne);
        for (auto& e : G.e) { uint8_t b[2]; if (fread(b, 1, 2, f) != 2) throw std::runtime_error("trunc"); if (b[0] >= n || b[1] >= n || b[0] == b[1]) throw std::runtime_error("bad edge"); e = {b[0], b[1]}; }
        if (fread(&nm, 4, 1, f) != 1) throw std::runtime_error("trunc");
        G.num.resize(nm);
        for (auto& x : G.num) { uint8_t b[3]; if (fread(b, 1, 3, f) != 3) throw std::runtime_error("trunc"); if (b[0] >= n || b[1] >= n || b[0] == b[1]) throw std::runtime_error("bad numerator"); x = {b[0], b[1], b[2]}; }
    }
    fclose(f);
    return g;
}

struct CycleDFS {     // the undirected k-cycles through s on vertices >= s, each once (second vertex < last)
    int k, s; const u32* allowed; vector<int> path; vector<vector<int>>* out;
    void dfs(int v, u32 seen) {
        if ((int)path.size() == k) {
            if ((allowed[v] >> s & 1u) && path[1] < path[k - 1]) out->push_back(path);
            return;
        }
        u32 m = allowed[v] & ~seen;
        while (m) {
            int w = __builtin_ctz(m); m &= m - 1;
            path.push_back(w); dfs(w, seen | (1u << w)); path.pop_back();
        }
    }
};

static vector<std::string> split_paths(const char* gpaths) {
    vector<std::string> files;
    std::string all = gpaths;
    size_t q = 0;
    while (q <= all.size()) {
        size_t c = all.find(',', q);
        if (c == std::string::npos) c = all.size();
        if (c > q) files.push_back(all.substr(q, c - q));
        q = c + 1;
    }
    return files;
}

static vector<Graph> read_graph_files(const char* gpaths, int n) {
    vector<Graph> gs;
    for (auto& f : split_paths(gpaths)) {
        FILE* h = fopen(f.c_str(), "rb");
        if (!h) throw std::runtime_error("cannot open " + f);
        auto g = read_graphs(h, n);
        gs.insert(gs.end(), g.begin(), g.end());
    }
    return gs;
}

static vector<vector<u64>> read_points(const char* path, int width) {
    vector<vector<u64>> pts;
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open points");
    while (true) {
        vector<u64> z(width);
        for (auto& x : z) if (!(in >> x)) return pts;
        pts.push_back(z);
    }
}

static void write_matrix(const char* path, int64_t P, int64_t K, const vector<u32>& out) {
    FILE* f = fopen(path, "wb");
    if (!f) throw std::runtime_error(std::string("cannot open ") + path);
    int64_t hdr[2] = {P, K};
    fwrite(hdr, 8, 2, f);
    fwrite(out.data(), 4, out.size(), f);
    fclose(f);
}

static int64_t kgon_pairs(int n, int k) { return n * (n - 1) / 2 - k; }

static inline bool kgon_pair(int a, int b, int k) {   // (a, b) an edge of the k-gon on the labels 0..k-1
    if (a >= k || b >= k) return false;
    int d = a > b ? a - b : b - a;
    return d == 1 || d == k - 1;
}

struct EvalStats { vector<u64> ncyc, nterm; u64 cycles = 0, terms = 0; double secs = 0; };

// The P x K matrix of the k-gon limits (the commands eval, evalx, evalp).
static EvalStats eval_core(int n, int k, u32 p, const vector<vector<u64>>& pts, const vector<Graph>& gs, u32* out, int threads,
                           int B, bool xsq, bool verbose) {
    double t0 = now();
    Mont M(p);
    if (k < 4 || k > n || n > 31) throw std::runtime_error("need 4 <= k <= n <= 31");
    if (k < n && !xsq) throw std::runtime_error("a partial limit (k < n) takes x^2 points");
    // pair index of the unordered pairs (a < b) that are not k-gon edges
    vector<int> pidx(n * n, -1);
    int np = 0;
    for (int a = 0; a < n; a++) for (int b = a + 1; b < n; b++) {
        if (kgon_pair(a, b, k)) continue;
        pidx[a * n + b] = pidx[b * n + a] = np++;
    }
    // points: 4n twistor entries, or (xsq) the np values x^2_ab
    const long P = pts.size();
    if (P == 0) throw std::runtime_error("no points");
    // tables: T[f * P + s], f < np: X (Montgomery), f >= np: X^-1
    vector<u32> T((size_t)2 * np * P), XI(P);
    for (long s = 0; s < P; s++) {
        const u64* z = pts[s].data();
        auto Z = [&](int i) { return z + 4 * (((i % n) + n) % n); };
        u32 xi = M.one();
        for (int a = 0; a < n; a++) for (int b = a + 1; b < n; b++) {
            int q = pidx[a * n + b];
            if (q < 0) continue;
            u32 x = xsq ? (u32)(z[q] % p) : det4(Z(a - 1), Z(a), Z(b - 1), Z(b), p);
            if (!x) throw std::runtime_error("X = 0 at a sample point (non-generic)");
            T[(size_t)q * P + s] = M.to(x);
            T[(size_t)(np + q) * P + s] = M.to((u32)powmod(x, p - 2, p));
        }
        for (int a = 0; a < k; a++) xi = M.mul(xi, T[(size_t)pidx[a * n + (a + 2) % k] * P + s]);
        XI[s] = xi;
    }
    const long K = gs.size();
    for (auto& G : gs) {
        size_t nf = G.e.size();
        for (auto& x : G.num) nf += x[2];
        if (nf > 90) throw std::runtime_error("too many factors");
    }
    if (verbose) fprintf(stderr, "llmat eval: n=%d k=%d p=%u P=%ld K=%ld pairs=%d setup %.1fs\n", n, k, p, P, K, np, now() - t0);
    std::fill(out, out + (size_t)P * K, 0u);
    vector<u64> ncyc(K, 0), nterm(K, 0);
    const u32 one = M.one();
    u64 tot_terms = 0, tot_cyc = 0;
    long done = 0, step = std::max<long>(1, K / 20);
    double t1 = now();
    #pragma omp parallel num_threads(threads) reduction(+:tot_terms, tot_cyc)
    {
        vector<vector<int>> cyc;
        vector<int> nm(n * n);
        vector<uint16_t> flat;           // factor lists of the distinct terms, each preceded by its length
        std::unordered_set<std::string> seen;
        vector<u32> acc(B), tmp(B);
        #pragma omp for schedule(dynamic, 1)
        for (long gi = 0; gi < K; gi++) {
            const Graph& G = gs[gi];
            u32 allowed[32] = {0};
            std::fill(nm.begin(), nm.end(), 0);
            for (auto& x : G.num) { nm[x[0] * n + x[1]] += x[2]; nm[x[1] * n + x[0]] += x[2]; }
            for (auto& e : G.e)
                if (!nm[e.first * n + e.second]) { allowed[e.first] |= 1u << e.second; allowed[e.second] |= 1u << e.first; }
            cyc.clear();
            for (int s0 = 0; n - s0 >= k; s0++) {
                CycleDFS D{k, s0, allowed, {s0}, &cyc};
                D.dfs(s0, (2u << s0) - 1);
            }
            ncyc[gi] = cyc.size();
            tot_cyc += cyc.size();
            if (cyc.empty()) continue;
            seen.clear();
            flat.clear();
            int lab[32];
            uint16_t fl[96];
            vector<int> rest;
            for (auto& c : cyc) {
                u32 in = 0;
                for (int v : c) in |= 1u << v;
                rest.clear();
                for (int v = 0; v < n; v++) if (!(in >> v & 1u)) rest.push_back(v);
                do {                                                  // the free points: every assignment
                    for (int j = 0; j < n - k; j++) lab[rest[j]] = k + j;
                    for (int start = 0; start < k; start++) for (int dir = 1; dir >= -1; dir -= 2) {
                        for (int i = 0; i < k; i++) lab[c[((start + dir * i) % k + k) % k]] = i;
                        int nf = 0;
                        for (auto& e : G.e) {
                            int a = lab[e.first], b = lab[e.second];
                            if (kgon_pair(a, b, k)) continue;                 // cycle edge, cancelled by xi
                            fl[nf++] = (uint16_t)(np + pidx[a * n + b]);    // 1 / X
                        }
                        for (auto& x : G.num) {
                            int q = pidx[lab[x[0]] * n + lab[x[1]]];
                            if (q < 0) throw std::runtime_error("numerator on a cycle pair");
                            for (int r = 0; r < x[2]; r++) fl[nf++] = (uint16_t)q;
                        }
                        if (nf > 90) throw std::runtime_error("too many factors");
                        std::sort(fl, fl + nf);
                        std::string key((const char*)fl, 2 * nf);
                        if (!seen.insert(key).second) continue;
                        flat.push_back((uint16_t)nf);
                        flat.insert(flat.end(), fl, fl + nf);
                    }
                } while (std::next_permutation(rest.begin(), rest.end()));
            }
            nterm[gi] = seen.size();
            tot_terms += seen.size();
            for (long s0 = 0; s0 < P; s0 += B) {
                int nb = (int)std::min<long>(B, P - s0);
                std::fill(acc.begin(), acc.begin() + nb, 0u);
                size_t q = 0;
                while (q < flat.size()) {
                    int nf = flat[q++];
                    if (!nf) { for (int s = 0; s < nb; s++) { u32 v = acc[s] + one; acc[s] = v >= p ? v - p : v; } continue; }
                    const u32* t0p = &T[(size_t)flat[q] * P + s0];
                    for (int s = 0; s < nb; s++) tmp[s] = t0p[s];
                    for (int i = 1; i < nf; i++) {
                        const u32* tp = &T[(size_t)flat[q + i] * P + s0];
                        for (int s = 0; s < nb; s++) tmp[s] = M.mul(tmp[s], tp[s]);
                    }
                    q += nf;
                    for (int s = 0; s < nb; s++) { u32 v = acc[s] + tmp[s]; acc[s] = v >= p ? v - p : v; }
                }
                for (int s = 0; s < nb; s++) out[(size_t)(s0 + s) * K + gi] = M.from(M.mul(acc[s], XI[s0 + s]));
            }
            long d;
            #pragma omp atomic capture
            d = ++done;
            if (verbose && d % step == 0) fprintf(stderr, "llmat eval: %ld of %ld graphs (%.0fs)\n", d, K, now() - t1);
        }
    }
    EvalStats st;
    st.ncyc.swap(ncyc); st.nterm.swap(nterm);
    st.cycles = tot_cyc; st.terms = tot_terms; st.secs = now() - t1;
    return st;
}

static int cmd_eval(int n, int k, u32 p, const char* ppath, const char* gpaths, const char* opath, int threads,
                    int B, bool xsq) {
    const vector<vector<u64>> pts = read_points(ppath, xsq ? kgon_pairs(n, k) : 4 * n);
    const vector<Graph> gs = read_graph_files(gpaths, n);
    const long P = pts.size(), K = gs.size();
    vector<u32> out((size_t)P * K);
    EvalStats st = eval_core(n, k, p, pts, gs, out.data(), threads, B, xsq, true);
    fprintf(stderr, "llmat eval: %llu cycles, %llu distinct terms, %.1fs (%.2f core-ns per term-point)\n",
            (unsigned long long)st.cycles, (unsigned long long)st.terms, st.secs,
            st.secs * threads * 1e9 / std::max<double>(1, (double)st.terms * P));
    write_matrix(opath, P, K, out);
    std::string sp = std::string(opath) + ".stats";
    FILE* g = fopen(sp.c_str(), "w");
    for (long i = 0; i < K; i++) fprintf(g, "%ld %llu %llu\n", i, (unsigned long long)st.ncyc[i], (unsigned long long)st.nterm[i]);
    fclose(g);
    printf("P %ld K %ld cycles %llu terms %llu time %.1f\n", P, K, (unsigned long long)st.cycles, (unsigned long long)st.terms, st.secs);
    return 0;
}

// evalsym: the brute-force sum over all bijections sigma: vertices -> labels, depth first in a vertex order that meets
// the graph's pairs early, the partial products vectorised over the points.
struct SymDFS {
    const Mont* M; int n, k, P;
    vector<int> order;                       // vertex at each level
    vector<vector<std::pair<int, int>>> back; // per level: (earlier level, net exponent) of the pairs with nonzero exponent
    vector<vector<std::pair<int, int>>> all;  // per level: (earlier level, net exponent) of every earlier vertex (k >= 4)
    const vector<u32>* T; int npair; const vector<int>* pid; const vector<char>* kg;
    vector<vector<u32>> buf; vector<int> lab; vector<u32> acc;
    const u32* tab(int e, int a, int b) const {   // the P values of X_ab^e (Montgomery), e in -1..4, e != 0
        int r = e < 0 ? 0 : e;
        return &(*T)[((size_t)r * npair + (*pid)[a * n + b]) * P];
    }
    void rec(int lv, u32 used) {
        const u32* cur = buf[lv].data();
        u32* nx = buf[lv + 1].data();
        u32 freem = ((n == 32) ? ~0u : ((1u << n) - 1)) & ~used;
        while (freem) {
            int l = __builtin_ctz(freem); freem &= freem - 1;
            bool zero = false;
            for (int s = 0; s < P; s++) nx[s] = cur[s];
            if (k >= 4) {
                for (auto& pe : all[lv]) {
                    int m = lab[pe.first];
                    if ((*kg)[l * n + m]) {          // a k-gon pair: needs a solid edge with no numerator (cancelled)
                        if (pe.second != -1) { zero = true; break; }
                        continue;
                    }
                    if (!pe.second) continue;
                    const u32* t = tab(pe.second, l, m);
                    for (int s = 0; s < P; s++) nx[s] = M->mul(nx[s], t[s]);
                }
            } else {
                for (auto& pe : back[lv]) {
                    const u32* t = tab(pe.second, l, lab[pe.first]);
                    for (int s = 0; s < P; s++) nx[s] = M->mul(nx[s], t[s]);
                }
            }
            if (zero) continue;
            if (lv == n - 1) {
                for (int s = 0; s < P; s++) { u32 v = acc[s] + nx[s]; acc[s] = v >= M->p ? v - M->p : v; }
            } else {
                lab[lv] = l;
                rec(lv + 1, used | (1u << l));
            }
        }
    }
};

// powers x^1 .. x^(NPOW-1) are tabulated (slot 0 is x^-1); a numerator edge has multiplicity <= n - 5
static const int NPOW = 27;

static int cmd_sym(int n, u32 p, const char* ppath, const char* gpaths, const char* opath, int threads, int k) {
    double t0 = now();
    Mont M(p);
    if (n > 31 || n < 4) throw std::runtime_error("need 4 <= n <= 31");
    if (k && (k < 4 || k > n)) throw std::runtime_error("need k = 0 or 4 <= k <= n");
    vector<int> pid(n * n, -1);
    int npair = 0;
    for (int a = 0; a < n; a++) for (int b = a + 1; b < n; b++) pid[a * n + b] = pid[b * n + a] = npair++;
    vector<char> kg(n * n, 0);
    for (int a = 0; a < n; a++) for (int b = 0; b < n; b++) if (a != b && k) kg[a * n + b] = kgon_pair(a, b, k);
    vector<vector<u64>> pts;
    {
        std::ifstream in(ppath);
        if (!in) throw std::runtime_error("cannot open points");
        while (true) {
            vector<u64> z(npair);
            bool ok = true;
            for (auto& x : z) if (!(in >> x)) { ok = false; break; }
            if (!ok) break;
            pts.push_back(z);
        }
    }
    const int P = pts.size();
    if (P == 0) throw std::runtime_error("no points");
    // T[(r * npair + q) * P + s]: r = 0: X^-1, r = 1..NPOW-1: X^r (Montgomery)
    vector<u32> T((size_t)NPOW * npair * P), XI(P, M.one());
    for (int s = 0; s < P; s++) for (int a = 0; a < n; a++) for (int b = a + 1; b < n; b++) {
        int q = pid[a * n + b];
        u32 x = (u32)(pts[s][q] % p);
        if (k && kgon_pair(a, b, k)) { for (int r = 0; r < NPOW; r++) T[((size_t)r * npair + q) * P + s] = 0; continue; }
        if (!x) throw std::runtime_error("X = 0 at a sample point (non-generic)");
        u32 xm = M.to(x), pw = xm;
        T[((size_t)0 * npair + q) * P + s] = M.to((u32)powmod(x, p - 2, p));
        for (int r = 1; r < NPOW; r++) { T[((size_t)r * npair + q) * P + s] = pw; pw = M.mul(pw, xm); }
    }
    if (k) for (int s = 0; s < P; s++) for (int a = 0; a < k; a++)
        XI[s] = M.mul(XI[s], T[((size_t)1 * npair + pid[a * n + (a + 2) % k]) * P + s]);
    vector<Graph> gs;
    gs = read_graph_files(gpaths, n);
    const long K = gs.size();
    fprintf(stderr, "llmat evalsym: n=%d k=%d p=%u P=%d K=%ld setup %.1fs\n", n, k, p, P, K, now() - t0);
    vector<u32> out((size_t)P * K, 0);
    double t1 = now();
    for (long gi = 0; gi < K; gi++) {
        const Graph& G = gs[gi];
        vector<int> ex(n * n, 0);                          // net exponent: numerators minus solid edges
        for (auto& e : G.e) { ex[e.first * n + e.second]--; ex[e.second * n + e.first]--; }
        for (auto& x : G.num) { ex[x[0] * n + x[1]] += x[2]; ex[x[1] * n + x[0]] += x[2]; }
        for (int a = 0; a < n * n; a++) if (ex[a] < -1 || ex[a] >= NPOW) throw std::runtime_error("exponent out of range");
        // vertex order: greedily the vertex with the most nonzero pairs to the vertices already placed
        vector<int> order;
        vector<char> placed(n, 0);
        for (int lv = 0; lv < n; lv++) {
            int best = -1, bc = -1;
            for (int v = 0; v < n; v++) if (!placed[v]) {
                int c = 0;
                for (int u : order) c += ex[u * n + v] != 0;
                if (c > bc) { bc = c; best = v; }
            }
            order.push_back(best); placed[best] = 1;
        }
        SymDFS base;
        base.M = &M; base.n = n; base.k = k; base.P = P; base.order = order; base.T = &T; base.npair = npair;
        base.pid = &pid; base.kg = &kg;
        base.back.assign(n, {}); base.all.assign(n, {});
        for (int lv = 0; lv < n; lv++) for (int j = 0; j < lv; j++) {
            int e = ex[order[lv] * n + order[j]];
            if (e) base.back[lv].push_back({j, e});
            base.all[lv].push_back({j, e});
        }
        // tasks: the labels of the first two levels
        vector<std::pair<int, int>> tasks;
        for (int a = 0; a < n; a++) for (int b = 0; b < n; b++) if (a != b) tasks.push_back({a, b});
        vector<u32> tot(P, 0);
        #pragma omp parallel num_threads(threads)
        {
            SymDFS D = base;
            D.buf.assign(n + 1, vector<u32>(P));
            D.lab.assign(n, -1);
            D.acc.assign(P, 0);
            #pragma omp for schedule(dynamic, 1)
            for (size_t t = 0; t < tasks.size(); t++) {
                int a = tasks[t].first, b = tasks[t].second;
                // level 0 gets label a, level 1 label b: the factor between them, or the k-gon rule
                vector<u32>& b2 = D.buf[2];
                for (int s = 0; s < P; s++) b2[s] = M.one();
                int e = ex[order[1] * n + order[0]];
                if (k && kg[a * n + b]) { if (e != -1) continue; }
                else if (e) { const u32* tv = D.tab(e, b, a); for (int s = 0; s < P; s++) b2[s] = M.mul(b2[s], tv[s]); }
                D.lab[0] = a; D.lab[1] = b;
                if (n == 2) { for (int s = 0; s < P; s++) { u32 v = D.acc[s] + b2[s]; D.acc[s] = v >= p ? v - p : v; } }
                else D.rec(2, (1u << a) | (1u << b));
            }
            #pragma omp critical
            for (int s = 0; s < P; s++) { u32 v = tot[s] + D.acc[s]; tot[s] = v >= p ? v - p : v; }
        }
        for (int s = 0; s < P; s++) out[(size_t)s * K + gi] = M.from(M.mul(tot[s], XI[s]));
        fprintf(stderr, "llmat evalsym: graph %ld of %ld (%.0fs)\n", gi + 1, K, now() - t1);
    }
    FILE* f = fopen(opath, "wb");
    int64_t hdr[2] = {P, K};
    fwrite(hdr, 8, 2, f);
    fwrite(out.data(), 4, out.size(), f);
    fclose(f);
    printf("P %d K %ld time %.1f\n", P, K, now() - t1);
    return 0;
}

static std::atomic<long long> mem_used{0};

static double binom(int n, int k) { double r = 1; for (int i = 0; i < k; i++) r = r * (n - i) / (i + 1); return r; }
static double perm(int n, int k) { double r = 1; for (int i = 0; i < k; i++) r *= n - i; return r; }

struct DPOrder { vector<int> order; vector<int> fsize; double cost = 0; double peak = 0; };

static DPOrder dp_order(int n, const vector<int>& ex, int tries, u64 seed) {
    // randomised greedy: next the vertex that leaves the smallest frontier; cost = number of transitions
    DPOrder best;
    best.cost = 1e300;
    u64 st = seed * 2654435761ull + 12345;
    auto rnd = [&]() { st ^= st << 13; st ^= st >> 7; st ^= st << 17; return st; };
    for (int t = 0; t < tries; t++) {
        DPOrder o;
        u32 placed = 0;
        auto frontier = [&](u32 pl) {
            int f = 0;
            for (int u = 0; u < n; u++) if (pl >> u & 1u) {
                bool open = false;
                for (int w = 0; w < n && !open; w++) if (!(pl >> w & 1u) && ex[u * n + w]) open = true;
                f += open;
            }
            return f;
        };
        int first = (int)(rnd() % n);
        o.order.push_back(first); placed |= 1u << first;
        while ((int)o.order.size() < n) {
            int bv = -1, bf = 1 << 30; u64 br = 0;
            for (int v = 0; v < n; v++) if (!(placed >> v & 1u)) {
                int f = frontier(placed | (1u << v));
                u64 r = rnd();
                if (f < bf || (f == bf && r < br)) { bf = f; bv = v; br = r; }
            }
            o.order.push_back(bv); placed |= 1u << bv;
        }
        u32 pl = 0;
        int fprev = 0;
        for (int i = 0; i < n; i++) {
            o.cost += binom(n, i) * perm(i, fprev) * (n - i);
            pl |= 1u << o.order[i];
            int f = frontier(pl);
            o.fsize.push_back(f);
            o.peak = std::max(o.peak, binom(n, i + 1) * perm(i + 1, f));
            fprev = f;
        }
        if (o.cost < best.cost) best = o;
    }
    return best;
}

struct DPStats { vector<double> cost, peak; double secs = 0; };

// The P x K matrix of the sums over all n! labellings (the command evalsymdp).
static DPStats symdp_core(int n, u32 p, const vector<vector<u64>>& pts, const vector<Graph>& gs, u32* out, int threads, int tries,
                          double budget_gb, bool verbose) {
    double t0 = now();
    Mont M(p);
    if (n > 15 || n < 4) throw std::runtime_error("need 4 <= n <= 15");
    vector<int> pid(n * n, -1);
    int npair = 0;
    for (int a = 0; a < n; a++) for (int b = a + 1; b < n; b++) pid[a * n + b] = pid[b * n + a] = npair++;
    const int P = pts.size();
    if (P == 0) throw std::runtime_error("no points");
    // T[((r * n + a) * n + b) * P + s]: r = 0: X_ab^-1, r = 1..NPOW-1: X_ab^r (Montgomery); a = b unused
    vector<u32> T((size_t)NPOW * n * n * P, 0);
    for (int s = 0; s < P; s++) for (int a = 0; a < n; a++) for (int b = 0; b < n; b++) {
        if (a == b) continue;
        u32 x = (u32)(pts[s][pid[a * n + b]] % p);
        if (!x) throw std::runtime_error("X = 0 at a sample point (non-generic)");
        u32 xm = M.to(x), pw = xm;
        T[(((size_t)0 * n + a) * n + b) * P + s] = M.to((u32)powmod(x, p - 2, p));
        for (int r = 1; r < NPOW; r++) { T[(((size_t)r * n + a) * n + b) * P + s] = pw; pw = M.mul(pw, xm); }
    }
    const long K = gs.size();
    for (auto& G : gs) {
        vector<int> ex(n * n, 0);
        for (auto& e : G.e) ex[std::min(e.first, e.second) * n + std::max(e.first, e.second)]--;
        for (auto& x : G.num) ex[std::min(x[0], x[1]) * n + std::max(x[0], x[1])] += x[2];
        for (int q : ex) if (q < -1 || q >= NPOW) throw std::runtime_error("exponent out of range");
    }
    if (verbose) fprintf(stderr, "llmat evalsymdp: n=%d p=%u P=%d K=%ld setup %.1fs\n", n, p, P, K, now() - t0);
    vector<vector<u32>> subs(n + 1);                     // the label sets by size, and each one's rank
    vector<u32> srank((size_t)1 << n);
    for (u32 U = 0; U < (1u << n); U++) { int m = __builtin_popcount(U); srank[U] = subs[m].size(); subs[m].push_back(U); }
    std::fill(out, out + (size_t)P * K, 0u);
    vector<double> cost(K), peak(K);
    double t1 = now();
    long done = 0, step = std::max<long>(1, K / 20);
    #pragma omp parallel num_threads(threads)
    {
        vector<u32> fac(P);
        #pragma omp for schedule(dynamic, 1)
        for (long gi = 0; gi < K; gi++) {
            const Graph& G = gs[gi];
            vector<int> ex(n * n, 0);
            for (auto& e : G.e) { ex[e.first * n + e.second]--; ex[e.second * n + e.first]--; }
            for (auto& x : G.num) { ex[x[0] * n + x[1]] += x[2]; ex[x[1] * n + x[0]] += x[2]; }
            DPOrder o = dp_order(n, ex, tries, (u64)gi + 1);
            cost[gi] = o.cost; peak[gi] = o.peak;
            // memory: the source and target tables of the largest consecutive pair of steps; wait for the budget
            double need = 0;
            for (int i = 0; i < n; i++)
                need = std::max(need, (binom(n, i) * perm(i, i ? o.fsize[i - 1] : 0) + binom(n, i + 1) * perm(i + 1, o.fsize[i]))
                                          * P * 4.0);
            const long long nb = (long long)need;
            if (budget_gb > 0) {
                const long long cap = (long long)(budget_gb * 1e9);
                while (true) {
                    long long cur = mem_used.load();
                    if ((cur == 0 || cur + nb <= cap) && mem_used.compare_exchange_weak(cur, cur + nb)) break;
                    std::this_thread::sleep_for(std::chrono::milliseconds(20));
                }
            }
            // frontier lists: F[i] = the frontier after step i (vertices, in a fixed order)
            vector<vector<int>> F(n);
            u32 pl = 0;
            for (int i = 0; i < n; i++) {
                pl |= 1u << o.order[i];
                const vector<int>& prev = i ? F[i - 1] : vector<int>();
                vector<int> ext = prev;
                ext.push_back(o.order[i]);
                for (int u : ext) {
                    bool open = false;
                    for (int w = 0; w < n && !open; w++) if (!(pl >> w & 1u) && ex[u * n + w]) open = true;
                    if (open) F[i].push_back(u);
                }
            }
            // dense tables: block of the label set U (rank among the sets of its size), then the frontier's labels as
            // an injective tuple of positions in U, ranked lexicographically (Lehmer code)
            vector<u32> A(P, M.one()), Bv;
            for (int i = 0; i < n; i++) {
                const int v = o.order[i];
                const vector<int> prev = i ? F[i - 1] : vector<int>();
                const int fp = prev.size(), f = F[i].size(), m = i + 1;
                vector<std::pair<int, int>> back;              // (position in prev, exponent)
                for (int j = 0; j < fp; j++) if (ex[prev[j] * n + v]) back.push_back({j, ex[prev[j] * n + v] < 0 ? 0 : ex[prev[j] * n + v]});
                vector<int> src;                                // new frontier: positions in prev + [v] (fp = v)
                for (int u : F[i]) {
                    int q = -1;
                    for (int j = 0; j < fp; j++) if (prev[j] == u) q = j;
                    src.push_back(u == v ? fp : q);
                }
                const size_t nsrc = (size_t)perm(m - 1, fp), ntgt = (size_t)perm(m, f);
                vector<u32>().swap(Bv);                         // release the step-before-last's table first, so
                Bv.assign(subs[m].size() * ntgt * P, 0);         // that only the two tables of the budget are alive
                int el[16], pos[16], lab[16], posn[16];
                for (size_t ut = 0; ut < subs[m].size(); ut++) {
                    const u32 Ut = subs[m][ut];
                    for (int x = 0, q = 0; x < n; x++) if (Ut >> x & 1u) posn[x] = q++;
                    u32* tb = &Bv[ut * ntgt * P];
                    for (u32 lm = Ut; lm; lm &= lm - 1) {
                        const int l = __builtin_ctz(lm);
                        const u32 U = Ut ^ (1u << l);
                        int q = 0;
                        for (int x = 0; x < n; x++) if (U >> x & 1u) el[q++] = x;
                        const u32* sb = &A[(size_t)srank[U] * nsrc * P];
                        // the source tuples in lexicographic order = rank order
                        for (int j = 0; j < fp; j++) pos[j] = j;
                        for (size_t si = 0; si < nsrc; si++) {
                            for (int j = 0; j < fp; j++) lab[j] = el[pos[j]];
                            lab[fp] = l;
                            for (int s2 = 0; s2 < P; s2++) fac[s2] = sb[si * P + s2];
                            for (auto& be : back) {
                                const u32* t = &T[(((size_t)be.second * n + l) * n + lab[be.first]) * P];
                                for (int s2 = 0; s2 < P; s2++) fac[s2] = M.mul(fac[s2], t[s2]);
                            }
                            size_t r = 0;
                            u32 used = 0;
                            for (int j = 0; j < f; j++) {
                                int x = posn[lab[src[j]]];
                                r = r * (m - j) + (x - __builtin_popcount(used & ((1u << x) - 1)));
                                used |= 1u << x;
                            }
                            u32* tv = &tb[r * P];
                            for (int s2 = 0; s2 < P; s2++) { u32 w = tv[s2] + fac[s2]; tv[s2] = w >= p ? w - p : w; }
                            // next injective tuple of fp positions from 0..m-2
                            int j = fp - 1;
                            while (j >= 0) {
                                u32 taken = 0;
                                for (int k = 0; k < j; k++) taken |= 1u << pos[k];
                                int x = pos[j] + 1;
                                while (x < m - 1 && (taken >> x & 1u)) x++;
                                if (x < m - 1) {
                                    pos[j] = x;
                                    taken |= 1u << x;
                                    for (int k = j + 1, y = 0; k < fp; k++) { while (taken >> y & 1u) y++; pos[k] = y; taken |= 1u << y; }
                                    break;
                                }
                                j--;
                            }
                        }
                    }
                }
                std::swap(A, Bv);
            }
            if (A.size() != (size_t)P) throw std::runtime_error("DP did not end in one state");
            for (int s2 = 0; s2 < P; s2++) out[(size_t)s2 * K + gi] = M.from(A[s2]);
            A.clear(); A.shrink_to_fit(); Bv.clear(); Bv.shrink_to_fit();
            if (budget_gb > 0) mem_used -= nb;
            long d;
            #pragma omp atomic capture
            d = ++done;
            if (verbose && d % step == 0) fprintf(stderr, "llmat evalsymdp: %ld of %ld graphs (%.0fs)\n", d, K, now() - t1);
        }
    }
    DPStats st;
    st.cost.swap(cost); st.peak.swap(peak); st.secs = now() - t1;
    return st;
}

static int cmd_symdp(int n, u32 p, const char* ppath, const char* gpaths, const char* opath, int threads, int tries,
                     double budget_gb) {
    const vector<vector<u64>> pts = read_points(ppath, n * (n - 1) / 2);
    const vector<Graph> gs = read_graph_files(gpaths, n);
    const long P = pts.size(), K = gs.size();
    vector<u32> out((size_t)P * K);
    DPStats st = symdp_core(n, p, pts, gs, out.data(), threads, tries, budget_gb, true);
    write_matrix(opath, P, K, out);
    std::string sp = std::string(opath) + ".stats";
    FILE* g = fopen(sp.c_str(), "w");
    for (long i = 0; i < K; i++) fprintf(g, "%ld %.0f %.0f\n", i, st.cost[i], st.peak[i]);
    fclose(g);
    double tc = 0, mp = 0;
    for (long i = 0; i < K; i++) { tc += st.cost[i]; mp = std::max(mp, st.peak[i]); }
    printf("P %ld K %ld transitions %.3g peak_states %.3g time %.1f\n", P, K, tc, mp, st.secs);
    return 0;
}

static vector<u32> read_matrix(const char* path, long& P, long& K) {
    FILE* f = fopen(path, "rb");
    if (!f) throw std::runtime_error(std::string("cannot open ") + path);
    int64_t hdr[2];
    if (fread(hdr, 8, 2, f) != 2) throw std::runtime_error("bad matrix header");
    P = hdr[0]; K = hdr[1];
    vector<u32> m((size_t)P * K);
    if (fread(m.data(), 4, m.size(), f) != m.size()) throw std::runtime_error("short matrix");
    fclose(f);
    return m;
}

static int cmd_rank(u32 p, const char* mpath, const char* opath, int threads, const char* xpath) {
    Mont M(p);
    long P, K, P2 = 0, E = 0;
    vector<u32> A = read_matrix(mpath, P, K);
    vector<u32> X;
    if (xpath) { X = read_matrix(xpath, P2, E); if (P2 != P) throw std::runtime_error("extra columns: row count differs"); }
    const long C = K + E;
    vector<u32> W((size_t)P * C);
    for (long i = 0; i < P; i++) {
        memcpy(&W[(size_t)i * C], &A[(size_t)i * K], 4 * K);
        if (E) memcpy(&W[(size_t)i * C + K], &X[(size_t)i * E], 4 * E);
    }
    A.clear(); A.shrink_to_fit(); X.clear();
    double t0 = now();
    vector<long> piv;          // pivot column of row r
    long r = 0;
    vector<u32> prm(C);
    for (long c = 0; c < K && r < P; c++) {
        long q = -1;
        for (long i = r; i < P; i++) if (W[(size_t)i * C + c]) { q = i; break; }
        if (q < 0) continue;
        if (q != r) for (long j = 0; j < C; j++) std::swap(W[(size_t)r * C + j], W[(size_t)q * C + j]);
        u32* pr = &W[(size_t)r * C];
        u32 inv = (u32)powmod(pr[c], p - 2, p);
        u32 invm = M.to(inv);
        for (long j = c; j < C; j++) pr[j] = M.mul(pr[j], invm);     // normal form: x * inv
        for (long j = c; j < C; j++) prm[j] = M.to(pr[j]);
        #pragma omp parallel for num_threads(threads) schedule(static)
        for (long i = r + 1; i < P; i++) {
            u32* pi = &W[(size_t)i * C];
            u32 f = pi[c];
            if (!f) continue;
            for (long j = c; j < C; j++) { u32 v = M.mul(f, prm[j]); u32 w = pi[j]; pi[j] = w >= v ? w - v : w + p - v; }
        }
        piv.push_back(c);
        r++;
        if (r % 2000 == 0) fprintf(stderr, "llmat rank: %ld pivots (%.0fs)\n", r, now() - t0);
    }
    const long rk = r;
    vector<char> ispiv(K, 0);
    for (long c : piv) ispiv[c] = 1;
    FILE* o = fopen(opath, "w");
    fprintf(o, "P %ld K %ld rank %ld nullity %ld time %.1f\n", P, K, rk, K - rk, now() - t0);
    fprintf(o, "free");
    for (long c = 0; c < K; c++) if (!ispiv[c]) fprintf(o, " %ld", c);
    fprintf(o, "\n");
    // kernel basis: for each free column f, back-substitute x_piv on the echelon rows (unit pivots), x_f = 1
    for (long fc = 0; fc < K; fc++) {
        if (ispiv[fc]) continue;
        vector<u32> x(K, 0);
        vector<long> nz{fc};
        x[fc] = 1;
        for (long i = rk - 1; i >= 0; i--) {
            long c = piv[i];
            const u32* row = &W[(size_t)i * C];
            u64 s = 0;
            for (long j : nz) if (j > c && row[j]) s = (s + (u64)row[j] * x[j]) % p;
            if (s) { x[c] = (u32)((p - s) % p); nz.push_back(c); }
        }
        std::sort(nz.begin(), nz.end());
        fprintf(o, "kernel %ld:", fc);
        for (long j : nz) fprintf(o, " %ld:%u", j, x[j]);
        fprintf(o, "\n");
    }
    for (long e = 0; e < E; e++) {
        bool z = true;
        for (long i = rk; i < P && z; i++) if (W[(size_t)i * C + K + e]) z = false;
        fprintf(o, "extra %ld inspan %d\n", e, z ? 1 : 0);
        if (z) {   // coordinates: solve the echelon system for this column
            vector<u32> x(K, 0);
            for (long i = rk - 1; i >= 0; i--) {
                long c = piv[i];
                const u32* row = &W[(size_t)i * C];
                u64 s = row[K + e];
                for (long j = c + 1; j < K; j++) if (x[j] && row[j]) s = (s + (u64)(p - row[j]) * x[j]) % p;
                x[c] = (u32)s;
            }
            fprintf(o, "solution %ld:", e);
            for (long j = 0; j < K; j++) fprintf(o, " %u", x[j]);
            fprintf(o, "\n");
        }
    }
    fclose(o);
    printf("rank %ld of %ld (P=%ld), %.1fs\n", rk, K, P, now() - t0);
    return 0;
}

// The same matrices for n4ne.fourpoint, in memory: k = 0 the sum over all n! labellings (no limit), k >= 4 the k-gon limit.
// pts: P x (number of pairs) values x^2_ab in [0, p), in the order of evalsymdp or evalp; graphs: the bytes of a graph file with K
// graphs; out: P x K. Returns 0, or -1 with a message in err (at least 256 bytes).
extern "C" int n4ne_graphs(int n, int k, u32 p, long P, const u64* pts, const void* graphs, long bytes, long K, int threads, u32* out,
                           char* err) {
    try {
        if (n < 4 || n > 31 || (k && (k < 4 || k > n))) throw std::runtime_error("need 4 <= k <= n");
        const int np = k ? (int)kgon_pairs(n, k) : n * (n - 1) / 2;
        vector<vector<u64>> v(P);
        for (long s = 0; s < P; s++) v[s].assign(pts + s * np, pts + (s + 1) * np);
        FILE* f = fmemopen(const_cast<void*>(graphs), bytes, "rb");
        if (!f) throw std::runtime_error("no graphs");
        const vector<Graph> gs = read_graphs(f, n);
        if ((long)gs.size() != K) throw std::runtime_error("number of graphs");
        if (k) eval_core(n, k, p, v, gs, out, threads, 256, true, false);
        else symdp_core(n, p, v, gs, out, threads, 64, 0, false);
        return 0;
    } catch (std::exception& e) {
        snprintf(err, 256, "%s", e.what());
        return -1;
    }
}

#ifndef LLMAT_LIB
int main(int argc, char** argv) {
    try {
        if (argc >= 7 && (std::string(argv[1]) == "eval" || std::string(argv[1]) == "evalx"))
            return cmd_eval(atoi(argv[2]), atoi(argv[2]), (u32)strtoul(argv[3], nullptr, 10), argv[4], argv[5],
                            argv[6], argc > 7 ? atoi(argv[7]) : 1, argc > 8 ? atoi(argv[8]) : 256,
                            std::string(argv[1]) == "evalx");
        if (argc >= 8 && std::string(argv[1]) == "evalp")
            return cmd_eval(atoi(argv[2]), atoi(argv[3]), (u32)strtoul(argv[4], nullptr, 10), argv[5], argv[6],
                            argv[7], argc > 8 ? atoi(argv[8]) : 1, argc > 9 ? atoi(argv[9]) : 256, true);
        if (argc >= 7 && std::string(argv[1]) == "evalsymdp")
            return cmd_symdp(atoi(argv[2]), (u32)strtoul(argv[3], nullptr, 10), argv[4], argv[5], argv[6],
                             argc > 7 ? atoi(argv[7]) : 1, argc > 8 ? atoi(argv[8]) : 64, argc > 9 ? atof(argv[9]) : 0);
        if (argc >= 7 && std::string(argv[1]) == "evalsym")
            return cmd_sym(atoi(argv[2]), (u32)strtoul(argv[3], nullptr, 10), argv[4], argv[5], argv[6],
                           argc > 7 ? atoi(argv[7]) : 1, argc > 8 ? atoi(argv[8]) : 0);
        if (argc >= 5 && std::string(argv[1]) == "rank")
            return cmd_rank((u32)strtoul(argv[2], nullptr, 10), argv[3], argv[4], argc > 5 ? atoi(argv[5]) : 1,
                            argc > 6 ? argv[6] : nullptr);
    } catch (std::exception& e) {
        fprintf(stderr, "llmat: %s\n", e.what());
        return 1;
    }
    fprintf(stderr, "usage: llmat eval|evalx <n> <p> <points> <graphs[,..]> <out> [threads] [block]\n"
                    "       llmat evalp <n> <k> <p> <points> <graphs[,..]> <out> [threads] [block]\n"
                    "       llmat evalsym <n> <p> <points> <graphs[,..]> <out> [threads] [k]\n"
                    "       llmat evalsymdp <n> <p> <points> <graphs[,..]> <out> [threads] [tries] [budget_GB]\n"
                    "       llmat rank <p> <matrix> <out.txt> [threads] [extra]\n");
    return 2;
}
#endif
