// The correlator side, grouped: host code shared by `n4ne lhsg` (CPU) and `n4ne_gpu` (CUDA).
//
// Two savings over `lhsdl`, neither changing what is summed:
//  - The consecutive entries of a graph file that share their edge list (one parquet row: one f-graph, several
//    numerators) have the same Hamiltonian cycles, since the cycles avoid numerator pairs and numerator pairs are
//    not edges. So the cycles are enumerated once per group, and per traversal the denominator's log sum is formed
//    once; each entry then adds its numerator logs. A group whose entries' allowed edge sets differ is split.
//  - |Aut| is the number of traversals that reproduce a reference labelling. It equals the order of the
//    automorphism group of the graph with its numerator (an automorphism maps the reference traversal to exactly
//    one traversal with the same labelled graph, and a traversal with the same labelled graph defines one). So it
//    is computed once per entry, from the graph's automorphisms filtered by the numerator, instead of per traversal.
// Each entry then contributes w * sum_traversals g^E with w = c / |Aut| mod p, and the sum needs no fractions.
#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>
#include "lhs4.hpp"

namespace gx {

typedef unsigned __int128 u128;
const int NL = 4;

inline uint64_t mulmod(uint64_t a, uint64_t b, uint64_t p) { return (uint64_t)((u128)a * b % p); }
inline uint64_t powmod(uint64_t a, uint64_t e, uint64_t p) {
    uint64_t r = 1; a %= p;
    while (e) { if (e & 1) r = mulmod(r, a, p); a = mulmod(a, a, p); e >>= 1; }
    return r;
}
inline uint64_t primitive_root(uint64_t p) {
    std::vector<uint64_t> fac;
    uint64_t m = p - 1;
    for (uint64_t q = 2; q * q <= m; q++) if (m % q == 0) { fac.push_back(q); while (m % q == 0) m /= q; }
    if (m > 1) fac.push_back(m);
    for (uint64_t g = 2;; g++) {
        bool ok = true;
        for (uint64_t q : fac) if (powmod(g, (p - 1) / q, p) == 1) { ok = false; break; }
        if (ok) return g;
    }
}
struct DLog {    // baby-step giant-step, p < 2^31
    uint64_t p, g, m, gm_inv;
    std::unordered_map<uint32_t, uint32_t> baby;
    DLog(uint64_t p_, uint64_t g_) : p(p_), g(g_) {
        m = 1; while (m * m < p - 1) m++;
        baby.reserve(m * 2);
        uint64_t x = 1;
        for (uint64_t j = 0; j < m; j++) { baby.emplace((uint32_t)x, (uint32_t)j); x = mulmod(x, g, p); }
        gm_inv = powmod(powmod(g, m, p), p - 2, p);
    }
    uint64_t log(uint64_t y) const {
        y %= p;
        if (!y) throw std::runtime_error("log of 0 (non-generic point)");
        for (uint64_t i = 0; i < m; i++) {
            auto it = baby.find((uint32_t)y);
            if (it != baby.end()) return (i * m + it->second) % (p - 1);
            y = mulmod(y, gm_inv, p);
        }
        throw std::runtime_error("discrete log not found");
    }
};
inline uint64_t det4(const uint64_t* a, const uint64_t* b, const uint64_t* c, const uint64_t* d, uint64_t p) {
    uint64_t m[4][4];
    for (int j = 0; j < 4; j++) { m[0][j] = a[j] % p; m[1][j] = b[j] % p; m[2][j] = c[j] % p; m[3][j] = d[j] % p; }
    uint64_t det = 1;
    for (int col = 0; col < 4; col++) {
        int piv = -1;
        for (int r = col; r < 4; r++) if (m[r][col]) { piv = r; break; }
        if (piv < 0) return 0;
        if (piv != col) { for (int j = 0; j < 4; j++) std::swap(m[col][j], m[piv][j]); det = (p - det) % p; }
        det = mulmod(det, m[col][col], p);
        uint64_t inv = powmod(m[col][col], p - 2, p);
        for (int r = col + 1; r < 4; r++) {
            uint64_t f = mulmod(m[r][col], inv, p);
            for (int j = col; j < 4; j++) m[r][j] = (m[r][j] + p - mulmod(f, m[col][j], p)) % p;
        }
    }
    return det;
}

inline std::vector<uint64_t> parse_primes(char** spec) {
    std::vector<uint64_t> p(NL);
    for (int l = 0; l < NL; l++) p[l] = strtoull(std::string(spec[l]).substr(0, std::string(spec[l]).find(':')).c_str(), nullptr, 10);
    return p;
}

// Per lane: the logs of X[a][b] = <a-1 a b-1 b>, the power tables of g, and xi2 = prod_a X(a, a+2).
struct Setup {
    int n;
    std::vector<uint64_t> primes;
    Lanes<NL> LN;
    std::vector<uint32_t> LX;   // LX[(a*n + b)*NL + l] = log X[a][b]; 0 for a = b and for cycle-adjacent pairs
    std::vector<uint32_t> TP;   // TP[(k*512 + i)*NL + l] = g^(i 2^(9k)) (Montgomery), k = 0..3, i < 512 (k = 3: 1024)
    uint32_t xi2[NL];           // Montgomery
    Setup(int n_, char** spec) : n(n_), primes(parse_primes(spec)), LN(primes.data()) {
        LX.assign((size_t)n * n * NL, 0);
        TP.assign(5 * 512 * NL, 0);
        for (int l = 0; l < NL; l++) {
            std::string sp = spec[l];
            std::ifstream in(sp.substr(sp.find(':') + 1));
            std::vector<uint64_t> z(4 * n);
            for (auto& x : z) in >> x;
            if (!in) throw std::runtime_error("bad twistor file " + sp);
            uint64_t p = primes[l], g = primitive_root(p);
            DLog D(p, g);
            auto Z = [&](int i) { return z.data() + 4 * (((i % n) + n) % n); };
            xi2[l] = LN.r1[l];
            for (int a = 0; a < n; a++) for (int b = 0; b < n; b++) if (a != b) {
                uint64_t x = det4(Z(a - 1), Z(a), Z(b - 1), Z(b), p);
                int dd = (b - a + n) % n;
                if (dd == 1 || dd == n - 1) continue;
                LX[((size_t)a * n + b) * NL + l] = (uint32_t)D.log(x);
                if (dd == 2) xi2[l] = LN.mul1(l, xi2[l], LN.to_mont(l, x));
            }
            for (int k = 0; k < 4; k++) {
                uint64_t step = powmod(g, 1ULL << (9 * k), p), x = 1;
                for (int i = 0; i < (k == 3 ? 1024 : 512); i++) {
                    TP[((size_t)k * 512 + i) * NL + l] = LN.to_mont(l, x);
                    x = mulmod(x, step, p);
                }
            }
        }
    }
    uint64_t maxp() const { return *std::max_element(primes.begin(), primes.end()); }
};

// ---------------------------------------------------------------- groups
struct Entry { int64_t cn, cd; std::vector<std::array<int, 3>> num; };
struct Group {
    std::vector<std::pair<int, int>> e;
    uint32_t adj[32], allowed[32];
    std::vector<Entry> ent;
};

// graphs.bin as written by n4ne.native.write_graphs; consecutive entries with the same edges and allowed sets
inline std::vector<Group> read_groups(const char* path, int n, size_t* nentries = nullptr) {
    FILE* f = fopen(path, "rb");
    if (!f) throw std::runtime_error(std::string("cannot open ") + path);
    int32_t nn, cnt;
    if (fread(&nn, 4, 1, f) != 1 || fread(&cnt, 4, 1, f) != 1 || nn != n) throw std::runtime_error("bad header");
    std::vector<Group> gs;
    for (int32_t i = 0; i < cnt; i++) {
        Entry E;
        int32_t ne, nm;
        if (fread(&E.cn, 8, 1, f) != 1 || fread(&E.cd, 8, 1, f) != 1 || fread(&ne, 4, 1, f) != 1) throw std::runtime_error("trunc");
        std::vector<std::pair<int, int>> e(ne);
        for (auto& x : e) { uint8_t b[2]; if (fread(b, 1, 2, f) != 2) throw std::runtime_error("trunc"); x = {b[0], b[1]}; }
        if (fread(&nm, 4, 1, f) != 1) throw std::runtime_error("trunc");
        E.num.resize(nm);
        for (auto& x : E.num) { uint8_t b[3]; if (fread(b, 1, 3, f) != 3) throw std::runtime_error("trunc"); x = {b[0], b[1], b[2]}; }
        uint32_t adj[32] = {0}, allowed[32] = {0};
        std::vector<uint8_t> isnum((size_t)n * n, 0);
        for (auto& x : E.num) isnum[x[0] * n + x[1]] = isnum[x[1] * n + x[0]] = 1;
        for (auto& x : e) {
            adj[x.first] |= 1u << x.second; adj[x.second] |= 1u << x.first;
            if (!isnum[x.first * n + x.second]) { allowed[x.first] |= 1u << x.second; allowed[x.second] |= 1u << x.first; }
        }
        bool same = !gs.empty() && gs.back().e == e && std::equal(allowed, allowed + n, gs.back().allowed);
        if (!same) {
            gs.emplace_back();
            Group& G = gs.back();
            G.e = std::move(e);
            std::copy(adj, adj + 32, G.adj);
            std::copy(allowed, allowed + 32, G.allowed);
        }
        gs.back().ent.push_back(std::move(E));
    }
    fclose(f);
    if (nentries) *nentries = (size_t)cnt;
    return gs;
}

// ---------------------------------------------------------------- automorphisms
// All automorphisms of the graph (adjacency masks adj[0..n-1]), by colour refinement and backtracking along a
// spanning-tree order (each vertex after the first is mapped among the neighbours of its parent's image).
inline void automorphisms(const uint32_t* adj, int n, std::vector<std::array<uint8_t, 32>>& out) {
    out.clear();
    std::vector<int> col(n);
    for (int v = 0; v < n; v++) col[v] = __builtin_popcount(adj[v]);
    int ncls = 0;
    for (int it = 0; it < n; it++) {
        std::vector<std::vector<int>> key(n);
        for (int v = 0; v < n; v++) {
            key[v].push_back(col[v]);
            std::vector<int> nb;
            for (uint32_t m = adj[v]; m; m &= m - 1) nb.push_back(col[__builtin_ctz(m)]);
            std::sort(nb.begin(), nb.end());
            key[v].insert(key[v].end(), nb.begin(), nb.end());
        }
        std::vector<std::vector<int>> keys(key);
        std::sort(keys.begin(), keys.end());
        keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
        for (int v = 0; v < n; v++) col[v] = (int)(std::lower_bound(keys.begin(), keys.end(), key[v]) - keys.begin());
        if ((int)keys.size() == ncls) break;
        ncls = (int)keys.size();
    }
    std::vector<uint32_t> cls(n, 0);
    for (int v = 0; v < n; v++) cls[col[v]] |= 1u << v;
    // order: start in a smallest class, then BFS
    int start = 0;
    for (int v = 0; v < n; v++) if (__builtin_popcount(cls[col[v]]) < __builtin_popcount(cls[col[start]])) start = v;
    std::vector<int> order, parent(n, -1);
    uint32_t seen = 1u << start;
    order.push_back(start);
    for (size_t q = 0; q < order.size(); q++)
        for (uint32_t m = adj[order[q]] & ~seen; m; m &= m - 1) {
            int w = __builtin_ctz(m);
            seen |= 1u << w; parent[w] = order[q]; order.push_back(w);
        }
    if ((int)order.size() != n) throw std::runtime_error("automorphisms: disconnected graph");
    std::array<uint8_t, 32> img{};
    struct Rec {
        const uint32_t* adj; int n; const std::vector<int>& order; const std::vector<int>& parent;
        const std::vector<int>& col; const std::vector<uint32_t>& cls; std::array<uint8_t, 32>& img;
        std::vector<std::array<uint8_t, 32>>& out;
        void go(int i, uint32_t used) {
            if (i == n) { out.push_back(img); return; }
            int v = order[i];
            uint32_t cand = cls[col[v]] & ~used;
            if (parent[v] >= 0) cand &= adj[img[parent[v]]];
            for (; cand; cand &= cand - 1) {
                int w = __builtin_ctz(cand);
                bool ok = true;
                for (int j = 0; j < i && ok; j++) {
                    int u = order[j];
                    if (((adj[u] >> v) & 1u) != ((adj[img[u]] >> w) & 1u)) ok = false;
                }
                if (!ok) continue;
                img[v] = (uint8_t)w;
                go(i + 1, used | (1u << w));
            }
        }
    } R{adj, n, order, parent, col, cls, img, out};
    R.go(0, 0);
}

// |Aut(G, numerator)| for every entry of the group: the graph's automorphisms that preserve the numerator
inline std::vector<uint64_t> entry_aut(const Group& G, int n) {
    std::vector<std::array<uint8_t, 32>> A;
    automorphisms(G.adj, n, A);
    std::vector<uint64_t> aut(G.ent.size(), 0);
    std::vector<uint8_t> nm((size_t)n * n);
    for (size_t k = 0; k < G.ent.size(); k++) {
        std::fill(nm.begin(), nm.end(), 0);
        for (auto& x : G.ent[k].num) { nm[x[0] * n + x[1]] += x[2]; nm[x[1] * n + x[0]] += x[2]; }
        for (auto& s : A) {
            bool ok = true;
            for (auto& x : G.ent[k].num) if (nm[s[x[0]] * n + s[x[1]]] != nm[x[0] * n + x[1]]) { ok = false; break; }
            aut[k] += ok;
        }
    }
    return aut;
}

// w = c / |Aut| per entry and lane (Montgomery)
inline void entry_weights(const Group& G, const std::vector<uint64_t>& aut, const Lanes<NL>& LN, uint32_t* w) {
    for (size_t k = 0; k < G.ent.size(); k++)
        for (int l = 0; l < NL; l++) {
            int64_t p = LN.p[l];
            int64_t cn = G.ent[k].cn % p; if (cn < 0) cn += p;
            int64_t cd = G.ent[k].cd % p; if (cd < 0) cd += p;
            uint32_t den = LN.mul1(l, LN.to_mont(l, cd), LN.to_mont(l, aut[k]));
            w[k * NL + l] = LN.mul1(l, LN.to_mont(l, cn), LN.inv1(l, den));
        }
}

inline std::vector<std::string> split_files(const char* s) {
    std::vector<std::string> out;
    std::string all = s;
    size_t q = 0;
    while (q <= all.size()) {
        size_t c = all.find(',', q);
        if (c == std::string::npos) c = all.size();
        if (c > q) out.push_back(all.substr(q, c - q));
        q = c + 1;
    }
    return out;
}

}  // namespace gx
