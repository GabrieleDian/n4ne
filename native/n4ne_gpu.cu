// n4ne_gpu: the correlator side of `n4ne lhsg` on CUDA GPUs (same sum, same 4 lanes, same output lines).
//
//   n4ne_gpu <n> <p:twistors> x4 <graphs.bin[,graphs2.bin,...]> [host threads] [census dir]
//
// With a census dir (M5) every work item is one entry, and for each graph file F the binary writes
// <dir>/<basename F>.cyc (uint32 per entry, file order: the entry's Hamiltonian cycles) and <dir>/<basename F>.val
// (4 x uint32 per entry: the entry's contribution to the value in each lane, with the same normalisation as the
// printed value, so that the per-entry values sum to it mod p).
//
// Host (grouped.hpp, shared with lhsg): read a graph file, group the entries of each f-graph, |Aut| and the weight
// w = c / |Aut| per entry and lane, the log tables of X and the power tables of g. Device: one persistent warp per
// work item at a time: up to KCHUNK entries of one group, items ordered largest group first (the cycles are
// re-enumerated per item, which costs little next to the evaluations). Lane 0 lists the DFS prefixes of length P from vertex 0; the lanes take prefixes dynamically and
// run the bitmask DFS to Hamiltonian cycles; each lane evaluates its cycle's 2n traversals for every entry of the
// group, g^E with E = nden (p-1) - sum_den log X + sum_num log X, and accumulates w g^E (Montgomery, per lane).
// Files are processed in order; with several GPUs, files go round-robin to one host thread per device.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <string>
#include <tuple>
#include <vector>
#include <omp.h>
#include <cuda_runtime.h>
#include "grouped.hpp"

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(3); } } while (0)

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

using gx::NL;
const int TPN = 5 * 512;       // power-table entries per lane
const int PCAP = 4096;         // DFS prefixes per warp
const int WARPS = 8;           // warps per block

struct LaneC { uint32_t p[NL], pinv[NL], pm1[NL], tab[NL]; };   // tab: the lane's power table (one per prime)
__constant__ LaneC LC;

__device__ __forceinline__ uint32_t mmul(uint32_t a, uint32_t b, int l) {
    uint64_t t = (uint64_t)a * b;
    uint32_t m = (uint32_t)t * LC.pinv[l];
    uint32_t r = (uint32_t)((t + (uint64_t)m * LC.p[l]) >> 32);
    return r >= LC.p[l] ? r - LC.p[l] : r;
}
__device__ __forceinline__ uint32_t madd(uint32_t a, uint32_t b, int l) { uint32_t s = a + b; return s >= LC.p[l] ? s - LC.p[l] : s; }

struct Batch {   // device pointers for one file
    int G, I;                  // groups, work items
    const uint32_t* items;     // I * 3: group, first entry, end entry (a group's entries in chunks, largest first)
    const uint32_t* allowed;   // G * n
    const uint32_t* eoff;      // G + 1
    const uint16_t* edges;     // u | w << 8
    const uint32_t* koff;      // G + 1
    const uint32_t* noff;      // K + 1
    const uint16_t* num;       // u | w << 8, expanded by multiplicity
    const uint32_t* w;         // K * NL, Montgomery
};

__global__ void __launch_bounds__(32 * WARPS) lhs_kernel(int n, int ntab, Batch B, const uint4* __restrict__ XLg, const uint32_t* __restrict__ TPg,
                                                          unsigned* gctr, uint32_t* pref_all, uint32_t* out, unsigned long long* cyc_out,
                                                          unsigned long long* eval_out, uint32_t* ival, uint32_t* icyc) {
    // shared: XL (n*n uint4), the power tables (ntab * TPN), the DFS stacks (n words per thread, interleaved so that
    // a warp's lanes at any depths hit distinct banks), the group's allowed masks per warp
    extern __shared__ uint4 smv[];
    uint4* XL = smv;
    uint32_t* TP = (uint32_t*)(smv + n * n);
    uint32_t* STK = TP + ntab * TPN;
    __shared__ uint32_t ALW[WARPS][32];
    __shared__ int pc[WARPS], npref[WARPS], cur[WARPS];
    for (int i = threadIdx.x; i < ntab * TPN; i += blockDim.x) TP[i] = TPg[i];
    for (int i = threadIdx.x; i < n * n; i += blockDim.x) XL[i] = XLg[i];
    __syncthreads();
    const int lane = threadIdx.x & 31, wib = threadIdx.x >> 5;
    const int BD = 32 * WARPS;
    uint32_t* stk = STK + threadIdx.x;                     // depth d of this thread's stack: stk[d * BD]
    const uint32_t CM = (1u << 27) - 1, FULLN = n == 32 ? 0xffffffffu : (1u << n) - 1;
    const unsigned FULL = 0xffffffffu;
    uint32_t* pref = pref_all + (size_t)(blockIdx.x * WARPS + wib) * PCAP;
    uint32_t acc[NL] = {0, 0, 0, 0};
    unsigned long long my_cyc = 0, my_eval = 0;
    uint8_t path[32], pos[32], labv[32];
    uint32_t cand[32];                                     // lane 0's prefix listing only
    uint16_t den[64];
    while (true) {
        if (lane == 0) cur[wib] = atomicAdd(gctr, 1);
        __syncwarp();
        const int it = cur[wib];
        if (it >= B.I) break;
        const int g = (int)B.items[3 * it];
        if (lane < n) ALW[wib][lane] = B.allowed[(size_t)g * n + lane];
        __syncwarp();
        const uint32_t* allowed = ALW[wib];
        // prefixes: simple paths 0 = v0, v1, ..., vP (P = min(4, n - 2)), packed 5 bits per vertex v1..vP
        if (lane == 0) {
            int P = n - 2 < 4 ? n - 2 : 4;
            for (;; P--) {
                int cnt = 0, d = 0;
                uint32_t seen = 1u;
                path[0] = 0; cand[0] = allowed[0];
                bool over = false;
                while (true) {
                    if (d == P) {
                        if (cnt == PCAP) { over = true; break; }
                        uint32_t c = 0;
                        for (int i = 1; i <= P; i++) c |= (uint32_t)path[i] << (5 * (i - 1));
                        pref[cnt++] = c | ((uint32_t)P << 28);
                        seen &= ~(1u << path[d]); d--;
                        continue;
                    }
                    if (!cand[d]) { if (d == 0) break; seen &= ~(1u << path[d]); d--; continue; }
                    int w = __ffs(cand[d]) - 1; cand[d] &= cand[d] - 1;
                    d++; path[d] = (uint8_t)w; seen |= 1u << w; cand[d] = allowed[w] & ~seen;
                }
                if (!over) { npref[wib] = cnt; break; }
            }
            pc[wib] = 0;
        }
        __syncwarp();
        const int np = npref[wib];
        const uint32_t e0 = B.eoff[g], e1 = B.eoff[g + 1];
        const int nd = (int)(e1 - e0) - n;
        const uint32_t k0 = B.items[3 * it + 1], k1 = B.items[3 * it + 2];
        uint64_t E0[NL];
        for (int l = 0; l < NL; l++) E0[l] = (uint64_t)nd * LC.pm1[l];
        bool done = false, have = false;
        int d = 0, P = 0;
        unsigned icount = 0;                         // this lane's cycles of this item (census)
        uint32_t seen = 0;
        while (true) {
            bool found = false;
            while (!done && !found) {
                if (!have) {
                    int i = atomicAdd(&pc[wib], 1);
                    if (i >= np) { done = true; break; }
                    uint32_t c = pref[i];
                    P = (int)(c >> 28);
                    stk[0] = 0; seen = 1u;
                    int v = 0;
                    for (int j = 1; j <= P; j++) { v = (int)((c >> (5 * (j - 1))) & 31); stk[j * BD] = (uint32_t)v << 27; seen |= 1u << v; }
                    d = P; stk[d * BD] = ((uint32_t)v << 27) | (allowed[v] & ~seen);
                    have = true;
                }
                // advance the DFS below the prefix to the next Hamiltonian cycle (path[1] < path[n-1]). A push to w
                // is pruned when an unvisited neighbour u of the old endpoint keeps fewer than 2 possible cycle
                // neighbours (unvisited vertices, the new endpoint w, the start 0): only those counts drop.
                while (true) {
                    if (d == n - 1) {
                        uint32_t v = stk[d * BD] >> 27;
                        bool ok = (allowed[v] & 1u) && (stk[BD] >> 27) < v;
                        seen &= ~(1u << v); d--;
                        if (ok) { found = true; break; }
                        continue;
                    }
                    uint32_t sw = stk[d * BD], c = sw & CM;
                    if (!c) {
                        if (d == P) { have = false; break; }
                        seen &= ~(1u << (sw >> 27)); d--;
                        continue;
                    }
                    int w = __ffs(c) - 1;
                    stk[d * BD] = sw & ~(1u << w);
                    const uint32_t ns = seen | (1u << w), U = ~ns & FULLN, keep = U | (1u << w) | 1u;
                    bool dead = false;
                    for (uint32_t m = allowed[sw >> 27] & U; m; m &= m - 1)
                        if (__popc(allowed[__ffs(m) - 1] & keep) < 2) { dead = true; break; }
                    if (dead) continue;
                    d++; seen = ns; stk[d * BD] = ((uint32_t)w << 27) | (allowed[w] & ~ns);
                }
            }
            if (!__ballot_sync(FULL, found)) break;
            if (found) {
                my_cyc += k0 == B.koff[g];          // a group's cycles are counted by its first chunk
                icount++;
                my_eval += (unsigned long long)(2 * n) * (k1 - k0);
                for (int i = 0; i < n; i++) pos[stk[i * BD] >> 27] = (uint8_t)i;
                int q = 0;
                for (uint32_t e = e0; e < e1; e++) {
                    uint16_t uw = B.edges[e];
                    int pu = pos[uw & 255], pw = pos[uw >> 8];
                    int dd = pu > pw ? pu - pw : pw - pu;
                    if (dd == 1 || dd == n - 1) continue;
                    den[q++] = uw;
                }
                for (int t = 0; t < 2 * n; t++) {
                    const int dir = t >= n, s0 = dir ? t - n : t;
                    for (int v = 0; v < n; v++) {
                        int x = pos[v] - s0; x += x < 0 ? n : 0;
                        if (dir && x) x = n - x;
                        labv[v] = (uint8_t)x;
                    }
                    uint64_t base[NL] = {E0[0], E0[1], E0[2], E0[3]};
                    for (int i = 0; i < nd; i++) {
                        uint16_t uw = den[i];
                        uint4 x = XL[labv[uw & 255] * n + labv[uw >> 8]];
                        base[0] -= x.x; base[1] -= x.y; base[2] -= x.z; base[3] -= x.w;
                    }
                    for (uint32_t k = k0; k < k1; k++) {
                        uint64_t E[NL] = {base[0], base[1], base[2], base[3]};
                        const uint32_t j1 = B.noff[k + 1];
                        for (uint32_t j = B.noff[k]; j < j1; j++) {
                            uint16_t uw = B.num[j];
                            uint4 x = XL[labv[uw & 255] * n + labv[uw >> 8]];
                            E[0] += x.x; E[1] += x.y; E[2] += x.z; E[3] += x.w;
                        }
                        #pragma unroll
                        for (int l = 0; l < NL; l++) {
                            const uint64_t e = E[l];
                            const uint32_t* T = TP + LC.tab[l] * TPN;
                            uint32_t v = mmul(mmul(T[e & 511], T[512 + ((e >> 9) & 511)], l),
                                              mmul(T[1024 + ((e >> 18) & 511)], T[1536 + (e >> 27)], l), l);
                            acc[l] = madd(acc[l], mmul(B.w[(size_t)k * NL + l], v, l), l);
                        }
                    }
                }
            }
        }
        if (ival) {                                  // census: the item's (one entry's) value and cycle count
            for (int l = 0; l < NL; l++) {
                uint32_t a = acc[l];
                for (int o = 16; o; o >>= 1) a = madd(a, __shfl_down_sync(FULL, a, o), l);
                if (lane == 0) ival[(size_t)it * NL + l] = a;
                acc[l] = 0;
            }
            const unsigned c = __reduce_add_sync(FULL, icount);
            if (lane == 0) icyc[it] = c;
        }
        __syncwarp();
    }
    // warp reduction mod p, one row per warp
    for (int l = 0; l < NL; l++) {
        uint32_t a = acc[l];
        for (int o = 16; o; o >>= 1) a = madd(a, __shfl_down_sync(FULL, a, o), l);
        if (lane == 0) out[(size_t)(blockIdx.x * WARPS + wib) * NL + l] = a;
    }
    for (int o = 16; o; o >>= 1) { my_cyc += __shfl_down_sync(FULL, my_cyc, o); my_eval += __shfl_down_sync(FULL, my_eval, o); }
    if (lane == 0) { atomicAdd(cyc_out, my_cyc); atomicAdd(eval_out, my_eval); }
}

const int KCHUNK = 16;         // entries per work item (1 in census mode)

struct HostBatch {
    int G = 0;
    std::vector<uint32_t> allowed, eoff, koff, noff, w, items;
    std::vector<uint16_t> edges, num;
    size_t entries = 0;
};

static HostBatch prepare(const char* path, int n, const gx::Setup& S, int threads, int kchunk) {
    std::vector<gx::Group> gs = gx::read_groups(path, n, nullptr);
    HostBatch H;
    H.G = (int)gs.size();
    H.allowed.resize((size_t)H.G * n);
    H.eoff.assign(H.G + 1, 0);
    H.koff.assign(H.G + 1, 0);
    for (int g = 0; g < H.G; g++) {
        H.eoff[g + 1] = H.eoff[g] + (uint32_t)gs[g].e.size();
        H.koff[g + 1] = H.koff[g] + (uint32_t)gs[g].ent.size();
    }
    const size_t K = H.koff[H.G];
    H.entries = K;
    H.edges.resize(H.eoff[H.G]);
    H.w.resize(K * NL);
    std::vector<uint32_t> nnum(K + 1, 0);
    for (int g = 0; g < H.G; g++)
        for (size_t k = 0; k < gs[g].ent.size(); k++) {
            uint32_t c = 0;
            for (auto& x : gs[g].ent[k].num) c += x[2];
            nnum[H.koff[g] + k + 1] = c;
        }
    H.noff.assign(K + 1, 0);
    for (size_t k = 0; k < K; k++) H.noff[k + 1] = H.noff[k] + nnum[k + 1];
    H.num.resize(H.noff[K]);
    const uint64_t maxp = S.maxp();
    #pragma omp parallel for schedule(dynamic, 64) num_threads(threads)
    for (int g = 0; g < H.G; g++) {
        const gx::Group& Gr = gs[g];
        for (int v = 0; v < n; v++) H.allowed[(size_t)g * n + v] = Gr.allowed[v];
        for (size_t i = 0; i < Gr.e.size(); i++) H.edges[H.eoff[g] + i] = (uint16_t)(Gr.e[i].first | (Gr.e[i].second << 8));
        const int nd = (int)Gr.e.size() - n;
        if (nd > 64) throw std::runtime_error("more than 64 non-cycle edges");
        std::vector<uint64_t> aut = gx::entry_aut(Gr, n);
        gx::entry_weights(Gr, aut, S.LN, &H.w[(size_t)H.koff[g] * NL]);
        for (size_t k = 0; k < Gr.ent.size(); k++) {
            size_t kk = H.koff[g] + k;
            uint32_t q = H.noff[kk];
            for (auto& x : Gr.ent[k].num) for (int r = 0; r < x[2]; r++) H.num[q++] = (uint16_t)(x[0] | (x[1] << 8));
            if ((uint64_t)(nd + (H.noff[kk + 1] - H.noff[kk])) * (maxp - 1) >= (1ULL << 37)) throw std::runtime_error("exponent >= 2^37");
        }
    }
    // work items: each group's entries in chunks of KCHUNK; ordered by group size, largest first, so that the
    // biggest groups do not form the tail
    std::vector<int> order(H.G);
    for (int g = 0; g < H.G; g++) order[g] = g;
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
        return H.koff[a + 1] - H.koff[a] > H.koff[b + 1] - H.koff[b]; });
    for (int g : order)
        for (uint32_t k = H.koff[g]; k < H.koff[g + 1]; k += kchunk) {
            H.items.push_back((uint32_t)g); H.items.push_back(k); H.items.push_back(std::min<uint32_t>(k + kchunk, H.koff[g + 1]));
        }
    return H;
}

template <class T> static T* upload(const std::vector<T>& v) {
    T* d = nullptr;
    CK(cudaMalloc(&d, std::max<size_t>(1, v.size()) * sizeof(T)));
    if (!v.empty()) CK(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}

int main(int argc, char** argv) {
    if (argc < 3 + NL) { fprintf(stderr, "usage: n4ne_gpu <n> <p:z> x4 <graphs[,graphs...]> [host threads] [census dir]\n"); return 2; }
    try {
        const int n = atoi(argv[1]);
        if (n > 32) throw std::runtime_error("n > 32");
        double ts = now();
        gx::Setup S(n, argv + 2);
        std::vector<std::string> files = gx::split_files(argv[2 + NL]);
        int threads = argc > 3 + NL ? atoi(argv[3 + NL]) : omp_get_max_threads();
        const std::string census = argc > 4 + NL ? argv[4 + NL] : "";
        const int kchunk = census.empty() ? KCHUNK : 1;
        int ndev = 0;
        CK(cudaGetDeviceCount(&ndev));
        if (ndev < 1) throw std::runtime_error("no CUDA device");
        // device tables: XL[a*n + b] = (log X[a][b], 4 lanes); TP[l*TPN + i]
        std::vector<uint4> XL((size_t)n * n);
        for (int a = 0; a < n; a++) for (int b = 0; b < n; b++) {
            const uint32_t* x = &S.LX[((size_t)a * n + b) * NL];
            XL[a * n + b] = make_uint4(x[0], x[1], x[2], x[3]);
        }
        // one power table per distinct prime (it depends on p and its primitive root only)
        LaneC lc;
        std::vector<uint64_t> tprimes;
        std::vector<uint32_t> TP;
        for (int l = 0; l < NL; l++) {
            lc.p[l] = S.LN.p[l]; lc.pinv[l] = S.LN.pinv[l]; lc.pm1[l] = S.LN.p[l] - 1;
            auto it = std::find(tprimes.begin(), tprimes.end(), S.primes[l]);
            lc.tab[l] = (uint32_t)(it - tprimes.begin());
            if (it == tprimes.end()) {
                tprimes.push_back(S.primes[l]);
                for (int i = 0; i < TPN; i++) TP.push_back(S.TP[(size_t)i * NL + l]);
            }
        }
        const int ntab = (int)tprimes.size();
        if (n > 27) throw std::runtime_error("n > 27 (the DFS stack packs a vertex in 5 bits above a 27-bit mask)");
        printf("setup %.2fs devices %d\n", now() - ts, ndev);
        double t0 = now();
        uint32_t tot[NL] = {0, 0, 0, 0};
        unsigned long long tot_cyc = 0, tot_eval = 0, tot_groups = 0, tot_entries = 0;
        double t_prep = 0, t_gpu = 0;
        int host_per_dev = std::max(1, threads / ndev);
        #pragma omp parallel num_threads(ndev)
        {
            const int dev = omp_get_thread_num();
            CK(cudaSetDevice(dev));
            cudaDeviceProp prop;
            CK(cudaGetDeviceProperties(&prop, dev));
            CK(cudaMemcpyToSymbol(LC, &lc, sizeof(lc)));
            const size_t shm = (size_t)n * n * 16 + (size_t)ntab * TPN * 4 + (size_t)n * 32 * WARPS * 4;
            CK(cudaFuncSetAttribute(lhs_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)shm));
            int bps = 0;
            CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bps, lhs_kernel, 32 * WARPS, shm));
            const int blocks = prop.multiProcessorCount * std::max(1, bps);
            #pragma omp critical
            printf("device %d %s SMs %d blocks/SM %d shared %zu B\n", dev, prop.name, prop.multiProcessorCount, bps, shm);
            uint4* dXL = upload(XL);
            uint32_t* dTP = upload(TP);
            uint32_t* dpref; CK(cudaMalloc(&dpref, (size_t)blocks * WARPS * PCAP * 4));
            uint32_t* dout; CK(cudaMalloc(&dout, (size_t)blocks * WARPS * NL * 4));
            unsigned* dctr; CK(cudaMalloc(&dctr, 4));
            unsigned long long* dstat; CK(cudaMalloc(&dstat, 16));
            uint32_t mine[NL] = {0, 0, 0, 0};
            unsigned long long my_cyc = 0, my_eval = 0, my_g = 0, my_e = 0;
            double my_prep = 0, my_gpu = 0;
            std::vector<uint32_t> hout((size_t)blocks * WARPS * NL);
            for (size_t f = dev; f < files.size(); f += ndev) {
                double ta = now();
                HostBatch H = prepare(files[f].c_str(), n, S, host_per_dev, kchunk);
                double tb = now();
                Batch B;
                B.G = H.G; B.I = (int)(H.items.size() / 3);
                B.items = upload(H.items);
                B.allowed = upload(H.allowed); B.eoff = upload(H.eoff); B.edges = upload(H.edges);
                B.koff = upload(H.koff); B.noff = upload(H.noff); B.num = upload(H.num); B.w = upload(H.w);
                uint32_t *dival = nullptr, *dicyc = nullptr;
                if (!census.empty()) {
                    CK(cudaMalloc(&dival, std::max<size_t>(1, (size_t)B.I * NL) * 4));
                    CK(cudaMalloc(&dicyc, std::max<size_t>(1, (size_t)B.I) * 4));
                }
                CK(cudaMemset(dctr, 0, 4));
                CK(cudaMemset(dstat, 0, 16));
                lhs_kernel<<<blocks, 32 * WARPS, shm>>>(n, ntab, B, dXL, dTP, dctr, dpref, dout, dstat, dstat + 1, dival, dicyc);
                CK(cudaGetLastError());
                CK(cudaDeviceSynchronize());
                CK(cudaMemcpy(hout.data(), dout, hout.size() * 4, cudaMemcpyDeviceToHost));
                unsigned long long st[2];
                CK(cudaMemcpy(st, dstat, 16, cudaMemcpyDeviceToHost));
                for (size_t r = 0; r < hout.size() / NL; r++)
                    for (int l = 0; l < NL; l++) mine[l] = S.LN.add1(l, mine[l], hout[r * NL + l]);
                if (!census.empty()) {
                    // items -> entries (file order); the per-entry values are summed into the total here, since the
                    // kernel's per-warp rows are zero in this mode; all entries of a group must see the same cycles
                    std::vector<uint32_t> iv((size_t)B.I * NL), ic(B.I), ev(H.entries * NL), ec(H.entries, 0xffffffffu);
                    CK(cudaMemcpy(iv.data(), dival, iv.size() * 4, cudaMemcpyDeviceToHost));
                    CK(cudaMemcpy(ic.data(), dicyc, ic.size() * 4, cudaMemcpyDeviceToHost));
                    for (int it = 0; it < B.I; it++) {
                        const uint32_t k = H.items[3 * it + 1];
                        if (H.items[3 * it + 2] != k + 1) throw std::runtime_error("census item with more than one entry");
                        ec[k] = ic[it];
                        for (int l = 0; l < NL; l++) {
                            mine[l] = S.LN.add1(l, mine[l], iv[(size_t)it * NL + l]);
                            ev[(size_t)k * NL + l] = S.LN.from_mont(l, S.LN.mul1(l, iv[(size_t)it * NL + l], S.xi2[l]));
                        }
                    }
                    for (size_t k = 0; k < H.entries; k++) if (ec[k] == 0xffffffffu) throw std::runtime_error("census: entry without an item");
                    for (int g = 0; g < H.G; g++)
                        for (uint32_t k = H.koff[g]; k < H.koff[g + 1]; k++)
                            if (ec[k] != ec[H.koff[g]]) throw std::runtime_error("census: cycle counts differ within a group");
                    std::string base = files[f].substr(files[f].find_last_of('/') + 1);
                    for (auto [ext, data, sz] : {std::tuple<const char*, const void*, size_t>{".cyc", ec.data(), ec.size() * 4},
                                                 std::tuple<const char*, const void*, size_t>{".val", ev.data(), ev.size() * 4}}) {
                        std::string dst = census + "/" + base + ext, tmp = dst + ".tmp";
                        FILE* o = fopen(tmp.c_str(), "wb");
                        if (!o || fwrite(data, 1, sz, o) != sz || fclose(o)) throw std::runtime_error("cannot write " + tmp);
                        if (rename(tmp.c_str(), dst.c_str())) throw std::runtime_error("cannot rename " + tmp);
                    }
                    cudaFree(dival); cudaFree(dicyc);
                }
                for (const void* p : {(const void*)B.items, (const void*)B.allowed, (const void*)B.eoff, (const void*)B.edges, (const void*)B.koff,
                                      (const void*)B.noff, (const void*)B.num, (const void*)B.w}) CK(cudaFree((void*)p));
                double tc = now();
                my_prep += tb - ta; my_gpu += tc - tb;
                my_cyc += st[0]; my_eval += st[1]; my_g += H.G; my_e += H.entries;
                #pragma omp critical
                fprintf(stderr, "dev %d done %s (%d groups, prep %.1fs, gpu %.1fs, %.3g evaluations/s)\n", dev, files[f].c_str(), H.G,
                        tb - ta, tc - tb, st[1] / std::max(1e-9, tc - tb));
            }
            #pragma omp critical
            {
                for (int l = 0; l < NL; l++) tot[l] = S.LN.add1(l, tot[l], mine[l]);
                tot_cyc += my_cyc; tot_eval += my_eval; tot_groups += my_g; tot_entries += my_e;
                t_prep = std::max(t_prep, my_prep); t_gpu = std::max(t_gpu, my_gpu);
            }
            cudaFree(dXL); cudaFree(dTP); cudaFree(dpref); cudaFree(dout); cudaFree(dctr); cudaFree(dstat);
        }
        double dt = now() - t0;
        printf("groups %llu entries %llu cycles %llu evaluations %llu time %.2fs (prep %.1fs, gpu %.1fs per device) "
               "evaluations/s %.4g (%d devices)\n", tot_groups, tot_entries, tot_cyc, tot_eval, dt, t_prep, t_gpu,
               tot_eval / std::max(1e-9, dt), ndev);
        for (int l = 0; l < NL; l++)
            printf("value %d %llu %u\n", l, (unsigned long long)S.primes[l], S.LN.from_mont(l, S.LN.mul1(l, tot[l], S.xi2[l])));
    } catch (std::exception& e) { fprintf(stderr, "error: %s\n", e.what()); return 1; }
    return 0;
}
