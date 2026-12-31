// All pairs of invariants at one kinematic point, summed over orbits: out[ga[a] * nob + gb[b]] += sa[a] sb[b] (sum_S A[a][S] B[b][S])^4 mod p.
// A: (na, m) minors; B: (nb, m) the complementary signed minors; gb increasing; sym: only the blocks with gb >= ga are complete.
// p = 2^31 - c with c < 2^11: x -> (x mod 2^31) + c floor(x / 2^31) keeps the residue and vectorises.
#include <stdint.h>
typedef uint32_t u32; typedef uint64_t u64;
enum { W = 512, MM = 32 };
#define FOLD(x) (((x) & 0x7fffffffu) + ((x) >> 31) * c)
int pairs4(int64_t na, int64_t nb, int64_t m, const u32* A, const u32* B, const u32* sa, const u32* sb, const int32_t* ga, const int32_t* gb,
           int64_t noa, int64_t nob, u32 p, u64* out, int sym) {
    const u64 c = (1ull << 31) - p;
    if (p >= (1u << 31) || c >= 2048 || m > MM) return 1;
    u32 T[MM][W]; u64 t[W];
    for (int64_t b0 = 0; b0 < nb; b0 += W) {
        const int64_t w = nb - b0 < W ? nb - b0 : W;
        for (int64_t s = 0; s < m; s++) for (int64_t j = 0; j < w; j++) T[s][j] = B[(b0 + j) * m + s];
        for (int64_t a = 0; a < na; a++) {
            if (sym && gb[b0 + w - 1] < ga[a]) continue;
            const u64 f = sa[a];
            for (int64_t j = 0; j < w; j++) t[j] = 0;
            for (int64_t s = 0; s < m; s++) {                                 // terms below 2^31 + 2^31 c: 32 of them stay below 2^48
                const u64 x = A[a * m + s];
                if (x) for (int64_t j = 0; j < w; j++) { u64 q = x * T[s][j]; t[j] += FOLD(q); }
            }
            for (int64_t j = 0; j < w; j++) {                                 // every y below is < 2^31 + 2^12, so y * y < 2^63
                u64 y = t[j]; y = FOLD(y); y = FOLD(y);
                y = y * y; y = FOLD(y); y = FOLD(y); y = FOLD(y);
                y = y * y; y = FOLD(y); y = FOLD(y); y = FOLD(y);
                y = y * sb[b0 + j]; y = FOLD(y); y = FOLD(y); y = FOLD(y);
                y = y * f; y = FOLD(y); y = FOLD(y); t[j] = y;
            }
            u64* o = out + (int64_t)ga[a] * nob;
            for (int64_t j = 0; j < w; j++) o[gb[b0 + j]] += t[j];
        }
    }
    for (int64_t i = 0; i < noa * nob; i++) out[i] %= p;
    return 0;
}
