// Arithmetic in Z/p for an odd prime p < 2^62, in Montgomery form (R = 2^64).
// Values are kept in [0, p). All functions take and return Montgomery representatives unless named *_int.
#pragma once
#include <cstdint>
#include <stdexcept>
#include <vector>

typedef uint64_t u64;
typedef unsigned __int128 u128;

struct Fp {
    u64 p = 0, pinv = 0, r1 = 0, r2 = 0;  // pinv = -p^{-1} mod 2^64, r1 = R mod p, r2 = R^2 mod p

    explicit Fp(u64 prime) : p(prime) {
        if (p % 2 == 0 || p >= (1ULL << 62)) throw std::runtime_error("need an odd prime < 2^62");
        u64 inv = p;                                   // Newton: inv = p^{-1} mod 2^64
        for (int i = 0; i < 6; i++) inv *= 2 - p * inv;
        pinv = (u64)0 - inv;
        r1 = ((u64)0 - p) % p;
        r2 = (u64)(((u128)r1 * r1) % p);
    }
    inline u64 redc(u128 t) const {
        u64 m = (u64)t * pinv;
        u64 r = (u64)((t + (u128)m * p) >> 64);
        return r >= p ? r - p : r;
    }
    inline u64 mul(u64 a, u64 b) const { return redc((u128)a * b); }
    inline u64 add(u64 a, u64 b) const { u64 s = a + b; return s >= p ? s - p : s; }
    inline u64 sub(u64 a, u64 b) const { return a >= b ? a - b : a + p - b; }
    inline u64 neg(u64 a) const { return a ? p - a : 0; }
    inline u64 one() const { return r1; }
    inline u64 from_int(int64_t x) const {
        int64_t m = x % (int64_t)p;
        if (m < 0) m += (int64_t)p;
        return mul((u64)m, r2);
    }
    inline u64 from_u64(u64 x) const { return mul(x % p, r2); }
    inline u64 to_int(u64 a) const { return redc(a); }
    u64 pow(u64 a, u64 e) const {
        u64 r = r1;
        while (e) { if (e & 1) r = mul(r, a); a = mul(a, a); e >>= 1; }
        return r;
    }
    u64 inv(u64 a) const {
        if (a == 0) throw std::runtime_error("inverse of 0 (non-generic point?)");
        return pow(a, p - 2);
    }
    // Determinant of a k x k matrix (row-major, copied), Gaussian elimination with inverses.
    u64 det(std::vector<u64> m, int k) const {
        u64 d = r1;
        for (int c = 0; c < k; c++) {
            int piv = -1;
            for (int r = c; r < k; r++) if (m[r * k + c]) { piv = r; break; }
            if (piv < 0) return 0;
            if (piv != c) { for (int j = 0; j < k; j++) std::swap(m[c * k + j], m[piv * k + j]); d = neg(d); }
            u64 pc = m[c * k + c], ipc = inv(pc);
            d = mul(d, pc);
            for (int r = c + 1; r < k; r++) {
                u64 f = mul(m[r * k + c], ipc);
                if (!f) continue;
                for (int j = c + 1; j < k; j++) m[r * k + j] = sub(m[r * k + j], mul(f, m[c * k + j]));
            }
        }
        return d;
    }
};
