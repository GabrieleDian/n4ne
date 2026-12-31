// The correlator side over L lanes at once: lane l is the prime p[l] < 2^31 at the twistor point of lane l.
// Lanes share the cycle enumeration, the automorphism count and every index; only the multiplications are per lane.
// Per kinematic point, XT[d][s] is the X table seen through the traversal (direction d, start s) in CYCLE
// coordinates, so a (graph, cycle) is precomputed once as a list of pair indices pu*n+pw and each of its 2n
// traversals is a run of contiguous L-lane loads and Montgomery multiplications.
#pragma once
#include <cstdint>
#include <vector>

template <int L>
struct Lanes {
    uint32_t p[L], pinv[L], r1[L], r2[L];       // Montgomery, R = 2^32
    explicit Lanes(const uint64_t* primes) {
        for (int l = 0; l < L; l++) {
            uint32_t q = (uint32_t)primes[l];
            if (q % 2 == 0 || primes[l] >= (1ULL << 31)) throw std::runtime_error("lane primes must be odd and < 2^31");
            uint32_t inv = q;
            for (int i = 0; i < 5; i++) inv *= 2 - q * inv;
            p[l] = q; pinv[l] = 0u - inv;
            r1[l] = (uint32_t)((1ULL << 32) % q);
            r2[l] = (uint32_t)(((uint64_t)r1[l] * r1[l]) % q);
        }
    }
    static inline uint32_t redc(uint64_t t, uint32_t p, uint32_t pinv) {
        uint32_t m = (uint32_t)t * pinv;
        uint32_t r = (uint32_t)((t + (uint64_t)m * p) >> 32);
        return r >= p ? r - p : r;
    }
    inline void mul(uint32_t* a, const uint32_t* b) const {     // a *= b
        for (int l = 0; l < L; l++) a[l] = redc((uint64_t)a[l] * b[l], p[l], pinv[l]);
    }
    inline uint32_t mul1(int l, uint32_t a, uint32_t b) const { return redc((uint64_t)a * b, p[l], pinv[l]); }
    inline uint32_t add1(int l, uint32_t a, uint32_t b) const { uint32_t s = a + b; return s >= p[l] ? s - p[l] : s; }
    inline uint32_t to_mont(int l, uint64_t x) const { return mul1(l, (uint32_t)(x % p[l]), r2[l]); }
    inline uint32_t from_mont(int l, uint32_t a) const { return redc(a, p[l], pinv[l]); }
    uint32_t pow1(int l, uint32_t a, uint64_t e) const {
        uint32_t r = r1[l];
        while (e) { if (e & 1) r = mul1(l, r, a); a = mul1(l, a, a); e >>= 1; }
        return r;
    }
    uint32_t inv1(int l, uint32_t a) const {
        if (!a) throw std::runtime_error("inverse of 0 in a lane");
        return pow1(l, a, p[l] - 2);
    }
};
