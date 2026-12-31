// The BCFW recursion as a tree of alternatives with shared rows, and the sum over pairs of diagrams of s_s s_t det(stack)^4.
// Used by n4ne.cpp (top sector: the coordinates of a shifted twistor are its n coefficients in the external ones, and a row keeps
// the last n-4) and by lib.cpp (generic (Z, Y): the coordinates are the K projected Grassmann ones, and a row keeps all K).
// The code itself is bcfw_body.hpp, written for field elements `elem` with the arithmetic *F. Here elem = u64 and F is Z/p;
// oneloop.hpp includes it a second time over F_{p^2}.
#pragma once
#include <algorithm>
#include <chrono>
#include <deque>
#include <memory>
#include <vector>
#include <omp.h>
#include "ff.hpp"

using std::vector;
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

typedef u64 elem;
static Fp* F;
#include "bcfw_body.hpp"
