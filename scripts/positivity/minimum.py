"""Local minima of F(Y) = log|Omega| + (K+4)/n sum_i log|<Y i i+1 i+2 i+3>| inside the amplituhedron, Omega = A_{n,k1} * A_{n,K-k1}.

F is a function on Gr(K,K+4), and rescaling the Z_i only adds a constant. Descent: Newton steps with the moduli of the eigenvalues of the
Hessian (differences of the gradients of n4ne.gradient), in the affine chart centred at the current plane; a step is halved until F
decreases and all physical brackets keep their sign.
    python minimum.py n K k1 seed matrices [cyclic] [out.json]
Five random starting points for each matrix Z, all counted. The last line of the output is a json summary; minimum.py sum FILES adds them."""
import json, sys, time
import numpy as np
from n4ne import gradient


def positive_matrix(k, n, s, r):
    """a random k x n matrix with positive maximal minors: rows of a product of elementary totally positive matrices"""
    M = np.eye(n)
    for up in (0, 1):
        for a in range(n - 1):
            for i in range(n - 1, a, -1):
                x = np.exp(r.normal(0, s))
                if up: M[:, i] += x * M[:, i - 1]
                else: M[i] += x * M[i - 1]
    return M[:k]


def cyclic(n, K):
    """the Z invariant under the twisted cyclic rotation up to GL(K+4)"""
    t = np.arange(1, n + 1) * np.pi / n
    c = []
    for a in sorted({abs(a) for a in range(-K - 3, K + 4, 2)}):
        c += [np.cos(a * t)] if a == 0 else [np.cos(a * t), np.sin(a * t)]
    return np.array(c).T


def physical(Z, Y):
    n = len(Z)
    M = np.array([np.vstack([Y, Z[[i, i + 1, j, (j + 1) % n]]]) for i in range(n) for j in range(i + 2, n) if (j + 1) % n != i])
    return np.linalg.det(M)


def flips(Z, Y):
    """sign flips of <Y 1 2 3 j>, j = 4..n: equal to K in the amplituhedron"""
    b = [np.linalg.det(np.vstack([Y, Z[[0, 1, 2, j]]])) for j in range(3, len(Z))]
    return sum(x * y < 0 for x, y in zip(b, b[1:]))


def F(Z, Y, k1, sign=0):
    """F and its derivative with respect to Y; None where Omega changes sign or is not computed accurately enough"""
    n, K = len(Z), len(Y)
    try: v, _, dY, _ = gradient(Z, Y, k1, tol=1e-10)
    except (ArithmeticError, ValueError): return None
    if v * sign < 0: return None
    f, g = float(np.log(abs(v))), (dY / v).astype(float)
    for i in range(n):
        M = np.vstack([Y, Z[[(i + a) % n for a in range(4)]]])
        f += (K + 4) / n * np.log(abs(np.linalg.det(M)))
        g += (K + 4) / n * np.linalg.inv(M).T[:K]
    return f, g, float(np.sign(v))


def descend(Z, Y, k1, steps=100, tol=1e-14):
    """(F, projector on Y, smallest eigenvalue of the Hessian scaled to unit diagonal, flips), path, reason of the stop.
    Converged: positive Hessian H and g H^-1 g < tol, i.e. F is within tol/2 of its value at the minimum of the quadratic approximation."""
    K = len(Y); path = []
    for _ in range(steps):
        R = np.linalg.qr(Y.T, mode="complete")[0].T
        if np.linalg.det(R[:K] @ Y.T) < 0: R[0] *= -1                    # keep the orientation of Y
        Y, E = R[:K], R[K:]
        cur = F(Z, Y, k1)
        if cur is None: return None, path, "lost"
        g = (cur[1] @ E.T).ravel(); path.append((cur[0], float(np.linalg.norm(g)))); m = len(g)
        H = np.zeros((m, m)); ok = True; b = physical(Z, Y)
        for a in range(m):
            e = np.zeros(m); e[a] = 1; e = e.reshape(K, 4) @ E
            h = min(1e-5, 1e-4 / abs((physical(Z, Y + e) - b) / b).max())  # the brackets are linear along e: they change by 0.01% at most
            p, q = F(Z, Y + h * e, k1, cur[2]), F(Z, Y - h * e, k1, cur[2])
            if p is None or q is None: ok = False; break
            H[a] = ((p[1] - q[1]) @ E.T).ravel() / (2 * h)
        if ok:
            c = 1 / np.sqrt(abs(np.diag(H))); w, U = np.linalg.eigh(c[:, None] * (H + H.T) / 2 * c)
            d = -c * (U @ ((U.T @ (c * g)) / np.maximum(abs(w), 1e-12)))
            done = (cur[0], Y.T @ Y, float(w.min()), flips(Z, Y)) if w.min() > 0 else None
            if done and -d @ g < tol: return done, path, "converged"
        else: d, done = -g / np.linalg.norm(g) * 1e-2, None
        t = 1.0; new = None
        while t > 1e-12:
            Y2 = Y + t * d.reshape(K, 4) @ E
            if (np.sign(physical(Z, Y2)) == np.sign(b)).all():
                f = F(Z, Y2, k1, cur[2])
                if f is not None and f[0] <= cur[0] + 1e-4 * t * (d @ g) + 1e-14 * abs(cur[0]): new = Y2; break
            t /= 2
        if new is None:
            if done and -d @ g < 1e3 * tol: return done, path, "converged"
            return None, path, "line search"
        Y = new
    return None, path, "steps"


def distinct(minima):
    """the values of F of the different planes"""
    out = []
    for f, P in sorted(minima, key=lambda a: a[0]):
        if all(abs(P - Q).max() > 1e-4 for _, Q in out): out.append((f, P))
    return [f for f, _ in out]


def random_Z(n, K, r):
    Z = np.linalg.qr(positive_matrix(K + 4, n, .7, r).T)[0]
    if np.linalg.det(Z[:K + 4]) < 0: Z[:, -1] *= -1                      # positive maximal minors
    return Z


if __name__ == "__main__":
    if sys.argv[1] == "sum":
        tot = {}
        for l in (l for p in sys.argv[2:] for l in open(p) if l.startswith("{")):
            d = json.loads(l); t = tot.setdefault((*d["case"], d["cyclic"]), dict(Z=0, starts=0, converged=0, several=0, outside=0, hessian=np.inf, short=0))
            for k in t: t[k] = min(t[k], d[k]) if k == "hessian" else t[k] + d[k]
        for k in sorted(tot): print(k, tot[k])
        sys.exit()
    n, K, k1, seed, N = map(int, sys.argv[1:6]); r = np.random.default_rng(seed); cyc = "cyclic" in sys.argv
    out, stop = [], {}
    for _ in range(N):
        Z = cyclic(n, K) if cyc else random_Z(n, K, r); o = dict(Z=Z.tolist(), F=[], hess=[], paths=[]); got = []
        for _ in range(5):
            q, path, why = descend(Z, positive_matrix(K, n, 1., r) @ Z, k1); stop[why] = stop.get(why, 0) + 1
            o["paths"].append(path)
            if q: got.append((q[0], q[1])); o["F"].append(q[0]); o["hess"].append(q[2]); o["outside"] = o.get("outside", 0) + int(q[3] != K)
        o["distinct"] = distinct(got); out.append(o)
        if cyc and got:
            R = np.linalg.qr(np.eye(K, K + 4).T)[0]; o["to_cyclic"] = float(max(abs(P - R @ R.T).max() for _, P in got))
    steps = [len(p) for o in out for p in o["paths"]]
    print("steps: median %d, max %d; stops %s; several minima:" % (np.median(steps), max(steps), stop), [o["distinct"] for o in out if len(o["distinct"]) > 1],
          "largest distance from the cyclic point: %.1e" % max([o.get("to_cyclic", 0) for o in out]) if cyc else "")
    print(json.dumps(dict(case=[n, K, k1], cyclic=cyc, seed=seed, Z=N, starts=5 * N, converged=stop.get("converged", 0), several=sum(len(o["distinct"]) > 1 for o in out),
                          outside=sum(o.get("outside", 0) for o in out), hessian=min([h for o in out for h in o["hess"]] or [np.inf]), short=int(sum(s < 20 for s in steps)))))
    if sys.argv[-1].endswith(".json"): json.dump(dict(case=[n, K, k1], cyclic=cyc, stop=stop, runs=out), open(sys.argv[-1], "w"))
