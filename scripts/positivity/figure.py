"""The figure of section 7 (tikz): (a) Omega = A_{7,2} on the segment of the text, with the chord of log Omega; (b) descents to the
minimum. python figure.py runs.json [fig_positivity.tex], with runs.json the output of `minimum.py 7 2 0 31 1 runs.json`."""
import json, math, sys
from fractions import Fraction as F
from n4ne import over_Q, tree

Z = [[int(i == j) for j in range(6)] for i in range(6)] + [[-1, 1, -1, 1, -1, 1]]
Y = lambda t, e: [[1, 0, -e**2, -1, -3 * e**2, -2], [0, 1, e, 1 + t, 2 * e**2, 1]]
e, ts = F(1, 100), [F(i, 50) for i in range(-10, 11)]
om = [over_Q(lambda p: tree(Z, Y(t, e), p)) for t in ts]
print("Omega(-1/5), Omega(0), Omega(1/5) =", *["%.6e" % float(om[i]) for i in (0, 10, 20)], " Omega(0)^2/(Omega(-1/5) Omega(1/5)) = %.6f" % float(om[10]**2 / om[0] / om[20]))
pt = lambda v: " ".join("(%.3f,%.3f)" % a for a in v)
lo, hi = math.log(om[0]), math.log(om[-1])
xa, ya = lambda t: 2.5 + 10 * float(t), lambda v: 0.4 + 3 * (v - lo) / (hi - lo)
out = [r"\begin{tikzpicture}[font=\footnotesize]", r"\draw[->] (0,0) -- (5,0) node[below left=1pt and -2pt] {$t$};", r"\draw[->] (0,0) -- (0,3.9) node[right] {$\log\Omega$};"]
for t in (-0.2, 0, 0.2): out.append(r"\draw (%.2f,0) -- ++(0,-0.08) node[below] {$%g$};" % (xa(t), t))
for v in (22, 22.2, 22.4, 22.6): out.append(r"\draw (0,%.3f) -- ++(-0.08,0) node[left] {$%g$};" % (ya(v), v))
out += [r"\draw[dashed] (%.3f,%.3f) -- (%.3f,%.3f);" % (xa(ts[0]), ya(lo), xa(ts[-1]), ya(hi)), r"\draw[thick] plot coordinates {%s};" % pt([(xa(t), ya(math.log(o))) for t, o in zip(ts, om)])]
out += [r"\begin{scope}[xshift=7.3cm]", r"\draw[->] (0,0) -- (6,0) node[below left=1pt and -2pt] {step};", r"\draw[->] (0,0) -- (0,3.9) node[right] {$F-F_{\rm min}$};"]
run = json.load(open(sys.argv[1]))["runs"][0]; m = min(run["F"]); x, y = lambda s: 0.25 * s, lambda v: 0.25 + 0.25 * (math.log10(v) + 10)
for s in (0, 5, 10, 15, 20): out.append(r"\draw (%.2f,0) -- ++(0,-0.08) node[below] {$%d$};" % (x(s), s))
for q in (-10, -5, 0): out.append(r"\draw (0,%.2f) -- ++(-0.08,0) node[left] {$10^{%d}$};" % (y(10.0**q), q))
print("descents:", [len(p) for p in run["paths"]], "minima", run["F"])
for p in run["paths"]: out.append(r"\draw plot[mark=*,mark size=0.7pt] coordinates {%s};" % pt([(x(i), y(a[0] - m)) for i, a in enumerate(p) if a[0] - m > 1e-10]))
out += [r"\end{scope}", r"\end{tikzpicture}"]
open(sys.argv[2] if len(sys.argv) > 2 else "fig_positivity.tex", "w").write("\n".join(out) + "\n")
