"""Negative control: replace the data y by one that no pair of amplitudes gives (one coefficient of the true amplitudes changed in
only one of the products), and check that the case analysis then returns no solution."""
import sys, numpy as np
import solve as S
q=next(q for q in range(len(S.I)) if S.true[S.I[q]]*S.true[S.J[q]]!=0 and (S.name(S.I[q])[0]==(1 if sys.argv[3]=="side" else 2)))
S.y[:]=(S.y+S.E[:,q])%S.p
sys.argv=sys.argv[:3]
import os; exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),"global_solve.py")).read())

