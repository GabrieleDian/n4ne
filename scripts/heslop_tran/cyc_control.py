"""Negative control of cyc.py: one f-graph coefficient changed; the correlator must leave the span of the products, or give a matrix
of rank > 1. usage: n p"""
import sys, numpy as np
from fractions import Fraction
import corr, modrank as gr
from cells import U
from n4ne.lightlike import load_fgraphs
n=int(sys.argv[1]); p=int(sys.argv[2]); d=np.load(f"cyc{n}_{p}.npz"); A=d["A"].astype(U); y=d["y"]; ch=16; G=load_fgraphs(n-4)
def data(graphs):
    corr.load_fgraphs=lambda L: graphs; T=corr.terms(n)
    return np.concatenate([corr.lhs((n,p,9000+i,ch,T)) for i in range(len(A)//ch)])
print("same points as the saved run:",np.array_equal(data(G),y))
rk=gr.rank(A,p)
for g in range(len(G)):
    H=[(e,m,c+(1 if i==g else 0),*r) for i,(e,m,c,*r) in enumerate(G)]
    print(f"graph {g}, coefficient {G[g][2]} -> {G[g][2]+1}: still in the span:",gr.rank(np.concatenate([A,data(H)[:,None]],1),p)==rk,flush=True)
