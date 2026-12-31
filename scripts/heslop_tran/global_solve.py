"""Case analysis closing the global problem. Step 1: products A_k A_{r-k}, k<r/2, scaling fixed by one coefficient = 1.
Step 2 (r even): middle sector b, homogeneous: b = t b', b'_i = 1, u = 1/t^2 an extra unknown multiplying the right-hand side."""
import sys, itertools, numpy as np, time
import solve as S
from solve import U, gr, p, NV, I, J, E, y, true, off, r, n, name
UU=NV
def polyroots(f):
    """All roots in F_p of a univariate polynomial of degree <= 3 (cubics: a small root must exist). Raises if some roots lie in an
    extension, so that no solution can be lost."""
    d=max(len(m) for m in f); c=[0]*(d+1)
    for m,x in f.items(): c[len(m)]=x
    out=set()
    while len(c)>3:
        t=next((t%p for t in range(-8,9) if sum(x*pow(t%p,i,p) for i,x in enumerate(c))%p==0),None)
        if t is None: raise RuntimeError(f"cubic without a small root {c}")
        out.add(t); q=[0]*(len(c)-1); r_=0
        for i in range(len(c)-1,0,-1): r_=(c[i]+r_*t)%p; q[i-1]=r_
        c=q
    if len(c)==2: out.add(-c[0]*pow(c[1],-1,p)%p)
    else:
        D=(c[1]*c[1]-4*c[0]*c[2])%p; q=pow(D,(p+1)//4,p)
        if q*q%p!=D: raise RuntimeError(f"quadratic without roots in F_p {c}")
        i=pow(2*c[2],-1,p); out|={(-c[1]+q)*i%p,(-c[1]-q)*i%p}
    return sorted(out)
class Sys:
    def __init__(s,known,hom): s.k0=dict(known); s.hom=hom
    def linear(s,known):
        kv=np.array([known.get(v,-1) for v in range(NV+1)],dtype=np.int64); ki=kv[I]; kj=kv[J]
        quad=np.nonzero((ki<0)&(kj<0))[0]; lin=np.zeros((len(E),NV+2),np.int64); A=E; base=y.copy()
        for q in np.nonzero((ki>=0)&(kj>=0))[0]:
            c=ki[q]*kj[q]%p
            if not c: continue
            if s.hom and (I[q] in s.k0 or J[q] in s.k0): base=(base-A[:,q]*c)%p     # the sector solved in step 1
            else: lin[:,-1]=(lin[:,-1]-A[:,q]*c)%p
        if s.hom:
            if kv[UU]>=0: lin[:,-1]=(lin[:,-1]+base*kv[UU])%p
            else: lin[:,UU]=(p-base)%p
        else: lin[:,-1]=(lin[:,-1]+base)%p
        for a,b,ka,kb in ((I,J,ki,kj),(J,I,kj,ki)):
            for q in np.nonzero((ka>0)&(kb<0))[0]: lin[:,b[q]]=(lin[:,b[q]]+A[:,q]*ka[q])%p
        T=np.concatenate([A[:,quad],lin],1); T=T[T.any(1)]
        R,pv=gr.ech(T.astype(U),p); R=R.astype(np.int64); nq=len(quad); m=sum(x<nq for x in pv)
        return R[m:,nq:],[x-nq for x in pv[m:]],R[:m],quad,pv[:m]
    def propagate(s,known,nz):
        known=dict(known); nz=set(nz)|{v for v,x in known.items() if x}
        while True:
            L,lp,Q,quad,qp=s.linear(known); new={}; nq=len(quad); before=len(nz)
            if NV+1 in lp: return "contradiction",known,nz
            for row,c in zip(L,lp):
                w=np.nonzero(row[:NV+1])[0]
                if len(w)==1: new[c]=int(row[NV+1])
                elif len(w)==2 and not row[NV+1]:                       # x + a y = 0
                    if nz&set(w.tolist()): nz|=set(w.tolist())
            for row,c in zip(Q,qp):
                if np.count_nonzero(row[:nq])==1:
                    a,b=int(I[quad[c]]),int(J[quad[c]]); w=np.nonzero(row[nq:nq+NV+1])[0]; const=int(row[-1])
                    if len(w)==0:
                        if const: nz|={a,b}
                        elif a in nz: new.setdefault(b,0)
                        elif b in nz: new.setdefault(a,0)
                    elif len(w)==1 and int(w[0])==UU and not const: nz|={a,b}
            nz|={v for v,x in new.items() if x}
            if any(new.get(v,known.get(v,1))==0 for v in nz): return "contradiction",known,nz
            if not new and len(nz)==before: return ("solved" if all(v in known for v in s.vars) else "stuck"),known,nz
            known.update(new)
    def close(s,known,nz,D=3,cap=48):
        """Macaulay elimination in degree D on what is left; division by variables known to be nonzero. Returns
        (known, nz, roots) with roots = (v,[values]) when a variable satisfies a univariate equation; None = no solution."""
        L,lp,Q,quad,qp=s.linear(known); nq=len(quad); un=[v for v in range(NV+1) if v not in known]
        P=[]
        for row in list(Q)+list(L):
            f={}; off0=nq if len(row)==nq+NV+2 else 0
            if off0:
                for c in np.nonzero(row[:nq])[0]: f[tuple(sorted((int(I[quad[c]]),int(J[quad[c]]))))]=int(row[c])
            for c in np.nonzero(row[off0:off0+NV+1])[0]: f[(int(c),)]=int(row[off0+c])
            if row[-1]: f[()]=(-int(row[-1]))%p
            P.append(f)
        un=sorted({v for f in P for m in f for v in m}); 
        if len(un)>cap or not un: return known,nz,None
        for it in range(12):
            rowsP=[]
            for f in P:
                d=max(len(m) for m in f)
                for e in range(D-d+1):
                    for mm in itertools.combinations_with_replacement(un,e): rowsP.append({tuple(sorted(m+mm)):c for m,c in f.items()})
            mons=sorted({m for f in rowsP for m in f},key=lambda m:(-len(m),m)); ix={m:i for i,m in enumerate(mons)}
            A=np.zeros((len(rowsP),len(mons)),U)
            for i,f in enumerate(rowsP):
                for m,c in f.items(): A[i,ix[m]]=c
            R,pv=gr.ech(A,p); new=[]; ln={}; seen=set(nz); roots=None
            for row in R:
                w=np.nonzero(row)[0]; f={mons[c]:int(row[c]) for c in w}
                while True:
                    com=[v for v in nz if all(v in m for m in f)]
                    if not com: break
                    g={}
                    for m,c in f.items(): m=list(m); m.remove(com[0]); g[tuple(m)]=c
                    f=g
                if set(f)=={()}: return None
                vs={v for m in f for v in m}; dg=max(len(m) for m in f)
                if dg==1 and len(vs)==1:
                    v=vs.pop(); ln[v]=(-f.get((),0)*pow(f[(v,)],-1,p))%p
                elif len(f)==1:                                              # a monomial vanishes
                    left=[v for v in set(next(iter(f))) if v not in nz]
                    if not left: return None
                    if len(left)==1: ln[left[0]]=0
                elif len(vs)==1:
                    v=next(iter(vs)); rt=polyroots(f); roots=roots or (v,rt)
                elif len(f)==2 and () in f: nz=set(nz)|vs                    # monomial = nonzero constant
                if dg<=2: new.append(f)
            if ln:
                if any(ln[v]==0 for v in ln if v in nz): return None
                return {**known,**ln},set(nz)|{v for v in ln if ln[v]},None
            key=lambda Q:{tuple(sorted(f.items())) for f in Q}
            if key(new)==key(P) and len(nz)==len(seen): break
            P=new
        return known,nz,roots
    def dfs(s,known,nz,depth=0,gauge=True):
        """Return the list of solutions; every branching is x = 0 / x != 0."""
        st,known,nz=s.propagate(known,nz); s.nodes+=1
        un=[v for v in s.vars if v not in known]
        if depth<7: print("  "*depth+f"{st}: unknown {len(un)}, nonzero {len([v for v in nz if v in s.vars])}",flush=True)
        if st=="contradiction": return []
        if st=="solved": return [known]
        if not gauge:
            c=s.close(known,nz,2,120)
            if c is not None and len(c[0])==len(known) and c[2] is None: c=s.close(known,c[1],3,48)
            if c is None: print("  "*depth+"contradiction (elimination)"); return []
            k2,nz2,roots=c
            if len(k2)>len(known): return s.dfs(k2,nz2,depth,False)
            nz=nz2
            if roots:
                print("  "*depth+f"roots of {name(roots[0]) if roots[0]<NV else 'u'}: {roots[1]}")
                return [x for t in roots[1] for x in s.dfs({**known,roots[0]:t},nz|({roots[0]} if t else set()),depth+1,False)]
        if gauge:
            c=[v for v in un if v in nz and v in s.gset]
            if c: return s.dfs({**known,c[0]:1},nz,depth,False)
            v=max((v for v in un if v in s.gset),key=lambda v:s.deg[v],default=None)
            if v is None: raise RuntimeError("no variable left to fix the scale: the zero vector was not excluded")
            return s.dfs({**known,v:0},nz,depth+1,True)+s.dfs({**known,v:1},nz|{v},depth+1,False)
        c=[v for v in un if v not in nz]
        if not c: raise RuntimeError(f"stuck, no branching left: {[name(v) for v in un if v<NV]}")
        v=max(c,key=lambda v:s.deg[v])
        return s.dfs({**known,v:0},nz,depth+1,False)+s.dfs(known,nz|{v},depth+1,False)
if __name__=="__main__":
    t0=time.time()
    # branching order: the variable that occurs most often in the equations with nonzero data
    w=(S.E!=0)[y!=0].sum(0); deg=np.bincount(np.concatenate([I,J]),weights=np.concatenate([w,w]),minlength=NV+1); mid=set(range(off[r//2],off[r//2+1] if r//2+1 in off else NV)) if r%2==0 else set()
    side=[v for v in range(NV) if v not in mid]; sols=[{}]
    if side:
        s=Sys({},False); s.vars=side; s.gset=set(range(off[1],off[2])); s.deg=deg; s.nodes=0; sols=s.dfs({},set())
        print(f"n={n}: side sectors: {len(sols)} solution(s) after fixing the scaling, {s.nodes} nodes, {time.time()-t0:.0f}s",flush=True)
    for so in sols:
        so={v:x for v,x in so.items() if v in side}
        if side:
            i=next(v for v in side if so[v]==1); lam=pow(int(true[i]) or 1,-1,p)
            ok=bool(true[i]) and all((so[v]-int(true[v])*(lam if v<off[2] else pow(lam,-1,p)))%p==0 for v in side); print("  equals the tree amplitudes up to scaling:",ok)
        if mid:
            m=Sys(so,True); m.vars=sorted(mid)+[UU]; m.gset=mid; m.deg=deg; m.nodes=0; sb=m.dfs(so,{UU})
            print(f"  middle sector: {len(sb)} solution(s) up to overall sign, {m.nodes} nodes")
            for b in sb:
                i=next(v for v in sorted(mid) if b[v]==1); lam=int(true[i]) or 1; print("  u =",b[UU],"; equals the tree amplitude up to sign:",all((b[v]*lam-int(true[v]))%p==0 for v in mid) and b[UU]==1)
    full=[{**so,**b} for so in sols for b in (sb if mid else [{}])]
    if len(full)==1 and full[0].get(UU,1)==1:                      # the recovered trees, in the scale chosen above
        x=[full[0][v] for v in range(NV)]; x=[a-p if a>p//2 else a for a in x]
        np.savez(f"recovered{n}_{p}.npz",**{f"t{k}":np.array(x[off[k]:off.get(k+1,NV)]) for k in off}); print("recovered trees saved")
    print(f"{time.time()-t0:.0f}s")
