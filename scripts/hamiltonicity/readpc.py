import sys
def read(fn):
    d=open(fn,'rb').read()
    assert d.startswith(b'>>planar_code<<'); i=15; out=[]
    while i<len(d):
        n=d[i]; i+=1; adj=[]
        for v in range(n):
            l=[]
            while d[i]!=0: l.append(d[i]-1); i+=1
            i+=1; adj.append(l)
        out.append(adj)
    return out
if __name__=="__main__":
 for fn in sys.argv[1:]:
      for g in read(fn):
          degs=[len(a) for a in g]
          print(fn.split('/')[-1], "n=%d m=%d degs=%s"%(len(g),sum(degs)//2,sorted(degs)))
          print("  ", "; ".join("%d:%s"%(v,",".join(map(str,a))) for v,a in enumerate(g)))
