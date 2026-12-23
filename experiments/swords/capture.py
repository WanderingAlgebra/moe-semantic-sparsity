"""Extract the last-layer input at the substituted token and at +1 and +4 in one causal pass."""
import numpy as np
import granite as g
from sample import sources
from pathlib import Path
import time
def capture(rows,bs=30):
    seqs=[left+[x]+right[:4] for _,left,xs,right in rows for x in xs]
    n=len(seqs)
    embed=g.tensor("embed_tokens")
    order=np.argsort(list(map(len,seqs)),kind="stable")
    batch=[]
    for start in range(0,n,bs):
        ix=order[start:start+bs]
        u=[seqs[j] for j in ix]
        pos=np.array(list(map(len,u)))-1
        t=pos.max()+1
        tokens=np.array([s+[0]*(t-len(s)) for s in u])
        batch.append([ix,pos,embed[tokens]*12.0])
    start=time.time()
    ysel=np.zeros((n,3,1024),'f')
    for l in range(24):
        L=g.layer(l)
        for item in batch:
            ix,pos,x=item
            y=g.attention(x,L)
            if l==23:
                ysel[ix]=y[np.arange(len(ix))[:,None],pos[:,None]+np.array([-4,-3,0])]
                continue
            z=g.rms(y.reshape(-1,1024),L[5])
            p=z@L[6].T
            ids=np.argsort(-p,axis=1,kind="stable")[:,:8]
            item[2]=y+0.22*g.moe(z,p,ids,L).reshape(y.shape)
        print(l+1,round(time.time()-start,1),flush=True)
    return ysel.reshape(len(rows),3,3,1024)
if __name__=='__main__':
    rows=sources()
    assert len(rows)==248
    y=capture(rows)
    np.savez('capture.npz',y=y,tid=[r[0] for r in rows],xs=[r[2] for r in rows],targets=[[r[3][t] for t in (0,1,4)] for r in rows])
