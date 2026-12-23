"""Reconstruct selected KLs by explicit slicing of actual rows and columns."""
from pathlib import Path
import numpy as np
import granite as g
from stats import dump

def check(style):
    with np.load("wic_"+style+".npz") as f:
        z,p,ids,y,cal=[f[x] for x in ['z23','p23','ids23','y23','cal']]
    d=np.load(f'results/b_{style}_23_1_original.npz')
    assert not cal[d['rows']].any()
    L=g.layer(23)
    E=g.tensor('embed_tokens')
    nrm=g.tensor('norm')
    out=[]
    val={}
    def norms(e,idx):
        a,u=np.split(z[idx] @ L[7][e].T,2,axis=-1)
        act=a/(1+np.exp(-np.clip(a,-70,70)))*u
        return act**2*(L[8][e]**2).sum(0)
    def selected(e,idx):
        if e not in val:
            members=np.where((ids==e).any(1))[0]
            sc=norms(e,members)
            top=np.argsort(-sc,axis=1,kind='stable')[:,:256]
            calrows=cal[members]
            if calrows.any():
                st=np.bincount(top[calrows].ravel(),minlength=512)
                frac=sc[calrows]/np.maximum(sc[calrows].sum(1,keepdims=True),1e-15)
                static=np.argsort(-(st+0.25*frac.mean(0)),kind='stable')[:256]
            else:static=np.arange(511,255,-1)
            val[e]=(dict(zip(members,top)),static)
        return val[e][1] if idx is None else val[e][0][idx]
    for j in [0,73,369,987,1585,2146]:
        a,b,c=d['rows'][j]
        shared=set(ids[a])&set(ids[b])&set(ids[c])
        coef=g.softmax(p[a,ids[a]])
        def logits(kind,source):
            out=np.zeros(1024,dtype='f')
            for e,w in sorted(zip(ids[a],coef)):
                units=np.arange(512) if kind=='full' or e not in shared else np.sort(selected(e,source))
                assert (len(units)==256 if (kind!='full' and e in shared) else len(units)==512)
                W=L[7][e]
                gate=W[units] @ z[a]
                up=W[units+512] @ z[a]
                act=gate/(1+np.exp(-np.clip(gate,-70,70)))*up
                contribution=act@L[8][e].T[units]
                out+=w*contribution
            return g.logprob(g.head(y[a]+0.22*out,nrm,E))
        lp=logits('full',None)
        for name,idx in [('same',b),('diff',c),('static',None)]:
            q=logits(name,idx)
            direct=(np.exp(lp)*(lp-q)).sum()*1000
            v=d['kl'][j,list(d['methods']).index(name)]*1000
            out.append(dict(prompt=style,triple_index=j,method=name,explicit_slicing=direct,mask=v,absolute_difference=abs(direct-v)))
    return out
if __name__=='__main__':
    rows=check('means')+check('word')
    dump(Path('results/slicing_check.csv'),rows)
    print('Maximum absolute difference (KL x1000) on 36 explicit slicing checks:', max(r['absolute_difference'] for r in rows))
