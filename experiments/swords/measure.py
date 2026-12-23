"""Counterfactual neuron selection. Each row has its own masks. No cross-row pooling."""
import numpy as np
import granite as g
import gzip,json,csv
from pathlib import Path

def dump(filename,records):
    with open(filename,'w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)

def measure(cap,slot,dist,db,L,E,nrm):
    y=cap['y'][:,:,slot]
    N=len(y)
    z=g.rms(y,L[5])
    p=z@L[6].T
    ids=np.argsort(-p,axis=2,kind='stable')[:,:,:8]
    shared=np.zeros((N,3,32),bool)
    np.put_along_axis(shared,ids,True,axis=2)
    common=shared.all(1)
    count=common.sum(1)
    wa=g.softmax(np.take_along_axis(p[:,0],ids[:,0],axis=1))
    check=Path('raw/cross/cross_%d.npz'%dist)
    if check.exists():
        prev=np.load(check)
        assert np.array_equal(prev['tid'],cap['tid'])
        print('check vs old route',dist,(ids[:,0]==prev['ids']).mean(),(prev['same']==count).mean())
    full=g.moe(z[:,0],p[:,0],ids[:,0],L)
    settings=[(k,m) for k in (256,128) for m in ('self','positive','zero')]
    D=len(settings)
    # full replay + 6 ablations
    out=np.zeros((N,D+1,1024),'f')
    overlap=np.zeros((N,D))
    retained=np.zeros((N,D))
    common_weight=np.zeros(N)
    for e in range(32):
        ix,j=np.where(ids[:,0]==e)
        if not len(ix):continue
        ok=common[ix,e]
        a,b=np.split(z[ix]@L[7][e].T,2,axis=-1)
        act=(a/(1+np.exp(-np.clip(a,-70,70))))*b
        V=L[8][e]
        contrib=act**2*(V**2).sum(0)
        ranks=np.argsort(np.argsort(-contrib,axis=-1,kind='stable'),axis=-1)
        keep=np.stack([ranks[:,i%3]<k for i,(k,_) in enumerate(settings)],axis=1)
        assert np.all(keep.sum(-1)==np.array([v[0] for v in settings]))
        retained[ix]+=(keep*contrib[:,0,None]).sum(-1)/contrib[:,0].sum(-1,keepdims=True)*ok[:,None]
        overlap[ix]+=np.stack([(keep[:,i]&keep[:,i-i%3]).sum(-1)/k for i,(k,_) in enumerate(settings)],axis=1)*ok[:,None]
        common_weight[ix]+=wa[ix,j]*ok
        keep[~ok]=True
        masks=np.concatenate([np.ones_like(keep[:,:1]),keep],axis=1)
        masked=act[:,0,None,:]*masks
        values=(masked.reshape(-1,512)@V.T).reshape(len(ix),D+1,1024)
        out[ix]+=wa[ix,j,None,None]*values
    overlap/=np.maximum(count,1)[:,None]
    retained/=np.maximum(count,1)[:,None]
    assert np.allclose(out[:,0],full,atol=2e-5,rtol=1e-4)
    H=y[:,0,None]+.22*np.concatenate([full[:,None],out],axis=1)
    kl=[]; dnll=[]; flip=[]
    for start in range(0,N,12):
        h=H[start:start+12]
        lp=g.logprob(g.head(h.reshape(-1,1024),nrm,E)).reshape(len(h),D+2,-1)
        dif=lp[:,:1]-lp[:,1:]
        kl.append((np.exp(lp[:,:1])*dif).sum(-1))
        dnll.append(np.take_along_axis(dif,cap['targets'][start:start+12,slot,None,None],axis=-1)[...,0])
        flip.append(lp[:,:1].argmax(-1)!=lp[:,1:].argmax(-1))
    kl,dnll,flip=map(np.vstack,(kl,dnll,flip))
    print('position',dist,'n',N,'mean common',count.mean(),'none',sum(count==0),'max noop KL',abs(kl[:,0]).max())
    assert np.isfinite(kl).all() and abs(kl[:,0]).max()<1e-7 and kl.min()>-1e-8
    rows=[]
    for r,tid in enumerate(cap['tid']):
        target=db['targets'][tid]
        for offset,k in [(0,256),(3,128)]:
            rec=dict(tid=tid,context_id=target['context_id'],target=target['target'],positive=g.tok.decode([int(cap['xs'][r,1])]).strip(),zero=g.tok.decode([int(cap['xs'][r,2])]).strip(),
                     distance=dist,k=k,common=int(count[r]),common_mass=common_weight[r],noop=kl[r,0])
            for i in range(offset,offset+3):
                m=settings[i][1]
                for metric,ar in [('kl',kl),('dnll',dnll),('flip',flip)]:
                    rec[metric+'_'+m]=float(ar[r,i+1])
                for metric,ar in [('overlap',overlap),('retained',retained)]:
                    rec[metric+'_'+m]=ar[r,i] if count[r] else ''
            rec['gain_x1000']=1000*(rec['kl_zero']-rec['kl_positive'])
            rows.append(rec)
    return rows
if __name__=='__main__':
    cap=dict(np.load('capture.npz'))
    db=json.load(gzip.open('gr/swords_test.json.gz'))
    L=g.layer(23)
    E=g.tensor('embed_tokens')
    nrm=g.tensor('norm')
    rows=[]
    for slot,dist in enumerate([0,1,4]):
        rows.extend(measure(cap,slot,dist,db,L,E,nrm))
    dump('per_item.csv',rows)
