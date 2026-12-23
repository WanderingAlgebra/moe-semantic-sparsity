"""Independent small replays. A shorter forward checks causality and no leakage.
Recompute selected neurons using explicit sliced output matrices per case."""
import csv
import numpy as np
import granite as g
from sample import sources
from pathlib import Path
rows=sources()
cap=dict(np.load('capture.npz'))
results={(r['tid'],int(r['distance']),int(r['k'])):r for r in csv.DictReader(open('per_item.csv',encoding='utf-8-sig'))}
indices=[0,97,245]
cases=[(i,slot,d) for i in indices for slot,d in enumerate((0,1,4))]
seqs=[rows[i][1]+[x]+rows[i][3][:d] for i,s,d in cases for x in rows[i][2]]
ref=g.forward(seqs,bs=27,access=(23,))
orig=np.stack([cap['y'][i,:,s] for i,s,d in cases]).reshape(-1,1024)
print('max absolute hidden difference across prefix replays',abs(orig-ref['y']).max())
assert np.allclose(orig,ref['y'],atol=.002,rtol=.002)
L=g.layer(23)
embed=g.tensor('embed_tokens')
norm=g.tensor('norm')
errors=[]
for ci,(i,s,d) in enumerate(cases):
    # Use original captured values for a separate sparse forward.
    a=orig[3*ci:3*ci+3]
    z=g.rms(a,L[5])
    p=z@L[6].T
    ids=np.argsort(-p,axis=1,kind='stable')[:,:8]
    assert (ids==ref['ids23'][3*ci:3*ci+3]).all()
    same=set(ids[0])&set(ids[1])&set(ids[2])
    for k in [128,256]:
        r=results[(rows[i][0],d,k)]
        assert len(same)==int(r['common'])
        outputs=np.zeros((4,1024),dtype='d')
        for w,e in zip(g.softmax(p[0,ids[0]]),ids[0]):
            gate,up=np.split(z@L[7][e].T,2,axis=1)
            act=gate/(1+np.exp(-np.clip(gate,-70,70)))*up
            V=L[8][e]
            for j in range(4):
                idx=np.arange(512)
                if e in same and j:
                    score=(act[j-1]**2)*(V**2).sum(0)
                    idx=np.argsort(-score,kind='stable')[:k]
                outputs[j]+=w*(V[:,idx]@act[0,idx])
        lp=g.logprob(g.head((a[0]+.22*outputs).astype('f'),norm,embed))
        kl=np.sum(np.exp(lp[0])*(lp[0]-lp[1:]),axis=1)
        errors.extend(abs(kl-np.array([float(r['kl_'+m]) for m in ['self','positive','zero']])))
print('sparse replay checks',len(errors),'maximum KL discrepancy in nats',max(errors))
assert max(errors)<1e-4
