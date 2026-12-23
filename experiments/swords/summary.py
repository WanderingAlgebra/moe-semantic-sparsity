"""Paired uncertainty across contexts. No requests share masks."""
import numpy as np,csv
from pathlib import Path
with open('per_item.csv',encoding='utf-8-sig') as f:
    data=list(csv.DictReader(f))
groups={}
for row in data:
    groups.setdefault((int(row['k']),int(row['distance'])),[]).append(row)
assert len(groups)==6
def ci(x):
    rng=np.random.default_rng(20261221)
    draws=x[rng.integers(len(x),size=(10000,len(x)))].mean(1)
    return np.percentile(draws,[2.5,97.5])
results=[]
for (k,dist),rows in sorted(groups.items(),key=lambda t:(-t[0][0],t[0][1])):
    def col(key):return np.array([float(r[key]) if r[key] else np.nan for r in rows])
    assert len(rows)==len(set(r['context_id'] for r in rows))==len(set(r['target'].lower() for r in rows))==248
    use=col('common')>0
    def field(key):return col(key)[use]
    gain=field('gain_x1000')
    lo,hi=ci(gain)
    rec=dict(k=k,distance=dist,n=sum(use),mean_common=field('common').mean(),mean_common_mass=field('common_mass').mean(),
             positive_kl_x1000=field('kl_positive').mean()*1000,zero_kl_x1000=field('kl_zero').mean()*1000,
             self_kl_x1000=field('kl_self').mean()*1000,gain=gain.mean(),lo=lo,hi=hi,
             wins=sum(gain>1e-8),ties=sum(abs(gain)<=1e-8),median=np.median(gain),drop_best=np.delete(gain,np.argmax(gain)).mean())
    for m in ('overlap','retained','dnll','flip'):
        a,b=field(m+'_positive'),field(m+'_zero')
        d=(a-b)*100 if m in ('overlap','retained') else (b-a)*(1000 if m=='dnll' else 100)
        rec.update({m+'_positive':a.mean(),m+'_zero':b.mean(),m+'_gain':d.mean(),m+'_lo':ci(d)[0],m+'_hi':ci(d)[1]})
    results.append(rec)
    print(' '.join(f'{name}={float(v):.4f}' for name,v in rec.items()))
with open('summary.csv','w',newline='',encoding='utf-8-sig') as f:
    w=csv.DictWriter(f,fieldnames=list(results[0]))
    w.writeheader()
    w.writerows(results)
