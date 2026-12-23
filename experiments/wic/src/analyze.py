"""Offline reanalysis. Averages over donors for each anchor then over anchors for each word."""
import sys
from pathlib import Path
from stats import ci, dump, average
import numpy as np

def load(file):
    with np.load(file,allow_pickle=False) as a:
        return dict(a)

def byword(d,mask):
    anchors=d['rows'][mask,0]
    _,idx=np.unique(anchors,return_index=True)
    terms=d['word'][mask][idx]
    scores=d['kl'][mask][:,[list(d['methods']).index(m) for m in methods]]*1000
    words,vals=average(terms,average(anchors,scores)[1])
    return words,vals

def get(file):
    d=load(file)
    assert np.isfinite(d['kl']).all() and d['kl'].min()>-1e-8
    assert d['layer']==23 and len(d['rows'])==2147
    return d

def common(d,x):
    assert all(np.array_equal(d[k],x[k]) for k in ['rows','word','methods'])
    return np.mean(d['shared']==x['shared'])

methods=['same','diff','static','self','random','gate','near']
summ=[];terms=[];audit=[];pairs=[];stability=[]
styles=sys.argv[1:] or ['means','word']
for style in styles:
    base=None
    for width,layout in [(1,'original'),(1,'hot'),(16,'original'),(16,'hot')]:
        name=f'b_{style}_23_{width}_{layout}.npz'
        d=get(Path('results')/name)
        full=d['shared']>=0
        if base is None:base=d
        assert common(d,base)==1
        is_ref=width==16
        cmp=get(Path('baseline')/name) if is_ref else base
        same_fraction=common(d,cmp)
        assert len(np.unique(d['word']))==268 and len(np.unique(d['rows'][:,0]))==851
        conf=dict(prompt=style,width=width,layout=layout)
        kl_index=[list(d['methods']).index(m) for m in methods[:4]]
        delta_triple=np.abs(d['kl'][:,kl_index]-cmp['kl'][:,kl_index])*1000
        delta_word=np.abs(byword(d,full)[1][:,:4].mean(0)-byword(cmp,full)[1][:,:4].mean(0))
        audit.append(dict(**conf,reference='archive16' if is_ref else 'run1_original',
                       shared_count_agreement=same_fraction,max_abs_kl_diff_x1000=delta_triple.max(),
                       max_mean_diff_x1000=delta_word.max(),empty=int(sum(d['shared']==0)),
                       fallback=int(sum(d['hot_fallback']>0))))
        if width==1 and layout=='original':
            for i,((a,b,c),w) in enumerate(zip(d['rows'],d['word'])):
                pairs.append(dict(prompt=style,word=w,anchor=a,same_ref=b,diff_ref=c,shared=d['shared'][i],
                 **dict(zip(methods,d['kl'][i,[list(d['methods']).index(m) for m in methods]]*1000))))
        masks={'all':full,'no_fallback':d['hot_fallback']==0,'identical_experts':d['shared']==8,
               'matched':(d['router_overlap'][:,0]==d['router_overlap'][:,1])&(np.abs(d['hidden_cos_diff'])<0.05)}
        for group,mask in masks.items():
            if not mask.any():continue
            w,x=byword(d,mask)
            a,b,c=x.T[:3]
            gaps={}
            for key,z in [('diff_minus_same',b-a),('static_minus_same',c-a)]:
                gaps[key],gaps[key+'_lo'],gaps[key+'_hi']=ci(z)
                gaps[key+'_median']=float(np.median(z))
                gaps[key+'_positive_words']=int((z>0).sum())
            row=dict(**conf,subset=group,nwords=len(w),nanchors=len(np.unique(d['rows'][mask,0])),
              ntriples=int(mask.sum()),**dict(zip(methods,x.mean(0))),**gaps)
            summ.append(row)
            if group=='all':
                print(style,width,layout,'means',x.mean(0).round(5),'diff-same',np.round(ci(b-a),5),'static-same',np.round(ci(c-a),5))
                if width==1 and layout=='original':
                    for word,vals in zip(w,x):
                        terms.append(dict(prompt=style,word=word,**dict(zip(methods,vals)),
                         diff_minus_same=vals[1]-vals[0],static_minus_same=vals[2]-vals[0]))
                    for key,z in [('diff_minus_same',b-a),('static_minus_same',c-a)]:
                        loo=(z.sum()-z)/(len(z)-1)
                        stability.append(dict(prompt=style,contrast=key,leave_one_word_out_min=loo.min(),
                          leave_one_word_out_max=loo.max(),median=np.median(z),positive=int((z>0).sum()),
                          negative=int((z<0).sum()),tied=int((z==0).sum())))
for filename,rows in [('summary',summ),('by_word',terms),('by_triple',pairs),('checks',audit),('sensitivity',stability)]:
    dump(Path('results')/(filename+'.csv'),rows)
print(audit)
