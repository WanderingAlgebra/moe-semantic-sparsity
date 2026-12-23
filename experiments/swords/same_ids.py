"""Exploratory subset with identical top-8 sets in all three runs."""
from summary import groups,ci
import csv, numpy as np
with open('same_ids.csv','w',newline='',encoding='utf-8-sig') as f:
    w=csv.writer(f)
    w.writerow(['k','distance','n','wins','gain_x1000','lo','hi','median'])
    for (k,d),rr in groups.items():
        x=np.array([float(row['gain_x1000']) for row in rr if int(row['common'])==8])
        if len(x):
            line=[k,d,len(x),sum(x>1e-8),x.mean(),*ci(x),np.median(x)]
            print('sameIDs',line)
            w.writerow(line)
