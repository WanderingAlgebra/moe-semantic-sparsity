"""Compare neuron-level reuse with original fixed-size blocks on the same triples."""
import block
import sys
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np

def measure(job):
    style, width, layout=job
    start=time.time()
    file=Path('results')/f'b_{style}_23_{width}_{layout}.npz'
    block.probe(file,'wic_'+style,layer=23,block=width,layout=layout,do_head=True)
    print('finished',file,round(time.time()-start,1),flush=True)

if __name__=='__main__':
    Path('results').mkdir(exist_ok=True)
    for style in sys.argv[1:]:
        # Run identical counterfactuals after permutation at width one as a negative control.
        jobs=[(style,b,l) for b,l in [(1,'original'),(1,'hot'),(16,'original'),(16,'hot')]]
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(measure,jobs))
