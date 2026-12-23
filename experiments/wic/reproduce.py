"""Run from this directory with Python 3.12. Without --infer, only recompute statistics."""
import os, sys, subprocess, argparse, hashlib, json
from pathlib import Path
from urllib.request import urlopen
from shutil import copyfileobj

def ok(p,x):
    if not p.is_file() or p.stat().st_size!=x['bytes']:return False
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()==x['sha256']

def run(script,*opts):
    subprocess.run([sys.executable,'-u','src/'+script+'.py',*opts],check=True)

if __name__=='__main__':
    os.chdir(Path(__file__).resolve().parent)
    ap=argparse.ArgumentParser()
    ap.add_argument('--infer',action='store_true',help='Rerun full model on CPU, replacing results in this copy.')
    ap.add_argument('--fetch',action='store_true',help='Download missing inputs with fixed revisions and validate SHA256.')
    ap.add_argument('--workers',type=int,default=7)
    args=ap.parse_args()
    os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',WIC_WORKERS=str(max(args.workers,1)))
    if args.infer or args.fetch:
        for k,x in json.load(open('wic_assets.json')).items():
            p=Path(k)
            if not p.exists() and args.fetch:
                p.parent.mkdir(exist_ok=True)
                tmp=p.with_suffix(p.suffix+'.part')
                print('Downloading',k,flush=True)
                with urlopen(x['url'],timeout=180) as src,tmp.open('wb') as out:
                    copyfileobj(src,out,1024*1024)
                if not ok(tmp,x):raise ValueError('Incorrect checksum: '+str(tmp))
                os.replace(tmp,p)
            if not ok(p,x):raise ValueError('Missing or unverified input: '+k)
    if args.infer:
        for style in ('means','word'):
            run('wic_parallel',style)
            run('measure',style)
        run('verify')
    run('analyze')
