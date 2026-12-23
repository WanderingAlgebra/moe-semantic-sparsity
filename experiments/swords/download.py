"""Download and check versioned public assets, or verify local copies in gr/."""
from pathlib import Path
import hashlib,json,urllib.request,shutil
def digest(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
Path('gr').mkdir(exist_ok=True)
for fn,meta in json.loads(Path('assets.json').read_text()).items():
    path=Path(fn)
    if not path.exists():
        tmp=path.with_suffix('.download')
        print('Downloading',fn,flush=True)
        with urllib.request.urlopen(meta['url'],timeout=180) as src,tmp.open('wb') as out:
            shutil.copyfileobj(src,out)
        if digest(tmp)!=meta['sha256']:raise ValueError('Checksum failed: '+str(tmp))
        tmp.rename(path)
    if digest(path)!=meta['sha256']:raise ValueError('Checksum failed: '+fn)
    print('Verified',fn)
