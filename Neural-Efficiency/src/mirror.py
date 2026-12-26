"""One-shot local replication. Requires an authenticated OpenSSH master or key. Accept a host alias from caller."""
import sys,shlex,subprocess,hashlib,json,os,tempfile
from pathlib import Path
remote=sys.argv[1];opts=shlex.split(os.getenv('E_SSH','ssh'))
datasets=sys.argv[2:] or ['e01','e02','e03','e04','e05','e06','e07','e08','e09']
for label in datasets:
    assert label in ['e%02d'%i for i in range(1,22)]
    src='/root/codex-eff01/'+('results' if label=='e01' else label)
    dst=Path('data')/label;dst.mkdir(exist_ok=True)
    # First take the digest list of immutable completed records. Atomic renames publish all records.
    summary=subprocess.check_output([*opts,remote,"cd "+src+" && find . -maxdepth 1 -type f \\( -name '*.npz' -o -name '*.pt' \\) -print0 | sort -z | xargs -0 -r sha256sum"],text=True)
    files={Path(k).name:h for h,k in (line.split(maxsplit=1) for line in summary.splitlines())}
    def match(k):
        p=dst/k
        if not p.is_file():return False
        with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()==files[k]
    missing=[k for k in files if not match(k)]
    if missing:
        for k in missing:
            if (dst/k).exists():raise RuntimeError('conflicting local file '+k)
        subprocess.run(['rsync','-a','--ignore-existing','--files-from=-','-e',shlex.join(opts),remote+':'+src+'/',str(dst)+'/'],input=''.join(k+'\n' for k in missing),text=True,check=True)
        assert all(match(k) for k in missing)
    (dst/'checksums.json').write_text(json.dumps(files,indent=1))
    print(label,len(files),'hashes matched, new',len(missing),flush=True)
