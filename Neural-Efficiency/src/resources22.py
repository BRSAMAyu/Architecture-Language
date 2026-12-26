"""Read telemetry. Run on server. Collect observations only, not process arguments."""
import time,os,shutil,json,subprocess
from pathlib import Path
root=Path('/root/autodl-tmp/codex-eff02');out=root/'resources22.jsonl'
def usage():
    u=Path('/sys/fs/cgroup/cpu.stat').read_text().split()
    return int(u[u.index('usage_usec')+1])*1e-6
q=Path('/sys/fs/cgroup/cpu.max').read_text().split()
capacity=int(q[0])/int(q[1])
prev=usage();tm=time.monotonic()
for _ in range(310):
    time.sleep(20)
    nxt=usage();t1=time.monotonic()
    frac=(nxt-prev)/(t1-tm)/capacity
    prev=nxt;tm=t1
    gpu=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,power.draw,temperature.gpu','--format=csv,noheader,nounits'],text=True).strip().splitlines()
    counts={d:sum(f.suffix in ('.pt','.npz','.json') for f in (root/d).iterdir()) for d in ('e22','e23')}
    with out.open('a') as f:
        f.write(json.dumps(dict(ts=time.time(),cpu=frac,capacity=capacity,gpu=[[float(x.strip()) for x in r.split(',')] for r in gpu],gb_free=shutil.disk_usage(root).free/2**30,counts=counts))+'\n')
    if counts['e22']==48 and counts['e23']==2195:break
