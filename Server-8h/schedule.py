"""Offline capacity planner. No network, training, or GPU calls. Python 3.10+."""
from pathlib import Path
from collections import Counter
from itertools import product
import argparse,csv,math
P=Path(__file__).resolve().parent
MODELS="""Perceptron
Linear-SVM
CART
Histogram-GBDT
Softmax
MLP
Plain20
ResNet20
ViT-small
Elman-RNN
LSTM
GRU
Transformer-4H
TCN
Transformer-1H
Mamba-2
MoE-2of8
Tied-Transformer
Adaptive-depth
MQA
GQA
Latent-KV
SwiGLU
RoPE
Post-LN
TTT-Linear
Gated-DeltaNet
RWKV
SSM-Attention
Diffusion-LM
ConvNeXt
MLP-Mixer
LeNet
AlexNet
I-JEPA
World-model
Random-Forest
RBF-SVM
Gaussian-NB
k-NN""".splitlines()
assert len(MODELS)==len(set(MODELS))==40
SEEDS=(1709,2713,3911)
# cap in reference training FLOPs; second limit is exposures, including repeats
CAPS=dict(O=(10**12,61440),V=(3*10**14,2160000),W=(2*10**14,33554432),S=(10**12,32768))
BASE_V=[6,7,8,9,11,13]
BASE_W=[10,11,12,13]
CONTROL=[5,6,8,13]
BLOCKS=[
 ('A1','O',range(5,14),SEEDS[:1]),
 ('A1','V',BASE_V,SEEDS[:1]),('A1','W',BASE_W,SEEDS[:1]),
 ('A2','O',range(5,14),SEEDS[1:]),
 ('A2','V',BASE_V,SEEDS[1:]),('A2','W',BASE_W,SEEDS[1:]),
 ('A3','S',CONTROL,range(4)),
 ('B1','W',[14,15,16,17,18,19],SEEDS),
 ('B2','VP',[6,8,9],SEEDS),
 ('C1','W',[20,21,22,23,24,25],SEEDS),
 ('C2','V',[31,32,33,34],SEEDS),
 ('C3','W',[26,27,28,29],SEEDS),
 ('C4','S',CONTROL,range(4,12)),
 ('C5','WN',[11,13,17,18],SEEDS),
 ('C6','W2',[11,13,17,18],SEEDS),
 ('C7','V',[6,7,8,9],[5101,6211]),
 ('C7','W',BASE_W,[5101,6211]),
]
def build():
    jobs=[]
    for phase,task,models,seeds in BLOCKS:
        for i,s in product(models,seeds):
            world=s if task=='S' else ''
            seed=(9901+s//2) if task=='S' else s
            f,n=CAPS[task[0]]
            if task=='W2': f*=4
            jobs.append(dict(job=f'{phase}-{task}-{i:02}-{s}',phase=phase,device='GPU',task=task,
                   model_id=i,model=MODELS[i-1],seed=seed,world=world,cap_F=f,exposure_cap=n,
                   timing_key=f'{task}-{i:02}'))
    for i,n in product([1,2,3,4],[512,1536,3072]):
        jobs.append(dict(job=f'CPU-O-{i:02}-{n}',phase='CPU',device='CPU',task='O',model_id=i,
                   model=MODELS[i-1],seed=1709,world='',cap_F='',exposure_cap='',timing_key=f'O-{i:02}-{n}',unique_train=n))
    assert len({r['job'] for r in jobs})==len(jobs)
    assert Counter(r['phase'] for r in jobs)==dict(A1=19,A2=38,A3=16,B1=18,B2=9,C1=18,C2=12,C3=12,C4=32,C5=12,C6=12,C7=16,CPU=12)
    return jobs
def save(path,rows):
    with open(path,'w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader();w.writerows(rows)
def cpu_extra():
    # Independent sampling replicates on two official train pools. Never re-fit the base condition.
    return [dict(job=f'CPUplus-{task}-{i:02}-{seed}-{n}',task=task,model_id=i,model=MODELS[i-1],
            seed=seed,unique_train=n,device='CPU') for seed,task,n,i in product(
            (8011,8017,8021,8039,8053),('O','P'),(512,1536,2560),(1,2,3,4,37,38,39,40))]
def estimate(jobs,times,minutes,margin,finished=()):
    # No stage barrier. Unmeasured keys stay pending; end-of-window gaps admit shorter jobs.
    priority={p:k for k,p in enumerate(dict.fromkeys(r['phase'] for r in jobs))}
    pending=[r for r in jobs if r['device']=='GPU' and r['job'] not in finished]
    missing={r['timing_key'] for r in pending if r['timing_key'] not in times}
    if missing:print('PENDING timings:',','.join(sorted(missing)))
    def order(r):
        a=r['phase']=='A1'
        bridge=(r['task'] in ['V','W'] and r['model_id'] in (11,13))
        vision=(r['task']=='V' and r['model_id'] in (7,8))
        small=(r['task']=='O' and r['model_id'] in (5,6,8,11,13))
        tier=(0 if bridge else 1 if vision else 2 if small else 3) if a else 0
        return (priority[r['phase']],tier,-times[r['timing_key']],r['job'])
    ready=sorted((r for r in pending if r['timing_key'] in times),key=order)
    plan=[];lanes=[0.,0.]
    for r in ready:
        k=0 if lanes[0]<=lanes[1] else 1
        start=lanes[k]; end=start+margin*times[r['timing_key']]
        if end>60*minutes:continue
        lanes[k]=end
        plan.append(dict(job=r['job'],gpu=k,start_s=round(start,3),end_s=round(end,3)))
    ids={r['job'] for r in plan}
    for phase in priority:
        subset=[r for r in pending if r['phase']==phase]
        if subset:print(phase,sum(r['job'] in ids for r in subset),'/',len(subset))
    print('reserved lane minutes',*(round(t/60,2) for t in lanes))
    return plan
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--times',type=Path);ap.add_argument('--minutes',type=float,default=450)
    ap.add_argument('--margin',type=float,default=1.25)
    ap.add_argument('--done',type=Path,help='one completed or explicitly excluded job id per line')
    ap.add_argument('--output',type=Path)
    args=ap.parse_args()
    jobs=build()
    if not args.times:
        save(P/'matrix.csv',jobs)
        save(P/'cpu-extra.csv',cpu_extra())
        save(P/'timing-template.csv',[dict(timing_key=k,seconds='') for k in sorted({r['timing_key'] for r in jobs if r['device']=='GPU'})])
        save(P/'models.csv',[dict(model_id=i,model=name,first_phase=next((r['phase'] for r in jobs if r['model_id']==i),'later')) for i,name in enumerate(MODELS,1)])
        for phase in dict.fromkeys(r['phase'] for r in jobs):
            g=[r for r in jobs if r['phase']==phase]
            print(phase,len(g),sum(r['cap_F'] or 0 for r in g))
        return
    times={}
    with args.times.open(encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            if not r['seconds'].strip():continue
            val=float(r['seconds']);key=r['timing_key']
            if key in times or not math.isfinite(val) or val<=0:raise ValueError(r)
            times[key]=val
    done=set(args.done.read_text().split()) if args.done else set()
    if not done.issubset({r['job'] for r in jobs}):raise ValueError('unknown job')
    if not (math.isfinite(args.margin) and args.margin>=1 and math.isfinite(args.minutes) and args.minutes>0):raise ValueError('time settings')
    plan=estimate(jobs,times,args.minutes,args.margin,done)
    if args.output:
        if args.output.exists():raise FileExistsError(args.output)
        if plan:save(args.output,plan)
if __name__=='__main__':main()
