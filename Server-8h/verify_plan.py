"""Verify the offline plan without requesting a GPU or any training data."""
import contextlib,csv,io,itertools,random
from schedule import build,estimate,P,cpu_extra
def calc(*args):
    with contextlib.redirect_stdout(io.StringIO()):return estimate(*args)
jobs=build()
gpu=[q for q in jobs if q['device']=='GPU']
keys={r['timing_key'] for r in gpu}
assert len(jobs)==226 and len(gpu)==214
assert {v['timing_key'] for v in csv.DictReader((P/'timing-template.csv').open())}==keys
assert len(list(csv.DictReader((P/'matrix.csv').open())))==len(jobs)
assert len({q["job"] for q in cpu_extra()})==240
assert not calc(jobs,{},450,1.25)
for t,n in [(180,214),(300,144),(380,112),(400,108),(500,86),(600,72)]:
    times=dict.fromkeys(keys,t)
    assert len(calc(jobs,times,450,1.25))==n
R=random.Random(902)
for _ in range(100):
    timing={k:R.uniform(10,800) for k in sorted(keys)}
    done={v['job'] for v in gpu if R.random()<.2}
    out=calc(jobs,timing,450,1.25,done)
    ids={v['job'] for v in out}
    assert len(ids)==len(out) and not (ids&done)
    for dev in (0,1):
        seq=sorted([v for v in out if v['gpu']==dev],key=lambda v:v['start_s'])
        assert all(a['end_s']<=b['start_s'] for a,b in zip(seq,seq[1:]))
        assert all(v['end_s']<=450*60 for v in seq)
        assert all(a['end_s']==b['start_s'] for a,b in zip(seq,seq[1:]))
    assert all(q['job'] not in done for q in out)
mixed=calc(jobs,{'W-11':130,'W-13':5},1,1)
assert mixed and all('-13-' in j['job'] for j in mixed)
print('OK: 226 jobs + 240 CPU reserve, 6 speed scenarios, 100 continuous dispatch simulations')
