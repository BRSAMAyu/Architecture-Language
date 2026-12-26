"""Usage: python analyse.py /path/to/Architecture-Language. Read only. Python 3.11+, pandas numpy pyarrow."""
from pathlib import Path
import sys, hashlib, sqlite3
import pandas as pd, numpy as np
from math import log,exp
root=Path(sys.argv[1]).resolve()
here=Path(__file__).resolve().parent
out=here/'results'
out.mkdir(exist_ok=True)
manifest=pd.read_csv(here/'inputs.tsv',sep='\t',header=None,names=['id','path','size','sha']).set_index('id')
def f(i):
    p=root/manifest.loc[i,'path']
    if not p.exists() and (root/'map.tsv').exists():p=root/str(i)
    b=p.read_bytes()
    assert hashlib.sha1(b'blob %d\0'%len(b)+b).hexdigest()==manifest.loc[i,'sha'],p
    return p
def csv(i):return pd.read_csv(f(i))
def pq(i):return pd.read_parquet(f(i))
def save(data,title):
    d=pd.DataFrame(data);d.to_csv(out/(title+'.csv'),index=False,float_format='%.11g');return d
def interp(x,y,z):
    ix=np.argsort(x);return np.interp(z,np.array(x)[ix],np.array(y)[ix],left=np.nan,right=np.nan)
def val(d,c,key='val_loss'):
    return interp(np.log(d.compute_flops),d[key],np.log(c))
def inv(d,l,key='val_loss'):
    assert (np.diff(d.sort_values('compute_flops')[key])<0).all()
    return np.exp(interp(d[key],np.log(d.compute_flops),l))
def beta(a,b,r,e):return np.log((a-e)/(b-e))/np.log(r)
# Coverage and source identity
hist=pq(980);save(hist.groupby('track').agg(n=('year','size'),first=('year','min'),last=('year','max'),metrics=('metric_value','nunique')).reset_index(),'history')
d=pq(387); raw=pq(389)
assert not raw.duplicated(['sha','line']).any()
r=d.merge(raw,on=['sha','line'],suffixes=('','_raw'),validate='1:1')
assert len(r)==len(d)
for k in ['loss','F','F6','tokens']:assert np.allclose(r[k],r[k+'_raw'],equal_nan=True)
print('C4',len(d),d.sha.nunique(),d.loss.isna().sum(),len(raw))
fr=[];tc=[]
for acc in ['F','F6']:
 for a,g in d.groupby('arm'):
    for omit in [0]+sorted(g.dim.unique()):
        z=g[g.dim!=omit].copy().sort_values(['sha','step'])
        z['twice']=np.maximum(z.loss,z.groupby('sha').loss.shift())
        for n,key in [(1,'loss'),(2,'twice')]:
            w=z.dropna(subset=[key]).sort_values(acc)
            for c in [1e16,2e16,4e16,8e16]:
                h=w[w[acc]<=c]
                if h.empty:continue
                t=h.loc[h[key].idxmin()]
                fr.append(dict(account=acc,arm=a,omit=omit,confirm=n,C=c,L=t[key],width=t['dim'],tokens=t.tokens,actual=t[acc]))
            for goal in np.arange(48,54)/10:
                h=w[w[key]<=goal]
                if h.empty:continue
                t=h.iloc[0];tc.append(dict(account=acc,arm=a,omit=omit,confirm=n,target=goal,C=t[acc],width=t['dim'],M=t.tokens,q=t[acc]/t.tokens))
fr=save(fr,'C4_frontier');tc=save(tc,'C4_target')
sel='account=="F" and omit==0 and confirm==1'
print(tc.query(sel).pivot(index='target',columns='arm',values='C'))
b=[]
for ks,g in fr.groupby(['account','arm','omit','confirm']):
    if len(g)<4 or g.actual.max()<7.2e16:continue
    a,z=g.L.iloc[[0,-1]]
    for e in [0,1.68,1.9,2.01]:
        b.append(dict(zip(['acc','arm','omit','n'],ks),E=e,low=a,high=z,beta=beta(a,z,8,e),fraction=(a-z)/(a-e),absolute=a-z))
b=save(b,'C4_scale')
print(b.query('acc=="F" and n==1 and E==1.9 and omit==0').round(5))
print(b.query('acc=="F" and n==1 and E==1.9 and omit>0').groupby('arm').beta.agg(['min','max','size']))
# Fixed windows across recipe ladders and independent ArchSpace table
ch=csv(414)
arch=csv(390).rename(columns={'loss':'val_loss','budget':'compute_flops'})
dn=csv(407)
rows=[]
for domain,d0,base in [('FineWeb',ch,'van'),('Edu',dn.query('protocol=="Edu"'),'van'),('ArchSpace',arch,'OLMo3')]:
 for ref in ([base,'deep_van','dep','k2'] if domain=='FineWeb' else [base]):
    refd=d0[d0.arm==ref]
    for arm,g in d0.groupby('arm'):
        for c in [1e18,2e18,3e18,1e19,3e19,8e19,1e20]:
            y=val(refd,c);x=val(g,c);q=inv(g,y) if (np.diff(g.sort_values('compute_flops').val_loss)<0).all() else np.nan
            rows.append(dict(domain=domain,ref=ref,arm=arm,C=c,L0=y,L=x,delta=y-x,G=c/q))
gains=save(rows,'ladders')
print(gains.query('ref in ["van","OLMo3"] and C in [1e18,1e19,1e20]').pivot(index=['domain','arm'],columns='C',values=['delta','G']).round(4).to_string())
# Re-index each task at a common validation loss, with a compute-matched control
t=csv(433);tr=[];ss=[]
for p,pd0 in dn.groupby('protocol'):
    z=pd0[pd0.arm=='van'].sort_values('compute_flops')
    for arm,d0 in pd0.groupby('arm'):
        if arm=='van':continue
        for _,r in z.iterrows():
            c=r.compute_flops
            cx=inv(d0,r.val_loss);cy=inv(d0,r.answer_nll,'answer_nll') if (np.diff(d0.sort_values('compute_flops').answer_nll)<0).all() else np.nan
            tr.append(dict(protocol=p,arm=arm,C=c,Gval=c/cx,Ganswer=c/cy,ratio=cx/cy,ans_gap_equal_val=r.answer_nll-val(d0,cx,'answer_nll'),ans_gap_equal_C=r.answer_nll-val(d0,c,'answer_nll')))
            if not np.isfinite(cx):continue
            sub=t[(t.protocol==p)&(t.arm==arm)]
            for _,u in t[(t.protocol==p)&(t.arm=='van')&(t.depth==r.depth)].iterrows():
                v=sub[sub.task==u.task]
                ss.append(dict(protocol=p,arm=arm,C=c,depth=r.depth,task=u.task,subset=u.in17,gap_equal_val=u.nll-interp(np.log(v.F),v.nll,np.log(cx)),gap_equal_C=u.nll-interp(np.log(v.F),v.nll,np.log(c))))
tr=save(tr,'transfer');ss=save(ss,'transfer_tasks')
print(tr.query('arm=="dep_grow"').dropna().round(4).to_string(index=False))
print(ss.query('arm=="dep_grow"').groupby(['protocol','depth']).gap_equal_val.agg(['mean','median',lambda x:(x>0).sum()]))
r=ss.query('arm=="dep_grow" and depth>=10')
bytask=save(r.groupby('task').gap_equal_val.agg(['mean','median','min','max',lambda x:(x>0).sum()]).reset_index().rename(columns={'<lambda_0>':'wins'}),'task_summary')
print(bytask.round(3).sort_values('mean',ascending=False).to_string(index=False))
print('trim top 5 globally',r[~r.task.isin(bytask.nlargest(5,'mean').task)].groupby(['protocol','depth']).gap_equal_val.mean().round(4))
print('17', r[r.subset==True].groupby(['protocol','depth']).gap_equal_val.mean().round(4))
print('equal val all methods',tr.query('C>2e18').groupby(['protocol','arm']).ans_gap_equal_val.agg(['mean','min','max']))
# Fresh versus repeated data. Frontier (minimum within budget) and point estimates.
loop=[]
rg=csv(398)
wd=csv(397).rename(columns={'compute_flops':'compute','val_loss':'loss'})
for typ,tab in [('data',rg),('decay',wd)]:
 for (reg,k),g in tab.groupby(['regime' if typ=='data' else 'weight_decay','loops']):
    for c in [1e18,2e18,4e18,6e18,7e18]:
        z=g[g.compute<=c]
        if z.empty:continue
        u=z.loc[z.loss.idxmin()]
        loop.append(dict(test=typ,regime=reg,K=k,C=c,linear=interp(np.log(g.compute),g.loss,np.log(c)),best=u.loss,depth=u.depth,spent=u.compute))
loop=save(loop,'recurrence')
print(loop.query('test=="data"').pivot(index=['regime','C'],columns='K',values='linear').round(4))
print(loop.query('test=="data" and C==7e18').pivot(index=['regime','C'],columns='K',values='best').round(4))
print(loop.query('test=="decay" and C==7e18').pivot(index=['regime','C'],columns='K',values='linear').round(4))
# Image-text. Exclude composites and missing top-1. Points are dependent.
cl=pq(970)
cl=cl[(cl.acc1.notna())&~cl.downstream_dataset.isin(['imagenet_robustness','vtab','vtab+'])&cl.upstream_dataset.str.startswith('LAION')].copy()
cl=cl[cl.arch.isin(['ViT-B-32','ViT-B-16','ViT-L-14'])].sort_values('samples_seen')
cl['step']=cl.groupby(['arch','downstream_dataset','upstream_dataset']).cumcount()
pair=cl[cl.step.isin([0,2])].pivot(index=['arch','downstream_dataset','upstream_dataset'],columns='step',values=['acc1','compute_train_flops'])
assert pair.notna().all().all()
v=pd.DataFrame(dict(gain=pair.acc1[2]-pair.acc1[0],ratio=pair.compute_train_flops[2]/pair.compute_train_flops[0],lo=pair.acc1[0],hi=pair.acc1[2]))
v['per_doubling']=v.gain/np.log2(v.ratio)
v=save(v.reset_index(),'openclip')
print(v.groupby(['arch','upstream_dataset']).agg({'gain':['mean','median'],'ratio':'mean','per_doubling':'mean'}).round(4))
for a,l in v.groupby('arch'):
    mat=l.pivot(index='downstream_dataset',columns='upstream_dataset',values='per_doubling')
    print(a,len(mat),(mat['LAION-2B']>mat['LAION-80M']).sum(),((mat['LAION-2B']>mat['LAION-400M'])&(mat['LAION-400M']>mat['LAION-80M'])).sum())
print(v.query('downstream_dataset=="imagenet1k"').round(5))
# Context and scale. Original digitisation in paper; compare in log2 PPL (bits).
d=csv(546)
print(d.method.unique())
tt=[]
for (corp,ctx,m),g in d.groupby(['corpus','ctx_K','method']):
    for c in [1.2e19,3e19,6e19,1.2e20]:
        tt.append(dict(corpus=corp,ctx=ctx,m=m,C=c,loss=interp(np.log(g.training_FLOPs_est),np.log2(g.ppl_est),np.log(c))))
tt=pd.DataFrame(tt).pivot(index=['corpus','ctx','C'],columns='m',values='loss').reset_index()
for m in ['TTT-Linear','Mamba','TTT-MLP']:tt[m+'_gain']=tt.TF-tt[m]
save(tt,'ttt');print(tt[tt.C.isin([1.2e19,1.2e20])].round(4).to_string(index=False))
# Disentangle a continuing absolute advantage from growth of that advantage.
def split(a,b,x,y,r,e):
    # old: a->b new: x->y. Counterfactual carries over initial absolute gap.
    delta=a-x
    p=beta(a,b,r,e);q=beta(x,y,r,e);s=beta(x,b-delta,r,e)
    return dict(base0=a,base1=b,new0=x,new1=y,delta0=delta,delta1=b-y,E=e,beta_base=p,beta_new=q,beta_fixed_gap=s,share=(s-p)/(q-p) if abs(q-p)>1e-10 else np.nan)
dec=[]
for base,arm in [('lstm','modern'),('lstm','retro'),('retro','modern')]:
    t0=fr.query(sel).pivot(index='C',columns='arm',values='L')
    for e in [0,1.68,1.9,2.01]:
        dec.append(dict(domain='C4',ref=base,arm=arm,**split(*t0[base].iloc[[0,-1]],*t0[arm].iloc[[0,-1]],8,e)))
for (domain,ref,arm),g in gains.query('C in [1e18,1e20]').groupby(['domain','ref','arm']):
    if arm==ref or g.L.isna().any() or g.L0.isna().any():continue
    for e in [0,1.5,1.9,2.1]:
        dec.append(dict(domain=domain,ref=ref,arm=arm,**split(*g.L0,*g.L,100,e)))
dec=save(dec,'gap_counterfactual')
print(dec.query("E==1.9 and (domain=='C4' or (ref=='van' and arm in ['k1_glr','dep_grow','van_grow','k2_grow','dep']))").round(5).to_string(index=False))
# Conditional out-of-range checks. Only low-budget candidate & baseline to learn offsets.
checks=[]
main=['k1_glr','k2','k2_grow','dep','dep_grow','deep_van','deep_van_grow']
for dom,src,ref,arms in [('FineWeb',ch,'van',main),('Edu',dn.query('protocol=="Edu"'),'van',['dep_grow']),('ArchSpace',arch,'OLMo3',['Qwen3.5'])]:
    old=src[src.arm==ref].sort_values('compute_flops')
    for arm in arms:
        new=src[src.arm==arm].sort_values('compute_flops')
        cut=1e19
        small=old[old.compute_flops<=cut]
        t0=new[new.compute_flops<=cut].copy()
        t0['D']=val(small,t0.compute_flops)-t0.val_loss
        t0=t0.dropna(subset=['D'])
        assert len(t0)>=2
        dif=t0.D.mean()
        # Predict loss at larger *candidate* sizes using the observed reference curve
        for _,row in new[new.compute_flops>cut].iterrows():
            c=row.compute_flops;y=row.val_loss
            z=val(old,c)
            if not np.isfinite(z):continue
            slope,inter=np.polyfit(np.log(t0.compute_flops/cut),t0.D,1)
            checks.append(dict(domain=dom,arm=arm,n=len(t0),C=c,measured_gap=z-y,constant=dif,trend=inter+slope*log(c/cut),last=t0.D.iloc[-1],err_constant=abs(z-y-dif),err_trend=abs(z-y-inter-slope*log(c/cut)),err_last=abs(z-y-t0.D.iloc[-1]),err_none=abs(z-y)))
ck=save(checks,'gap_forecast')
print(ck.groupby(['domain','arm'])[['err_constant','err_trend','err_last','err_none']].mean().round(5))
print(ck.groupby('domain')[['err_constant','err_trend','err_last','err_none']].agg(['mean','size']).to_string())
# Aggregate external setup and test source controlled transfer of task differences
mat=r.groupby(['task','protocol']).gap_equal_val.mean().unstack()
print('task agreement',mat.corr('spearman').iloc[0,1],(mat.prod(axis=1)>0).sum(),bytask.nlargest(5,'mean')['mean'].sum()/bytask['mean'].sum(),r.gap_equal_val.mean(),(r.gap_equal_val>0).sum())
print('task split',mat.drop(index=mat.FineWeb.nlargest(5).index).Edu.mean(),mat.drop(index=mat.Edu.nlargest(5).index).FineWeb.mean())
save(mat.reset_index(),'task_by_corpus')
# Joint panel, ties and pretraining cost proxies
panel=csv(1298)
print('frontier',len(panel),panel.F.nunique(),panel.groupby('F').size().max())
same=[]
for c,t0 in panel.groupby('F'):
    if len(t0)<2:continue
    same.append(dict(F=c,n=len(t0),science_range=t0.science.max()-t0.science.min(),math_range=t0.math.max()-t0.math.min()))
print(save(same,'frontier_ties').round(4))
# Check the effect of simultaneous read demands
rs=[]
for ver,i,loc in [(29,1267,0),(30,1273,7),(32,1279,3)]:
    g=csv(i)
    print(ver,len(g))
    if ver==29:continue
    x=g[g.kind.str.startswith('att')].copy()
    x['local']=(x.i==loc)|(x.j==loc)
    x['expense']=x.firstF.where(x.hit==1,x.mm*256) # first successful reading, not confirmation
    z=x.groupby(['local','kind']).agg(n=('hit','size'),hit=('hit','sum'),avg_first_capped=('expense','mean')).reset_index();z['version']=ver
    rs.append(z)
print(save(pd.concat(rs),'local_read'))
# Shard coverage: inventories can overlap. Distinct by run, step, metric content reference.
snap=[];names=[];seen=set()
for i in manifest.index[manifest.path.str.endswith('.sqlite')]:
    with sqlite3.connect(f(i).as_uri()+'?mode=ro&immutable=1',uri=True) as db:
        assert db.execute('pragma quick_check').fetchone()==('ok',)
        allr=db.execute('select run_id,status from run').fetchall()
        z=db.execute('select e.run_id,e.step,e.metrics,s.actual_f from evaluation e left join snapshot s using(run_id,step)').fetchall()
        seen.update(z);names.extend(k for k,s in allr if s=='sealed')
        snap.append(dict(id=i,shard=manifest.loc[i,'path'],runs=len(allr),sealed=sum(s=='sealed' for k,s in allr),events=len(z),matched=sum(row[-1]!=None for row in z)))
print('sqlite',len(snap),len(set(names)),len(seen),save(snap,'shards')[['runs','sealed','events','matched']].sum().to_dict())
# Robustness. Match in log loss and relative NLL. Transfer low-budget task profile to high budgets.
rob=[]
for p,pd0 in dn.groupby('protocol'):
    z=pd0[pd0.arm=='van'].sort_values('compute_flops')
    d0=pd0[pd0.arm=='dep_grow']
    for _,u in z[z.depth>=10].iterrows():
        xlog=interp(np.log(d0.val_loss),np.log(d0.compute_flops),np.log(u.val_loss))
        for _,a in t[(t.protocol==p)&(t.arm=='van')&(t.depth==u.depth)].iterrows():
            g=t[(t.protocol==p)&(t.arm=='dep_grow')&(t.task==a.task)]
            q=r.loc[(r.protocol==p)&(r.depth==u.depth)&(r.task==a.task),'gap_equal_val'].item()
            rob.append(dict(protocol=p,task=a.task,depth=u.depth,gap=q,relative=q/a.nll,alt=a.nll-np.exp(interp(np.log(g.F),np.log(g.nll),xlog)),nll=a.nll))
rob=save(rob,'transfer_robust')
scores=[]
for key in ['gap','relative','alt','nll']:
 for pa,pb in [('FineWeb','Edu'),('Edu','FineWeb')]:
    for early,late in [(20,10),(14,16),(12,18)]:
        aa=rob[(rob.depth<=early)&(rob.protocol==pa)].groupby('task')[key].mean()
        bb=rob[(rob.depth>=late)&(rob.protocol==pb)].groupby('task')[key].mean()
        scores.append(dict(metric=key,train=pa,test=pb,through=early,after_incl=late,spearman=aa.corr(bb,'spearman'),agree=(aa*bb>0).sum(),mae=(aa-bb).abs().mean(),flat=(aa.mean()-bb).abs().mean(),zero=bb.abs().mean(),remove_top5=bb.drop(aa.nlargest(5).index).mean()))
print(save(scores,'task_forecast').round(4).to_string(index=False))
# Same-loss elasticity, with a different local decomposition window.
win=[]
for acc in ['F','F6']:
 for order in [1,2]:
    h=tc[(tc.account==acc)&(tc.omit==0)&(tc.confirm==order)]
    for ref,m in [('lstm','modern'),('lstm','retro'),('retro','modern')]:
        q=h[h.arm==ref].merge(h[h.arm==m],on='target',suffixes=('0','1')).sort_values('target',ascending=False)
        for a,b in [(5.3,4.8),(5.3,5.0),(5.0,4.8),(5.2,4.9)]:
            u,v=[q[q.target==w].iloc[0] for w in [a,b]]
            old=v.C0/u.C0;new=v.C1/u.C1
            win.append(dict(account=acc,order=order,ref=ref,arm=m,lo=a,hi=b,old_ratio=old,new_ratio=new,k=1-log(new)/log(old),price_change=(v.q0/v.q1)/(u.q0/u.q1),exposure_change=(v.M0/v.M1)/(u.M0/u.M1)))
print(save(win,'target_elasticity').query('ref=="lstm" and arm=="modern"').round(4).to_string(index=False))
# Programmed accounting alternative. F6 is a proxy only, in particular at long contexts.
xl=csv(437);xl=xl[xl.main&xl.complete&xl.loss.notna()]
xx=[]
for (ctx,a),g in xl.groupby(['context','arm']):
    for c in [8e18,1e19,1.5e19,1.9e19,3e19,6e19]:
        h=g[g.F6<=c]
        if h.empty or c>g.F6.max():continue
        w=h.loc[h.loss.idxmin()];xx.append(dict(ctx=ctx,arm=a,cap=c,n=len(h),spent=w.F6,loss=w.loss,tokens=w.tokens,params=w.params))
print(save(xx,'xLSTM_proxy').pivot(index=['ctx','cap'],columns='arm',values=['loss','n']).round(4))
# Date coverage. Unknown dates excluded.
ledger=csv(1114);year=pd.to_numeric(ledger['Publication date'].str[:4],errors='coerce')
report=[]
for low,high in [(1950,1979),(1980,1999),(2000,2009),(2010,2019),(2020,2026)]:
    x=ledger[year.between(low,high)];report.append(dict(start=low,end=high,n=len(x),cost=(x['Training compute (FLOP)']>0).sum()))
print(save(report,'dates'))
print('gates',csv(1311).query('closed==1')[['n','hits']].sum())
print('classic',pq(959).groupby('source_paper').size().to_dict())
