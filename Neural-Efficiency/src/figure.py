from pathlib import Path
import pandas as pd,numpy as np
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt, font_manager
font=Path('/System/Library/Fonts/Hiragino Sans GB.ttc')
if font.exists():
    font_manager.fontManager.addfont(font)
    mpl.rcParams['font.family']=font_manager.FontProperties(fname=font).get_name()
mpl.rcParams.update({'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#A4ADBA','font.size':11,'text.color':'#182A3C','axes.labelcolor':'#182A3C','xtick.color':'#415364','ytick.color':'#415364'})
p=Path('results')
u=pd.read_csv('data/nds_index.csv.gz')
a=np.load('data/nds100.npz')['error_pct']
pairs=pd.read_csv(p/'nds_pairs.csv.gz')
v=pd.read_csv(p/'atg_cifar.csv')
fig,axs=plt.subplots(2,2,figsize=(14,9))
fig.subplots_adjust(top=.84,left=.074,right=.96,bottom=.13,hspace=.48,wspace=.24)
fig.text(.057,.942,'同一条残差通路，能省多少训练算力？',size=23)
fig.text(.058,.898,'CIFAR-10  ·  NDS 公开训练记录与 4090 实测  /  正值表示残差网络更好  /  各来源按各自的训练协议统计',size=12,color='#526475')
cols=['#3564AC','#C45429','#028479']
for ax,title in zip(axs.flat,['A    估算训练运算量与测试错误率','B    同为九块网络，收益方向随实验协议变化','C    目标越难，达标成本倍率也会改变','D    预测未见宽度和深度组合的算力倍率']):
    ax.set_title(title,loc='left',pad=14,fontsize=13)
    ax.grid(axis='y',alpha=.23);ax.set_axisbelow(True)
ax=axs[0,0]
for i,name in enumerate(['Vanilla','ResNet']):
    rows=u[u.job.isin(pairs['job_'+['p','r'][i]])]
    for k in [4,16,48,100]:
        ax.scatter(rows.F_epoch_proxy*k,a[rows.row,k-1],s=4,color=cols[i],alpha=.035,rasterized=True)
    ax.scatter([],[],s=18,color=cols[i],label='NDS '+name)
    h=v[(v.lr==.001)&(v.model_id==7+i)].groupby('actual_f').err.mean()
    h=h[h.index>=1e13];ax.plot(h.index,h,color=cols[i],marker=['o','^'][i],markersize=3.5,linestyle='--',label='ATG '+['Plain20','ResNet20'][i])
ax.set_xscale('log');ax.set_xlabel('估算训练运算量（对数轴）');ax.set_ylabel('测试错误率（%）');ax.legend(fontsize=9,ncol=2,frameon=False,loc='upper left')
ax=axs[0,1]
b=pairs[pairs.blocks_p==9];k=pd.read_csv(p/'atg_residual_pairs.csv')
ix=u.set_index('job').row
diff=a[ix.loc[b.job_p]]-a[ix.loc[b.job_r]]
x=np.arange(1,49); y=diff[:,:48]
ax.fill_between(x,*np.quantile(y,[.25,.75],axis=0),color=cols[2],alpha=.14)
ax.plot(x,np.median(y,0),color=cols[2],lw=2,label='NDS 103 对 · 中位数与四分位区间')
for t,h in k[(k.lr==.001)&(k.exposure>=45000)].groupby('seed'):
    ax.plot(h.exposure/45000,h.gap,color=cols[1],lw=1,marker='o',ms=3,alpha=.75,label='ATG 3 对 · 固定学习率' if t==1709 else None)
ax.axhline(0,color='#6B7785',lw=.9);ax.set_xlabel('等效训练轮次');ax.set_ylabel('普通网络错误率 - 残差网络错误率（百分点）');ax.legend(fontsize=9,frameon=False)
ax=axs[1,0]
for i,k in enumerate([30,20,10]):
    c=f'factor_{k}';bins=[0,6,9,12,15,19,24,30,39,56]
    grp=pairs.groupby(pd.cut(pairs.blocks_p,bins),observed=True)
    z=grp[c].median();x=grp.blocks_p.mean()
    ax.plot(x,z,color=cols[i],marker='o',ms=5,label=f'错误率 ≤ {k}%  ·  共同达标 {pairs[c].count()} 对')
ax.axhline(1,lw=.8,color='#576675');ax.legend(frameon=False,fontsize=9);ax.set_xlabel('网络块数（按区间汇总）');ax.set_ylabel('普通 / 残差达标成本中位数（倍）')
ax=axs[1,1]
s=pd.read_csv(p/'forecast.csv');s=s[(s.rule=='joint')&(s.target==20)].iloc[:4]
for i,row in enumerate(s.itertuples()):
    ax.barh(i,row.median_factor-1,left=1,height=.5,color=cols[0] if i<2 else cols[2])
    ax.text(row.median_factor+.015,i,f'{row.median_factor:.3f}×',va='center')
ax.set_yticks(range(4),['常数','规模与成本','总深度','分段深宽']);ax.set_xlim(1,1.85);ax.invert_yaxis();ax.set_xlabel('倍率误差中位数  ·  1 为完全准确')
fig.text(.055,.038,'图 A 的两个来源使用不同成本估计，不能直接归因于架构。图 C 只列同时达标者，目标越难，删失越多。图 D 使用 20% 错误率目标。',size=10,color='#526475')
fig.savefig(p/'cifar.png',dpi=160)
fig.savefig('/tmp/e01view.png',dpi=64)
