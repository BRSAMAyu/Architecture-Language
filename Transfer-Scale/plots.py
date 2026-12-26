import pandas as pd,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from pathlib import Path
Path('figures').mkdir(exist_ok=True)
plt.rcParams.update({'font.sans-serif':['PingFang SC','Heiti TC','Arial Unicode MS','Noto Sans CJK SC','DejaVu Sans'],'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'text.color':'#183447','xtick.color':'#344c64','ytick.color':'#344c64','font.size':11})
def save(f,name):
 f.savefig('figures/'+name+'.png',dpi=158,bbox_inches='tight');plt.close(f)
g='#017568';n='#254b70';r='#b54a32'
a=pd.read_csv('results/heldsize.csv')
f,ax=plt.subplots(1,2,figsize=(11,3.9),layout='constrained')
for col,label,color in [('loss_err','固定算力预测损失',g),('inverse_err','固定损失反推算力',r)]:
 y=np.sort(a[col])*100
 ax[0].step(y,np.arange(1,len(y)+1)/len(y),label=label,lw=2.3,color=color)
ax[0].axvline(1,ls='--',color=n)
ax[0].set(xscale='log',xlabel='相对误差阈值（%）',xlim=(.01,250),ylim=(0,1.05));ax[0].yaxis.set_major_formatter(PercentFormatter(1))
ax[0].legend(frameon=False,loc='lower right',fontsize=10)
ax[0].set_title('A   275 个留出观测的达标率',loc='left',pad=12)
t=pd.read_csv('results/scores.csv')
for i,(k,txt,c) in enumerate([('study','留整篇论文',g),('family','另排除重合家族',r)]):
 y=t[t.split==k].geometric_error*100
 ax[1].barh(np.arange(5)+.18*(2*i-1),y,height=.3,label=txt,color=c)
 for j,val in enumerate(y):ax[1].text(val+3,j+.18*(2*i-1),f'{val:.1f}%',va='center',fontsize=9)
ax[1].set(yticks=range(5),yticklabels=['等效基线','读取自由度','注意力开销','二者结合','六项特征'],xlim=(0,332),xlabel='几何平均倍率误差（%）')
ax[1].invert_yaxis();ax[1].legend(frameon=False,loc='upper right',fontsize=10)
ax[1].set_title('B   跨范式预测的迁移误差',loc='left',pad=12)
for h in ax:h.grid(axis='x',alpha=.15);h.tick_params(length=0)
save(f,'error')
f,ax=plt.subplots(1,2,figsize=(11,4.2),layout='constrained',width_ratios=(1,1.35))
s=pd.read_csv('results/shape_transfer.csv')
v=s.groupby(['A','B'])[['token_term','flop_term','measured']].mean()
y=np.arange(len(v))
for offset,color,col,txt in [(-.16,g,'token_term','达标所需 token 数'),(.16,r,'flop_term','每 token 计算')]:
 ax[0].barh(y+offset,v[col]/np.log(2),height=.3,color=color,label=txt)
ax[0].scatter(v.measured/np.log(2),y,color='#142c47',zorder=5,label='合计')
ax[0].set(yticks=y,yticklabels=[' / '.join(k) for k in v.index],xlim=(-2.8,2.8),ylim=(7,-1),xlabel='log₂（B / A），正值表示 A 更省')
ax[0].legend(loc='upper center',bbox_to_anchor=(.48,-.18),ncol=3,fontsize=8.7,frameon=False)
ax[0].set_title('A   规模改变会同时影响两个成本项',loc='left',pad=12)
ax[0].axvline(0,color=n,lw=.7)
t=pd.read_csv('results/contrasts.csv').sort_values(['paper','mid']).reset_index()
for p,c in zip(['ArchSpace','Griffin','MAD','TTT'],[n,'#9e6f0b',r,g]):
 v=t[t.paper==p]
 ax[1].vlines(v.index,v.lower/np.log(2),v.upper/np.log(2),color=c,alpha=.55,lw=1.8)
 ax[1].scatter(v.index,v.mid/np.log(2),color=c,s=13,label=p)
ax[1].axhline(0,color=n,lw=.85)
ax[1].set(ylabel='log₂（B / A）',xlabel='按研究及倍率排列的 63 组比较')
ax[1].legend(loc='upper center',bbox_to_anchor=(.48,-.18),frameon=False,ncol=4,fontsize=9)
ax[1].set_title('B   插值点和单调性允许的范围',loc='left',pad=12)
for h in ax:h.tick_params(length=0);h.grid(axis='x',alpha=.12)
save(f,'trade')
