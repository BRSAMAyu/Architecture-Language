from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import numpy as np,pandas as pd
p=Path('/System/Library/Fonts/STHeiti Light.ttc')
font=FontProperties(fname=p).get_name() if p.exists() else 'Noto Sans CJK SC'
ink='#173149'; teal='#007d73';rust='#ba5127';blue='#475cb5';gray='#607384'
plt.rcParams.update({'font.family':font,'font.size':11,'text.color':ink,'axes.labelcolor':gray,'xtick.color':gray,'ytick.color':gray,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#c9d4e1','axes.unicode_minus':False,'legend.frameon':False,'axes.titlepad':15})
def panels():
 fig,axs=plt.subplots(1,2,figsize=(12.4,4.5))
 fig.subplots_adjust(left=.07,right=.96,wspace=.27,bottom=.16,top=.82)
 for x in axs:x.grid(axis='y',color='#e1e9f1');x.set_axisbelow(True);x.tick_params(length=0,pad=6)
 return axs
def finish(name):
 plt.savefig('figures/'+name+'.png',dpi=168,bbox_inches='tight',pad_inches=.22);plt.close()
def csv(s):return pd.read_csv('results/'+s+'.csv',dtype={'budget':float})
a,b=panels()
p=csv('recipe_pairs').query('usable').sort_values(['budget','depth','gap']).reset_index(drop=True)
for i,(c,g) in enumerate(p.groupby('budget')):
 a.scatter(g.index,g.gap,color=[blue,teal][i%2],s=9,alpha=.68)
 a.text(np.mean(g.index),.138,['1','3','10','30','100'][i],ha='center')
a.axhline(0,color=ink,lw=1);a.set_ylim(-.006,.15);a.set_xticks([]);a.set_ylabel('OLMo3 损失 - Qwen3.5 损失');a.set_xlabel('按训练预算分组（10^18 FLOPs），组内按层数排列')
a.set_title('同一配方下，457 对的损失差均为正',loc='left')
x=csv('finite_ratios').query('loss>2.85')
z=x.groupby('K').ratio.agg(['min','median','max'])
b.fill_between(range(7),z['min'],z['max'],color=teal,alpha=.12,label='六个目标的范围')
b.plot(range(7),z['median'],'o-',color=teal,lw=2.4,label='六个目标的中位数')
b.set_xticks(range(7),z.index);b.set_ylim(1.15,1.45);b.set_ylabel('OLMo3 / Qwen3.5 达标计算量');b.set_xlabel('每个训练预算内随机尝试的配置数 K');b.legend(loc='lower left',ncol=2,fontsize=10)
b.set_title('允许更多次选择，估计优势略有缩小',loc='left')
finish('recipe')
a,b=panels()
d=csv('domain')
for i,(t,label) in enumerate([('Pile','文本 · The Pile'),('DNA','DNA · 核苷酸')]):
 g=d[d.domain==t];gains=g.TF_gain_bits
 a.bar(np.arange(4)+(i-.5)*.33,gains,width=.32,color=[teal,rust][i],label=label)
a.axhline(0,color=ink,lw=1);a.set_xticks(range(4),['8','20','40','80']);a.set_xlabel('训练预算（10^18 FLOPs）');a.set_ylabel('Transformer 相对 Hyena 的收益（bit / 符号）')
a.set_title('同一对范式，四档预算的胜负都反转',loc='left');a.legend()
e=csv('stress')
for i,(t,label,c) in enumerate([('scratch','从头训练',blue),('alternative_TF','允许分阶段训练',teal),('grid','原始离散规模',rust)]):
 g=e[e.data==t];b.bar(np.arange(3)+(i-1)*.23,g.skill*100,width=.22,color=c,label=label)
b.axhline(0,color=ink,lw=1)
b.set_xticks(range(3),['逐层秩密度','注意力开销','合并秩密度'])
b.set_ylabel('相对等效预测的均方误差下降（%）');b.set_ylim(-5,32)
b.legend(fontsize=9.5,ncol=2,loc='upper left');b.set_title('同一预测指标，换训练日程后解释力改变',loc='left')
finish('stress')
a,b=panels()
u=csv('task_transfer').query('gap_pp==0')
for i,(key,label,col) in enumerate([('all','所有可比对',teal),('top10','高分区内部',rust)]):
 g=u[u.subset==key].groupby('model').accuracy.mean().reindex(['counts','skip','depth','paths','positions'])
 a.bar(np.arange(5)+(i-.5)*.34,g.values*100,width=.33,color=col,label=label)
a.set_ylim(40,95);a.axhline(50,color=ink,ls='--',lw=1);a.set_xticks(range(5),['算子数','直连','路径深度','路径七项','全部位置'])
a.legend(ncol=2,fontsize=10);a.set_ylabel('两两排序正确率（%）');a.set_title('同时留出新任务和新算子组合',loc='left')
d=csv('task_bound');b.plot(range(5),d.unanimous*100,'o-',color=blue,lw=2.4)
for i,v in enumerate(d.unanimous):b.text(i,v*100+1.4,f'{v:.1%}',ha='center',size=10)
b.set_xticks(range(5),['0','0.25','0.5','1','2']);b.set_ylim(65,105);b.set_xlabel('三个任务各自的最低分差（百分点）');b.set_ylabel('三个任务排序一致的比例（%）');b.set_title('分差越大，同类任务中的排序越稳定',loc='left')
finish('vision')
