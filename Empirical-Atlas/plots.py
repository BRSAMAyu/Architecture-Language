import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from pathlib import Path
import numpy as np,pandas as pd
p=Path('/System/Library/Fonts/STHeiti Light.ttc')
font=FontProperties(fname=p).get_name() if p.exists() else 'Noto Sans CJK SC'
ink='#192e45'; teal='#007e78'; gold='#c86421';blue='#4163a7';gray='#687788'
plt.rcParams.update({'font.family':font,'font.size':11,'text.color':ink,'axes.labelcolor':gray,'xtick.color':gray,'ytick.color':gray,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#dbe2ea','axes.unicode_minus':False,'legend.frameon':False,'axes.titlepad':16})
def pair():
 fig,ax=plt.subplots(1,2,figsize=(12,4.35))
 fig.subplots_adjust(left=.055,right=.965,wspace=.24,bottom=.17,top=.82)
 for x in ax:x.grid(axis='y',color='#e6ebf0');x.set_axisbelow(True);x.tick_params(length=0,pad=7)
 return ax
def done(n):
 plt.savefig('figures/'+n+'.png',dpi=180,bbox_inches='tight',pad_inches=.24);plt.close()
def csv(s):return pd.read_csv('analysis/'+s+'.csv')
a,b=pair()
d=csv('nds_summary').tail(4)
a.set_title('配对后，残差连接的收益随深度增加',loc='left')
a.bar(d.group,d.med_pp,color=teal,width=.55)
a.errorbar(d.group,d.med_pp,yerr=[d.med_pp-d.lo,d.hi-d.med_pp],fmt='none',ecolor=ink,capsize=4)
for i,k in enumerate(d.itertuples()):a.text(i,k.hi+.28,'%.2f'%k.med_pp,ha='center')
a.set_ylim(0,14);a.set_xlabel('三个阶段的总块数');a.set_ylabel('测试误差下降中位数（百分点）')
d=csv('search_budget').query('error_target==8')
for k,c in [(4,gray),(12,blue),(8,teal)]:
 g=d[d.bins_per_doubling==k]
 b.plot(range(6),g.ratio,'o-',label=f'每倍 {k} 档',lw=2.8 if k==8 else 1.1,color=c)
b.axhline(1,ls='--',lw=1,color=gray);b.set_xticks(range(6),g.K)
b.set_xlabel('每个算力档随机抽取的候选数'); b.set_ylabel('普通网络 / 残差网络的前向算力')
b.set_title('误差达到 8% 的机会过半，所需算力差异',loc='left');b.legend()
done('residual')
a,b=pair()
tasks=['cifar10','cifar100','ImageNet16-120']
names=['CIFAR-10','CIFAR-100','ImageNet16-120']
q=csv('nb_swap_summary').query('op_direct=="s" and op_else=="b"')
a.set_title('同一组操作，只把直连与 3×3 卷积换位',loc='left')
for i,t in enumerate(tasks):
 g=q[q.task==t].sort_values('position')
 a.bar(np.arange(5)+(i-1)*.24,g.median_pp,width=.235,label=names[i],color=[blue,teal,gold][i])
a.set_xticks(range(5),['0→1','0→2','1→2','1→3','2→3']);a.set_xlabel('卷积换到哪条边（直连放在 0→3）');a.set_ylim(0,4);a.legend(fontsize=10);a.set_ylabel('准确率增益中位数（百分点）')
d=csv('nb_holdout_scores');e=csv('nb_ablation')
b.set_title('留出整组未见过的操作组合',loc='left')
for t,n,c in zip(tasks,names,[blue,teal,gold]):
 y=d[d.task==t].set_index('model').MAE_pp
 z=e[e.task==t].set_index('extra').MAE_pp
 b.plot(range(5),[y['counts'],z.direct,z.depth,y.paths,y.positions],'-o',label=n,color=c,lw=2)
b.set_ylim(0,3);b.set_xticks(range(5),['计数','直连标记','路径深度','路径七项','完整位置']);b.set_ylabel('预测平均绝对误差（百分点）');b.set_xlabel('各列分别在算力、参数和计数基础上加入特征');b.legend(fontsize=9,ncol=3,loc='upper center',handlelength=1,columnspacing=.9)
done('paths')
a,b=pair()
d=pd.read_csv('data/ttt_curves.csv').query('ctx_K==32')
for t,col in zip(['TF','TF-ft','Mamba','TTT-Linear','TTT-MLP'],[gray,blue,'#9c72ab',teal,gold]):
 g=d[d.method==t]; a.plot(g.training_FLOPs_est/1e19,g.ppl_est,'-o',label=t,color=col,ms=5)
a.set_xscale('log');a.set_yscale('log');a.axhline(10,ls='--',lw=1,color=gray);a.set_xticks([.2,1,5,20,70],['0.2','1','5','20','70']);a.set_yticks([8,10,12,15,19],['8','10','12','15','19']);a.minorticks_off()
a.set_ylabel('困惑度（越低越好）');a.set_xlabel('训练算力（10^19 FLOPs）');a.legend(fontsize=9)
a.set_title('Books 32K，点为论文图中的训练结果',loc='left')
d=csv('strong_baseline').query('corpus=="Books" and target_ppl==10 and interp=="log"')
for t,col,n in [('TF',gray,'从头训练'),('best_TF',teal,'两种日程取优')]:b.plot(range(6),d[t]/d['TTT-Linear'],'o-',color=col,label=n,lw=2.4)
b.set_xticks(range(6),d.ctx_K.astype(str)+'K');b.axhline(1,ls='--',lw=1,color=gray);b.set_ylabel('Transformer / TTT-Linear 的训练算力');b.set_ylim(.55,4.8);b.set_xlabel('上下文长度');b.legend()
b.set_title('达到困惑度 10，基线日程改变估算优势',loc='left')
done('ttt')
