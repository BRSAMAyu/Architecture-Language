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
r=Path('results')
fig,axs=plt.subplots(2,2,figsize=(14,9.5))
fig.subplots_adjust(top=.85,bottom=.105,left=.08,right=.96,wspace=.25,hspace=.52)
fig.text(.055,.944,'训练效率取决于预算，也取决于能看到多少数据',size=22)
fig.text(.056,.899,'各面板内采用相同任务和计量方式。历史面板按设计年份定位简化模型，其他三幅来自本轮服务器实验。',size=12,color='#526475')
pal=['#007B75','#BF5028','#345A99','#7F55A4','#A68B2B','#637784']
for ax,title in zip(axs.flat,['A   年代与固定预算表现  /  四任务平均','B   同一计算上限，线性混合领先多少？','C   固定样本曝光，领先还能保留吗？','D   字节预测的收益从哪来？']):
    ax.set_title(title,loc='left',pad=13,size=13)
    ax.grid(axis='y',alpha=.22);ax.set_axisbelow(True)
ax=axs[0,0]
h=pd.read_csv('../Training-History/results/observations.csv')
h=h[(h.rule=='regular')&(h.budget.isin(['32','288','864']))].copy()
assert h.groupby(['budget','model']).size().eq(20).all()
s=h.groupby(['year','supplement','model','budget']).score.mean().unstack().reset_index()
s.to_csv(r/'history_panel.csv',index=False)
for i,m in enumerate(['32','288','864']):
    for flag in [True,False]:
        g=s[s.supplement==flag]
        ax.scatter(g.year,g[m],facecolors='none' if flag else pal[i],edgecolors=pal[i],s=35,label=None if flag else m+' M',alpha=.85)
ax.set(xlim=(1950,2028),ylim=(-7,81),xticks=[1950,1965,1980,1995,2010,2026],xlabel='机制年份  ·  空心为补充项，M 为百万参考运算',ylabel='基线校正准确率（分）')
ax.legend(frameon=False,ncol=3,fontsize=9,loc='lower left')
z=pd.read_csv(r/'e14_ranks.csv').query('unit=="billion"')
v=pd.read_csv(r/'e14_exposure.csv').query('mode=="latest" and width==0')
models=['conv','lstm','rnn','att1','att4']
for ax,g,unit in [(axs[0,1],z,'训练运算上限（十亿）'),(axs[1,0],v,'曝光批数（每批 128）')]:
    for j,(ds,lab) in enumerate([('cifar8','缩小图像'),('text','下一字符')]):
        a=g[g.ds==ds].copy()
        a['gap']=a[models].min(axis=1)-a.linear
        b=a.groupby('budget').gap.agg(['mean','min','max'])
        ax.fill_between(np.arange(len(b)),b['min'],b['max'],color=pal[j],alpha=.09)
        ax.plot(np.arange(len(b)),b['mean'],marker='o',color=pal[j],lw=2,label=lab)
    ax.set_xticks(np.arange(len(b)),b.index.tolist())
    ax.axhline(0,color='#475D71',lw=.8)
    ax.set(xlabel=unit,ylabel='最佳对照损失 - 线性混合损失（bit/目标）')
    ax.legend(frameon=False,fontsize=9,ncol=2,loc='upper right' if g is z else 'lower left')
ax=axs[1,1]
a=pd.read_csv(r/'w512_components.csv').query('C==4e13 and method=="interp" and ref=="Transformer-4H"').set_index('model')
a=a.loc[['Elman-RNN','TCN','LSTM','Mamba-2','Modern-TF','Modern-MoE','MoE-2of8']]
y=np.arange(len(a));ax.invert_yaxis()
ax.barh(y,a.at_fixed_bytes,color=pal[0],height=.60,label='等曝光差异')
ax.barh(y,a.from_price,left=a.at_fixed_bytes,color=pal[1],height=.60,label='每字节成本差异')
ax.set_yticks(y,a.index,fontsize=9);ax.set_xlim(0,1.57)
for i,v in enumerate(a.net):ax.text(v+.023,i,f'{v:.3f}',va='center',fontsize=9)
ax.set_xlabel('对比四头基线节约的 bit/字节  ·  40 万亿参考运算')
ax.legend(fontsize=9,frameon=False,loc='lower right')
fig.text(.06,.021,'B、C 的实线为三个样本量的均值，阴影为最小至最大值。对照取其他五个模块的最小平均损失。D 为缩小实现，固定学习率 0.001。',size=10,color='#526475')
fig.savefig(r/'panels.png',dpi=155)
fig.savefig(r/'panels.pdf')
