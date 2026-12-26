import numpy as np,pandas as pd,matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt, font_manager as fm
from matplotlib.lines import Line2D
from pathlib import Path
F=Path('figures');R=Path('results')
font=Path('/System/Library/Fonts/Hiragino Sans GB.ttc')
if font.exists():fm.fontManager.addfont(font);mpl.rcParams['font.family']=fm.FontProperties(fname=font).get_name()
navy='#132c48';teal='#067c6b';gold='#bf6810';blue='#21598a';gray='#51677b'
mpl.rcParams.update({'text.color':navy,'axes.labelcolor':navy,'xtick.color':gray,'ytick.color':gray,'axes.edgecolor':'#a2b3c3','svg.fonttype':'none','pdf.fonttype':42,'font.size':10,'axes.unicode_minus':False})
d=pd.read_csv(R/'gpqa_all.csv');d=d[d.valid_cost];z=pd.read_csv(R/'protocol_drift.csv').sort_values('2412.19437')
fig=plt.figure(figsize=(13.6,6.9));ax=fig.add_axes([.067,.235,.485,.515]);b=fig.add_axes([.695,.235,.272,.515])
fig.text(.04,.928,'大模型的训练成本与评测表现',size=22,weight='bold')
fig.text(.04,.872,'2024—2026  ·  总参数至少 30B   /   每个点代表一项已发布结果，训练成本含估算，推理预算未统一',size=11,color=gray)
fig.add_artist(Line2D([.04,.966],[.843,.843],transform=fig.transFigure,c=gold,lw=1.5))
fig.text(.041,.783,'A    GPQA Diamond  ·  44 个模型组，51 个版本',size=13,weight='bold')
fig.text(.60,.783,'B    换一套评测，模型间的差距会变吗？',size=13,weight='bold')
colors=[blue,teal,gold]
ax.set_xscale('log');ax.set_xlim(4.4e23,9e26);ax.set_ylim(21,103);ax.set_yticks([25,40,55,70,85,100]);ax.set_ylabel('平均得分（%）');ax.set_xlabel('目录训练计算量（FLOPs，对数轴）')
ax.set_xticks([1e24,1e25,1e26],[r'$10^{24}$',r'$10^{25}$',r'$10^{26}$'])
for frame in (ax,b):
 frame.set_axisbelow(True);frame.spines[['top','right']].set_visible(False);frame.grid(True,color='#e1e8ee',lw=.8);frame.tick_params(length=2)
for k,v in d.groupby('model'):
 if len(v)>1:ax.plot([v.F.min()]*2,[100*v.mean_score.min(),100*v.mean_score.max()],lw=1.3,c='#8596a5',zorder=1)
for i,(group,c) in enumerate(zip(['30–99B','100–999B','1T+'],colors)):
 for strong in [True,False]:
  q=d[(d.scale==group)&(d.op_only==strong)]
  ax.scatter(q.F,100*q.mean_score,s=34+i*8,facecolor=c if strong else 'white',edgecolor=c,lw=1.4,zorder=3,alpha=.94)
for name,dx,dy,lab in [('Llama 3.1-405B',9,-12,'Llama 3.1 405B'),('DeepSeek-V3',-71,-3,'DeepSeek V3'),('Grok 3',-53,-10,'Grok 3'),('Grok 4',-47,-12,'Grok 4'),('Kimi K2 Thinking',69,-22,'Kimi K2 Thinking'),('Qwen3-30B-A3B',-3,-22,'Qwen3 30B'),('DBRX',12,-12,'DBRX')]:
 r=d[d.model==name].sort_values('mean_score').iloc[0]
 ax.annotate(lab,xy=(r.F,r.mean_score*100),xytext=(dx,dy),textcoords='offset points',ha='left',fontsize=8.5,arrowprops=dict(arrowstyle='-',lw=.65,color=gray),bbox=dict(pad=.5,fc='white',ec='none',alpha=.88))
legend=[Line2D([],[],ls='',marker='o',mfc='white',mec=c,mew=1.5,label=lab) for c,lab in zip(colors,['30B 至 <100B','100B 至 <1T','≥1T'])]
ax.legend(handles=legend,loc='upper center',bbox_to_anchor=(.5,-.158),ncol=3,frameon=False,fontsize=9.5)
yy=np.arange(len(z));b.set_yticks(yy,z.task);b.set_xlim(-4,12);b.set_xticks([-4,0,4,8,12]);b.axvline(0,color=navy,lw=1)
b.hlines(yy,z['2412.19437'],z['2507.20534'],color='#9cb0bb',lw=1.5)
b.scatter(z['2412.19437'],yy,c=blue,s=31,label='DeepSeek 表 3',zorder=3);b.scatter(z['2507.20534'],yy,c=gold,s=34,label='Kimi 表 4',marker='D',zorder=4)
b.set_xlabel('V3 减 Qwen2.5 72B（百分点）')
b.legend(loc='upper center',bbox_to_anchor=(.5,-.158),ncol=2,frameon=False,fontsize=9.5,columnspacing=1,handletextpad=.25)
fig.text(.04,.051,'A  实心限较高置信度的操作计数口径，空心为其余估计。竖线连接同一模型组的配置。   B  仅比较同名、同示例数的基座任务，10 项中 3 项翻转。',size=9.5,color=gray)
fig.text(.04,.016,'来源   Epoch AI  ·  GPQA Diamond 与模型目录，2026 年 12 月快照      /      DeepSeek-V3 与 Kimi K2 技术报告',size=8.5,color=gray)
for kind in ['svg','png','pdf']:fig.savefig(F/('frontier.'+kind),dpi=160)
