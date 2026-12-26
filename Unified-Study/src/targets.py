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
import duckdb
d=duckdb.connect('study.duckdb',read_only=True)
h=d.execute('select * from transfer.history where extra_data=0 and final_compute_estimate>0').df()
d.close()
a=pd.read_csv(R/'menu.csv');b0=pd.read_csv(R/'joint_menu.csv')
rows=[]
for name,y,z,t,source in [('ImageNet   ≥ 70%',2014,2016,.7,'image'),('ImageNet   ≥ 75%',2015,2016,.75,'image'),('GPQA   ≥ 50%',2024,2025,.5,'mean_score'),('GPQA   ≥ 50%   保守',2024,2025,.5,'score_low'),('GPQA   ≥ 70%',2025,2026,.7,'mean_score'),('科学、数学均 ≥ 70%',2025,2026,.7,'joint'),('科学、数学均 ≥ 80%',2025,2026,.8,'joint')]:
 def best(year):
  if source=='image':
   v=h[(h.year<=year)&(h.top_1_error<=(1-t)*100+1e-8)].sort_values('final_compute_estimate').iloc[0]
   return v.model_name,v.final_compute_estimate
  if source=='joint':v=b0[(b0.year==year)&(b0.pool=='all')&(b0.both==t)].iloc[0]
  else:v=a[(a.year==year)&(a.pool=='all')&(a.threshold==t)&(a['mode']==source)].iloc[0]
  return v.winner,v.F
 n0,c0=best(y);n1,c1=best(z)
 rows.append(dict(label=name,start=y,end=z,score=t,metric=source,at_start=n0,at_end=n1,F0=c0,F1=c1,ratio=c0/c1))
x=pd.DataFrame(rows);x.to_csv(R/'targets.csv',index=False)
fig=plt.figure(figsize=(13.6,6.9));ax=fig.add_axes([.275,.218,.365,.52]);b=fig.add_axes([.721,.218,.205,.52])
fig.text(.04,.928,'同一目标，后来能少用多少训练算力？',size=22,weight='bold')
fig.text(.04,.872,'每行独立固定目标，比较截至各年的最低已观察完成预算。各行的能力门槛不同。',size=11,color=gray)
fig.add_artist(Line2D([.04,.966],[.843,.843],transform=fig.transFigure,c=gold,lw=1.5))
fig.text(.04,.783,'A    任务与年份',size=13,weight='bold');fig.text(.275,.783,'已发布模型的训练预算估计',size=13,weight='bold')
fig.text(.72,.783,'B    早期预算 ÷ 后期预算',size=13,weight='bold')
for f in [ax,b]:
 f.set_axisbelow(True);f.spines[['top','right','left']].set_visible(False);f.grid(True,color='#e1e8ee',lw=.8);f.tick_params(length=0)
 f.set_yticks(range(7),['']*7);f.set_ylim(6.53,-.53);f.set_xscale('log');f.minorticks_off()
ax.set_xlim(4e17,1.6e25);ax.set_xticks([1e18,1e20,1e22,1e24],[r'$10^{18}$',r'$10^{20}$',r'$10^{22}$',r'$10^{24}$'])
b.set_xlim(.91,8);b.set_xticks([1,2,3,5],['1','2','3','5']);b.axvline(1,color=navy,lw=1)
for i,t in x.iterrows():
 ax.text(-.645,i,t.label,va='center',transform=ax.get_yaxis_transform(),fontsize=10)
 ax.text(-.038,i,str(t.start)+'–'+str(t.end),va='center',ha='right',transform=ax.get_yaxis_transform(),color=gray)
 ax.plot([t.F0,t.F1],[i,i],c=gray,lw=1.5)
 ax.scatter([t.F0],[i],s=56,color=blue,marker='o',zorder=3);ax.scatter([t.F1],[i],s=43,color=gold,marker='D',zorder=4)
 b.plot([1,t.ratio],[i,i],lw=1.7,color=teal);b.scatter([t.ratio],[i],s=40,c=teal,zorder=3);b.text(t.ratio*1.08,i,f'{t.ratio:.2f}×',va='center')
ax.set_xlabel('训练 FLOPs（对数轴）');b.set_xlabel('预算倍数（对数轴）')
fig.legend(handles=[Line2D([],[],ls='',marker=m,color=c,label=l) for m,c,l in [('o',blue,'早期'),('D',gold,'后期')]],loc='lower left',bbox_to_anchor=(.032,.101),ncol=2,frameon=False)
fig.text(.04,.058,'ImageNet 取 Top-1、无额外数据。科学与数学分别为 GPQA Diamond 和 OTIS Mock AIME，联合目标要求版本相同。保守行按均值减 1.96 个标准误筛选。',size=9.6,color=gray)
fig.text(.04,.019,'来源   本地 ImageNet 历史表、Epoch AI 模型与评测快照。预算为估计，后训练与推理设置未统一。横轴不表示首次达标所需算力。',size=9,color=gray)
for k in ['svg','pdf','png']:fig.savefig(F/('targets.'+k),dpi=160)
