import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
import numpy as np,pandas as pd
from matplotlib.ticker import FixedLocator
plt.rcParams.update({'font.family':['PingFang SC','DejaVu Sans'],'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#bfccce','axes.unicode_minus':False,'axes.axisbelow':True,'ytick.major.size':0,'xtick.major.size':3,'figure.facecolor':'#fbfaf6','axes.facecolor':'#fbfaf6','text.color':'#142f40','axes.labelcolor':'#304a56','xtick.color':'#455963','ytick.color':'#455963','axes.titlelocation':'left','axes.titlepad':12,'axes.titlesize':14})
ink='#123348';blue='#146d99';gr='#008577';orange='#c25629';soft='#657b84';gray='#dce4e3'
def read(n):return pd.read_csv('results/'+n+'.csv')
def title(f,a,b):
 f.text(.061,.94,a,fontsize=22,weight='bold');f.text(.062,.895,b,fontsize=12,color=soft)
def end(f,n,cap):
 f.text(.062,.033,cap,fontsize=10,color=soft)
 f.savefig('plots/'+n+'.png',dpi=165);plt.close(f)
def grid(a):
 a.grid(axis='y',color=gray,lw=.8);a.tick_params(pad=6)
ds=read('overall');s=ds[(ds.rule=='regular')&(ds.budget=='288')]
f=plt.figure(figsize=(14,8.6));title(f,'1950—2026   /   同一训练预算下，历代机制能学到多少？','今天从零复测的简化机制，横轴按代表年份排列。每项任务上限 2.88 亿 FLOP*，四项任务等权，分数越高越好。')
a=f.add_axes([.071,.35,.887,.48]);grid(a)
a.set(xlim=(1950,2026.985),ylim=(24,71),yticks=[30,40,50,60,70],xticks=[1950,1960,1970,1980,1990,2000,2010,2017,2026])
a.set_ylabel('相对常数预测消除的错误（%）')
for (start,stop),z in zip([(1950,1980),(1980,2000),(2000,2017),(2017,2020),(2020,2027)],read('periods').query('budget=="288"').itertuples()):
 a.hlines(z.median,start,stop,color='#e5ab71',lw=3,zorder=1)
for more,g in s.groupby('supplement'):
 a.errorbar(g.year,g.score,g.halfwidth,fmt='D' if more else 'o',ms=6,mfc='white' if more else blue,mec=gr if more else blue,color=gr if more else blue,lw=1.1,capsize=2,zorder=3)
for k,label,x,y in [('Vote','感知机',1955,67),('Delta','Delta',1963,55),('MLP','MLP',1983,67),('Local','局部卷积',1984,51),('RNN','RNN',1993,51),('LSTM','LSTM',1992,28),('LSTMall','LSTM 全位置读出',2003,44),('ProjCat','共享投影',2003,68),('Skip','残差',2012,68),('GRU','GRU',2010,33),('Att4','注意力 / 专家',2014,47),('Mixer','Mixer',2022,66),('DepthAtt','深度加权',2024,42)]:
 z=s[s.model==k].iloc[0];a.annotate(label,(z.year,z.score),(x,y),ha='center',va='center',fontsize=10,color=ink,arrowprops=dict(arrowstyle='-',color='#91a2a5',shrinkB=5,lw=.85))
a.legend(handles=[Line2D([],[],color=blue,marker='o',ls='',label='主面板 15 种'),Line2D([],[],color=gr,marker='D',ls='',mfc='white',label='探索性补测 9 种'),Line2D([],[],color='#e5ab71',lw=3,label='主面板阶段中位数')],loc='lower left',frameon=False)
b=f.add_axes([.071,.112,.887,.134])
m=read('disposition').iloc[1:-1]
for i,z in enumerate(m.itertuples()):
 x=i*10+1950;w=9 if i<7 else 6
 b.bar(x+.45+w/2,1,width=w,color='#ebece7');y=z.check_recipe_and_outcome+z.check_ancestor
 b.bar(x+.45+w/2,y/int(z.All),width=w,color='#abc9c4')
 b.text(x+.45+w/2,.48,f'{y} / {z.All}',ha='center',va='center',fontsize=10)
b.set_xlim(a.get_xlim());b.axis('off');b.set_title('历史资料覆盖    每个年代具有较高置信度的报告或操作计数候选数 / 模型目录记录数',fontsize=12,pad=3)
end(f,'timeline','上下两图来源不同。误差线只覆盖 5 个种子的波动，同年点可能重叠。1950—1957 年没有复测点。下图另有 13 条日期缺失。截止日为 2026-12-25。')
f,ax=plt.subplots(1,2,figsize=(14,6.8));f.subplots_adjust(left=.07,right=.967,wspace=.23,top=.76,bottom=.175)
title(f,'历史论文   /   能力提高和训练成本下降，分别有多少证据？','两个独立的 ImageNet 面板。左图看训练成本相近时的表现，右图看达到约定表现的训练成本。')
a,b=ax;grid(a);grid(b)
t=read('cv_pairs');p=t[t.cost<=1.10]
for k,col in [('old',soft),('new',blue)]:
 h=p[['year_'+k,'model_name_'+k,'acc_'+k,'source_'+k]].drop_duplicates()
 a.scatter(h['year_'+k],h['acc_'+k],c=col,s=34,alpha=.8,zorder=3,edgecolor='white')
for z in p.itertuples():a.plot([z.year_old,z.year_new],[z.acc_old,z.acc_new],color='#c1d2d6',lw=.9)
a.set(xticks=range(2014,2022),ylim=(68,86),ylabel='Top-1 准确率（%）',xlabel='论文年份')
a.set_title('同算力附近   /   23 对，按论文加权 +5.35 个百分点')
x=read('imagenet');b.set_yscale('log',base=2)
b.scatter(x.year,x.ratio,c=blue,s=46,edgecolor='white',zorder=4)
front=x.groupby('year').ratio.max().cummax();b.step(front.index,front.values,where='post',color=gr,lw=2)
for k,txt,dx,dy in [('AlexNet','AlexNet',0,12),('GoogLeNet','GoogLeNet',-12,11),('EfficientNet-b0','EfficientNet-B0',-40,12),('ShuffleNet_v2_1x','ShuffleNet V2',-40,10)]:
 z=x[x.model==k].iloc[0];b.annotate(txt,(z.year,z.ratio),(dx,dy),textcoords='offset points',fontsize=10)
b.set(yticks=[.5,1,2,4,8,16,32,64],yticklabels=['0.5','1','2','4','8','16','32','64'],ylim=(.43,86),xlabel='架构代表年份',ylabel='参照训练成本 / 达标成本（倍）')
b.set_title('同目标附近   /   Top-5 约 79.1%，16 种架构')
end(f,'historical','左图为 Besiroglu 汇编，连线表示成本比不超过 1.10，配对可复用。右图按 Hernandez 与 Brown 表 3 重算，绿线为历年样本最佳值。两图都不能单独识别架构的因果效应。')
f,ax=plt.subplots(1,2,figsize=(14,7));f.subplots_adjust(left=.085,right=.965,wspace=.28,top=.76,bottom=.18)
title(f,'机制的收益   /   深度和训练日程会改变结论','左图对齐宽度、深度与训练配方。右图在同一语料及同一训练成本上，分别采用两种 Transformer 基准。')
a,b=ax;grid(a);grid(b)
d=read('residual_stats')
for off,lim,col,lab in [(-.1,1.06,blue,'全部 2,195 对'),(.1,1.01,orange,'成本和参数量差 ≤1% 的 1,057 对')]:
 h=d[(d.limit==lim)&(d.blocks!='all')]
 a.errorbar(np.arange(3)+off,h['median'],[h['median']-h.low,h.high-h['median']],fmt='o',color=col,ms=8,capsize=4,label=lab)
a.set(xticks=range(3),xticklabels=['3–11','12–20','21–56'],xlim=(-.5,2.5),ylim=(0,7),ylabel='残差相对普通卷积的准确率中位增益（百分点）',xlabel='主体块数');a.set_title('CIFAR-10   /   残差带来的增益随深度增加')
d=read('ttt_fixed').query("C==3e19 and task=='Books'")
for key,col,lab in [('gain_linear',blue,'全程固定长度训练'),('gain_linear_over_ft',orange,'短上下文预训练后再延长')]:
 b.plot(range(6),d[key],'o-',ms=7,lw=2,color=col,label=lab)
b.set(xticks=range(6),xticklabels=['1K','2K','4K','8K','16K','32K'],ylim=(-.025,.51),ylabel='TTT-Linear 节省的预测损失（bit / token）',xlabel='上下文长度');b.set_title('Books   /   约 3 × 10¹⁹ 训练 FLOPs')
for a in ax:a.legend(loc='upper left',frameon=False,fontsize=10)
end(f,'mechanisms','左图为 NDS 架构对重采样的 95% 区间。右图为 TTT 图 15 读图插值，橙色基准多用 20% token。两图都保留了训练策略与机制的相互影响。')
