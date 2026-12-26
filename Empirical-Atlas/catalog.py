"""Re-key primary tables as tidy observations. Labels are short, local names. Dates by public paper year."""
import pandas as pd, numpy as np, re
from pathlib import Path
rows=[]
ZIP89="https://proceedings.neurips.cc/paper_files/paper/1989/file/53c3bce66e43be4f209556518c2fcb54-Paper.pdf"
LE='https://princetonuniversity.github.io/NEU-PSY-502/_static/pdf/Class%204/LeCunn1998.pdf'
def add(src,table,group,task,metric,names,y,conditions,params=None,cost=None,unit='',category='protocol'):
 if isinstance(names,str):names=names.split()
 if isinstance(y,str):y=y.split()
 assert len(names)==len(y),(src,table,names,y)
 for i,(model,v) in enumerate(zip(names,y)):
  if v=='-':continue
  param=params[i] if isinstance(params,list) else params
  c=cost[i] if isinstance(cost,list) else cost
  rows.append([1989 if src=="zip89" else 1998 if src=='lecun' else 2000+int(src[:2]),src,table,group,task,model,metric,'lower' if metric in ['PPL','reject%','error%','BPC','logPPL','loss','PER','avg_PPL'] else 'higher',float(v),param,c,unit if c else '',category,conditions,ZIP89 if src=="zip89" else LE if src=='lecun' else 'https://arxiv.org/pdf/'+src])
def lines(src,a,b):
 return Path('sources/'+src+'.txt').read_text().replace('–','-').split('\n')[a-1:b]
def many(src,table,group,models,vals,tasks,metric,cond,p=None,category='protocol'):
 if isinstance(models,str):models=models.split()
 if isinstance(tasks,str):tasks=tasks.split()
 assert len(models)==len(vals)
 for row in vals:assert len(row)==len(tasks),(row,tasks)
 for k,t in enumerate(tasks):add(src,table,group,t,metric[k] if isinstance(metric,list) else metric,models,[v[k] for v in vals],cond,p,category=category)
def parsed(src,lo,hi,cols):
 vals=[];names=[]
 for l in lines(src,lo,hi):
  z=l.split()
  if len(z)<=cols:continue
  try: v=list(map(float,z[-cols:]))
  except ValueError:continue
  vals.append(v);names.append(' '.join(z[:-cols]))
 return names,vals
add('zip89','Sec5','ZIP89','USPS+print','error%','shared-local','3.4','30 epochs, 98442 connections, test includes 2007 handwritten and 700 printed; no rejection',.002578,category='context')
add('zip89','Sec5','ZIP89-reject','USPS+print','reject%','shared-local','5.7','1% error, threshold selected on test set',.002578,category='context')
add('zip89','Sec5','ZIP89-reject','USPS-hand','reject%','shared-local','9','1% error, threshold selected on test set',.002578,category='context')
add('lecun','Fig9+11','MNIST98','MNIST','error%','Linear Linear-deslant Pairwise KNN KNN-deslant PCA40-quad RBF1000 Tangent16 SVM4 RS-SVM5 V-SVM9-dist MLP300 MLP300-dist MLP300-deslant20 MLP1000 MLP1000-dist MLP300-100 MLP300-100-dist MLP500-150 MLP500-150-dist LeNet1-16 LeNet4 LeNet4-local LeNet4-KNN LeNet5 LeNet5-dist LeNet4-boost-dist','12 8.4 7.6 5 2.4 3.3 3.6 1.1 1.1 1 .8 4.7 3.6 1.6 4.5 3.8 3.05 2.5 2.95 2.45 1.7 1.1 1.1 1.1 .95 .8 .7','dist=augmented, deslant=preprocess, 16/20=input size where noted. Native Fig11 axis only, not rescaled.',None,[4,None,36,None,24000,39,794,20000,14000,650,28000,None,None,123,795,None,267,None,469,None,100,260,20000,10000,401,None,460],'Fig11 MAC chart units/image','context')
add('1312.3005','T1','LM1B13','1B-word','PPL','KN5 Katz5 SBO5 KN5-small Katz5-small MaxEnt MaxEntSkip HME RNN256+MaxEnt RNN512+MaxEnt RNN1024+MaxEnt','67.6 79.9 87.9 243.2 127.5 115.4 107.1 101.3 58.3 54.5 51.3','Same benchmark; different objectives and feature sets',[1760,1740,1130,30,30,1130,1800,6000,20000,20000,20000],category='context')
add('1512.03385','T1/2','ResNet15','ImageNet-10crop','error%','Plain18 ResNet18 Plain34 ResNet34','27.94 27.88 28.54 25.03','Option A; MACs per single input; 10 crops for score',None,[1.8,1.8,3.6,3.6],'G MAC/image','forward')
add('1602.02410','T1','LM1B16','1B-word','PPL','LSTM512 LSTM1024 LSTM2048 LSTM8192-noDO LSTM8192-DO BigLSTM BigLSTM+CNN +CNNsoftmax +CNNsoftmax128 +charLSTM','54.1 48.2 43.7 37.9 32.2 30.6 30 39.8 35.8 47.9','Single model; different capacity & schedules',[820,820,830,3300,3300,1800,1040,290,390,230],category='context')
for task,t,y in [('PTB',1,[59.6,60.8,60.1,63.5,62.7,59.5,59.6,58.3,62.2,59.7]),('WT2',2,[69.1,70.7,74.3,79.5,75.9,65.9,65.9,67.6,75.6,69.8])]:
 for n,p in enumerate([10,24]):add('1707.05589','T'+str(t),'Melis'+str(p),task,'PPL','LSTM1 LSTM2 LSTM4 RHN5 NAS1',y[n*5:n*5+5],'Tuned per architecture; same parameter budget',p)
for p,y in [(27,[1.31,1.31,1.4]),(46,[1.30,1.30,1.33])]:add('1707.05589','T3','Melis'+str(p),'Enwik8','BPC','LSTM4 RHN5 NAS4',y,'14 epochs tuning limit',p)
add('1706.03762','T2','WMT14','EN-DE/test','BLEU','GNMT+RL ConvS2S MoE Transformer-base Transformer-big','24.6 25.16 26.03 27.3 28.4','Historical only. Costs estimated by time x sustained hardware rate are excluded.',category='context')
many('1706.03762','T3','WMT13','base h1 h4 h16 h32 dk16 dk32 N2 N4 N8 d256 d1024 FF1024 FF4096 drop0 drop.2 smooth0 smooth.2 pos-learned',[[4.92,25.8],[5.29,24.9],[5,25.5],[4.91,25.8],[5.01,25.4],[5.16,25.1],[5.01,25.4],[6.11,23.7],[5.19,25.3],[4.88,25.5],[5.75,24.5],[4.66,26],[5.12,25.4],[4.75,26.2],[5.77,24.6],[4.95,25.5],[4.67,25.3],[5.47,25.7],[4.92,25.7]],['EN-DE/dev']*2,['PPL','BLEU'],'100k updates. h changes head dimensions too; PPL per wordpiece',[65]*5+[58,60,36,50,80,28,168,53,90]+[65]*5)
for t,m,p,y in zip('seqMNIST permMNIST adding600 copy1000 JSB Nottingham PTBword WT103 LAMBADA PTBchar text8'.split(),['acc%']*2+['loss']*4+['PPL']*3+['BPC']*2,[.07,.07,.07,.016,.3,1,13,None,None,3,5],['87.2 96.2 21.5 99 99','85.7 87.3 25.3 97.2 96.9','.164 .000053 .177 .000058 .000056','.0204 .0197 .0202 .000035 .00508','8.45 8.43 8.91 8.10 8.13','3.29 3.46 4.05 3.07 3.12','78.93 92.48 114.5 88.68 87.94','48.4 - - 45.19 -','4186 - 14725 1279 -','1.36 1.37 1.48 1.31 1.306','1.50 1.53 1.69 1.45 1.485']):
 add('1803.01271','T1/5','Bai',t,m,'LSTM GRU RNN TCN gatedTCN',y,'T1 nominal scale only; gated variant from T5; no compute control',[p]*4+[None])
for t,y,c in [('MobileNetV2',[72,76.8,76.4,74.8,77.4],[.3,1.2,1.1,1.2,1.3]),('ResNet50',[76,78.1,77.7,77.5,78.8],[4.1,16.2,14.7,16.4,16.7])]:
 add('1905.11946','T3',t,'ImageNet','acc%','base depth width resolution compound',y,'Different resolutions and budgets; paper FLOP convention',None,c,'G reported/image','forward')
add('2006.16236','T3','WSJ','WSJ-val','PER','BiLSTM Softmax LSH4 Linear','10.94 5.12 9.33 8.08','3-layer BiLSTM vs 9-layer transformers. Excludes timing.',category='context')
src='2011.04006'
a=[l.split() for l in lines(src,320,330)]
many(src,'T1','LRA',[' '.join(r[:-7]) for r in a],[r[-7:-2] for r in a],'ListOps Text Retrieval Image Pathfinder','acc%','Path-X: all FAIL, omitted. Use individual columns; reported Avg not used.')
add('2105.03824','T2','FNet','GLUE-dev','avg_score','BERT-B Linear-B FNet-B Random-B FF-B FNetHybrid-B BERT-L Linear-L FNet-L FNetHybrid-L','83.3 77 76.7 56.6 49.3 80.6 86.6 59.8 81.9 83.6','Reported aggregate excludes failed tasks; FF-B failed STS-B',category='context')
src='2105.08050'
a=[l.split() for l in lines(src,200,223) if re.search(r'\d+\.\d+\s+\d+\s+\d+\s+[\d.]+\s*$',l)]
for z in a:add(src,'T2','vision21','ImageNet','acc%',[' '.join(z[:-4])],[z[-4]],'Resolution '+z[-3]+', differing recipes',float(z[-2]),[float(z[-1])],'G MAC/image','context')
add(src,'T3','gMLP','C4-MLM','PPL','BERT BERT-rel BERT-rel-noAttn Mixer gMLP-linear gMLP-add gMLP-multiply gMLP-split','4.37 4.26 5.64 5.34 5.14 4.97 4.53 4.35','MLM validation; equal 92M for unsplit three',[110,110,96,112,92,92,92,102])
a=parsed(src,341,348,4)[1]
assert len(a)==8
many(src,'T4','gMLP-scaling','TF6 gMLP18 TF12 gMLP36 TF24 gMLP72 TF48 gMLP144',[v[1:] for v in a],'C4-MLM SST2 MNLI-m',['PPL','acc%','acc%'],'Matched scales; different param counts, dev tasks',[v[0] for v in a])
for steps,values in [(65536,'1.997 1.983 1.994 1.982 1.960 1.942 1.944 1.953'),(524288,'1.677 1.679 1.683 1.663 1.648 1.633 1.636 1.645')]:
 add('2002.05202','T1','GLU'+str(steps),'C4-span','logPPL','ReLU GELU Swish GLU Bilinear GEGLU SwiGLU ReGLU',values,f'{steps} steps, matched params & arithmetic; 128 examples of 512-in/114-out; short=4 runs; long single','' ,category='matched')
for l in lines('2010.11929',933,950):
 m,ep,*v,c=l.split()
 assert len(v)==6
 for task,y in zip('ImageNet ReaL CIFAR10 CIFAR100 Pets Flowers'.split(),v):
  add('2010.11929','T6','ViT-JFT',task,'acc%',[m+'@'+ep],[y],'JFT-300M '+ep+' epochs. Transfer tuning not in pretraining cost.',None,[float(c)*1e18],'pretrain FLOPs','training')
add('2101.03961','T1','Switch','C4','neg_logPPL','T5-base Switch2 Switch1.25 Switch1','-1.731 -1.554 -1.553 -1.561','100k steps. 128 experts top1 at alternating FFN. Matched applied FLOPs/token; memory differs.',category='matched')
names='original modern ratio patchify DW widen invert move k5 k7 k9 k11 GELU fewerAct fewerNorm LN downsample Swin'
for k in [0,1]:
 vals=[list(map(float,re.findall(r'\d+\.\d+',l))) for l in lines('2201.03545',695,712)]
 add('2201.03545','T'+str(10+k),['ConvNeXt-T','ConvNeXt-B'][k],'ImageNet','acc%',names,[v[-2] if k else v[0] for v in vals],'Modernization, kernel alternatives. original & Swin external. T series mean of 3 when SD given',None,[v[-1] if k else v[-3] for v in vals],'G reported/image','forward')
src='2301.08243'
add(src,'T1','SSL','IN1K-linear','acc%','MAE-B16 MAE-L16 MAE-H14 CAE-B16 CAE-L16 IJEPA-B16 IJEPA-L16 IJEPA-H14','68 76 77.2 70.4 78.1 72.9 77.5 79.3','IN1k MAE/CAE 1600 epochs; I-JEPA 600/600/300. Different pretraining costs',category='context')
for table,names,y in [('6','multi-block rasterized single-block random','54.2 15.5 20.2 17.6'),('8','area075-20 area10-20 area125-20 area15-20 area20-25 area20-30','19.2 39.2 42.4 54.2 38.9 33.6'),('9','ctx40-100 ctx65-100 ctx75-100 ctx85-100','31.2 47.1 49.3 54.2'),('10','targets1 targets2 targets3 targets4','9 22 48.5 54.2')]:
 add(src,'T'+table,'IJEPA'+table,'IN1k-1%-linear','acc%',names,y,'ViT-B/16 300 epochs. Shared 54.2 reference reused across tables. Masks change visibility & work.')
games,scores=parsed('2301.04104',1502,1527,8)
assert len(games)==26
many('2301.04104','T9','Atari100k','PPO SimPLe SPR TWM IRIS DreamerV3',np.array(scores)[:,2:].T,games,'return','100k agent steps, 400k environment steps, policy-dependent observations; different protocols T10',category='interaction')
add('2305.13048','T5','RWKV','Enwik8','BPC','TF12 TF24 Reformer Synthesizer LinearAttn Performer AFT-simple RWKV-RNN','1.137 1.130 1.195 1.298 1.207 1.199 1.209 1.178','1024 context; recipe differs for RWKV. Missing scores skipped.',category='context')
src='2312.00752'
for k,y in [('staticBC','9.88 9.86 9.82 9.82 9.81'),('selectiveBC','9.73 9.4 9.09 8.84 8.71')]:
 add(src,'T10','SSM-state','Pile','PPL',[k+str(i) for i in [1,2,4,8,16]],y,'Delta projection 64, Chinchilla schedule; not iso-FLOPs',[367.1,367.4,368,369.1,371.5])
add(src,'T9','SSM-delta','Pile','PPL','static dim1 dim2 dim4 dim8 dim16 dim32 dim64','9.12 8.97 8.97 8.91 8.83 8.84 8.80 8.71','State 16, Chinchilla schedule; overlaps with T10',[358.9,359.1,359.3,359.7,360.5,362.1,365.2,371.5])
a=parsed('2402.19427',330,339,7)[1]
assert len(a)==9
many('2402.19427','T1','Griffin','MQA1 MQA3 MQA6 Hawk1 Hawk3 Hawk7 Griffin1 Griffin3 Griffin7',[v[:-1] for v in a],'MMLU HellaSwag PIQA WinoGrande ARC-E ARC-C','score%','300B tokens; paper char-normalized except WinoGrande; nominal sizes',[1000,3000,6000,1000,3000,7000,1000,3000,7000])
add('2403.17844','TD.1','StripedHyena','Pile','PPL','(HA)x12 (2H2A)x6 (3H3A)x4 (4H4A)x3 (6H6A)x2 12H12A (2H4A4H2A)x2 (H5A5HA)x2 4H10A8H2A 4H12A8H 6H12A6H','9.52 9.32 9.33 9.37 9.28 9.41 9.25 9.31 9.33 9.31 9.30','12 Hyena + 12 attention. Exclude malformed 8H:12A:4A row.',750,[2e19]*11,'training FLOPs','training')
src='2405.21060'
add(src,'T2','SSD-share','Pile-GPT2','PPL','SSD0 att1 att2 att3 att4 att5 att6 att7 att9 att11 att15 att24 Transformer++','8.60 8.38 8.32 8.29 8.29 8.28 8.26 8.27 8.28 8.30 8.34 8.50 8.68','48 layers; same params, hparams and data 7B tokens. Numbers refer to attention count',350)
a=parsed(src,1735,1739,10)[1]
assert len(a)==5
many(src,'T3','SSD-hybrid','Transformer++ SSD SSD+MLP SSD+Attn SSD+MLP+Attn',a,'Pile-NeoX LAMBADA LAMBADA HellaSwag PIQA ARC-e ARC-c WinoGrande OpenBookQA avg7',['PPL']*2+['acc%']*8,'300B tokens; matched order, data, params and recipe, different operations',2700)
for label,p,vals in [('125',126.5,[11.66,12.62,12.59]),('360',361.8,[8.73,9.33,9.36])]:
 add(src,'T5','heads'+label,'Pile','PPL','MIS MCS MES',vals,'N=P=64; same depth and params first three rows per scale only; 2.5B/7B tokens',p)
add(src,'T6','SSD-features','Pile','PPL','none Swish Exp ReLU ReLU-norm cosFormer RFA Performer','11.58 11.66 11.62 11.73 11.64 11.97 11.57 12.21','Feature maps differ in computation.',130)
add('2407.04620','T1','TTT-steps','Pile-2k','PPL','LA improved equivalent learn-init LN+res mini-batch learn-rate Mamba-backbone','15.91 15.23 15.23 15.27 14.05 12.35 11.99 11.09','Cumulative changes, last row also Fig10',125)
src='2412.06464'
for t,lo,hi,n,ts,ms in [('2',340,342,11,'pass1 pass2 pass4 pass8 number1 number2 number4 number8 uuid1 uuid2 uuid4','acc%'),('3',524,535,11,'WT LAMBADA LAMBADA PIQA HellaSwag Wino ARC-e ARC-c SIQA BoolQ avg8',['PPL']*2+['acc%']*9)]:
 names,a=parsed(src,lo,hi,n)
 assert len(a)==(3 if t=='2' else 10),(names,t)
 many(src,'T'+t,'GDN'+t,names,a,ts,ms,'FineWeb-Edu 100B tokens, Llama2 tokenizer, matched recipe; T2 suffix=context K',1300)
m='GDN128 naiveDelta noShortConv noOutGate noOutNorm L1-ReLU L1-ELU1 L1-SiLU L2-ReLU L2-ELU1 GDN64 GDN256'
a=parsed(src,1443,1459,2)[1];assert len(a)==12
many(src,'TS1','GDN-ablate',m,a,['avg2','avg8'],['avg_PPL','acc%'],'15B tokens FineWeb-Edu; no FLOP matching; aggregate PPL not a single perplexity',400)
a=[]
for l in lines('2504.03624',766,786):
 nums=re.findall(r'\b[0-9]+\.[0-9]+\b',l)
 if nums:a.append(nums[:2])
assert len(a)==15,a
many('2504.03624','T5','Nemotron','Nemotron-H Nemotron-T',np.array(a).T,'MMLU-Pro MMLU GSM8k MATH MATH-L5 STEM HumanEval HumanEval+ MBPP MBPP+ ARC-C HellaSwag Wino PIQA OpenBookQA','score%','Identical training data. Metrics include overlapping tasks. H hybrid vs T attention.',8000)
for t,lo,hi,n in [(1,293,295,10),(5,759,762,11)]:
 names,a=parsed('2608.30320',lo,hi,n)
 assert len(names)==(3 if t==1 else 4),names
 many('2608.30320','T'+str(t),'Qwen'+str(t),names,a,(['loss'] if t==5 else [])+'MMLU MMLU-Pro SuperGPQA MATH GSM8K BBH MMMLU EvalPlus MultiPL-E avg9'.split(),(['loss'] if t==5 else [])+['score%']*10,'25B-A3B; '+('400B@4k + 80B@32k' if t==1 else '560B tokens; widened 4 branches except pre-norm'),25000)
src='2405.04517'
add(src,'T1','Slim15B','SlimPajama','PPL','GPT-3 Llama H3 Mamba Hyena RWKV-4 RWKV-5 RWKV-6 RetNet HGRN GLA HGRN2 xLSTM[1:0] xLSTM[7:1]','14.26 14.25 18.23 13.70 17.59 15.62 14.25 15.03 16.23 17.59 16.15 14.32 13.43 13.48','15B tokens. Precision & embedding sharing differ.',[356,407,420,423,435,430,456,442,431,411,412,411,409,408])
add(src,'T2','xLSTM-backbone','SlimPajama','PPL','LSTM residual up exp matrix','2417.86 35.46 26.01 17.70 13.48','15B tokens. Cumulative, changing sizes; vanilla failed to train well.',[607.8,506.1,505.9,427.3,408.4])
add(src,'T2','xLSTM-gates','SlimPajama','PPL','fixed forget input forgetBias bothBias forget+inputBias both','13.95 13.58 13.69 13.76 13.73 13.55 13.43','15B tokens. Init range 3-6. Infinite bias run diverged; not included. Reuses T1.')
names,z=parsed(src,708,727,10)
assert len(z)==20
for i in range(4):
 rows4=z[5*i:5*(i+1)]
 many(src,'T3','Slim300B-'+str(i),'RWKV-4 Llama Mamba xLSTM[1:0] xLSTM[7:1]',[r[1:] for r in rows4],'SlimPajama LAMBADA LAMBADA HellaSwag PIQA ARC-e ARC-c Wino avg6',['PPL']*2+['acc%']*7,'300B tokens; scale by row order. Actual parameters. No FLOP control.',[r[0] for r in rows4])
d=pd.DataFrame(rows,columns='year source table comparison task model metric better value nominal_M work work_unit control conditions url'.split())
d=d.sort_values(['year','source'],kind='stable')
assert not d.duplicated(['comparison','task','model','metric']).any()
d.to_csv('data/catalog.csv',index=False)
print(d.groupby('source').size(),len(d))
print(d[d.comparison.isin(['Griffin','GDN3','Qwen1','Qwen5','SSD-hybrid'])].groupby('comparison').model.unique().to_dict())
