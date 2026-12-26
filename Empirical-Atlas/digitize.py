"""Read points, not fitted lines, at log-axis calibrations verified from figure labels."""
import pymupdf as fitz, math,csv
d=fitz.open('sources/2407.04620.pdf')
rows=[]
for p,k,x,y,z,line,count in [(12,2,2,21,list(range(6,12)),27,6),(12,8,75,96,list(range(6,12)),102,6),(31,1,2,21,list(range(10,19)),30,4),(31,2,64,83,[10,9]+list(range(11,18)),92,4),(31,4,126,146,[10,9]+list(range(11,18)),155,5),(31,8,196,217,[10,12,14,16],221,5),(31,16,263,285,[10,12,14,16,18],290,5),(31,32,332,358,[10,12,14,16,18],363,5)]:
 a=d[p].get_drawings()
 x0,x1=[a[j]['rect'].x0 for j in [x,x+1]]
 y0,y1=[a[j]['rect'].y0 for j in [y,y+len(z)-1]]
 toC=lambda u:10**(19+(u-x0)/(x1-x0))
 toP=lambda v:z[0]*(z[-1]/z[0])**((v-y0)/(y1-y0))
 for j,val in enumerate(z): assert abs(toP(a[y+j]['rect'].y0)-val)<.003
 names=(['TF-ft'] if count==5 else [])+['TF','Mamba','TTT-Linear','TTT-MLP']+(['TTT-Linear-T','TTT-MLP-T'] if count==6 else [])
 for j,name in enumerate(names):
  b=a[line+5*j]
  assert len(b['items'])==3
  for ix in range(4):
   mark=a[line+5*j+1+ix]['rect']
   u,v=(mark.x0+mark.x1)/2,(mark.y0+mark.y1)/2
   assert abs(mark.width-(2.1 if p==12 else 1.5))<.01 and max(abs(x-y) for x,y in zip((u,v),b['items'][max(0,ix-1)][1+(ix>0)]))<.002
   rows.append([10 if p==12 else 15,'Pile' if p==12 else 'Books',k,name,ix+1,round(u,4),round(v,4),float('%.6g'%toC(u)),round(toP(v),4)])
with open('data/ttt_points.csv','w') as f:
 w=csv.writer(f);w.writerow('figure corpus ctx_K method scale_order pdf_x pdf_y training_FLOPs_est ppl_est'.split());w.writerows(rows)
