"""Three cost curves -> a fourth, with no extrapolation. Each arm must have decreasing loss."""
import pandas as pd,numpy as np, argparse
def at(frame,arm,target,metric='log',drop=None):
 x=frame[frame.arm==arm].sort_values('compute_flops')
 if drop is not None:x=x.drop(drop)
 assert len(x)>=2 and (x.val_loss.diff().dropna()<0).all() and (x.compute_flops.diff().dropna()>0).all()
 f=np.log if metric=='log' else np.asarray
 return np.interp(-f(target),-f(x.val_loss),np.log(x.compute_flops),left=np.nan,right=np.nan)
def prediction(frame,base,a,b,target,metric='log',drop=None):
 d,x,y=[at(frame,k,target,metric,drop if drop is not None and frame.loc[drop,'arm']==k else None) for k in [base,a,b]]
 return np.exp(x+y-d)
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('csv');p.add_argument('base');p.add_argument('a');p.add_argument('b');p.add_argument('loss',type=float)
 a=p.parse_args();df=pd.read_csv(a.csv);df=df[df.arm.isin([a.base,a.a,a.b])].copy()
 y=prediction(df,a.base,a.a,a.b,a.loss)
 if not np.isfinite(y):p.error('outside common support')
 print('predicted train FLOPs',y,'gain vs base',np.exp(at(df,a.base,a.loss))/y)
