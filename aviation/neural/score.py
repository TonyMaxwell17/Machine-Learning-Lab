"""Paired route bootstrap, profile sensitivity, matched comparisons. No observed fuel targets."""
from pathlib import Path
from itertools import combinations_with_replacement
import os
import pandas as pd,numpy as np
os.chdir(Path(__file__).resolve().parent)
z=pd.read_csv('predictions.csv')
d=pd.read_csv('scenarios.csv').query('keep').reset_index(drop=True)
assert len(z)==len(d)
tr=z.part.eq('train');te=z.part.eq('test')
cols=['B6','B4','IAE','PS']
def get(name):return z[[name+'_'+c for c in cols]].to_numpy()
Y=get('sim')
X=np.column_stack([d.hmed,d.mass,d[['mid'+str(i) for i in range(4)]].mean(axis=1)])
A=(X-X[tr].mean(0))/X[tr].std(0)
B=np.column_stack([np.ones(len(A))]+[A[:,t].prod(axis=1) for l in (1,2,3) for t in combinations_with_replacement(range(3),l)])
beta=np.linalg.lstsq(B[tr],Y[tr],rcond=None)[0]
z[['Cubic_'+c for c in cols]]=B@beta
z.to_csv('scored.csv',index=False,float_format='%.13g')
assert z[te].groupby(['flight_id','idx']).size().eq(3).all()
def ci(e,ids):
    g=pd.DataFrame(dict(diff=e,group=ids)).groupby('group')['diff'].agg(['sum','size']).to_numpy()
    b=np.random.default_rng(871).integers(0,len(g),(5000,len(g)))
    s=g[b].sum(axis=1)
    return np.quantile(s[:,0]/s[:,1],[.025,.975])
rows=[]
for name in ['OLS','Cubic','MLP','MeanLSTM','LSTM']:
    v=get(name)
    for sub,sel in [('test',te),('novel',te&z.novel),('example',z.part.eq('example'))]:
        for j,output in enumerate(cols+['all']):
            r=slice(j,j+1) if j<4 else slice(0,4)
            error=(v-Y)[sel,r]*1000
            e=np.abs(error)
            diff=e.mean(1)-np.abs(get('LSTM')-Y)[sel,r].mean(1)*1000
            lo,hi=ci(diff,z.route[sel].values) if sub!='example' else (np.nan,np.nan)
            rows.append(dict(learner=name,split=sub,target=output,n=e.size,mae_g=e.mean(),rmse_g=np.mean(error**2)**.5,
                        p95_g=np.quantile(e,.95),worst_g=e.max(),flips=np.sum(np.sign(v[sel,r])!=np.sign(Y[sel,r])),
                        difference_g=diff.mean(),lo_g=lo,hi_g=hi))
s=pd.DataFrame(rows)
s.to_csv('metrics.csv',index=False,float_format='%.12g')
print(s.query("split=='test' and (target=='all' or learner=='LSTM') or split=='novel' and target=='all'").round(5).to_string(index=False))
print('example',Y[-1],get('LSTM')[-1])
summary=[]
for typ in ['sim','LSTM']:
 v=get(typ)
 for sub,sel in [('all',te),('p50',te&z.profile.eq('p50')),('novel',te&z.novel)]:
    t=v[sel]
    dc=pd.DataFrame(t,index=pd.MultiIndex.from_frame(z.loc[sel,['flight_id','idx']]),columns=cols)
    gr=dc.groupby(level=[0,1])
    low=gr.min().min(axis=1);high=gr.max().max(axis=1)
    flips=(gr.min()<0)&(gr.max()>0)
    print(typ,sub,len(low),'mixed',((low<0)&(high>0)).sum(),'mass flips',flips.sum().tolist(),'span',np.median(high-low))
    if sub=='all':
        summary.append(pd.DataFrame(dict(kind=typ,low=low,high=high,span=high-low,mixed=(low<0)&(high>0),mass_flip=flips.any(axis=1))).reset_index())
pd.concat(summary).to_csv('ranges.csv',index=False)
print('sign counts',np.sum(Y[te]>0,axis=0))
print('temperature ranges',np.quantile(np.ptp(d.loc[te,['mid'+str(i) for i in range(4)]].values,axis=1),[.5,.95,1]))
print('corresponding mass and T training min/max',X[tr].min(0),X[tr].max(0))
print('held out flights',z[te].flight_id.nunique(),z[te].route.nunique())
