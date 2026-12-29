"""Generate equal-distance simulator contrasts without reading fuel labels."""
from pathlib import Path
import sys,os
import numpy as np
import pandas as pd
here=Path(__file__).resolve().parent
base=here.parent/'study'
os.chdir(base)
sys.path.insert(0,str(base))
from physics import ar,grid,param,limits,FuelFlow
k=['flight_id','split','idx']
p=pd.read_csv('results/physical_intervals.csv',usecols=k+['hmed','route'])
m=pd.read_csv('results/mass_intervals.csv',usecols=k+['profile','mass'])
m=m.loc[m.profile.isin(['p10','p50','p90'])]
w=pd.read_csv('data/weather_nodes.csv.gz',usecols=['split','idx','station','air']).pivot(index=['split','idx'],columns='station',values='air')
w.columns=['T'+str(i) for i in w.columns]
df=m.merge(p,on=k,validate='m:1').merge(w.reset_index(),on=['split','idx'],validate='m:1')
assert len(df)==4611*3 and not df.isna().any().any()
reserve=sorted(df.loc[df.split=='rank','route'].unique())[::5]
df['part']=np.where(df.split=='final','test',np.where(df.route.isin(reserve),'dev','train'))
df['novel']=~df.route.isin(df.loc[df.split=='rank','route'])
T0=float(ar.temperature(36000*ar.ft))
entry=float(pd.read_csv('recorder/data/observations.csv',usecols=['phase','start']).set_index('phase').loc['level','start'])
df.loc[len(df)]=dict(flight_id='example',route='example',idx=-1,split='example',part='example',profile='ref',novel=False,
                    mass=entry,hmed=36000,**{'T'+str(i):T0 for i in range(5)})
T=df[['T'+str(i) for i in range(5)]].to_numpy()
T=(T[:,1:]+T[:,:-1])*.5
for i in range(4):df['mid'+str(i)]=T[:,i]
L=68011.7452579
M=np.tile([.768,.771],len(df))
mass=np.repeat(df.mass.to_numpy(),2)
h=np.repeat(df.hmed.to_numpy(),2)
P=ar.pressure(h*ar.ft)
qS=.7*P*M*M*124
engines={a:FuelFlow('A320',eng=b) for a,b in [('B6','CFM56-5B6/P'),('B4','CFM56-5B4'),('IAE','V2527-A5')]}
def simulate(n):
    keep=np.ones(len(M),dtype=bool)
    left={k:mass.copy() for k in [*engines,'PS']}
    for j in range(4):
        temp=np.repeat(T[:,j],2)
        dt=L/(4*n*M*np.sqrt(1.4*287.05*temp))
        perf=grid._PerfVariables(param,P,temp,M,grid.JetA().q_fuel)
        def rate(key,x):
            if key=='PS':return grid._nominal_perf(x,perf,.025).fuel_flow
            return engines[key].at_thrust(qS*(.018+.039*(ar.g0*x/qS)**2))
        for u in range(n+1):
            if u in (0,n):
                x=left['PS']
                keep &= ((M>=limits.minimum_mach_num(P,x,param))&(M<=limits.maximum_mach_num(h,P,x,temp,M*0,param))
                         &(limits.get_excess_thrust_available(M,temp,P,x,M*0,param)>0))
            if u<n:
                for key,x in left.items():
                    x-=dt*rate(key,x-.5*dt*rate(key,x))
    return keep.reshape(-1,2).all(axis=1),{key:(mass-x).reshape(-1,2) for key,x in left.items()}
ok1,y1=simulate(4)
ok,y=simulate(8)
assert np.array_equal(ok,ok1)
df['keep']=ok
df['keep']=df.groupby(['split','idx']).keep.transform('all')
for key,z in y.items():
    df[key+'_slow'],df[key+'_fast']=z.T
    df[key]=z[:,1]-z[:,0]
    diff=(y1[key][:,1]-y1[key][:,0])-df[key]
    print(key,'grid max kg',abs(diff[df.keep]).max(),'example',df[key].iloc[-1])
    df[key+'_grid']=diff
assert df.keep.iloc[-1]
print('air',T0,'excluded',(~df.keep).sum())
print(df[df.keep].groupby(['part','novel']).agg({'route':'nunique','idx':'size','flight_id':'nunique'}))
df.to_csv(here/'scenarios.csv',index=False,float_format='%.13g')
