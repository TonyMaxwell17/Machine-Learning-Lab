"""Additional A320 tests using ACARS Mach and ADS-B level-flight windows."""
import sys
from bounds import calculate
from audit import *
from openap import aero as ar,FuelFlow
from pycontrails.models.ps_model import ps_grid as grid,ps_operational_limits as limits
from pycontrails.models.ps_model.ps_aircraft_params import load_aircraft_engine_params
param=load_aircraft_engine_params()['A320']
engine=FuelFlow('A320',eng='CFM56-5B6/P')
def prepare(stages):
    d=screen(inputs())
    d['A']=fit(d,1)[0];d['B']=fit(d,10)[0]
    parts=[];counts=[]
    for s in stages:
        st=pd.read_csv('data/'+s+'_states.csv.gz')
        z=d.loc[d.split==s].merge(st,on='idx',validate='1:1')
        assert len(z)==(d.split==s).sum()
        z['mach']=(z.m0+z.m1)/2
        z['swing']=(z.m0-z.m1).abs()
        for name,ok in [('timing',z.dt>0),('mach',z.m0.between(.72,.82)&z.m1.between(.72,.82)),
               ('altitude',z.hmed.between(30000,39000)),('adsb', (z.gap<=60)&(z.span<=200)),
               ('stable',z.swing<=.0100001)]:
            z=z.loc[ok.reindex(z.index)]
            counts.append(dict(split=s,stage=name,n=len(z),flights=z.flight_id.nunique()))
        parts.append(z)
    z=pd.concat(parts).copy()
    h=z.hmed.to_numpy()*ar.ft
    M=z.mach.to_numpy()
    p=ar.pressure(h);T=ar.temperature(h)
    z['speed']=ar.vsound(h)*M
    dt=z.dt.to_numpy()
    for mass in [60,64,68]:
        m=np.full(len(z),mass*1000.)
        qS=.5*ar.density(h)*z.speed.to_numpy()**2*124
        cl=m*ar.g0/qS
        c=np.cos(np.deg2rad(25))
        wd=20*np.maximum(0,M-(.95/c-.12/c**2-.1*cl/c**3-.108))**4
        for tag,wd0 in [('OA',0),('W',wd)]:
            z[tag+str(mass)]=engine.at_thrust(qS*(.018+.039*cl**2+wd0))*dt
        perf=grid._PerfVariables(param,p,T,M,grid.JetA().q_fuel)
        z['PS'+str(mass)]=grid._nominal_perf(m,perf,.025).fuel_flow*dt
        z['ok'+str(mass)]=(M>=limits.minimum_mach_num(p,m,param))&(M<=limits.maximum_mach_num(h/ar.ft,p,m,T,M*0,param))&(limits.get_excess_thrust_available(M,T,p,m,M*0,param)>0)
    z=z[z.ok60&z.ok64&z.ok68].copy()
    for s,g in z.groupby('split'):
        counts.append(dict(split=s,stage='common_envelope',n=len(g),flights=g.flight_id.nunique()))
    save(counts,'physical_selection')
    return z
def main(stages):
    z=prepare(stages)
    r=[];cs=[];scores=[];metrics=[]
    for s,v0 in [('pooled',z),*z.groupby('split')]:
        g=v0.groupby('flight_id').filter(lambda q:len(q)>=3)
        for key in ['A','B','OA60','OA64','OA68','W64','PS60','PS64','PS68']:
            e=g[key]-g.fuel_kg
            grp=g.flight_id
            metrics.append(dict(split=s,model=key,n=len(g),flights=grp.nunique(),
                              bias=e.groupby(grp).mean().mean(),
                              mae=e.abs().groupby(grp).mean().mean(),
                              rmse=np.sqrt(e.pow(2).groupby(grp).mean().mean()),
                              pooled_rmse=np.sqrt(e.pow(2).mean()),
                              total_rmse=np.sqrt(e.groupby(grp).sum().pow(2).mean())))
    for name,x,a,b in [('OA_PS',z,'OA64','PS64'),('rank',z[z.split=='rank'],'OA64','PS64'),
                 ('final',z[z.split=='final'],'OA64','PS64'),('low',z,'OA60','PS60'),
                 ('high',z,'OA68','PS68'),('wave',z,'W64','PS64'),
                 ('tight',z[(z.gap<=30)&(z.span<=100)&(z.swing<=.0050001)],'OA64','PS64'),
                 ('time',z,'A','B'),('OA_time',z,'OA64','B'),('PS_time',z,'PS64','B')]:
        if not len(x):continue
        g=paired(x,a,b)
        if name=='OA_PS':save(g,'physical_flights')
        r.append(summary(g,name));cs+=curve(g,name)
        scores.append(g[['flight_id','reverse','radius']].assign(case=name))
    if len(stages)==2:
        factors={}
        for k in ['OA64','PS64']:
            a=z.loc[z.split=='rank']
            factors[k]=a.fuel_kg.sum()/a[k].sum()
            z[k+'scaled']=z[k]*factors[k]
        save([factors],'scales')
        g=paired(z[z.split=='final'],'OA64scaled','PS64scaled')
        r.append(summary(g,'scaled_final'))
        calculate(z,'OA64','PS64','physical')
    save(z,'physical_intervals');save(metrics,'physical_metrics')
    save(pd.concat(scores),'physical_comparison')
    save(r,'physical_sensitivity');save(cs,'physical_certificates')
    print(pd.DataFrame(r).round(4).to_string(index=False))
if __name__=='__main__':main(sys.argv[1:] or ['rank','final'])
