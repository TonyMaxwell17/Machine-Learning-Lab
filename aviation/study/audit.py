"""Paired A320 validation with bounded error on shared fuel-on-board readings."""
from pathlib import Path
from itertools import product
import numpy as np
import pandas as pd
from scipy.optimize import nnls
out=Path('results')
out.mkdir(exist_ok=True)
def save(rows,name):
    pd.DataFrame(rows).to_csv(out/(name+'.csv'),index=False,float_format='%.12g')
def inputs():
    d=pd.read_csv('data/a320.csv.gz')
    d['dt']=d.t1-d.t0
    assert len(d)==45015 and d.flight_id.nunique()==4074
    assert d.groupby('flight_id').split.nunique().max()==1
    return d
def screen(d,minimum=240):
    return d.loc[(d.t0>=0)&(d.t1<=d.duration)&d.dt.between(minimum,3600)].copy()
def fit(d,k):
    edges=d.duration.to_numpy()[:,None]*np.linspace(0,1,k+1)
    x=np.maximum(0,np.minimum(d.t1.to_numpy()[:,None],edges[:,1:])-
                   np.maximum(d.t0.to_numpy()[:,None],edges[:,:-1]))
    assert np.allclose(x.sum(1),d.dt)
    train=(d.split=='train').to_numpy()
    beta=nnls(x[train],d.fuel_kg.to_numpy()[train])[0]
    return x@beta,beta
def incidence(t0,t1):
    times,ix=np.unique(np.r_[t0,t1],return_inverse=True)
    B=np.eye(len(times))[ix[:len(t0)]]-np.eye(len(times))[ix[len(t0):]]
    return B
def contrast(a,b,y,B):
    v=a-b
    delta=np.array([v@(a+b-2*y),v.sum()*(a+b-2*y).sum()])
    slopes=2*np.array([np.abs(v@B).sum(),abs(v.sum())*np.abs(B.sum(0)).sum()])
    radii=np.divide(abs(delta),slopes,out=np.full(2,np.inf),where=slopes>1e-12)
    radii[abs(delta)<1e-8]=0.
    return delta,slopes,radii
def validate():
    rng=np.random.default_rng(843)
    for n in range(1,6):
        for rep in range(12):
            t=np.arange(n)*2
            B=incidence(t,t+rng.integers(1,3,n))
            a,b,y=rng.uniform(50,300,(3,n))
            delta,slope,radius=contrast(a,b,y,B)
            e=np.array(list(product([-5.,5.],repeat=B.shape[1])))
            obs=y+e@B.T
            vals=np.column_stack([((a-obs)**2-(b-obs)**2).sum(1), (a-obs).sum(1)**2-(b-obs).sum(1)**2])
            assert np.allclose(vals.min(0),delta-5*slope) and np.allclose(vals.max(0),delta+5*slope)
def paired(d,A,B,min_n=3):
    rows=[]
    for fid,g in d.groupby('flight_id'):
        if len(g)<min_n:continue
        a,b,y=g[[A,B,'fuel_kg']].to_numpy().T
        H=incidence(g.t0,g.t1)
        delta,slope,radii=contrast(a,b,y,H)
        assert (np.abs(H.sum(0))<=1).all()
        c=dict(flight_id=fid,split=g.split.iloc[0],route=g.route.iloc[0],n=len(g),
            runs=int(np.abs(H.sum(0)).sum()/2),coverage=g.dt.sum()/g.duration.iloc[0],
            fuel=y.sum(),local=delta[0],total=delta[1],rho_local=radii[0],rho_total=radii[1],
            slope_local=slope[0],slope_total=slope[1],radius=radii.min(),
            reverse=delta.prod()<0,abs_reverse=(abs(a-y).sum()-abs(b-y).sum())*delta[1]<0,
            naive_slope=4*abs(a-b).sum(),naive_total=4*len(g)*abs((a-b).sum()))
        for key,r in zip(['a','b'],[a-y,b-y]):
            c[key+'sse']=r@r
            c[key+'sum']=r.sum()
            c[key+'l1']=abs(r).sum()
            c[key+'cancel']=1-abs(r.sum())/abs(r).sum() if abs(r).sum()>0 else np.nan
        rows.append(c)
    return pd.DataFrame(rows)
def cluster(g,values,group='route',reps=5000):
    # Paired resampling of clusters with replacement, weighting flights equally.
    z=pd.DataFrame(dict(v=np.asarray(values,float),c=g[group].to_numpy())).groupby('c').v.agg(['sum','size'])
    rng=np.random.default_rng(32025)
    ix=rng.integers(len(z),size=(reps,len(z)))
    samp=z['sum'].to_numpy()[ix].sum(1)/z['size'].to_numpy()[ix].sum(1)
    return np.quantile(samp,[.025,.975])
def summary(g,case):
    lo,hi=cluster(g,g.reverse)
    f0,f1=cluster(g,g.reverse,'flight_id')
    a,b=cluster(g,g.local/g.n)
    u,v=cluster(g,g.total)
    return dict(case=case,flights=len(g),intervals=g.n.sum(),routes=g.route.nunique(),coverage=g.coverage.median(),
                aa=((g.local<0)&(g.total<0)).sum(),ab=((g.local<0)&(g.total>0)).sum(),
                ba=((g.local>0)&(g.total<0)).sum(),bb=((g.local>0)&(g.total>0)).sum(),
                ties=((g.local*g.total)==0).sum(),rev=g.reverse.sum(),share=g.reverse.mean(),lo=lo,hi=hi,
                flight_lo=f0,flight_hi=f1,abs_rev=g.abs_reverse.mean(),
                rmse_a=np.sqrt((g.asse/g.n).mean()),rmse_b=np.sqrt((g.bsse/g.n).mean()),
                sum_a=np.sqrt((g.asum**2).mean()),sum_b=np.sqrt((g.bsum**2).mean()),
                delta_local=(g.local/g.n).mean(),local_lo=a,local_hi=b,
                delta_sum=g.total.mean(),total_lo=u,total_hi=v,
                ca=g.acancel.median(),cb=g.bcancel.median(),runs=g.runs.median(),
                r_med=g.loc[g.reverse,'radius'].median())
def curve(g,case):
    outrows=[]
    for e in np.unique(np.r_[np.arange(0,51,.5),2.5]):
        ok=g.radius>e
        naive=(abs(g.local)>g.naive_slope*e)&(abs(g.total)>g.naive_total*e)
        assert not (naive&~ok).any()
        outrows.append(dict(case=case,eps=e,n=len(g),rev=(ok&g.reverse).sum(),
            same=(ok&~g.reverse).sum(),unknown=(~ok).sum(),naive=(naive&g.reverse).sum(),
            certain_local=(g.rho_local>e).sum(),certain_sum=(g.rho_total>e).sum()))
    return outrows
def main():
    validate()
    d=inputs()
    counts=[]
    for s,z in d.groupby('split'):
        for name,t in [('raw',z),('airborne',screen(z,0)),('duration',screen(z)),
                       ('three',screen(z).groupby('flight_id').filter(lambda g:len(g)>=3))]:
            counts.append(dict(split=s,stage=name,n=len(t),flights=t.flight_id.nunique(),
                       routes=t.route.nunique(),multiple100=(t.fuel_kg%100==0).mean(),short=(t.dt<300).sum()))
    save(counts,'selection')
    cs=[];coefs=[];sens=[]
    for tag,mins,k,n in [('main',240,10,3),('all',0,10,3),('strict',300,10,3),
                       ('five',240,10,5),('bins5',240,5,3),('bins20',240,20,3)]:
        t=screen(d,mins)
        for col,j in [('A',1),('B',k)]:
            t[col],beta=fit(t,j)
            coefs.extend(dict(case=tag,model=col,bin=i+1,kg_s=v) for i,v in enumerate(beta))
        train=set(t.loc[t.split=='train','route'])
        test=t.loc[t.split!='train']
        g=paired(test,'A','B',n)
        if tag=='main':
            save(g,'flight_scores')
            save(test,'interval_scores')
            for m,q in [('rank',g[g.split=='rank']),('final',g[g.split=='final']),('new_routes',g[~g.route.isin(train)]),
                        ('one_run',g[g.runs==1]),('multi_run',g[g.runs>1]),('half_coverage',g[g.coverage>=.5])]:
                if len(q):
                    sens.append(summary(q,m));cs+=curve(q,m)
        sens.append(summary(g,tag));cs+=curve(g,tag)
    save(coefs,'rates');save(sens,'sensitivity');save(cs,'certificates')
    print(pd.DataFrame(sens).round(4).to_string(index=False))
if __name__=='__main__':main()
