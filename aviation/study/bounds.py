"""Exact counts under bounded shared reading errors, including y_true >= 0."""
from audit import *
from scipy.optimize import linprog
def bounds(a,b,y,H,e,check=False):
    delta,slopes,_=contrast(a,b,y,H)
    v=a-b
    K=-2*np.vstack([v@H,v.sum()*H.sum(0)])
    # Positive scaling of each row improves conditioning and preserves winners.
    scale=np.maximum(1.,np.maximum(abs(delta),slopes))
    K/=scale[:,None]
    d=delta/scale
    r=slopes*e/scale
    lo=d-r;hi=d+r
    m=H.shape[1]
    def solve(obj):
        z=linprog(obj,A_ub=-H,b_ub=y,bounds=(-e,e),method='highs')
        assert z.success
        return z.fun
    if y.min()<2*e or check:
        low0,high0=lo.copy(),hi.copy()
        lo=np.array([d[j]+solve(K[j]) for j in [0,1]])
        hi=np.array([d[j]-solve(-K[j]) for j in [0,1]])
        if y.min()>=2*e:
            assert np.allclose(lo,low0) and np.allclose(hi,high0)
    tol=1e-8
    forced=(lo[0]>tol and hi[1]<-tol) or (lo[1]>tol and hi[0]<-tol)
    possible=bool(d.prod()<0)
    def joint(s):
        # Maximise t subject to s_j(d_j+K_j u)>=t and y+Hu>=0.
        A=np.vstack([np.c_[-s[:,None]*K,np.ones(2)],np.c_[-H,np.zeros(len(y))]])
        z=linprog(np.r_[np.zeros(m),-1.],A_ub=A,b_ub=np.r_[s*d,y],
                  bounds=[(-e,e)]*m+[(None,None)],method='highs')
        assert z.success
        return -z.fun
    marginal=(hi[0]>tol and lo[1]<-tol) or (hi[1]>tol and lo[0]<-tol)
    if check or (not possible and marginal):
        val=max(joint(np.array([1,-1])),joint(np.array([-1,1])))
        if check: assert (val>tol)==possible or not possible
        possible=val>tol
    assert not forced or possible
    return int(forced),int(possible),int(marginal)
def calculate(t,A,B,name):
    cases=[]
    for i,(fid,g) in enumerate(t.groupby('flight_id')):
        if len(g)<3:continue
        a,b,y=g[[A,B,'fuel_kg']].to_numpy().T
        H=incidence(g.t0,g.t1)
        prior=(1,0)
        for eps in [0,1,5,10,25,50]:
            lo,hi,marginal=bounds(a,b,y,H,eps,check=i<10)
            assert lo<=prior[0] and hi>=prior[1]
            prior=(lo,hi)
            cases.append(dict(flight_id=fid,split=g.split.iloc[0],eps=eps,lower=lo,upper=hi,
                              marginal=marginal,nonneg_active=int(y.min()<2*eps)))
    q=pd.DataFrame(cases)
    save(q,name+'_joint')
    report=[]
    for s,z in [('pooled',q),*q.groupby('split')]:
        for e,v in z.groupby('eps'):
            report.append(dict(split=s,eps=e,n=len(v),**v[['lower','upper','marginal','nonneg_active']].sum().to_dict()))
    save(report,name+'_limits')
    print(pd.DataFrame(report).to_string(index=False))
if __name__=='__main__':
    d=screen(inputs())
    d['A']=fit(d,1)[0];d['B']=fit(d,10)[0]
    calculate(d.loc[d.split!='train'],'A','B','time')
