"""Recheck aggregation at different duration, coverage and route thresholds."""
import os
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
from audit import *
from sklearn.ensemble import HistGradientBoostingRegressor
def study():
    d=inputs();rows=[]
    for secs in [0,240,300]:
        t=screen(d,secs)
        t['B']=fit(t,10)[0]
        train=t.split=='train'
        seen=set(t.loc[train,'route'])
        X=np.column_stack([t.dt,t.duration,t.t0,t.duration-t.t1,(t.t0+t.t1)/(2*t.duration)])
        x=t.loc[train]
        model=HistGradientBoostingRegressor(max_iter=150,learning_rate=.05,max_leaf_nodes=15,
                  min_samples_leaf=50,early_stopping=False,random_state=32025)
        model.fit(X[train],x.fuel_kg/x.dt,sample_weight=x.dt**2)
        v=t.loc[~train].copy()
        v['tree']=v.dt*np.maximum(0,model.predict(X[~train]))
        g=paired(v,'tree','B')
        rows.append(summary(g,'seconds'+str(secs)))
        if secs==240:
            assert (g.reverse==pd.read_csv(out/'boost_flights.csv').reverse).all()
            for name,q in [('new',g[~g.route.isin(seen)]),('seen',g[g.route.isin(seen)]),
                        ('five',g[g.n>=5]),('contiguous',g[g.runs==1]),
                        ('half',g[g.coverage>=.5]),('less',g[g.coverage<.5])]:
                rows.append(summary(q,name))
            m=g.groupby('route').reverse.agg(['sum','size','mean'])
            m['omit_rate']=(g.reverse.sum()-m['sum'])/(len(g)-m['size'])
            save(m.reset_index(),'route_omission')
            print(m['mean'].mean(),m.omit_rate.min(),m.omit_rate.max())
    save(rows,'transfer')
    print(pd.DataFrame(rows)[['case','flights','rev','share','lo','hi','rmse_a','rmse_b','sum_a','sum_b']].round(4))
if __name__=='__main__': study()
