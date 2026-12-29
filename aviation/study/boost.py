"""Additional nonlinear baseline (run with the preparation environment)."""
import os
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
from sklearn.ensemble import HistGradientBoostingRegressor
from audit import *
def main():
    d=screen(inputs())
    d['B']=fit(d,10)[0]
    X=np.column_stack([d.dt,d.duration,d.t0,d.duration-d.t1,(d.t1+d.t0)/(2*d.duration)])
    sel=(d.split=='train').to_numpy()
    # Squared error on fuel use by weighting rate residuals with duration squared.
    model=HistGradientBoostingRegressor(max_iter=150,learning_rate=.05,max_leaf_nodes=15,
                   min_samples_leaf=50,early_stopping=False,random_state=32025)
    model.fit(X[sel],(d.fuel_kg/d.dt).to_numpy()[sel],sample_weight=d.dt.to_numpy()[sel]**2)
    z=d[~sel].copy()
    z['tree']=z.dt*np.maximum(model.predict(X[~sel]),0)
    save(z,'boost_intervals')
    g=paired(z,'tree','B')
    save(g,'boost_flights')
    r=[summary(g,'boost')]+[summary(v,k) for k,v in g.groupby('split')]
    save(r,'boost_sensitivity');save(curve(g,'boost'),'boost_certificates')
    print(pd.DataFrame(r).round(4).to_string(index=False))
if __name__=='__main__':main()
