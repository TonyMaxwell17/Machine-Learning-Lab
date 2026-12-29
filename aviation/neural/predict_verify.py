"""Run all simulator and held-out checks, or supply h_ft mass_kg T1_K T2_K T3_K T4_K.
The only supported speeds are Mach 0.768 and 0.771, over 68.012 km.
"""
import os,sys,csv
from pathlib import Path
import numpy as np
os.chdir(Path(__file__).resolve().parent)
weights=np.load('lstm_weights.npz')
params=np.load('scaling.npz')
tags=['B6','B4','IAE','PS']
def sigmoid(x):return 1/(1+np.exp(-x))
def forward(X):
    """X is (cases,4,3) with columns altitude in feet, mass in kg, temperature in K."""
    X=(X-params['mu'])/params['sd']
    estimates=[]
    for seed in [17,29,43]:
        def v(k):return weights[str(seed)+'_'+k].astype(float)
        h=np.zeros((len(X),20));c=h.copy()
        for t in range(4):
            gates=X[:,t,:]@v('rec.weight_ih_l0').T+h@v('rec.weight_hh_l0').T+v('rec.bias_ih_l0')+v('rec.bias_hh_l0')
            i,f,g,o=np.split(gates,4,axis=1)
            c=sigmoid(f)*c+sigmoid(i)*np.tanh(g)
            h=sigmoid(o)*np.tanh(c)
        estimates.append((h@v('readout.weight').T+v('readout.bias'))*params['sy']+params['my'])
    return np.mean(estimates,axis=0)
if len(sys.argv)>1:
    if len(sys.argv)!=7:raise SystemExit(__doc__)
    a,m,*temps=map(float,sys.argv[1:])
    if not (30000<=a<=38025 and 51970<=m<=70644 and 217.45<=np.mean(temps)<=239.63):
        print('Caution: extrapolation beyond at least one observed training range.')
    print('Simulated fast minus slow fuel (kg), no operational use')
    print(dict(zip(tags,forward(np.array([[[a,m,t] for t in temps]]))[0].round(6).tolist())))
    raise SystemExit()
def rows(file):
    with open(file+'.csv',encoding='utf-8-sig') as f:return list(csv.DictReader(f))
d=[r for r in rows('scenarios') if r['keep']=='True']
p=rows('scored')
assert len(p)==len(d)==13834
assert all((r['flight_id'],r['idx'],r['profile'])==(s['flight_id'],s['idx'],s['profile']) for r,s in zip(d,p))
x=np.array([[[float(r['hmed']),float(r['mass']),float(r['mid'+str(t)])] for t in range(4)] for r in d])
def read(method):return np.array([[float(r[method+'_'+k]) for k in tags] for r in p])
Y=read('sim');pr=read('LSTM')
for j,k in enumerate(tags):
    assert np.max(np.abs(Y[:,j]-np.array([float(r[k+'_fast'])-float(r[k+'_slow']) for r in d])))<1.e-8
    assert max(abs(float(r[k+'_grid'])) for r in d)<4e-8
te=np.array([r['part']=='test' for r in p])
tr=np.array([r['part']=='train' for r in p])
assert tr.sum()==4452 and te.sum()==8208
assert np.allclose(x[tr].mean((0,1)),params['mu'])
assert np.allclose(Y[tr].mean(0),params['my'])
maximum=0.
for i in range(0,len(x),512):
    maximum=max(maximum,abs(forward(x[i:i+512])-pr[i:i+512]).max())
print('Largest NumPy versus PyTorch discrepancy in kg',maximum)
assert maximum<2e-6
for method in ('OLS','Cubic','MLP','MeanLSTM','LSTM'):
    r=next(r for r in rows('metrics') if r['learner']==method and r['split']=='test' and r['target']=='all')
    e=abs(read(method)[te]-Y[te])*1000
    assert abs(e.mean()-float(r['mae_g']))<1e-7 and abs(np.quantile(e,.95)-float(r['p95_g']))<1e-7
assert (Y[te,:3]>0).sum()==71 and ((Y[te,:3]>0)&(pr[te,:3]<0)).sum()==30
assert (Y[te,3]>0).all()
mask=np.load('masked_estimates.npz')
assert np.array_equal(mask['test_indices'],np.flatnonzero(te))
for r in rows('mask'):
    e=abs(mask[r['mask']]-Y[te])*1000
    assert abs(e.mean()-float(r['mae_g']))<1e-7
q=[r for r in rows('ranges') if r['kind']=='sim']
assert len(q)==2736 and all(float(r['low'])<0<float(r['high']) for r in q)
print('Passed: split sizes, scaling, grid, four targets, five regression comparisons, masking, signs and ranges.')
