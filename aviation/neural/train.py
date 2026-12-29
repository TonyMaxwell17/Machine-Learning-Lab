"""CPU PyTorch. Inputs are scenario features only. Labels are paired simulator outputs."""
import numpy as np,torch,copy,csv,os,sys
from torch import nn
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
torch.backends.mkldnn.enabled=False
print(sys.version,torch.__version__,np.__version__)
def save(fn,rows):
    with open(fn+'.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
d=[r for r in csv.DictReader(open('scenarios.csv')) if r['keep']=='True']
def arr(cols):return np.array([[float(r[k]) for k in cols] for r in d])
tags='B6 B4 IAE PS'.split()
Y=arr(tags)
x0=np.repeat(arr(['hmed','mass'])[:,None,:],4,axis=1)
X=np.concatenate((x0,arr(['mid'+str(i) for i in range(4)])[:,:,None]),axis=2)
tr,dev,te=[[i for i,r in enumerate(d) if r['part']==k] for k in ('train','dev','test')]
assert len(set(r['flight_id'] for r in d))==607 and not set(d[i]['flight_id'] for i in te)&set(d[i]['flight_id'] for i in tr+dev)
assert not set(d[i]['route'] for i in dev)&set(d[i]['route'] for i in tr)
mu=X[tr].mean((0,1));sd=X[tr].std((0,1));my=Y[tr].mean(0);sy=Y[tr].std(0)
np.savez('scaling.npz',mu=mu,sd=sd,my=my,sy=sy)
x=torch.tensor((X-mu)/sd,dtype=torch.float32)
y=torch.tensor((Y-my)/sy,dtype=torch.float32)
class Net(nn.Module):
    def __init__(self,typ):
        super().__init__()
        self.typ=typ
        if typ=='MLP':
            self.layers=nn.Sequential(nn.Linear(6,40),nn.Tanh(),nn.Linear(40,40),nn.Tanh(),nn.Linear(40,4))
        else:
            self.rec=nn.LSTM(3,20,batch_first=True)
            self.readout=nn.Linear(20,4)
    def forward(self,a):
        if self.typ=='MLP':return self.layers(torch.cat([a[:,0,:2],a[:,:,2]],1))
        if self.typ=='MeanLSTM':a=a.mean(1,keepdim=True).expand(-1,4,-1)
        return self.readout(self.rec(a)[0][:,-1])
feat=np.column_stack((np.ones(len(x)),X[:,0,:2],X[:,:,2]))
coeff=np.linalg.lstsq(feat[tr],Y[tr],rcond=None)[0]
pred={'OLS':feat@coeff}
np.save('linear.npy',coeff)
hist=[];summary=[]
for typ in ['LSTM','MLP','MeanLSTM']:
    reps=[]
    for seed in [17,29,43]:
        torch.manual_seed(seed)
        net=Net(typ)
        opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.0001)
        best=float('inf')
        for epoch in range(1,121):
            net.train()
            subset=torch.tensor(tr)[torch.randperm(len(tr))]
            for b in subset.split(128):
                opt.zero_grad();loss=(net(x[b])-y[b]).square().mean();loss.backward();opt.step()
            net.eval()
            with torch.no_grad():
                val=(net(x[dev])-y[dev]).square().mean().item()
                train=(net(x[tr])-y[tr]).square().mean().item()
            hist.append(dict(model=typ,seed=seed,epoch=epoch,train=train,dev=val))
            if val<best:
                best=val;weights=copy.deepcopy(net.state_dict());chosen=epoch
            if epoch-chosen>=16:break
        fn=typ+'_'+str(seed)+'.pt'
        torch.save(weights,fn)
        net.load_state_dict(torch.load(fn,weights_only=True))
        with torch.no_grad():pr=net(x).numpy()*sy+my
        reps.append(pr)
        row=dict(model=typ,seed=seed,parameters=sum(a.numel() for a in net.parameters()),epoch=chosen,dev_mse=best,test_mae_g=1000*np.abs(pr[te]-Y[te]).mean())
        print(row,flush=True);summary.append(row)
    pred[typ]=np.mean(reps,axis=0)
    np.save(typ+'_runs.npy',np.array(reps))
save('epochs',hist);save('fit',summary)
out=[]
for i,r in enumerate(d):
    z={k:r[k] for k in ['flight_id','split','idx','route','part','novel','profile','hmed','mass']}
    for name,v in dict(sim=Y,**pred).items():
        for j,code in enumerate(tags):z[name+'_'+code]=v[i,j]
    out.append(z)
save('predictions',out)
# Masking diagnostics. All rules fitted on training rows only.
H=(X[:,0,0]-36000.)/1000
Z=np.column_stack([np.ones(len(H)),H,np.maximum(0,H)])
coef=np.linalg.lstsq(Z[tr],X[tr,:,2].mean(1),rcond=None)[0]
print('K coefficients',coef,'mean absolute error K',np.abs(Z[te]@coef-X[te,:,2].mean(1)).mean())
np.savetxt('weather_coefficients.txt',coef)
ref={(r['split'],r['idx']):i for i,r in enumerate(d) if r['profile']=='p50'}
out=[];allmasked={}
for missing in ['temp','mass','both']:
    v=X[te].copy()
    if missing in ('temp','both'):v[:,:,2]=(Z[te]@coef)[:,None]
    if missing in ('mass','both'):v[:,:,1]=X[[ref[d[i]['split'],d[i]['idx']] for i in te],:,1]
    reps=[]
    for seed in (17,29,43):
        net=Net('LSTM')
        net.load_state_dict(torch.load('LSTM_'+str(seed)+'.pt',weights_only=True));net.eval()
        with torch.no_grad():reps.append(net(torch.tensor((v-mu)/sd,dtype=torch.float32)).numpy()*sy+my)
    allmasked[missing]=np.mean(reps,axis=0)
    err=(allmasked[missing]-Y[te])*1e3
    row=dict(mask=missing,mae_g=abs(err).mean(),p95_g=np.quantile(abs(err),.95),flips=(np.sign(allmasked[missing])!=np.sign(Y[te])).sum())
    print(row);out.append(row)
save('mask',out)
np.savez('masked_estimates.npz',test_indices=te,**allmasked)
