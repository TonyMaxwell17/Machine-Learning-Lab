"""Export ordinary NumPy arrays for independent forward calculation."""
from pathlib import Path
import os,torch,numpy as np
os.chdir(Path(__file__).resolve().parent)
weights={}
for seed in (17,29,43):
    p=torch.load('LSTM_'+str(seed)+'.pt',weights_only=True,map_location='cpu')
    for k,t in p.items():weights[str(seed)+'_'+k]=t.numpy()
np.savez('lstm_weights.npz',**weights)
