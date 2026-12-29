from pathlib import Path
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd,numpy as np
from matplotlib.ticker import FixedLocator,FixedFormatter
os.chdir(Path(__file__).resolve().parent)
plt.rcParams.update({'font.family':'Arial','font.size':9,'pdf.fonttype':42,'axes.linewidth':.7,'xtick.major.width':.7,'ytick.major.width':.7,'axes.titleweight':'bold','axes.titlesize':9.5,'legend.fontsize':8.3})
f,ax=plt.subplots(1,2,figsize=(170/25.4,3.15))
f.subplots_adjust(left=.084,bottom=.34,right=.975,top=.86,wspace=.23)
z=pd.read_csv('scored.csv').query("part=='test'")
def vals(model):return z[[model+'_'+k for k in ['B6','B4','IAE','PS']]].to_numpy()
Y=vals('sim')
a,b=ax
for u in ax:
    u.set_xscale('log');u.set_ylim(-.5,102)
    u.set_yticks([0,25,50,75,100])
    u.tick_params(length=3,pad=3)
    u.grid(axis='y',color='.86',linewidth=.5)
    u.set_xlabel('Absolute error in fuel difference (g)',labelpad=5)
    u.set_axisbelow(True)
def ticks(u,powers):
    u.xaxis.set_major_locator(FixedLocator(10.**np.array(powers)))
    u.xaxis.set_major_formatter(FixedFormatter([f'{10.**i:g}' for i in powers]))
    u.minorticks_off()
    u.set_xlim(10.**min(powers),10.**max(powers))
ticks(a,range(-3,3));ticks(b,range(-2,4))
a.set_ylabel('Share at or below threshold (%)')
a.set_title('(a)  Regression models',loc='left',pad=7)
b.set_title('(b)  Inputs withheld from LSTM',loc='left',pad=7)
def line(u,p,name,sty,c,width):
    x=np.sort(abs(p-Y).ravel()*1000)
    u.plot(x,np.arange(1,len(x)+1)*100/len(x),ls=sty,label=name,color=c,lw=width)
for name,label,ls,c,w in [('OLS','Linear','--','.35',1.1),('MLP','Feedforward',':','black',1.5),('Cubic','Cubic','-.','.47',1.25),('LSTM','LSTM','-','black',1.1)]:
    line(a,vals(name),label,ls,c,w)
mask=np.load('masked_estimates.npz')
assert (mask['test_indices']==z.index).all()
line(b,vals('LSTM'),'None','-','black',1.1)
line(b,mask['temp'],'Temperature','--','.35',1.2)
line(b,mask['mass'],'Mass',':','black',1.55)
line(b,mask['both'],'Both','-.','.45',1.2)
for u in ax:u.legend(loc='upper center',bbox_to_anchor=(.5,-.29),ncol=2,frameon=False,borderpad=.2,labelspacing=.32,handlelength=2.4)
f.savefig('../figures/surrogate.pdf')
