import os
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
sizes=[10,25,50,100,250,500,740,1000]
methods=['SCQPTH','LQP','QPTH','Cvxpylayers']
colors=['#E69F00','#56B4E9','#999999']
times=['backward','forward','total']
for mode in ['script','paper']:
    folder=Path('results')/mode
    if not (folder/'raw.csv').exists():continue
    data=pd.read_csv(folder/'raw.csv')
    assert not data.duplicated(['n','exp','solver','seed']).any()
    assert np.allclose(data.forward+data.backward,data.total)
    assert (data[times]>0).all().all()
    rows=[]
    for exp in [3,5]:
        fig,axs=plt.subplots(2,4,figsize=(15,7.6))
        for ax,n in zip(axs.flat,sizes):
            names=methods[:4 if n<=500 else 3]
            g=data[(data.n==n)&(data.exp==exp)]
            ax.set_title(f'n = {n}',weight='bold',size=12)
            if len(g)!=10*len(names):
                ax.text(.5,.5,f'{len(g)} / {10*len(names)} runs',ha='center',transform=ax.transAxes)
                ax.set_axis_off()
                continue
            assert set(g.solver)==set(names)
            for j,k in enumerate(names):
                part=g[g.solver==k]
                assert sorted(part.seed)==list(range(10))
                med=part[times].median()
                err=1.96*part[times].std()/np.sqrt(10)
                rows.append(dict(n=n,tol=10.**-exp,solver=k,**med.to_dict(),**err.add_suffix('_err').to_dict(),
                              finite_batches=part.finite.sum(),max_violation=part.max_violation.max(),warning_batches=part.warnings.notna().sum()))
                ax.bar(j+np.arange(-1,2)*.22,med,width=.21,yerr=err,color=colors,error_kw=dict(lw=.65,capsize=1))
            ax.set_yscale('log')
            ax.set_ylim(10.**np.floor(np.log10(g.backward.min())),10.**np.ceil(np.log10(g.total.max())))
            ax.set_xticks(range(len(names)),names,fontsize=8)
            ax.set_ylabel('Time (s)')
            ax.grid(axis='y',alpha=.2)
            ax.set_axisbelow(True)
            ax.spines[['top','right']].set_visible(False)
        bounds='bounds divided by n' if mode=='script' else 'unscaled bounds'
        fig.suptitle(f'Box-constrained QPs   /   {bounds}   /   tolerance $10^{{-{exp}}}$',size=16,y=.98)
        fig.legend([Patch(color=c) for c in colors],[k.title() for k in times],loc='upper center',bbox_to_anchor=(.5,.93),ncol=3,frameon=False)
        fig.tight_layout(rect=[0,.01,1,.89],w_pad=1.1,h_pad=2)
        for fmt in ['png','pdf']:
            fig.savefig(folder/f'Figure{1 if exp==3 else 2}.{fmt}',dpi=180)
        plt.close(fig)
    table=pd.DataFrame(rows)
    table.to_csv(folder/'summary.csv',index=False)
    print(mode,len(data),'of 600',len(table),'complete groups',sum(data.finite==0),'nonfinite batches')
    if len(data)==600:assert len(table)==60
