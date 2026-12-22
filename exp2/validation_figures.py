"""Figures for gradient accuracy, balanced ablations and verified solves."""

if __name__ == "__main__" and not __package__:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from exp2.figures import plt,np,load,top,finish,ink,grey,teal,blue,red,line,yellow
from matplotlib.ticker import FuncFormatter


def rank():
    fig,ax=plt.subplots(1,2,figsize=(12.4,5.55))
    fig.subplots_adjust(left=.073,right=.98,top=.735,bottom=.24,wspace=.265)
    top(fig,"When the constraint matrix loses a direction",
        "Left: same optimum and active constraint throughout. Right: 960 QPs with a shared forward solution and an independent reference.")
    example=load("counterexample")
    a,b=ax
    a.set_title("Sensitivity of the second coordinate")
    for label,name,color,marker in [("Original","original",red,"o"),("Compact","compact",teal,"s")]:
        vals=example[example.method==name]
        a.plot(range(len(vals)),vals.dp2,color=color,marker=marker,lw=2,label=label,ms=6,markerfacecolor="white")
    a.set_xticks(range(9),["0"]+[r"$10^{%d}$"%i for i in (-8,-6,-5,-4,-3,-2,-1,0)],fontsize=9)
    a.set_xlabel(r"Second entry $\delta$ in row $(1,\delta)$")
    a.set_ylabel(r"$\partial x_2/\partial p_2$")
    a.set_ylim(-1.12,.12)
    a.text(.15,-.87,"Analytic derivative = −1",color=teal,weight="bold",fontsize=10)
    b.set_title("Median relative error in the p gradient")
    d=load("rank_summary")
    vals=d[d.split=="test"].pivot(index="stratum",columns="method",values="dp_median")
    b.set_yscale("log")
    b.set_ylim(1e-16,15)
    for j,(cat,nlab) in enumerate([("full","871"),("deficient","89")]):
        for offset,m,color in [(-.165,"original",red),(.165,"compact",teal)]:
            y=vals.loc[cat,m]
            b.bar(j+offset,y,width=.295,color=color)
            b.text(j+offset,y*2.2,f"{y:.2g}",ha="center",fontsize=10,color=ink)
    b.set_xticks([0,1],["Full column rank\n871 problems","Rank deficient\n89 problems"])
    b.set_yticks([10.**k for k in (-15,-12,-9,-6,-3,0)])
    for x in ax:
        x.grid(axis="y",color=line)
    fig.legend(*a.get_legend_handles_labels(),loc="lower center",ncol=2,frameon=False,bbox_to_anchor=(.5,.035))
    finish(fig,"rank",True)


def controls():
    fig,ax=plt.subplots(1,2,figsize=(12.1,5.2))
    fig.subplots_adjust(left=.18,right=.98,top=.72,bottom=.22,wspace=.15)
    top(fig,"Which part of the update saves work?",
        "Same threshold (2) and multiplier rescaling in every row. Each batch was timed four times in rotating order at tolerance 10⁻⁵.")
    data=load("factor_nominal_summary")
    data=data[data.target==5].sort_values("group")
    y=np.arange(4)
    labels=["Batch  /  full LU","Batch  /  selective LU","Local  /  full LU","Local  /  selective LU"]
    for a,k,title in zip(ax,["refactors","total"],["Matrices refactorized","Forward + backward time (s)"]):
        a.barh(y,data[k],height=.56,color=[blue,blue,teal,teal])
        a.set_yticks(y,labels if a==ax[0] else [])
        a.set_xlim(0,1.24*data[k].max())
        a.invert_yaxis()
        for i,v in enumerate(data[k]):
            a.text(v+.025*data[k].max(),i,f"{v:,.0f}" if k=="refactors" else f"{v:.3f}",va="center")
        a.set_title(title)
        a.grid(axis="x",color=line)
    fig.text(.18,.058,"30 paired batches, 32 problems each. Values are sums of within-batch medians. Initial LU is excluded from the count.",color=grey,fontsize=9)
    finish(fig,"controls",True)


def checks():
    d=load("tested")
    s=d[d.split=="test"]
    names=["SCQPTH","G0-t2-rescaled","G3-t2-rescaled","verified-batch","verified-local"]
    labels=["Original","Batch + rescaling","Local + rescaling","Verified batch","Verified local"]
    fig,ax=plt.subplots(1,2,figsize=(12.4,5.6))
    fig.subplots_adjust(left=.185,right=.975,top=.73,bottom=.22,wspace=.17)
    top(fig,"Solution accuracy and gradient accuracy",
        "Fresh seeds 50–54. A batch passes only if all 32 relative solution errors are at most 10⁻⁵. Gradient errors are checked separately.")
    y=np.arange(5)
    for i,a in enumerate(ax):
        key="passed" if i==0 else "dp_rel"
        v=s.groupby("method")[key]
        v=(v.sum() if i==0 else v.max()).loc[names]
        if i==1:
            a.set_xscale("log")
        a.barh(y,v,color=[grey,blue,blue,teal,teal],height=.64)
        a.set_yticks(y,labels if i==0 else [])
        a.set_xlim((0,36) if i==0 else (1e-15,1e2))
        a.invert_yaxis()
        a.set_title("Passing batches out of 30" if i==0 else "Worst batch error in the p gradient")
        a.grid(axis="x",color=line)
        for j,val in enumerate(v):
            a.text(val+.6 if i==0 else val*1.9,j,str(int(val)) if i==0 else f"{val:.2g}",va="center",fontsize=9)
    fig.text(.185,.07,"The verified variants check a candidate active set, retry uncertain instances and share factors with the backward pass.",color=grey,fontsize=9)
    finish(fig,"verified",True)


if __name__=="__main__":
    rank()
    controls()
    checks()
