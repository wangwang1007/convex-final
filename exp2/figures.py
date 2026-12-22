"""Redraw all figures after summarize.py. Run offline from exp2."""

if __name__ == "__main__" and not __package__:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from exp2.summarize import c, load, D, table
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np

F = D / "figures"
F.mkdir(exist_ok=True, parents=True)
ink, grey, line, blue, teal, red, yellow = "#112f4a","#597084","#dce6ea","#3574b4","#00877c","#d45837","#dc9621"
plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":10, "axes.spines.top":False,
                     "text.color":ink, "axes.labelcolor":grey, "axes.spines.right":False,
                     "axes.edgecolor":line, "xtick.color":grey, "ytick.color":grey,
                     "axes.titleweight":"bold","axes.titlelocation":"left", "axes.titlepad":11,
                     "pdf.fonttype":42, "axes.axisbelow":True})


def finish(fig, file, vector=False):
    sections = {"peer_effect": "adaptive", "lu_cost": "adaptive", "scaling": "adaptive",
                "holdout": "ablation", "controls": "ablation", "rank": "gradient", "verified": "equal"}
    out = c.ROOT / sections[file] if file in sections else F
    fig.savefig(out/(file+".png"), dpi=155, facecolor="white", bbox_inches="tight", pad_inches=.19)
    if vector:
        fig.savefig(out/(file+".pdf"), facecolor="white", bbox_inches="tight", pad_inches=.14)
    plt.close(fig)


def top(fig, title, subtitle):
    fig.text(.047, .976, title, fontsize=17, weight="bold", va="top")
    fig.text(.048, .911, subtitle, color=grey, fontsize=10, va="top")


def paper():
    s = load("summary")
    for number, (k, exp) in enumerate(((1,3),(1,5),(2,3),(2,5)), start=3):
        fig, axes = plt.subplots(2, 4, figsize=(14, 7.4), sharey=True)
        fig.subplots_adjust(left=.07,right=.985,top=.765,bottom=.114,hspace=.53,wspace=.18)
        df = s[(s.m==s.n*k)&(s.exp==exp)]
        top(fig, f"Experiment 2    /    Figure {number}     ·     m = "+("n" if k==1 else "2n")+f"     ·     tolerance $10^{{-{exp}}}$",
            "Median wall time in seconds per batch of 32 QPs. Counts under solver names show measured batches out of ten.")
        lower = 10**np.floor(np.log10(df.backward.min()))
        upper = 10**np.ceil(np.log10((df.total+df.total_err.fillna(0)).max()))
        for n, ax in zip(c.SIZES, axes.ravel()):
            block = df[df.n==n].set_index("solver")
            methods = [m for m in c.SOLVERS if m in block.index]
            pos = np.arange(len(methods))
            ax.set_yscale("log")
            ax.set_ylim(lower,upper)
            ax.set_xlim(-.55,len(methods)-.45)
            ax.grid(axis="y", color=line, lw=.7)
            ax.set_title(f"n = {n}", fontsize=11)
            for j,(col,color) in enumerate(zip(("forward","backward","total"),(blue,yellow,teal))):
                values = block.loc[methods,col].to_numpy()
                err = block.loc[methods,col+"_err"].fillna(0).to_numpy()
                ax.bar(pos+(j-1)*.243,values,width=.216,color=color,label=col.title())
                mask = np.isfinite(values)&(err>0)
                if mask.any():
                    ax.errorbar((pos+(j-1)*.243)[mask], values[mask],
                                yerr=[np.minimum(err[mask],values[mask]-lower),err[mask]],
                                fmt="none",ecolor=ink,lw=.8,capsize=1.6)
            labels = []
            for i,m in enumerate(methods):
                count = int(block.loc[m,"batches"])
                labels.append(("CVX" if m=="CVXPYLayers" else m)+"\n"+str(count)+"/10")
                if not count:
                    ax.text(i,.38,"—",transform=ax.get_xaxis_transform(),ha="center",color=grey)
            ax.set_xticks(pos,labels,fontsize=8)
            ax.tick_params(axis="y",labelsize=8)
        fig.legend(*axes[0,0].get_legend_handles_labels(),loc="upper left",ncol=3,
                   bbox_to_anchor=(.042,.876),frameon=False)
        fig.text(.048,.017,"CVX = CVXPYLayers. Bars use 1.96 × sample SD / √N as in the upstream script. A dash indicates no measurement. The paper text uses 740, the code uses 750.",fontsize=9,color=grey)
        finish(fig,f"figure{number}")


def peer_effect():
    d = load("intervention")
    d = d[d.seed==0]
    fig, axes = plt.subplots(1, 2, figsize=(11.8,5.25))
    fig.subplots_adjust(left=.08,right=.985,top=.74,bottom=.22,wspace=.24)
    top(fig,"One target QP, different neighbors", "n = 25, m = 50   /   seed 0, target index 12   /   fixed iteration budgets, all batches have 32 entries")
    for ax,col,title in zip(axes,("rho","primal"),("Penalty for the target","Primal residual of the target")):
        for label,g,neighbors,color,marker,style in [
                ("Original · mixed batch","G0","peers",red,"o","-"),
                ("Original · 32 copies","G0","copies",blue,"s","-"),
                ("Local · mixed batch","G2","peers",teal,"x","--")]:
            part = d[(d.group==g)&(d.peers==neighbors)]
            ax.plot(range(4),part[col],color=color,label=label,marker=marker,ls=style,lw=2,
                    markersize=7,markerfacecolor="white",markeredgewidth=1.8)
        ax.set_title(title)
        ax.grid(axis="y",color=line,lw=.75)
        ax.set_xticks(range(4),["200","201","251","401"])
        ax.set_xlabel("Completed steps (selected checkpoints)")
        if col=="primal":
            ax.set_yscale("log")
        ax.axvline(1, color=grey, ls=":",lw=.9)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="lower center",ncol=3,frameon=False,
               bbox_to_anchor=(.5,.005))
    finish(fig,"peer_effect",True)


def costs():
    d = load("profile_summary").set_index("group")
    lu = load("lu_cost")
    fig, axes = plt.subplots(1,2,figsize=(12,5.5))
    fig.subplots_adjust(left=.074, right=.98, bottom=.19, top=.73, wspace=.24)
    top(fig,"Where does refactorization pay off?",
        "Left: original threshold, 24 instrumented batches per variant. Right: calibration on seeds 0 and 1, including indexing and writes.")
    a,b = axes
    a.bar(d.index,100*d.share,color=[red,blue,teal,teal],width=.6)
    a.set_ylim(0,max(d.share)*135)
    a.set_title("Repeated LU as a share of total time")
    a.yaxis.set_major_formatter(FuncFormatter(lambda y,pos:f"{y:.1f}%"))
    for i,(idx,row) in enumerate(d.iterrows()):
        a.text(i,row.share*100+.035,f"{row.share:.2%}\n{int(row.refactors):,} matrices",ha="center",fontsize=9)
    a.set_xlabel("G0 / G1 use batch triggers. G2 / G3 use local triggers.")
    b.axhline(1,color=ink,ls=":",lw=1.3)
    for n,color in zip((25,50,100,250),(red,yellow,blue,teal)):
        f = lu[lu.n==n].groupby("changed")[["subset","all"]].median()
        b.plot(f.index, f["subset"]/f["all"],color=color,lw=2,marker=".",label=f"n = {n}")
    b.set_title("Subset time / full LU time")
    b.set_xlabel("Changed matrices per batch of 32")
    b.set_xticks([1,4,8,12,16,20,24,28,32])
    b.legend(ncol=2,frameon=False,fontsize=9,loc="upper left")
    for ax in axes:
        ax.grid(axis="y",color=line,lw=.75)
    finish(fig,"lu_cost")


def scaling():
    data = load("scaling")
    methods = ["G0","G3","canonical-G0","canonical-G3"]
    fig,axes = plt.subplots(1,2,figsize=(12,5.5))
    fig.subplots_adjust(left=.074,right=.98,top=.74,bottom=.23,wspace=.21)
    top(fig,"Same feasible set, different constraint units",
        "Median relative error across 20 batches per method. Canonical rows have unit infinity norm in both the forward and backward passes.")
    for a,key,title in zip(axes,("x_rel","dp_rel"),("Primal solution","Gradient with respect to p")):
        a.set_title(title)
        for i,(spread,color,label) in enumerate([(0,blue,"Original units"),(3,red,"Row multipliers from 0.001 to 1,000")]):
            v=data[data.spread==spread].groupby("solver")[key].median().loc[methods]
            a.bar(np.arange(4)+.175*(2*i-1),v,width=.32,color=color,label=label)
        a.set_yscale("log")
        a.set_ylim((1e-6,1e-4) if key=="x_rel" else (1e-3,1))
        a.set_xticks(range(4),["G0","G3","Canonical\nG0","Canonical\nG3"])
        a.grid(axis="y",color=line)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="lower center",ncol=2,frameon=False,bbox_to_anchor=(.5,.025))
    finish(fig,"scaling",True)


def validation():
    h=load("holdout_overall")
    labels=["Original","G0","Fixed","Batch, τ=2","Live, τ=2","Local, τ=2"]
    names=["SCQPTH","G0","fixed","G0-t2-rescaled","live-t2-rescaled","G3-t2-rescaled"]
    fig,axes=plt.subplots(1,2,figsize=(12,6),sharey=True)
    fig.subplots_adjust(left=.157,top=.75,bottom=.15,right=.98,wspace=.09)
    top(fig,"Batched QP timing on fresh seeds",
        "30 batches per method and tolerance. Local, live and batch variants with τ = 2 all rescale the dual state after a penalty change.")
    for a,e in zip(axes,(3,5)):
        b=h[h.exp==e].set_index("solver").loc[names]
        a.set_title(f"Tolerance $10^{{-{e}}}$")
        colors=[grey,grey,grey,blue,blue,teal]
        y=np.arange(len(names))
        a.barh(y,b.forward,color=colors,height=.63,label="Forward")
        a.barh(y,b.backward,left=b.forward,color=yellow,height=.63,label="Backward")
        a.set_xlim(0,b.total.max()*1.19)
        for idx,v in enumerate(b.total):
            a.text(v+b.total.max()*.018,idx,f"{v:.2f}",va="center",fontsize=9)
        a.set_xlabel("Summed forward + backward time (s)")
        a.set_yticks(y,labels)
        a.grid(axis="x",color=line)
    axes[0].invert_yaxis()
    fig.text(.155,.021,"Gold segments show backward time. All other segments show forward time. The two panels use different horizontal scales.",fontsize=9,color=grey)
    finish(fig,"holdout",True)


if __name__ == "__main__":
    paper()
    peer_effect()
    costs()
    scaling()
    if table("holdout_overall").exists():
        validation()
