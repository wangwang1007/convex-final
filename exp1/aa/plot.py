"""Two figures for the standalone AA experiment."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from matplotlib import font_manager
from pathlib import Path
import numpy as np
import pandas as pd
here=Path(__file__).resolve().parent
for file in Path('C:/Windows/Fonts').glob('msyh*.ttc'):
    font_manager.fontManager.addfont(str(file))
plt.rcParams.update({'font.family':['Microsoft YaHei','DejaVu Sans'],'axes.unicode_minus':False,
                     'axes.spines.top':False,'axes.spines.right':False,'font.size':11,
                     'axes.labelcolor':'#344A5C','text.color':'#142C40','axes.edgecolor':'#A6B8BF',
                     'xtick.color':'#344A5C','ytick.color':'#344A5C','pdf.fonttype':42})
colors=['#197971','#D5782D']
s=pd.read_csv(here/'summary.csv')
t=pd.read_csv(here/'trace.csv')
def export(fig,stem):
    for fmt in ['png','pdf']:
        fig.savefig(here/(stem+'.'+fmt),dpi=180,facecolor='white')
    plt.close(fig)
def style(ax):
    ax.grid(axis='y',color='#E3EAEB',linewidth=.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0,pad=6)
def title(fig,a,b):
    fig.text(.065,.947,a,fontsize=19,weight='bold')
    fig.text(.065,.895,b,fontsize=11,color='#42596F')
fig,axs=plt.subplots(2,2,figsize=(13.8,8.6))
fig.subplots_adjust(left=.074,right=.973,bottom=.122,top=.806,hspace=.49,wspace=.15)
title(fig,'Anderson 加速对 SCQPTH 前向求解的影响','加速比 = 原版前向耗时中位数 / AA 版前向耗时中位数。高于 1 表示 AA 更快，低于 1 表示 AA 更慢。')
for ax,(mode,e) in zip(axs.flat,[('script',3),('script',5),('paper',3),('paper',5)]):
    g=s[(s['mode']==mode)&(s.exp==e)]
    x=np.arange(8)
    y=g.forward_speedup.values
    style(ax)
    top=max(1.85,max(y)*1.26)
    ax.set_ylim(0,top)
    ax.axhline(1,ls='--',lw=1.2,color='#687E8D',zorder=1)
    ax.bar(x,y,width=.66,color=[colors[int(a<1)] for a in y],zorder=2)
    for xx,yy in zip(x,y):
        ax.text(xx,yy+.025*top,f'{yy:.2f}',ha='center',fontsize=10)
    ax.set_xticks(x,g.n.astype(str))
    ax.set_title(('脚本组 · 上下界除以 n' if mode=='script' else '正文组 · 上下界不缩放')+'     |     容差 $10^{-'+str(e)+'}$',loc='left',weight='bold',pad=9)
    ax.set_ylabel('前向加速比')
    ax.set_xlabel('变量维度 n')
fig.text(.066,.028,'每组 10 个配对种子，每批 32 个问题。包括最小二乘、残差检查和回退开销。未加入 KKT 精修。',fontsize=10,color='#42596F')
export(fig,'speedup')
fig,axs=plt.subplots(2,2,figsize=(13.8,8.6))
fig.subplots_adjust(left=.09,right=.97,bottom=.12,top=.80,hspace=.5,wspace=.23)
title(fig,'高精度实验的收敛过程','纵轴为全批次中最差的残差与停止阈值之比。两个残差均低于阈值时停止，较低的曲线表示更接近满足停止条件。')
for ax,(mode,n) in zip(axs.flat,[('script',100),('script',250),('paper',100),('paper',250)]):
    g=t[(t['mode']==mode)&(t.n==n)&(t.exp==5)]
    style(ax)
    ax.set_yscale('log')
    ax.axhline(1,color='#9C6621',ls='--',lw=1.1)
    for m,c,marker,label in [('base','#536CA1','o','SCQPTH'),('aa','#148377','s','AA-SCQPTH')]:
        h=g[g.model==m]
        ax.plot(h.iteration,np.maximum(h.max_primal_ratio,h.max_dual_ratio),color=c,marker=marker,lw=2,ms=4,label=f'{label}  ({int(h.iteration.max())} 步)')
    ax.set_title(('脚本组' if mode=='script' else '正文组')+f'    |    n = {n}',loc='left',weight='bold')
    ax.set_xlabel('迭代步数')
    ax.set_ylabel('残差 / 阈值')
    ax.legend(fontsize=9,framealpha=.9,loc='best')
fig.text(.068,.025,'容差为 1e-5，种子固定为 0。曲线来自计时外单独回放，每 25 步记录一次，图中虚线为停止阈值。',fontsize=10,color='#42596F')
export(fig,'convergence')
