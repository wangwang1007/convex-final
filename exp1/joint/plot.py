"""Figures from the paired results. No benchmark code runs here."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd
import numpy as np
here=Path(__file__).resolve().parent
for p in Path('C:/Windows/Fonts').glob('msyh*.ttc'):
    font_manager.fontManager.addfont(str(p))
plt.rcParams.update({'font.family':['Microsoft YaHei','DejaVu Sans'],'axes.unicode_minus':False,
                     'axes.spines.top':False,'axes.spines.right':False,'font.size':11,
                     'axes.labelcolor':'#344A5C','text.color':'#142C40','axes.edgecolor':'#A6B8BF',
                     'xtick.color':'#344A5C','ytick.color':'#344A5C','pdf.fonttype':42})
methods=['SCQPTH','AA','KKT','AA-KKT']
names=['原版','仅 AA','仅 KKT','AA + KKT']
colors=['#525F70','#3278B8','#D57930','#00816D']
marks=['o','s','^','D']
modes={'script':'官方脚本组','paper':'论文正文组'}
pairs=[(m,e) for m in modes for e in [3,5]]
def save(fig,title,subtitle,foot,stem,handles=None):
    fig.text(.055,.965,title,va='top',fontsize=19,weight='bold')
    fig.text(.055,.90,subtitle,va='top',fontsize=11.5,color='#465E74')
    if handles:fig.legend(handles=handles,loc='upper right',bbox_to_anchor=(.982,.976),
                          frameon=False,ncol=len(handles),handlelength=1.4,columnspacing=1.25)
    fig.text(.055,.028,foot,fontsize=10.5,color='#465E74')
    for fmt in ('png','pdf'):
        fig.savefig(here/(stem+'.'+fmt),dpi=175,bbox_inches='tight',pad_inches=.22)
    plt.close(fig)

s=pd.read_csv(here/'summary.csv')
c=pd.read_csv(here/'comparisons.csv')
for k,title in [('total','前向与反向总耗时'),('forward','前向求解耗时')]:
    fig,axs=plt.subplots(2,2,figsize=(14.6,8.8))
    fig.subplots_adjust(left=.065,right=.975,top=.79,bottom=.135,wspace=.16,hspace=.44)
    for ax,(m,e) in zip(axs.flat,pairs):
        ax.set_title(f'{modes[m]}    /    容差 1e−{e}',loc='left',weight='bold',pad=9)
        ax.axhline(1,c='#9B4B48',lw=1.25,ls='--')
        ax.grid(axis='y',color='#E4EBEF')
        ax.set_axisbelow(True)
        for i,model in enumerate(methods[:3]):
            g=c[(c['mode']==m)&(c.exp==e)&(c.baseline==model)].sort_values('n')
            x=np.arange(len(g))
            y=g[k+'_speedup']
            ax.plot(x,y,marker=marks[i],ms=6,lw=2,color=colors[i])
        ax.set_xticks(x,g.n)
        ax.set_ylim(0,max(1.3,ax.get_ylim()[1]*1.05))
        ax.yaxis.set_major_locator(plt.MaxNLocator(6))
    handles=[Line2D([],[],color=colors[i],marker=marks[i],label='对比'+names[i],lw=2) for i in range(3)]
    save(fig,'联合算法加速比   /   '+title,'纵轴为对照算法耗时 ÷ 联合算法耗时。高于虚线表示联合算法更快。横轴为问题维度 n，等距列出各测试点。',
        '时间取同设置 10 个种子的批次中位数，每批 32 个问题。精修计入前向时间。各点的配对自助法区间见 comparisons.csv。','speed_'+k,handles)

g=pd.read_csv(here/'groups.csv').set_index(['mode','exp','method'])
fig,axs=plt.subplots(1,3,figsize=(15.7,6.5))
fig.subplots_adjust(left=.05,right=.99,top=.755,bottom=.20,wspace=.205)
for ax,(k,title) in zip(axs,[('x','最优解 x'),('dp','线性项梯度 ∂L/∂p'),('dQ','二次项梯度 ∂L/∂Q')]):
    ax.set_title(title,loc='left',weight='bold',pad=11)
    ax.grid(axis='y',color='#DEE5E9',which='major')
    ax.set_yscale('log')
    ax.set_xlim(-.5,3.5)
    ax.axvspan(-.5,1.5,color='#F4F7FA',zorder=-3)
    for i,model in enumerate(methods):
        v=[g.loc[(m,e,model),k+'_rel'] for m,e in pairs]
        ax.scatter(np.arange(4)+.187*(i-1.5),v,s=65,marker=marks[i],color=colors[i],zorder=3)
    ax.set_xticks(range(4),['脚本组\n1e−3','脚本组\n1e−5','正文组\n1e−3','正文组\n1e−5'])
    ax.margins(y=.14)
handles=[Line2D([],[],color=colors[i],marker=marks[i],label=names[i],lw=0,ms=8) for i in range(4)]
save(fig,'解和梯度的合并相对误差','纵轴为对数刻度，越低越好。每个点合并 8 个维度、10 个种子，共 2,560 个问题。','参考解来自高精度 OSQP。梯度以固定活跃集的解析解为参考，损失为所有解分量之和。合并误差易受少量异常值影响。','accuracy',handles)

t=pd.read_csv(here/'trace.csv')
fig,axs=plt.subplots(1,2,figsize=(14.6,6.5))
fig.subplots_adjust(left=.065,right=.975,bottom=.19,top=.75,wspace=.17)
for ax,m in zip(axs,modes):
    ax.set_title(modes[m],loc='left',weight='bold')
    ax.axhline(1,c='#9B4B48',ls='--',lw=1.1)
    ax.grid(axis='y',color='#DFE8EE')
    for i,model in enumerate(methods[:2]):
        v=t[(t['mode']==m)&(t.method==model)]
        ax.semilogy(v.iteration,v.ratio,color=colors[i],marker=marks[i],ms=4,lw=2,
                    label=('原版 / 仅 KKT' if not i else '仅 AA / 联合算法')+f'    {v.iteration.max()} 步')
    ax.legend(frameon=False,loc='upper right',fontsize=10)
    ax.set_xlabel('ADMM 迭代次数')
    ax.set_ylim(top=ax.get_ylim()[1]*100)
save(fig,'ADMM 收敛过程   /   250 维，种子 0，容差 1e−5','纵轴为整批原始与对偶残差除以各自停止阈值后的最大值。虚线表示比值为 1。','精修发生在 ADMM 停止之后，两条曲线各对应两种算法。图中只展示一个固定种子，完整数据见 batches.csv。','convergence')
