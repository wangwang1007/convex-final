"""Time profiles and matched accuracy comparisons."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager,colors as mplc
import numpy as np
import pandas as pd
here=Path(__file__).resolve().parent
for p in Path('C:/Windows/Fonts').glob('msyh*.ttc'):
    font_manager.fontManager.addfont(str(p))
plt.rcParams.update({'font.family':['Microsoft YaHei','DejaVu Sans'],'axes.unicode_minus':False,
                     'axes.spines.top':False,'axes.spines.right':False,'font.size':11,
                     'axes.labelcolor':'#344A5C','text.color':'#142C40','axes.edgecolor':'#A6B8BF',
                     'xtick.color':'#344A5C','ytick.color':'#344A5C','pdf.fonttype':42})
methods=['SCQPTH','LQP','QPTH','Cvxpylayers','AA-KKT']
labels=['SCQPTH','LQP','QPTH','CVXPYLayers','AA-KKT-SCQPTH']
colors=['#627285','#D36B1A','#3369B8','#8A63AD','#00795E']
marks=['s','^','o','v','D']
modes={'script':'官方脚本组','paper':'论文正文组'}
pairs=[(m,e) for m in modes for e in [3,5]]
s=pd.read_csv(here/'summary.csv')
c=pd.read_csv(here/'comparisons.csv')
sizes=sorted(s.n.unique())
def export(fig,title,sub,foot,name):
    fig.text(.052,.973,title,fontsize=19,weight='bold',va='top')
    fig.text(.052,.911,sub,fontsize=11.5,va='top',color='#4B6277')
    fig.text(.052,.023,foot,fontsize=10.5,color='#4B6277')
    for fmt in ['png','pdf']:
        fig.savefig(here/(name+'.'+fmt),dpi=180,bbox_inches='tight',pad_inches=.24)
    plt.close(fig)

fig,axs=plt.subplots(2,2,figsize=(15,9.8))
fig.subplots_adjust(left=.074,right=.976,top=.765,bottom=.11,hspace=.45,wspace=.16)
for ax,(m,e) in zip(axs.flat,pairs):
    ax.set_title(f'{modes[m]}     /     容差 1e−{e}',loc='left',weight='bold',pad=10)
    ax.grid(axis='y',which='major',color='#DFE8EF')
    ax.set_axisbelow(True)
    for i,method in enumerate(methods):
        g=s[(s['mode']==m)&(s.exp==e)&(s.method==method)].sort_values('n')
        ax.semilogy(range(len(g)),g.total,marker=marks[i],color=colors[i],lw=2.9 if i==4 else 1.65,
                    ms=7 if i==4 else 5.7,label=labels[i],markeredgewidth=.65,markeredgecolor='white')
    ax.set_xticks(range(8),sizes)
    ax.set_ylim(.002,375)
    ax.set_yticks([.01,.1,1,10,100],['0.01','0.1','1','10','100'])
    ax.minorticks_off()
fig.legend(*axs[0,0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,.875),ncol=5,frameon=False)
export(fig,'五种算法的前向与反向总耗时','纵轴为每批耗时中位数，单位秒，对数刻度，越低越好。横轴为问题维度，各测试点等距排列。',
       '每个点包含 10 个配对种子，每批 32 个问题。CVXPYLayers 测试至 500 维。AA-KKT-SCQPTH 的前向耗时包含精修。','time')

fig,axs=plt.subplots(2,2,figsize=(15,9.7))
fig.subplots_adjust(left=.119,right=.98,top=.826,bottom=.17,hspace=.49,wspace=.29)
cmap=mplc.LinearSegmentedColormap.from_list('adv',['#A54719','#F5C79F','#F6F7F6','#91D4BA','#006452'])
norm=mplc.Normalize(-2,2)
for ax,(m,e) in zip(axs.flat,pairs):
    a=c[(c['mode']==m)&(c.exp==e)].pivot(index='baseline',columns='n',values='total_speedup').reindex(methods[:4])
    im=ax.imshow(np.log2(a.to_numpy()),cmap=cmap,norm=norm,aspect='auto')
    ax.set_title(f'{modes[m]}     /     容差 1e−{e}',loc='left',weight='bold',pad=10)
    ax.set_xticks(range(8),sizes)
    ax.set_yticks(range(4),labels[:4])
    ax.tick_params(length=0,pad=7)
    for i in range(4):
        for j in range(8):
            x=a.iloc[i,j]
            ax.text(j,i,'—' if pd.isna(x) else f'{x:.2f}',ha='center',va='center',fontsize=10.5,
                    color='white' if abs(np.log2(x))>1.63 else '#182F40',weight='bold' if x>1 else 'normal')
    for spine in ax.spines.values():spine.set_visible(False)
cb=fig.colorbar(im,cax=fig.add_axes([.29,.091,.45,.019]),orientation='horizontal')
cb.set_ticks([-2,-1,0,1,2],labels=['≤ 0.25','0.5','1','2','≥ 4'])
export(fig,'联合算法相对各对照的加速比','各格为对照总耗时中位数 ÷ 联合总耗时中位数。绿色大于 1，联合版更快。橙色小于 1，对照更快。',
       '横轴为问题维度。颜色在 0.25 和 4 处截断，数字显示实际比值。横线表示该维度未测试，逐设置配对区间见 comparisons.csv。','speedup')

g=pd.read_csv(here/'groups500.csv')
fig,axs=plt.subplots(1,3,figsize=(15.4,6.9))
fig.subplots_adjust(left=.06,right=.98,top=.715,bottom=.19,wspace=.22)
for ax,(k,title) in zip(axs,[('x','解 x'),('dp','线性项梯度 ∂L/∂p'),('dQ','二次项梯度 ∂L/∂Q')]):
    ax.set_title(title,loc='left',weight='bold',pad=10)
    ax.axvspan(-.5,1.5,color='#F3F6F9',zorder=-2)
    ax.set_yscale('log')
    ax.grid(axis='y',color='#DCE6EE')
    ax.set_axisbelow(True)
    for i,method in enumerate(methods):
        a=g[g.method==method].set_index(['mode','exp'])
        ax.scatter(np.arange(4)+.156*(i-2),[a.loc[p,k+'_rel'] for p in pairs],marker=marks[i],s=70,
                   edgecolor='white',linewidth=.5,color=colors[i],label=labels[i])
    ax.set_xticks(range(4),['脚本组\n1e−3','脚本组\n1e−5','正文组\n1e−3','正文组\n1e−5'])
    ax.set_xlim(-.5,3.5)
    ax.margins(y=.12)
fig.legend(*axs[0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,.856),ncol=5,frameon=False)
export(fig,'五种算法的求解与梯度误差   /   10 至 500 维','每个点合并六个共同维度、10 个种子、每批 32 个问题。纵轴为合并相对误差，对数刻度，越低越好。',
       '参考解由高精度 OSQP 独立求出。以固定活跃集的解析梯度为参考，损失为解分量之和。合并误差可能受少量异常值影响。','accuracy')

