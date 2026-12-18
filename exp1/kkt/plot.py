from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from matplotlib import font_manager
from matplotlib.lines import Line2D
here=Path(__file__).resolve().parent
for file in Path('C:/Windows/Fonts').glob('msyh*.ttc'):
    font_manager.fontManager.addfont(str(file))
plt.rcParams.update({'font.family':['Microsoft YaHei','DejaVu Sans'],'axes.unicode_minus':False,
                     'axes.spines.top':False,'axes.spines.right':False,'font.size':11,
                     'axes.labelcolor':'#344A5C','text.color':'#142C40','axes.edgecolor':'#A6B8BF',
                     'xtick.color':'#344A5C','ytick.color':'#344A5C','pdf.fonttype':42})
colors=['#A94F27','#007969']
s=pd.read_csv(here/'summary.csv')
def export(fig,name):
    for fmt in ['png','pdf']:
        fig.savefig(here/(name+'.'+fmt),dpi=180,bbox_inches='tight',pad_inches=.25)
    plt.close(fig)
def setup(title,sub,foot,legend=True):
    fig,axs=plt.subplots(2,2,figsize=(13.6,8.4))
    fig.subplots_adjust(left=.08,right=.972,bottom=.13,top=.81,wspace=.20,hspace=.5)
    fig.text(.043,.956,title,fontsize=19,weight='bold')
    fig.text(.043,.904,sub,fontsize=11,color='#42596F')
    if legend:
        handles=[Line2D([0],[0],color=c,marker=m,ls=ls,lw=2) for c,m,ls in zip(colors,['o','s'],['-','--'])]
        fig.legend(handles,['SCQPTH','KKT-SCQPTH'],loc='upper right',bbox_to_anchor=(.98,1.002),ncol=2,frameon=False)
    fig.text(.043,.013,foot,fontsize=10,color='#42596F')
    groups=[]
    for ax,(mode,e) in zip(axs.flat,[('script',3),('script',5),('paper',3),('paper',5)]):
        g=s[(s['mode']==mode)&(s.exp==e)].sort_values('n')
        groups.append(g)
        ax.set_title(('脚本组 · 上下界除以 n' if mode=='script' else '正文组 · 上下界不缩放')+'     |     容差 $10^{-'+str(e)+'}$',loc='left',weight='bold',pad=9)
        ax.set_xticks(range(8),g.n.astype(str))
        ax.grid(axis='y',color='#DDE6EB',linewidth=.9)
        ax.set_axisbelow(True)
        ax.tick_params(length=0,pad=5)
        ax.set_xlabel('变量维度 n')
    return fig,axs.flat,groups
for metric,title,foot in [
    ('x','解与 OSQP 参考解的相对差异','参考解采用高精度 OSQP。接近参考解自身精度时，差异仅表示两种数值结果的一致程度。'),
    ('dp','线性项 p 的梯度相对误差','只精修前向解与对偶变量。若投影导数的活跃状态不变，原版反向公式给出的 p 梯度也不变。'),
    ('dQ','二次项 Q 的梯度相对误差','使用对称矩阵梯度和 Frobenius 范数。损失函数为所有解分量之和。')]:
    fig,axs,groups=setup(title,'每个点汇总 320 个问题。纵轴采用对数刻度，数值越小越好。虚线与实线重合表示两版误差相同或接近。',foot)
    values=s[['base_'+metric+'_pooled','kkt_'+metric+'_pooled']].values
    for ax,g in zip(axs,groups):
        for k,method in enumerate(['base_','kkt_']):
            ax.semilogy(range(8),g[method+metric+'_pooled'],color=colors[k],lw=2,ls=['-','--'][k],marker=['o','s'][k],ms=[7,5][k],mfc=[colors[0],'white'][k])
        ax.set_ylim(10.**np.floor(np.log10(values.min())-.15),10.**np.ceil(np.log10(values.max())+.15))
        ax.set_ylabel('合并相对误差')
    export(fig,metric+'_error')
fig,axs,groups=setup('精修增加的前向计算开销','每个设置的额外开销 = 10 个批次的精修总耗时 / 原始前向总耗时。','同一份原始 ADMM 解在计时后进行精修，未增加 ADMM 步数。包含识别活跃集、分解、验证及回退的时间。',False)
for ax,g in zip(axs,groups):
    ax.bar(range(8),g.extra_pct,width=.65,color='#385C85')
    ax.set_ylim(0,max(g.extra_pct)*1.24)
    ax.set_ylabel('开销占比 (%)')
    for i,v in enumerate(g.extra_pct):
        ax.text(i,v+.035*max(g.extra_pct),f'{v:.1f}',ha='center',fontsize=10)
export(fig,'overhead')
