"""Single-slide chart and concise Chinese summary; no solver calls."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle
here=Path(__file__).resolve().parent
s=pd.read_csv(here/'summary.csv')
c=pd.read_csv(here/'comparisons.csv')
for p in Path('C:/Windows/Fonts').glob('msyh*.ttc'):
    font_manager.fontManager.addfont(str(p))
plt.rcParams.update({'font.family':['Microsoft YaHei','DejaVu Sans'],'axes.unicode_minus':False,'pdf.fonttype':42})
names=['SCQPTH','LQP','QPTH','Cvxpylayers','AA-KKT']
labels=dict(zip(names,['SCQPTH','LQP','QPTH','CVXPYLayers','AA-KKT-SCQPTH']))
modes={'script':'官方脚本组','paper':'论文正文组'}
groups=[(m,e,n) for m in modes for e in [3,5] for n in [100,250,500]]
tab=s.set_index(['mode','target','n','method'])
def num(x):
    return f'{x:.3f}' if x<10 else f'{x:.2f}'
fig=plt.figure(figsize=(15.6,9.0),facecolor='white')
ax=fig.add_axes([0,0,1,1])
ax.set(xlim=(0,15.6),ylim=(0,9))
ax.axis('off')
def label(x,y,t,size=12,color='#183147',bold=False,align='center'):
    ax.text(x,y,t,ha=align,va='center',color=color,fontsize=size,weight='bold' if bold else 'normal')
label(.58,8.54,'相同解误差要求下，哪种算法更快？',23,bold=True,align='left')
label(.59,8.01,'前向与反向总耗时中位数，单位秒。每种方法用 5 个新种子测试，每批 32 个问题。',13,color='#445E70',align='left')
for x,fill,t in [(10.28,'#BCEADA','达标且最快'),(12.42,'#FAE8D9','未全部达标，显示通过批数')]:
    ax.add_patch(Rectangle((x,8.41),.25,.24,color=fill))
    label(x+.34,8.53,t,11,align='left')
xs=[.52,2.36,3.91,4.94,6.74,8.54,10.34,12.5,15.08]
titles=['数据组','误差上限','维度']+list(labels.values())
def rect(j,y,ht,fc):
    ax.add_patch(Rectangle((xs[j],y-ht/2),xs[j+1]-xs[j],ht,facecolor=fc,edgecolor='white',lw=1.5))
def col(j):return (xs[j]+xs[j+1])/2
for j,k in enumerate(titles):
    rect(j,7.42,.47,'#17374B' if j!=7 else '#0B675C')
    label(col(j),7.42,k,12,'white',True)
for i,(m,e,n) in enumerate(groups):
    y=6.945-.457*i-(.09 if i>=6 else 0)
    if i%6==0:
        rect(0,y-.457*2.5,.457*6,'#E6EDF3')
        label(col(0),y-.457*2.5,modes[m],13,bold=True)
    if i%3==0:
        rect(1,y-.457,.457*3,'#EEF3F7' if e==3 else '#E3EAF1')
        label(col(1),y-.457,'10⁻³' if e==3 else '10⁻⁵',15,bold=True)
    rect(2,y,.457,'#F2F6F8')
    label(col(2),y,str(n),13)
    for j,k in enumerate(names,3):
        r=tab.loc[m,e,n,k]
        if not r.qualified:
            rect(j,y,.457,'#FAE8D9')
            label(col(j),y,f'{int(r.ok_batches)} / 5',12,'#934215')
        else:
            win=r['rank']==1
            rect(j,y,.457,'#BCEADA' if win else ('#F3F6F9' if i%2==0 else '#EAF0F5'))
            label(col(j),y,num(r.total),13,'#005945' if win else '#1E394C',win)
label(.57,1.08,'达标规则   每批 32 个解相对高精度 OSQP 参考解的二范数相对误差均不超过上限。5 批全通过才参与该行排名。',12,color='#3A566B',align='left')
label(.57,.62,'各方法在两个独立校准种子上选定内部容差。两档目标选到相同参数时复用同一次计时。仅比较解精度达标后的时间。',11.6,color='#3A566B',align='left')
for ext in ('png','pdf'):fig.savefig(here/('equal_accuracy.'+ext),dpi=175)
plt.close(fig)
a=s[s.method=='AA-KKT']
lines=['# 实验一补充 · 相同解误差要求下的计时','']
if (here/'findings.md').exists():lines.extend([(here/'findings.md').read_text(encoding='utf-8-sig'),''])
lines+=['![等精度总耗时](equal_accuracy.png)','','## 可比范围','',
'每个设置为一种边界、一档实际解误差目标和一个维度。所有方法在同一批新问题上测试。每个设置有 5 批，每批 32 个问题。一批中误差最大的解也要符合要求。5 批全部达标才参与该设置的速度排名。','',
'| 方法 | 全部达标设置 | 达标批次 | 达标样本 | 达标方法中总耗时最短 | 与联合版均达标时联合版更快 |','|---|---:|---:|---:|---:|---:|']
for k in names:
    a=s[s.method==k]
    q=c[c.baseline==k].total_speedup.dropna()
    wins=f'{(q>1).sum()}/{len(q)}' if len(q) else '—'
    lines.append(f'| {labels[k]} | {a.qualified.sum()}/12 | {a.ok_batches.sum()}/60 | {a.ok_samples.sum()}/1920 | {(a["rank"]==1).sum()} | {wins} |')
lines+=['','分母按精度目标计数。两个目标共用同一批 960 个问题，不能视作 1,920 个独立问题。两档选到相同参数时，直接复用原始结果。此处仅对解误差设限，梯度误差另行记录。','',
'## 每批前向加反向总耗时中位数（秒）','',
'粗体表示达标方法中实测中位数最小。未通过 5 批的仅显示通过批数，未达标尝试的时间也保存在 summary.csv。','',
'| 边界 | 目标 | 维度 | SCQPTH | LQP | QPTH | CVXPYLayers | AA-KKT |','|---|---:|---:|---:|---:|---:|---:|---:|']
for m,e,n in groups:
    cells=[]
    for k in names:
        r=tab.loc[m,e,n,k]
        v=num(r.total) if r.qualified else f'{int(r.ok_batches)}/5 批'
        cells.append('**'+v+'**' if r['rank']==1 else v)
    lines.append(f'| {modes[m]} | 1e-{e} | {n} | '+' | '.join(cells)+' |')
lines+=['','## 联合版相对其他算法的总加速比','',
'按对照总耗时中位数除以联合版中位数。超过 1 表示联合版更快。横线表示至少一方未通过全部批次。每格只有 5 个计时样本，接近 1 的差距应谨慎解释。','',
'| 边界 | 目标 | 维度 | 相对 SCQPTH | 相对 LQP | 相对 QPTH | 相对 CVXPYLayers |','|---|---:|---:|---:|---:|---:|---:|']
for m,e,n in groups:
    row=c[(c['mode']==m)&(c.target==e)&(c.n==n)].set_index('baseline')
    lines.append(f'| {modes[m]} | 1e-{e} | {n} | '+' | '.join('—' if np.isnan(x) else f'{x:.2f}×' for x in row.loc[names[:-1],'total_speedup'])+' |')
lines+=['','[参数及复现步骤](README.md) · [分组统计](summary.csv) · [实测批次](batches.csv) · [联合版加速比](comparisons.csv) · [参数选择](selection.csv)']
(here/'RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
