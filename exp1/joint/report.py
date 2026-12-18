"""Create the numerical sections of the four-way comparison report."""
import pandas as pd
import numpy as np
from pathlib import Path
here=Path(__file__).resolve().parent
def read(stem):
    return pd.read_csv(here/(stem+'.csv'),float_precision='round_trip')
s,b,d,c,t,o,g,fd=map(read,'summary batches samples comparisons tolerances overall groups anomaly_fd'.split())
methods=['SCQPTH','AA','KKT','AA-KKT']
names={'script':'官方脚本组','paper':'论文正文组'}
o=o.set_index('method').loc[methods]
j=o.loc['AA-KKT']
def pct(a,b):return f'{100*(1-a/b):.1f}%'
def ratio(a,b):return f'{a/b:.2f}×'
def sortby(r):return r.set_index('method').loc[methods]
out=['# 实验一 · Anderson 加速与 KKT 精修的联合效果','']
if (here/'findings.md').exists():out.extend([(here/'findings.md').read_text(encoding='utf-8-sig'),''])
out+=['每个方法在两种边界、两档容差、八个维度上测试，共 32 个设置，320 批，每批 32 个问题。两个容差复用同一套 5,120 个参考问题。四个方法都在本次运行中重新计时。','',
'## 1　累计耗时与收敛','',
'各列时间单位为秒。每批统计一次 ADMM 步数，KKT 的活跃集校正单列。累计耗时反映跑完整套工作量所需时间，受大规模问题影响较大。','',
'| 方法 | ADMM 总步数 | ADMM | 精修 | 前向 | 反向 | 前向＋反向 | 达标样本 |','|---|---:|---:|---:|---:|---:|---:|---:|']
for m,r in o.iterrows():
    out.append(f'| {m} | {int(r.iterations_sum):,} | {r.admm_sum:.2f} | {r.polish_sum:.2f} | {r.forward_sum:.2f} | {r.backward_sum:.2f} | {r.total_sum:.2f} | {int(r.converged):,} |')
out+=['','原版与 KKT 共用同一次 ADMM 迭代，AA 与 AA-KKT 共用另一次。KKT 的全部精修代价计入前向，四次反向分别计时。精修不改变迭代步数。','',
'| 联合版对比 | 累计步数减少 | 前向加速比 | 总加速比 | 前向更快的设置 | 总耗时更短的设置 | 总耗时比区间下限 > 1 | 总耗时更短的批次 |','|---|---:|---:|---:|---:|---:|---:|---:|']
for m,r in o.iloc[:3].iterrows():
    a=c[c.baseline==m]
    out.append(f'| {m} | {pct(j.iterations_sum,r.iterations_sum)} | {ratio(r.forward_sum,j.forward_sum)} | {ratio(r.total_sum,j.total_sum)} | {(a.forward_speedup>1).sum()}/32 | {(a.total_speedup>1).sum()}/32 | {(a.total_lo>1).sum()}/32 | {a.total_wins.sum()}/320 |')
out+=['','加速比为对照耗时除以联合耗时，大于 1 表示联合版更快。前两列加速比按累计时间算。设置胜负按每组 10 批中位数判定，区间为种子配对自助法 95% 区间。逐批胜负只统计严格更快。','',
'![总加速比](speed_total.png)','','![前向加速比](speed_forward.png)','','![代表性收敛曲线](convergence.png)','',
'## 2　求解和梯度精度','',
'与独立 OSQP 参考解及固定活跃集解析梯度比较。损失为所有解分量之和。相对误差用拼接范数计算，单例中位数另列。参考解也存在数值误差，接近参考精度时请同时查看投影梯度残差。','']
for e,a in t.groupby('exp'):
    out+=[f'### 容差 1e-{e}，每个方法 5,120 个样本','','| 方法 | 解相对误差 | p 梯度相对误差 | Q 梯度相对误差 | 单例 p 梯度误差中位数 | 最大投影梯度残差 | 最大越界量 | 掩码误判样本 |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for m,r in sortby(a).iterrows():
        out.append(f'| {m} | {r.x_rel:.4g} | {r.dp_rel:.4g} | {r.dQ_rel:.4g} | {r.dp_median:.4g} | {r.pg_max:.3g} | {r.violation_max:.3g} | {int(r.mask_misses)} |')
    out+=['']
out+=['![精度对比](accuracy.png)','','### 单独检查两项改动的作用','',
'下表给出 32 个设置中，联合版合并相对误差相对对照降低、持平、升高的设置数。按相对差不超过 1e-10 判断持平。接近浮点精度的差异没有实际解释价值。','',
'| 对照 | 解误差 ↓ / = / ↑ | p 梯度 ↓ / = / ↑ | Q 梯度 ↓ / = / ↑ |','|---|---:|---:|---:|']
for m in methods[:3]:
    counts=[]
    for k in ['x_rel','dp_rel','dQ_rel']:
        a=s.pivot(index=['mode','exp','n'],columns='method',values=k)
        diff=a['AA-KKT']/a[m]-1
        counts.append(f'{(diff< -1e-10).sum()} / {(diff.abs()<=1e-10).sum()} / {(diff>1e-10).sum()}')
    out.append('| '+m+' | '+' | '.join(counts)+' |')
idx=['mode','exp','n','seed','sample']
u=d[d.method=='AA-KKT'].set_index(idx)
v=d[d.method=='AA'].set_index(idx)
w=d[d.method=='KKT'].set_index(idx)
fb=u[u.status!='accepted']
out+=['',f'联合版有 {int(j.accepted):,} 次精修通过验收，其中 {int(j.one_round):,} 次一轮完成。{len(fb):,} 次保留 AA 的输出，保留样本中最大投影梯度残差为 {fb.pg.max():.3g}。所有回退都计入上表。精修额外用时相当于 AA 迭代累计时间的 {j.overhead_pct:.2f}%。','',
f'相对 AA，联合版有 {(u.dp_err==v.dp_err).sum():,} 个样本的 p 梯度误差未变，{(u.dp_err<v.dp_err).sum():,} 个下降，{(u.dp_err>v.dp_err).sum():,} 个上升。Q 梯度误差下降、持平、上升分别有 {(u.dQ_err<v.dQ_err).sum():,}、{(u.dQ_err==v.dQ_err).sum():,}、{(u.dQ_err>v.dQ_err).sum():,} 个。相对仅 KKT，联合版单例相对误差差值的最大绝对值分别为解 {(u.x_rel-w.x_rel).abs().max():.3g}、p 梯度 {(u.dp_rel-w.dp_rel).abs().max():.3g}、Q 梯度 {(u.dQ_rel-w.dQ_rel).abs().max():.3g}。','',
'## 3　历史异常批次回查','',
'以下为容差 1e-3 时每批的 p 梯度相对误差。','',
'| 组别 | 维度 | 种子 | SCQPTH | AA | KKT | AA-KKT |','|---|---:|---:|---:|---:|---:|---:|']
for m,n,seed in [('script',10,5),('script',25,1),('paper',50,5)]:
    r=sortby(b[(b['mode']==m)&(b.n==n)&(b.seed==seed)&(b.exp==3)])
    out.append(f'| {names[m]} | {n} | {seed} | '+' | '.join(f'{x:.5g}' for x in r.dp_rel)+' |')
out+=['',f'针对这些批次中发生掩码误判的样本，额外做了 {len(fd)} 次定向中心差分。选择梯度与参考偏差最大的方向，分别检查 Q 和 p。归一化偏差为绝对差除以 1 加差分值的绝对值。下面的最大值只用于诊断异常。','',
'| 参数 | 参考解析式 | SCQPTH | AA | KKT | AA-KKT |','|---|---:|---:|---:|---:|---:|']
for field,a in fd.groupby('parameter'):
    out.append('| '+field+' | '+' | '.join(f"{a[m+'_diff'].max():.4g}" for m in ['reference']+methods)+' |')
out+=['','## 4　分组与分维度结果','',
'下表按组别与容差汇总。时间是联合版累计秒数，加速比均按累计时间计算。','',
'| 组别 | 容差 | 联合总时间 | 对原版 | 对 AA | 对 KKT | 联合解误差 | 联合 p 梯度误差 | 联合 Q 梯度误差 |','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
for (m,e),a in g.groupby(['mode','exp']):
    a=sortby(a)
    r=a.loc['AA-KKT']
    out.append(f'| {names[m]} | 1e-{e} | {r.total_sum:.2f} | '+' | '.join(ratio(x,r.total_sum) for x in a.total_sum.iloc[:3])+f' | {r.x_rel:.3g} | {r.dp_rel:.3g} | {r.dQ_rel:.3g} |')
out+=['','下列时间为每批前向加反向耗时中位数，单位秒。最后一列是相对原版的总加速比与配对 95% 区间。']
for (m,e),a in s.groupby(['mode','exp']):
    out+=['',f'### {names[m]}　1e-{e}','','| n | 原版步数 → AA 步数 | 原版 | AA | KKT | AA-KKT | 加速比及区间 |','|---:|---:|---:|---:|---:|---:|---:|']
    for n,r in a.groupby('n'):
        r=sortby(r)
        z=c[(c['mode']==m)&(c.exp==e)&(c.n==n)&(c.baseline=='SCQPTH')].iloc[0]
        out.append(f'| {n} | {r.iterations.iloc[0]:g} → {r.iterations.iloc[-1]:g} | '+' | '.join(f'{x:.4f}' for x in r.total)+f' | {z.total_speedup:.2f} [{z.total_lo:.2f}, {z.total_hi:.2f}] |')
out+=['','[方法与复现](README.md) · [完整汇总](summary.csv) · [逐批记录](batches.csv) · [逐例记录](samples.csv) · [全部区间](comparisons.csv) · [方向导数检查](anomaly_fd.csv)']
(here/'RESULTS.md').write_text('\n'.join(out)+'\n',encoding='utf8')
print('wrote',len(out),'lines')
