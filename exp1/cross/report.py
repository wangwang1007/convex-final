"""Numerical sections of the comparison report."""
from stats import here,methods,K,err,pd,np
def read(k):
    return pd.read_csv(here/(k+'.csv'),float_precision='round_trip')
s,c,b,full,common,groups=map(read,['summary','comparisons','batches','full','common500','groups500'])
s=s.sort_values(K)
names={'paper':'论文正文组','script':'官方脚本组'}
labels=dict(zip(methods,['SCQPTH','LQP','QPTH','CVXPYLayers','AA-KKT']))
lines=['# 实验一 · 联合算法与论文四种方法对比','']
if (here/'findings.md').exists():lines.extend([(here/'findings.md').read_text(encoding='utf-8-sig'),''])
lines+=['本次运行共 32 个设置，1,520 次可微层的整批前向与反向，共 48,640 条逐例记录。每种方法每个设置使用同样的 10 个种子，每批 32 个问题。不同容差复用输入。CVXPYLayers 仅覆盖前六个维度。','',
'## 1　速度和误差能否同时改善','',
'按每个设置的批次总耗时中位数与三项合并相对误差比较。每列都是联合版严格优于该行对照的设置数。最后一列要求耗时与三项误差同时更低。该计数没有设定最小实际差异。','',
'| 对照 | 共同设置 | 前向更快 | 反向更快 | 总耗时更短 | 解误差更低 | p 梯度更准 | Q 梯度更准 | 四项均优 |','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
for m in methods[:-1]:
    a=c[c.baseline==m]
    vals=[(a[k]>1).sum() for k in ['forward_speedup','backward_speedup','total_speedup','x_ratio','dp_ratio','dQ_ratio']]
    lines.append(f'| {labels[m]} | {len(a)} | '+' | '.join(map(str,vals))+f' | {a.faster_and_all_lower.sum()} |')
lines+=['','下表用配对种子重抽样的 95% 区间辅助判断总耗时差异。区间跨过 1 时，速度排序的不确定性较大。','',
'| 对照 | 区间完全高于 1 | 包含 1 | 完全低于 1 | 联合逐批更快 |','|---|---:|---:|---:|---:|']
for m in methods[:-1]:
    a=c[c.baseline==m]
    lo=(a.total_lo>1).sum()
    hi=(a.total_hi<1).sum()
    lines.append(f'| {labels[m]} | {lo} | {len(a)-lo-hi} | {hi} | {a.total_wins.sum()}/{10*len(a)} |')
lines+=['','![联合版加速比](speedup.png)','','![各方法实际用时](time.png)','','## 2　共同范围内的精度和耗时','',
'合并误差为拼接误差范数除以拼接参考值范数。单例误差中位数与合并误差分别列出，便于识别大偏差对总体结果的影响。时间单位为秒，累计耗时受大问题和极慢批次影响。']
for title,g in [('10 至 500 维，五种算法各 240 批',common),('10 至 1,000 维，四种算法各 320 批',full)]:
    lines+=['','### '+title,'','| 方法 | 累计前向 | 累计反向 | 累计总时间 | 解误差 | p 梯度误差 | Q 梯度误差 | 最大投影残差 | 最大越界量 |',
    '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for m in methods:
        if m not in set(g.method):continue
        r=g[g.method==m].iloc[0]
        lines.append(f'| {labels[m]} | {r.forward_sum:.2f} | {r.backward_sum:.2f} | {r.total_sum:.2f} | {r.x_rel:.4g} | {r.dp_rel:.4g} | {r.dQ_rel:.4g} | {r.pg_max:.3g} | {r.violation_max:.3g} |')
    lines+=['','| 方法 | 解误差中位数 | p 梯度中位数 | p 梯度 95 分位 | Q 梯度中位数 | Q 梯度 95 分位 |','|---|---:|---:|---:|---:|---:|']
    for m in methods:
        if m not in set(g.method):continue
        r=g[g.method==m].iloc[0]
        lines.append(f'| {labels[m]} | {r.x_median:.4g} | {r.dp_median:.4g} | {r.dp_p95:.4g} | {r.dQ_median:.4g} | {r.dQ_p95:.4g} |')
lines+=['','![共同范围内的精度](accuracy.png)','','## 3　分维度计时','',
'每格为一批 32 个问题的总耗时中位数，单位秒。粗体表示该设置中耗时最少，横线表示未运行。']
for (mode,e),g in s.groupby(['mode','exp']):
    lines+=['',f'### {names[mode]}　容差 1e-{e}','','| 维度 | SCQPTH | LQP | QPTH | CVXPYLayers | AA-KKT | 相比 LQP 加速比 |','|---:|---:|---:|---:|---:|---:|---:|']
    for n,a in g.groupby('n'):
        a=a.set_index('method')
        def cell(m):
            if m not in a.index:return '—'
            t=f"{a.loc[m,'total']:.4f}"
            return '**'+t+'**' if a.loc[m,'total_rank']==1 else t
        lines.append(f'| {n} | '+' | '.join(cell(m) for m in methods)+f" | {a.loc['LQP','total']/a.loc['AA-KKT','total']:.2f}× |")
lines+=['','## 4　大规模问题中的 LQP 和联合算法','',
'两种方法均以整批 ADMM 步数的中位数汇总，单步代价和终止检验方式不同。步数仅用于解释时间差异。列出到达 10,000 步上限的 LQP 批次数，并保留这些批次的耗时和精度。','',
'| 组别 | 容差 | 维度 | LQP 步数 | 联合步数 | LQP 触顶批次 | 总加速比及区间 | 解误差 LQP → 联合 | p 梯度 LQP → 联合 | Q 梯度 LQP → 联合 |',
'|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
for (mode,e,n),a in s[s.n>=250].groupby(K):
    a=a.set_index('method')
    l,j=a.loc['LQP'],a.loc['AA-KKT']
    z=c[(c['mode']==mode)&(c.exp==e)&(c.n==n)&(c.baseline=='LQP')].iloc[0]
    lines.append(f'| {names[mode]} | 1e-{e} | {n} | {l.steps:g} | {j.steps:g} | {int(l.cap_batches)}/10 | {z.total_speedup:.2f} [{z.total_lo:.2f}, {z.total_hi:.2f}] | '+
                 ' | '.join(f'{l[k]:.3g} → {j[k]:.3g}' for k in ['x_rel','dp_rel','dQ_rel'])+' |')
lines+=['','## 5　每种边界和容差下的精度','',
'每个设置组只比较 10 至 500 维。各项相对误差合并 1,920 个样本。更大维度的精度和各批信息见原始表格。','',
'| 边界 | 容差 | 方法 | 解误差 | p 梯度误差 | Q 梯度误差 | 最大投影残差 |','|---|---:|---|---:|---:|---:|---:|']
for (mode,e),g in groups.groupby(['mode','exp']):
    for m,r in g.set_index('method').loc[methods].iterrows():
        lines.append(f'| {names[mode]} | 1e-{e} | {labels[m]} | {r.x_rel:.4g} | {r.dp_rel:.4g} | {r.dQ_rel:.4g} | {r.pg_max:.3g} |')
lines+=['','[设置、误差定义和复现步骤](README.md) · [各设置详细统计](summary.csv) · [逐批记录](batches.csv) · [全部配对区间](comparisons.csv) · [逐例数据](samples.csv)']
(here/'RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
print('report written')
