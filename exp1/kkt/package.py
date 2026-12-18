"""Generate readable experiment results and archive; run from exp1 after stats and plot."""
from pathlib import Path
import zipfile
import pandas as pd
import numpy as np
here=Path(__file__).resolve().parent
root=here.parent
def table(stem):return pd.read_csv(here/(stem+'.csv'))
s,b,d,t=map(table,['summary','batches','samples','tolerances'])
assert len(d)==10240 and len(b)==320 and len(s)==32
assert (d.base_mask_wrong.eq(0)==d.base_dp_err.eq(d.kkt_dp_err)).all()
for (m,n,seed),g in d[d.exp==3].groupby(['mode','n','seed']):
    with np.load(here/'reference'/f'{n}-{m}-{seed}.npz') as f:
        assert np.allclose(f['stats'][:,4],g.sort_values('sample').ref_pg,atol=1e-18)
        for k in ['x','y','dp','stats']:assert np.isfinite(f[k]).all()
lines=['# 单独加入 KKT 解精修后的精度与代价','',
'**解精度在 32 个设置中全部改善。梯度改善主要来自纠正少量活跃集误判。** 原版与精修版共用同一次 ADMM 正向迭代，未使用 Anderson 加速。两版都用原始隐式求导，损失为所有解分量之和。因而本轮检验的是精修前向解和对偶变量对反向结果的影响。','',
'两种约束生成方式、八个维度、两种容差。各设置有 10 个种子，每批 32 个问题，合计 320 批、10240 次配对比较。两个容差复用同一套 5120 个 OSQP 参考问题。原始求解均达到停止准则。','',
'## 总体精度','',
'下表箭头从 SCQPTH 指向 KKT-SCQPTH。每个容差合并 5120 个实例。将所有误差向量拼接后取范数，除以对应参考值拼接后的范数，矩阵采用 Frobenius 范数。该指标会突出少数大误差，不能解释成典型样本的改善倍数。','',
'| 评价指标 | 容差 1e-3 | 容差 1e-5 |','|---|---:|---:|']
def change(r,key):return f"{r['base_'+key]:.4g} → {r['kkt_'+key]:.4g}"
for k,title in [('x_pooled','解的合并相对误差'),('dp_pooled','p 梯度合并相对误差'),('dQ_pooled','Q 梯度合并相对误差'),('dp_rel_median','单个问题 p 梯度相对误差中位数'),('pg_max','最大投影梯度残差'),('violation_max','最大越界量'),('obj_feas_abs_max','裁剪后最大目标值绝对差'),('miss','活跃掩码误判实例数')]:
    lines.append('| '+title+' | '+' | '.join(change(r,k) for _,r in t.sort_values('exp').iterrows())+' |')
lines+=['','## 精修在哪些地方起作用','',
'1. 反向求导通过 x+y 判断投影导数是否为零。对给定 Q、A 和上游梯度，若导数掩码不变，p 梯度也保持不变。低精度下 483 个问题、高精度下 1 个问题的掩码误判得到纠正。其余 9756 个问题的 p 梯度误差未变。低精度下单个问题的 p 梯度误差中位数仅从 1.705e-5 变为 1.684e-5，体现了改善主要集中在异常值。','',
'2. Q 梯度还依赖返回的 x。按设置合并，30 组变好。例外是脚本组高精度 500 维和 1000 维，两组相对误差分别增加约 0.040% 和 0.025%。按单例计，6093 个误差减小，3673 个增大，474 个保持。所有实例中，Q 梯度相对误差增加的最大绝对幅度约 2.65e-6。原版反向保留 1e-6 正则化，精修不消除反向求解本身的误差。','',
'3. 最大投影梯度残差降至 2.77e-12 以下。与 OSQP 的解差异接近参考精度时应结合该残差判断。1331 个单例对 OSQP 的相对差异有小幅增加，最大增幅不到 7.3e-9。用批量矩阵乘法重新计算残差时，10 个样本出现超过 1e-13 的微小增量，最大为 7.87e-13。逐例精修验收和批量复核的浮点计算顺序不同。精修验收阈值为 1e-9。','',
'![解的误差](x_error.png)','','![p 梯度的误差](dp_error.png)','','![Q 梯度的误差](dQ_error.png)','',
'## 回查上轮的异常批次','',
'三批均采用 1e-3 容差。这里只比较原始 SCQPTH 与单独精修。第三批上轮异常来自 AA 路径，本轮未启用 AA，故不能据此判断 AA 与精修的组合效果。','',
'| 组别 | n | 种子 | 整批 p 梯度相对误差 |','|---|---:|---:|---:|']
names={'script':'脚本组','paper':'正文组'}
for m,n,i in [('script',10,5),('script',25,1),('paper',50,5)]:
    r=b[(b['mode']==m)&(b.n==n)&(b.seed==i)&(b.exp==3)].iloc[0]
    lines.append(f'| {names[m]} | {n} | {i} | {change(r,"dp_rel")} |')
lines+=['','## 额外计算成本','',
'精修验收 9766 次（95.37%），其中 9282 次只需一轮。474 次保留原始解，其原始投影梯度残差均不超过 2.20e-12。回退不是 ADMM 不收敛。320 批基线前向合计 1185.68 秒，精修合计 26.69 秒，即增加 2.25%。总体比例受大规模长耗时批次影响。脚本组低精度 25 维的精修增加约 110% 前向时间，1000 维则约为 8%。正文组高精度 1000 维约增加 1.34%。','',
'![精修额外开销](overhead.png)','',
'## 分组明细','',
'解和梯度均列合并相对误差。时间是每批 32 个问题的精修耗时中位数，含回退。各组的 320 个问题全部参与统计。']
for (mode,e),g in s.groupby(['mode','exp']):
    lines+=['',f'### {names[mode]}　容差 1e-{e}','','| n | 解 | p 梯度 | Q 梯度 | 接受数 | 精修秒数 |','|---:|---:|---:|---:|---:|---:|']
    for _,r in g.iterrows():
        lines.append(f'| {int(r.n)} | '+ ' | '.join(change(r,k+'_pooled') for k in ['x','dp','dQ'])+f' | {int(r.accepted)} | {r.polish_time:.4f} |')
lines+=['','## 复核依据','',
'参考解使用独立 OSQP，不开启其精修功能。根据高精度参考活跃集求对称 Q 与 p 的解析梯度。16 个问题各做两个方向的中心差分检查，最大归一化偏差 2.99e-6。参考解为数值结果，不能将与参考解的差异直接视为与精确解的距离。','',
'本次进程曾中断，按已完成的整批记录恢复。汇总校验发现一份受损的 250 维正文组种子 6 文件，已整批重算。最终记录按模式、维度、容差、种子和样本编号检查无缺失、无重复。','',
'[方法与复现说明](README.md) · [逐例记录](samples.csv) · [逐批统计](batches.csv) · [各设置汇总](summary.csv) · [中心差分抽查](finite_difference.csv)']
(here/'RESULTS.md').write_text('\n'.join(lines),encoding='utf8')
archive=root.parent/'KKT-SCQPTH-Experiment1.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
    files=[here/k for k in 'README.md RESULTS.md common.py polish.py bench.py verify.py reference.py stats.py plot.py package.py verify.log stats.log'.split()]
    for pattern in ['*.csv','*.pdf','*.png','reference/*.npz','parts/*.csv']:files.extend(here.glob(pattern))
    files+=[root/'requirements.txt',root/'build.txt']
    for folder in ('scqpth','scqpth_bench'):
        files.extend(p for p in (root/'vendor'/folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    for p in files:z.write(p,p.relative_to(root.parent))
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None
    print('verified',len(z.namelist()),archive.stat().st_size)
