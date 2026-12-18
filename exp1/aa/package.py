from pathlib import Path
import zipfile
import pandas as pd
here=Path(__file__).resolve().parent
root=here.parent
s=pd.read_csv(here/'summary.csv')
d=pd.read_csv(here/'paired.csv')
lines=['# Anderson 加速能否缩短 SCQPTH 的求解时间？','',
'**在高精度设置下效果最稳定。** 容差 1e-5 且 n ≥ 250 时，脚本组和正文组共 8 个设置的前向加速比都大于 1，配对重抽区间的下限也都超过 1。正文组 1000 维的批次耗时中位数从 38.37 秒降到 22.65 秒。低精度脚本组 1000 维时，两版都在第 26 步停止，额外计算让 AA 版慢了约 1.6%。','',
'## 配对测试','',
'两种约束范围 × 两档容差 × 八个维度构成 32 个设置。每个设置有 10 个配对种子，每批 32 个独立问题。使用本轮同机复测的原版，包含相同的计时和诊断逻辑。保留反向求导、缩放、罚参数策略和停止阈值，仅加入带延迟启动、历史重置与回退的 Anderson 加速，未加入 KKT 精修。','',
'| 约束组 | 容差 | 迭代中位数下降 | 前向更快 | 总时间更短 | 前向区间下限 > 1 |','|---|---|---:|---:|---:|---:|']
names={'script':'脚本组','paper':'正文组'}
for (mode,e),g in s.groupby(['mode','exp'],sort=False):
    counts=[sum(g[k]>1) for k in ['iterations_speedup','forward_speedup','total_speedup','forward_lo']]
    lines.append(f'| {names[mode]} | 1e-{e} | '+' | '.join(f'{v}/8' for v in counts)+' |')
lines+=['','共 27/32 个设置减少了迭代步数，24/32 个设置前向耗时中位数下降，24/32 个设置总耗时中位数下降。按 320 个配对批次逐一计数，前向更快 217 次，包含反向的总时间更短 220 次。外推候选按样本计约 80.6% 通过回退检查。','',
'![前向加速比](speedup.png)','',
'## 各设置的完整结果','',
'时间为秒，每批 32 个问题。表内为中位数，箭头左侧为原版，右侧为 AA。加速比为两者中位数之比。区间基于种子成对重抽 10000 次的 95% 百分位区间。32 个设置中有 12 个前向区间整体高于 1，有 1 个整体低于 1，其余 19 个包含 1。仅 10 个种子且未校正多重比较，不宜将接近 1 的差异解释为稳定加速。']
for (mode,e),g in s.groupby(['mode','exp'],sort=False):
    lines+=['',f'### {names[mode]}　容差 1e-{e}','','| n | 步数 | 前向时间 | 前向加速比 [区间] | 反向时间 | 总时间 | 总加速比 |','|---:|---:|---:|---:|---:|---:|---:|']
    for r in g.itertuples():
        lines.append(f'| {r.n} | {r.base_iterations:g} → {r.aa_iterations:g} | {r.base_forward:.4f} → {r.aa_forward:.4f} | {r.forward_speedup:.3f} [{r.forward_lo:.3f}, {r.forward_hi:.3f}] | {r.base_backward:.4f} → {r.aa_backward:.4f} | {r.base_total:.4f} → {r.aa_total:.4f} | {r.total_speedup:.3f} |')
lines+=['','## 收敛与精度','',
'两版均有 10240/10240 个问题通过原始与对偶残差检查，解及梯度均为有限值。收敛图用固定的种子 0 在计时外回放。回放还核对了两个规模、两档容差和两组上下界共 8 个批次，关闭 AA 后，记录版与作者原模块返回的 x、Q 梯度和 p 梯度逐元素完全一致。','',
'![收敛过程](convergence.png)','',
'原版每 25 步检查一次。低精度下原版往往已经在第 26 步达标，节省的迭代成本很难覆盖最小二乘和回退开销。两版都按同一容差停止，实际精度仍有差别。下表用整批范数比较两个返回解与 p 梯度，分母取原版范数。最后一列为可行投影点 z 的归一化次优性上界，先在批内取平均，再取 80 批中位数。','',
'| 组别 | 容差 | 解差异中位数 | 解差异最大值 | p 梯度差异最大值 | 上界中位数（原版 → AA） |','|---|---|---:|---:|---:|---:|']
for (mode,e),g in d.groupby(['mode','exp'],sort=False):
    lines.append(f'| {names[mode]} | 1e-{e} | {g.aa_x_relative_diff.median():.3g} | {g.aa_x_relative_diff.max():.3g} | {g.aa_dp_relative_diff.max():.3g} | {g.base_mean_relative_gap_bound.median():.3g} → {g.aa_mean_relative_gap_bound.median():.3g} |')
lines+=['','### 对三批梯度差异最大的样本进行核对','',
'低精度下最大整批 p 梯度差异为 76.28%。计时外使用独立 OSQP（容差 1e-11，未启用精修），根据参考解的活跃集计算自由变量解析梯度。对损失 sum(x)，自由分量解 Q_FF g_F = −1，活跃分量为零。以下为相对参考梯度的误差。','',
'| 组别 | n | 种子 | 1e-3 原版 | 1e-3 AA | 1e-5 两版 |','|---|---:|---:|---:|---:|---:|']
for (m,n,i),g in pd.read_csv(here/'diagnosis.csv').groupby(['mode','n','seed'],sort=False):
    v=g.dp_error.to_numpy()
    assert v[2]==v[3]
    lines.append(f'| {names[m]} | {n} | {i} | {v[0]:.4g} | {v[1]:.4g} | {v[2]:.4g} |')
lines+=['','脚本组两批是原版投影导数的活跃状态判断与参考解不一致，正文组一批是 AA 版不一致。收紧容差后三批的两版掩码都与参考解一致。以上异常批次是事后选取，不能外推整体误差率。建议把高精度作为后续实验主结果，低精度保留作速度与梯度可靠性的对照。','',
'[实现与指标说明](README.md) · [原始配对数据](paired.csv) · [分组汇总](summary.csv) · [梯度诊断](diagnosis.csv) · [收敛轨迹](trace.csv)']
(here/'RESULTS.md').write_text('\n'.join(lines),encoding='utf8')
archive=root.parent/'AA-SCQPTH-Experiment1.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
    files=[here/k for k in 'README.md RESULTS.md bench.py build.py mixing.py paired_solver.py replay.py stats.py plot.py diagnose.py package.py analyze.ps1 paired.csv summary.csv trace.csv diagnosis.csv replay.log progress.log stats.log speedup.png speedup.pdf convergence.png convergence.pdf'.split()]
    files+=[root/'requirements.txt',root/'build.txt']
    for folder in ('scqpth','scqpth_bench'):
        files.extend(p for p in (root/'vendor'/folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    for p in files:z.write(p,p.relative_to(root.parent))
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None
    print('verified',len(z.namelist()),archive)
