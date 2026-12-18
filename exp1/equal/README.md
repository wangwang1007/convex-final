# 实验一补充 · 小规模等精度计时

[结论与数表](RESULTS.md)　[汇报用图](equal_accuracy.png)　[参数表](selection.csv)

## 实验设计

- 保留原实验的 CPU、双精度、4 线程和每批 32 个问题。100、250、500 维均在五种方法共同支持的范围内。script 取官方脚本中缩放后的界，paper 将上下界乘回 n。同种子、同维度的两种边界使用相同 Q 和 p。
- 两档达标要求分别为 1e-3 和 1e-5。对每个问题直接检验 ‖x − x_ref‖₂ / ‖x_ref‖₂。未裁剪返回解。参考解由独立 OSQP 双精度求解，检查可行性、平稳性、投影梯度和活跃集分离。参考解不进入被测算法。两档目标约束的是解向量的实际相对误差，未要求梯度达到相同阈值。
- 校准使用种子 0、1，每个设置 64 个问题。按方法、边界组、维度分别从 1e-3 开始逐级将内部容差缩小十倍，最紧至 1e-12。每档选校准集全部达标的最宽容差。若已满足 1e-5，或两批 ADMM 均触及 10,000 步上限，则提前停止搜索。若无通过项，选择校准最坏误差最小的一档，误差相同则取较宽者。是否达标仍根据新种子实测判定。该规则验证有限网格内给定设置的表现，不能保证每种方法都调到了最快。
- 对内部容差 1e-3、1e-5 的校准可复用前次 cross/batches.csv 的同种子误差，其余只算前向。校准耗时不混入正式计时。测试种子 10 至 14 均未用于前次对照实验或本轮校准。各方法参数在对应组正式计时前锁定，之后不根据测试表现重选。两个精度目标选到相同参数时，共用一次正式测量。
- 复用 cross/benchmark.py 的可微层调用与误差评估。计入前向求解、联合版的 KKT 精修、CVXPYLayers 的 Cholesky 及 PyTorch 反向传播。反向损失 L 为全部解分量之和。数据、参考解、模型构造、校准、误差检查与写盘不计时。按种子轮换各方法与参数的运行顺序。QPTH 保留 20 步上限，其余求解器上限沿用原配置。CVXPYLayers 沿用 250、500 维 Windows 稀疏编译兼容处理。代码来源与细节见 [原实验说明](../REPRODUCTION.md) 和 [五算法对照说明](../cross/README.md)。
- 在每个新种子中，32 个问题都符合要求才算该批达标。每个方法在 5 批均达标后才能参加该设置的主排名。总耗时先逐批相加，再取 5 个种子的中位数。未达标耗时完整保留于原始表，不把失败当作更快或无限慢。另提供双方同批达标时的配对统计作为补充。即使一种算法未获得主排名，也可能在部分样本上很快。每个设置只用了五个种子，不据此断言微小优势有统计显著性。

## 复现

在 exp1 下使用此前 Python 3.9、PyTorch 1.13.1 CPU 环境和 Windows PowerShell。依赖见 requirements.txt 和 build.txt。新环境可使用 uv venv --python 3.9 与 uv pip install -r requirements.txt -b build.txt。绘图默认使用微软雅黑。

~~~powershell
.\.venv\Scripts\python.exe kkt/reference.py
.\.venv\Scripts\python.exe equal/refs.py
.\.venv\Scripts\python.exe -u equal/measure.py
.\.venv\Scripts\python.exe equal/stats.py
.\.venv\Scripts\python.exe equal/report.py
.\.venv\Scripts\python.exe equal/package.py
~~~

Git 仓库保留汇总表和逐例记录。从仓库复测时，需要先生成校准参考解和测试参考解，再运行计时。若使用已含参考解及逐批断点的独立实验包，可直接从 stats.py 重建数表。已有记录会自动复用，独立复测前先备份改名 equal/parts 和 equal/checks。正式测试参考解放在 equal/reference，校准用的旧参考解放在 kkt/reference。计时不要并发。若另行复测，摘要文字 findings.md 也需根据结果更新。

## 文件说明

| 文件 | 含义 |
|---|---|
| calibration.csv | 校准轨迹，source 区分复用与新算的误差 |
| selection.csv | 目标 target 和选定的内部容差 exp 均表示 10 的负指数。cal_pass 是校准是否通过 |
| samples.csv | 每次真实调用的逐例记录，targets 中 3 和 5 表示对应目标，竖线分隔表示复用。批时间在同批重复 |
| batches.csv | 展开精度目标后的逐批统计，passed 表示本批全部满足解误差上限 |
| summary.csv | 设置级别汇总。ok_samples、ok_batches 为达标数量。qualified 为 5 批都达标。total 包括未达标尝试，qualified_time 仅在全达标时填写 |
| comparisons.csv | 主结果 total_speedup 为双方均全达标时对照中位数除以联合版中位数。matched 为双方均通过的批数，_matched_ratio 仅使用这部分批次。空值代表无对应比较 |
| stats.log | 样本完整性、参考精度及计时检查结果 |

x_rel、dp_rel、dQ_rel 为相对误差。分组时将误差向量拼接取范数，再除以参考值拼接后的范数。矩阵采用 Frobenius 范数并限于对称 Q 扰动。x_max 才是本轮达标判据。pg 为投影梯度无穷范数，violation 为最大越界量。目标函数差 obj_feas_abs 单独使用裁剪至可行区间的解计算。
