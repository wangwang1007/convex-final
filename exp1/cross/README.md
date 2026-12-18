# 实验一 · 联合算法与原论文对照方法

[比较结果](RESULTS.md)　[分维度汇总](summary.csv)　[按种子配对比较](comparisons.csv)

## 复现

在 exp1 下使用 PowerShell。沿用先前的 Python 3.9、PyTorch 1.13.1 CPU、双精度和 4 线程，依赖见 requirements.txt、build.txt。Windows 新环境可以先执行 uv venv --python 3.9 和 uv pip install -r requirements.txt -b build.txt，图中文字默认使用微软雅黑。

~~~powershell
.\.venv\Scripts\python.exe kkt/reference.py
.\.venv\Scripts\python.exe -u cross/benchmark.py
.\.venv\Scripts\python.exe cross/stats.py
.\.venv\Scripts\python.exe cross/verify.py
.\.venv\Scripts\python.exe cross/plot.py
.\.venv\Scripts\python.exe cross/report.py
.\.venv\Scripts\python.exe cross/package.py
~~~

从 Git 仓库复测时按上面的顺序运行。若使用已包含逐批断点和参考解的独立实验包，重建数表可直接从 stats.py 开始。benchmark.py 按完整方法批次写入 cross/parts，自动跳过通过结构检查的已有记录。如需重新计时，先将已有的 cross/parts 改名备份。如改变输入须同时备份改名 kkt/reference 并重算参考解。单独运行计时，避免其他高负荷任务。原始代码来源、依赖及编译兼容说明见 [实验一说明](../REPRODUCTION.md)，联合算法的细节见 [联合算法说明](../joint/README.md)。

## 数据和计时

- 盒约束二次规划的目标是最小化 ½ xᵀQx + pᵀx，满足 l ≤ x ≤ u。Q 为随机 Gram 矩阵加 0.01 I。script 沿用原始生成器的界，paper 乘回 n。固定 n 与 seed 时，两组复用 Q、p 和原始边界随机数。每批 32 例，种子 0 至 9。exp 为 3 或 5，对应容差 1e-3 或 1e-5，两个容差复用同一批输入。选用正文的 740 维。
- 每个设置的 10 个批次内，所有方法共享相同数据。对每个求解器单独建立 Q、p 梯度，核对共享输入的版本未发生变化。种子间轮换方法顺序，全部串行执行。原作者各方法参数来自 ../run.py 中的 models_for。共享的绝对和相对容差只适用于相应支持的求解器，不能把各求解器相同的名义容差理解为相同的实际误差。
- SCQPTH 与 LQP 的迭代上限均为 10,000。QPTH 使用原脚本参数 maxIter=20、notImprovedLim=3、check_Q_spd=False。CVXPYLayers 的 SCS 上限为 10,000，沿用原实验在 250、500 维所需的 Windows 稀疏编译兼容处理，SCS 与 diffcp 保持原样。按之前的约定，不运行 740 和 1,000 维的 CVXPYLayers。
- AA-KKT 直接调用 ../joint/compare.py 中的 JointBox.apply，包含内部单位阵创建、AA 迭代和 KKT 精修，反向保留原始隐式微分及 1e-6 正则化。每种模型前向和 PyTorch backward 分别计时，包括 CVXPYLayers 的 Cholesky。反向损失为所有解分量之和。与论文复现一致，模型构造、随机数据、参考解、误差复核和写盘均不计时，未单独预热，也未删除离群值。本次加入了轮换顺序及已返回的迭代步数记录。上一轮联合消融使用内部求解器计时，未混入这里的耗时。
- 每个设置的耗时是 10 个批次的中位数，total 先逐批将前向和反向相加。加速比为对照中位数除以联合版中位数，超过 1 表示联合版更快。对 10 个配对种子重抽 10,000 次，报告加速比的 2.5% 和 97.5% 分位数。区间反映本次样本波动，未做多重比较校正。实际耗时会受机器和运行负载影响。_sum 是各批时间之和，会受到耗时较长设置的影响。
- 步数 steps 为 SCQPTH、LQP 或联合版的 ADMM 循环数，联合版不把精修轮次当作 ADMM 步。达到 10,000 步单独标记为触及上限。不同求解器每步成本和停止准则均不同。QPTH 及 CVXPYLayers 没有在此记录步数。warnings 和 stdout 为批次警告和打印信息。不能仅由未收到警告推断收敛。

## 误差

- 独立参考解复用 ../kkt/reference.py 的高精度 OSQP 记录。关闭 OSQP 精修，从 1e-10 容差开始，检查平稳性、可行性及活跃集分离。参考梯度由参考活跃集直接计算。自由坐标 F 上 dp_F = −Q_FF⁻¹ 1，活跃坐标的 dp 为零，dQ = (dp xᵀ + x dpᵀ)/2。固定界和对称 Q 方向，比较梯度的对称部分。参考梯度的中心差分抽查见 ../kkt/finite_difference.csv。
- x_rel、dp_rel、dQ_rel 为拼接后的误差范数除以参考值拼接后的范数。向量使用二范数，矩阵使用 Frobenius 范数。合并误差会突出少数大偏差，_median、_p95 和 _max 分别为逐例相对误差的中位数、95 分位数和最大值。接近参考精度的数值不宜用倍数做过度解读。
- pg 为投影梯度残差 ‖x − clip(x − Qx − p,l,u)‖∞。violation 为最大越界量。obj_feas_abs 为裁剪至可行域后目标值与参考目标值差的绝对值。精度与速度分别统计，不把两者合为任意加权分数。

## 数据文件

| 文件 | 用途 |
|---|---|
| samples.csv | 逐例精度。每批时间在 32 行中重复，勿逐行累加 |
| batches.csv | 每个方法每批一行，含前向、反向、总时间和误差 |
| summary.csv | 按方法、边界组、容差、维度的汇总与排名 |
| comparisons.csv | 与联合版配对。_speedup 和 _ratio 均为对照除以联合版，越大表示联合版越有优势。faster_and_all_lower 要求总耗时、解及两项梯度误差均严格更低 |
| groups500.csv、common500.csv | 五种方法在 10 到 500 维的共同范围，分别按组汇总和总体汇总 |
| full.csv | 四种覆盖完整维度的方法，10 到 1,000 维 |
| groups.csv | 各方法自身覆盖范围内按组汇总，包含 CVXPYLayers 的行仅覆盖至 500 维 |
| stats.log | 完整性检查及与前次消融实验的核对 |

