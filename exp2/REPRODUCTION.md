# SCQPTH 实验二复现

本目录对应 Butler 的 [SCQPTH](https://arxiv.org/abs/2308.08232) §4.2。原始计时、诊断、选方案和最终验证分开保存。论文结果见 [RESULTS.md](RESULTS.md)，改进结果见 [实验导航](README.md#实验导航)，方法出处见 [REFERENCES.md](REFERENCES.md)。

## 运行

在团队仓库的 `exp2` 目录执行以下命令。需要保留相邻的 exp1/vendor 下的 scqpth 和 scqpth_bench。已配置好的本地环境可跳过前两行。

~~~powershell
uv venv --python 3.9
uv pip install -r requirements.txt -b build.txt
.\.venv\Scripts\python.exe quickstart.py
.\.venv\Scripts\python.exe verify.py
.\.venv\Scripts\python.exe gradient/reference.py
~~~

- 本次硬件为 Windows 笔记本，Intel Core i7-11800H，约 16 GB 内存。Python 3.9.25、PyTorch 1.13.1 CPU、NumPy 1.24.1、CVXPY 1.3.0、CVXPYLayers 0.1.5、QPTH 0.0.15、OSQP 0.6.2.post8。MKL、OpenBLAS、OMP 线程环境变量设为 4，diffcp 使用库自身的批处理方式。这里的四线程设置并不限制所有第三方工作线程。各计时实验顺序运行，机器存在正常系统负载。

## 代码出处

- 团队仓库基线为 40f5ce2。直接引用 [原版 SCQPTH](../exp1/vendor/scqpth/scqpth/scqpth.py) 的 863b73db 分析前向、复用反向。数据来自 [官方实验生成器](../exp1/vendor/scqpth_bench/experiments/utils.py)，版本 de33b9f9。一般约束的 [官方脚本快照](vendor/experiment_2.py) 和 [许可证](vendor/LICENSE) 仅供比对，脚本会在导入时执行实验。复现入口是 [run.py](run.py)。[adaptive/solver.py](adaptive/solver.py) 是按该版本修改的实验实现，只支持本实验的正定、有限边界、无热启动场景。
- [sparse_compile.py](sparse_compile.py) 将实验一的 Windows 稀疏编译适配推广至 2m 条不等式。仅在构造 CVXPYLayers 模型、n≥250 时替换仿射映射生成过程，完成后恢复。verify.py 在 n=3、10、25、50 和两种 m 上逐项校验原生与稀疏编译得到的两张矩阵和锥维度。

## 实验方案

同一维度、同一种子下，生成器先抽取目标参数 Q、p，再生成约束矩阵。m=n 与 m=2n 因而共享 Q、p。测试按种子与选型组分开，计数按求解的问题数统计。计时记录保留实验当时的实现，验证层后来补充了对无穷、重合和间距不超过 1e-10 的上下界的入口检查。

| 项目 | 本次采用的规则 |
|---|---|
| 问题 | 最小化 ½xᵀQx+pᵀx，满足 l≤Ax≤u。将双边约束写成 G=[−A; A] 和 h=[−l; u]，给 QPTH 与 CVXPYLayers。 |
| 数据 | Q=LᵀL+0.01I，L 的标准正态元素乘 50% 伯努利掩码。p 为标准正态，l 在 (−1,0)，u 在 (0,1)。A 的掩码概率为 15%，若一行掩码全零则重新抽掩码。故小 n 的实际密度可能超过 15%。 |
| 规模 | 正文取 n=10、25、50、100、250、500、740、1000，原图及脚本取 750。主表不把 740 当作 750。m=n 或 2n，内部绝对与相对容差分别同设 10⁻³ 或 10⁻⁵。每批 32 道题，种子 0–9。 |
| 求解器 | SCQPTH 与 QPTH 规划八档，CVXPYLayers 至 n=500。作者脚本默认只选一个组合，本地入口遍历组合。QPTH 最多 20 步，连续未改进上限 3。SCS 最多 10,000 步。相同的 eps 在不同求解器中含义不同。 |
| 计时 | CPU 双精度，使用高分辨率单调计时器。数据、建模、参考解和写盘在计时外。CVXPYLayers 的 Cholesky 在前向内。损失为 x 的分量和，原生接口反传全 1，梯度回传到 Q、p、A。作者的 l、u 在基准任务中不求导。 |
| 汇总 | 每次先相加得到总耗时，再分别取中位数。误差棒按作者函数使用 1.96 × 样本标准差 / √批数。这不是严格的中位数置信区间。少于两批不画误差棒，少于十批标出实测数，不参加完整网格结论。 |
| 缩放 | 论文 §2.3 和源码关于 E 的写法有差异。基线取源码的 1/‖(AD)ᵢ‖∞。额外对照 paper 只把这一个位置替为行范数，未声称还原论文的所有细节。 |
| 反向 | 默认实现前向保存 ρ，反向调用 scqpth_grad 时未传它，实际按 ρ=1 和正则量 10⁻⁶ 计算。本实验保留该行为。无论是否缓存，均不把前向缩放坐标下的 LU 直接交给反向。 |

## 重建顺序

下面是复现入口。要重新计时，请在独立副本中备份并移走各实验对应的 CSV，保留源代码、子目录和原始交付包。主表和逐批计时支持断点续跑，已存在的键会跳过。诊断、校准成本表和图表以新生成结果为准。多次计时不能共用同一写入文件并行启动。本地参考解缓存位于 .local/refs，仅在同版本生成器下复用。

~~~powershell
$py = ".\.venv\Scripts\python.exe"
& $py run.py --sizes 10 25 50 100 250
& $py run.py --sizes 500 --solvers SCQPTH
& $py run.py --sizes 500 --solvers QPTH --factors 1
& $py run.py --sizes 740 1000 --solvers SCQPTH --factors 1
& $py run.py --sizes 740 --solvers SCQPTH --factors 2
& $py run.py --sizes 740 --solvers QPTH --factors 1
& $py adaptive/diagnostics.py
& $py adaptive/intervention.py
& $py adaptive/batch_size.py
& $py ablation/study.py --modes ablation
& $py ablation/study.py --modes cross --sizes 25 50
& $py equal/measure.py
& $py adaptive/crossover.py
& $py ablation/study.py --modes mechanism active --exponents 5
& $py adaptive/scaling.py
& $py adaptive/scaling.py --sizes 25 --seeds 10 11 12 --methods none paper ruiz
& $py ablation/study.py --modes holdout
& $py equal/measure.py --confirm --sizes 25 50 100
& $py ablation/study.py --modes larger --sizes 250 --exponents 5 --seeds 20 21 22
& $py summarize.py
& $py figures.py
& $py gradient/reference.py
& $py audit.py
& $py ablation/factorial.py
& $py gradient/rank_study.py --large
& $py gradient/check_vjp.py
& $py cross/confirmation.py --large
& $py equal/tested.py
& $py validation.py
& $py validation_figures.py
~~~

**补测与资源限制**　run.py 无参数时按主表依次补缺。--sizes、--solvers、--factors、--exponents 和 --seeds 可只跑子集。--minutes 在批次之间检查预算。--retry 重试已记录异常。--allow-large 解开高内存组合限制，仅适合内存充足的机器。QPTH 的批量矩阵尺寸随 2m 增长，不能在小机器上假定完整批次都放得下。为保持论文口径，全程不把 32 个问题拆成小批再相加。每个计划位置的状态见 [coverage.csv](results/coverage.csv)。ok 表示返回解和所求梯度有限，收敛与实际精度需另行验证。

## 四组对照和梯度验证

推导与适用条件见 [METHOD.md](report/METHOD.md)。在 exp2 下执行 `python check.py`，脚本会复制源码及逐批数据，在临时目录运行数值检查并重建表格和图片。它不重做整套计时。

| 入口 | 输入与输出 |
|---|---|
| ablation/factorial.py | 同阈值 2 和乘子重标定的 2×2 四组对照。两套各 960 条，四轮平衡顺序。equal 模式从 new_selection.csv 取目标与对应内部容差。不同触发规则按各自校准结果运行，同规则的全量及缓存共用该容差。 |
| gradient/rank_study.py --large | 对每个批次共享前向状态，另用 OSQP 和独立零空间法求伴随。种子 20–24 是发现组，30–34 是检验组，250 维补充用 30–32。重复使用随机损失的样本单列。每种反向单独预热，三轮轮换。 |
| gradient/check_vjp.py | 二维反例，三种约束形状，Q、p、A、上下界五类输入的真实反向与中心差分对照，另测重复与弱活跃边界。 |
| cross/confirmation.py --large | 种子 30–34，同一局部调参的四种反向，与官方版、改良整批、QPTH、CVXPYLayers 做端到端比较。250 维补测五个方法，种子 30–32。 |
| equal/tested.py | 先用 30–34 诊断放宽前向精度的影响，再用 50–54 独立测试。前三个对照按 new_selection.csv 取 10⁻⁵ 解误差目标下已冻结的内部容差。两种验证版从 10⁻³ 开始，不用 OSQP 筛选活跃集。 |
| validation.py | 检查逐批数据完整性、缓存一致性、精度门槛与异常，生成验证表。 |

实验一与实验二均使用标准 KKT 原理。实验二新增代码针对一般双边约束，推导保留显式依赖的反向路径。为验证这一机制，单纯改反向时保持同一前向解。VerifiedQP 是单列的求解层，改变前向并复用分解。原有脚本默认仍调作者的反向。要编译独立 PDF，在 exp2 目录连续两次执行 `pdflatex -interaction=nonstopmode -halt-on-error -output-directory=report -jobname=Exp2_B report/preview.tex`，若相邻课程目录没有样式文件，预览会使用 article 默认排版和一英寸页边距。

## 数据字段与判据

1. **识别批内影响**。peers.csv 固定第 0 个样本。intervention.csv 根据种子 0 的首次事件选定索引 12，然后对所有十个种子保留此索引。分为单独求解、32 份复制、同批其余 31 题、其余题反序。只在诊断中强制运行至指定步数。profile.csv 保存另一次正常停止运行的首次分解和重分解计时。checks.csv 包含每次越阈数、停机掩码相关计数、实变掩码和更新后的 ρ。i 为零基循环索引，i=200 的更新影响第 201 步，依据上次 i=175 的检查值。
2. **隔离改动**。G0 是相同实验路径下的源码逻辑。G1 只缓存，G2 只改逐样本触发，G3 同时改两者。fixed 保留各实例初始化后固定 ρ。live 只允许未停止的实例触发，仍然全批更新未停止项。t2 表示倍率阈值从 10 降至 2。rescaled 表示更新 ρ 后做 u←(ρ旧/ρ新)u，保持换参瞬间的 y=ρu 连续。rescaled 单独作为名称时对应默认阈值的 G3 加此操作。
3. **校准工程策略**。adaptive/crossover.py 在种子 0、1 上对每种规模测 10 个变化数，交替执行两种 LU，预热两次，记录 9 次。按变化数等权、各取中位成本最小化，得到第一个改用全量分解的变化数。active.csv 在有真实调参的阈值 2 场景中验证。选择性缓存成立的前提是同一次前向内 Q、A、缩放及正则量固定，没有跨问题复用。
4. **行单位压力测试**。对每个问题独立打乱 10⁻³ 到 10³ 间的对数均匀行倍率，A、l、u 同乘。canonical 在进入求解层前把每行及边界除以该行无穷范数，反向也在这个坐标系工作，求导时固定正预处理系数。与原始问题的 OSQP 解、原始单位下的约束违反量以及 p、对称 Q 的参考梯度比较。此选项没有并入主速度数字。
5. **分离选型与测试**。新方案在种子 10–14 上探索，冻结配置后用 20–24 测量。每个规模与容差组合先用种子 42 预热，随后轮换方法顺序。holdout 保留原始八个计时位置中的六种实验二方法和原始顺序编号，复跑时另外两个位置留空。holdout 是相同内部容差，new_equal 是相同外部精度目标。equal 使用早期 10–14 的测试种子，不能与后续新验证混合。每张表中的 total 为秒，steps 为整批步数，refactors 为重分解矩阵个数，初次 32 个矩阵不计入。
6. **独立精度检查**。OSQP 的相对和绝对容差为 10⁻⁹，开启 polish。用平稳性和投影法锥残差复核。把 |yᵢ|>10⁻⁶ 的行组成活跃矩阵 B，若其不满行秩或非活跃行松弛量低于 10⁻⁷，排除该例的梯度比较。解分块系统 [Q Bᵀ; B 0][d;w]=[−1;0]，得 ∂L/∂p=d，∂L/∂Q=(dxᵀ+xdᵀ)/2。gradient/reference.py 用中心差分检查这个独立基准。求解器的梯度误差与基准自身的差分误差分开记录。
7. **等精度门槛**。校准种子 0、1 逐档试 10⁻³ 至 10⁻¹²，选两批最坏相对解误差均达标的最宽容差。两批都到步数上限或满足最严目标则停止。均未达标取最坏误差最小的档并标明校准失败。同一内部容差对应两个目标时共享一次测试。测试以每批内最大的 ‖x−x*‖₂/‖x*‖₂ 判断，五批全过才列为该设置达标。速度比为官方版与改进版各自总时间中位数之比。x_rel、dp_rel、dQ_rel 为单批拼接后的相对范数误差，汇总表取跨批中位数。这些列不等同于逐题最坏误差 worst。
