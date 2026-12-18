# 实验一 · AA-KKT-SCQPTH 四方法配对实验

[结果与分析](RESULTS.md)　[各设置统计](summary.csv)　[加速比与区间](comparisons.csv)

## 运行方式

在 exp1 目录运行。沿用 Windows、Python 3.9、PyTorch 1.13.1 CPU、双精度、4 线程。新环境可先执行 uv venv --python 3.9 和 uv pip install -r requirements.txt -b build.txt。图中中文默认采用 Windows 微软雅黑。

~~~powershell
.\.venv\Scripts\python.exe kkt/reference.py
.\.venv\Scripts\python.exe -u joint/compare.py
.\.venv\Scripts\python.exe joint/stats.py
.\.venv\Scripts\python.exe joint/verify.py
.\.venv\Scripts\python.exe joint/plot.py
.\.venv\Scripts\python.exe joint/report.py
.\.venv\Scripts\python.exe joint/package.py
~~~

从 Git 仓库复测时按上面的顺序运行。独立实验包另含参考解与逐批断点。reference.py 跳过已有参考解，compare.py 检查每批文件后跳过已有完整批次。如需独立重新计时，先备份改名已有的 joint/parts。若修改数据分布或种子，另行备份改名 kkt/reference 并重新生成，避免混用旧数据。计时期间请避免其他高负载任务。旧实验的 aa/paired.csv 与 kkt/batches.csv 只供交叉检查。

## 问题与对照

求最小值 ½ xᵀQx + pᵀx，约束 l ≤ x ≤ h。使用原实验生成器和固定 A = I。script 为官方脚本的上下界，paper 把脚本的界乘回 n。两组同种子使用相同的 Q、p。维度为 10、25、50、100、250、500、740、1000。绝对与相对容差同时设成 1e-3 或 1e-5。每个设置使用种子 0 至 9，每批 32 个问题。两种容差复用同一套 5,120 个参考问题。32 个设置中每个方法各有 10,240 条样本记录，并非 10,240 个独立随机问题。

| CSV 中的方法名 | 前向迭代 | 停止后处理 |
|---|---|---|
| SCQPTH | 原始 ADMM | 无 |
| AA | 带保护的 Anderson 加速 | 无 |
| KKT | 原始 ADMM | 活跃集精修 |
| AA-KKT | 带保护的 Anderson 加速 | 活跃集精修 |

联合算法的可微层为 compare.py 中的 JointBox.apply(Q,p,l,h,eps)。只支持本实验的正定 Q、固定盒约束以及对 Q、p 求导。Q 形状为 (B,n,n)，p、l、h 形状为 (B,n,1)。以下为其前向顺序。

1. 调用 ../aa/paired_solver.py，以 (x,z+u) 为混合状态，历史差分深度最多 5，间隔 3。最小二乘加正则化，候选在下一步残差变差时回退。初始超过半批对偶为零时等待 175 步，参数切换清空历史。沿用上轮 AA 设置。
2. 达到原 ADMM 停止条件后，将 x,z,y 交给 ../kkt/polish.py。由投影点 z 与乘子 y 估计上下界活跃集。设 B 为活跃坐标，F 为自由坐标，固定 x_B 为相应边界，由 Cholesky 解 Q_FF x_F = −p_F − Q_FB x_B。根据越界与乘子符号调整活跃集，至多 5 轮。
3. 逐例检查活跃集稳定性、平稳性与投影梯度残差。平稳性和投影梯度残差均须不超过 1e-9，后者也不得大于精修前。未通过则保留原始状态，照常计时和统计。
4. 将最终 x,z,y 送入原版 scqpth_grad，反向正则参数保持 1e-6。损失 L = Σᵢ xᵢ，上游梯度全 1。未对 AA 迭代或精修步骤展开求导。

## 计时和验证

- 各批按种子奇偶交替安排两条迭代路径的顺序，精修与未精修共用相同 ADMM 状态。先用 25 维预热。保持原始每 25 步检查停止条件的策略，步数为整批实际执行数。精修轮数单列，未折算成 ADMM 步数。
- 每个方法分别计时反向计算并轮换顺序。forward = admm + polish，total = forward + backward，单位秒。数据生成、参考解读取、诊断和自动求导框架调度未计入。各方法合计值表示单独使用该路径的求解成本，不能把四个方法的总数相加当作实验墙钟时间。
- 参考解复用 ../kkt/reference.py 独立 OSQP 双精度求解结果，关闭 OSQP 精修，从 1e-10 容差开始，检查残差及边界分类。参考梯度用高精度解的活跃集计算，dp_B = 0，dp_F = −Q_FF⁻¹ 1，dQ = (dp xᵀ + x dpᵀ)/2。参考解不参与求解或精修。原参考梯度抽查见 ../kkt/finite_difference.csv。
- verify.py 将原作者可微层、AA 层、KKT 层和 JointBox 的结果与计时调用逐元素比较。另对三批历史异常中的掩码误判样本，用梯度偏差最大的算法与参考梯度之差作为单位扰动方向，分别对 p 和对称 Q 做 OSQP 中心差分。两侧需保持活跃集稳定。该检查有意选择异常方向，不能估计平均误差。
- 原代码与许可证在 ../vendor/scqpth 与 ../vendor/scqpth_bench，固定版本见 ../kkt/README.md。

## 数据字段

- samples.csv 逐例保存，status 为精修结果，rounds 为精修轮数。时间、迭代步数和 converged 是批次量，在一批的 32 行中重复，统计时间请用 batches.csv。
- summary.csv 按约束组、容差、维度汇总。groups.csv、tolerances.csv、overall.csv 分别按约束组和容差、仅按容差、全部合并。exp 字段 3 和 5 分别代表 1e-3 和 1e-5。时间和步数默认批次中位数，带 _sum 后缀的为累计值。overhead_pct 为精修总时间占本路径 ADMM 总时间的百分比。
- x_rel、dp_rel、dQ_rel 为误差拼接后的范数除以参考值拼接后的范数，矩阵使用 Frobenius 范数。_median、_p95、_max 汇总各样本相对误差。pg 为 ‖x − clip(x − Qx − p,l,h)‖∞，station 为 ‖Qx + p + y‖∞，violation 为最大越界量。obj_feas_abs 为裁剪到可行域后的目标值与参考目标值之差的绝对值。
- 反向投影掩码由 x+y 是否越界确定。mask_wrong 为与 OSQP 参考活跃集不一致的坐标数，mask_misses 为含误判的样本数。掩码相同时 p 梯度不随 x 的数值精度继续提高，Q 梯度仍依赖 x。
- comparisons.csv 的加速比为对照方法中位数除以联合方法中位数。每个设置用同一批 10 个种子做 10,000 次配对有放回抽样，报告 2.5% 和 97.5% 分位数。区间描述当前种子下的波动，未做多重比较校正。wins 是逐批严格更快的次数。trace.csv 记录两条 ADMM 路径在 250 维、种子 0、容差 1e-5 的停止检查。
