# 实验一的 KKT 解精修消融

本目录只使用原版 SCQPTH 和盒约束 KKT 精修，没有导入 AA 代码。实验固定为 CPU 双精度、Windows、AMD Ryzen 7 6800H，PyTorch 1.13.1、Python 3.9、4 线程。计时与参考解生成串行分开。原始数据和求解器来自 [scqpth_bench](https://github.com/ipo-lab/scqpth_bench/tree/de33b9f958649bd4b62de710972188eba13d5234) 与 [scqpth](https://github.com/ipo-lab/scqpth/tree/863b73db1a2067520e0fb7b82d71d4dd5eb6e054)，源码与许可证在 ../vendor。

## 运行

在 exp1 目录使用 PowerShell。新环境可用 uv venv --python 3.9 后接 uv pip install -r requirements.txt -b build.txt。已有结果可以直接查看，无需复算。

```powershell
.\.venv\Scripts\python.exe kkt/reference.py
.\.venv\Scripts\python.exe kkt/verify.py
.\.venv\Scripts\python.exe -u kkt/bench.py
.\.venv\Scripts\python.exe kkt/stats.py
.\.venv\Scripts\python.exe kkt/plot.py
.\.venv\Scripts\python.exe kkt/package.py
```

reference.py 与 bench.py 会跳过已有的 reference 与 parts 文件。如需从头运行，先将对应目录备份改名。修改求解器后切勿混用不同版本的 parts。绘图默认使用 Windows 微软雅黑。代码提供 KKTBox.apply(Q,p,l,h,eps)，只对本实验的正定 Q 和 p 返回梯度，输入形状为 (批量,n,n) 与 (批量,n,1)，上下界为固定参数。

## 设计与计时

- 固定 8 个维度 10、25、50、100、250、500、740、1000。script 使用官方数据生成器的上下界，paper 将上下界乘回 n。两个容差 1e-3 和 1e-5 同时用于绝对和相对误差。每个设置重复 10 次，种子 0 到 9，每批 32。两档容差共用同一套 5120 个独立参考问题。两种尺度配对使用相同的 Q、p 和原始随机上下界。
- 每批只求一次原版 ADMM。未精修的 x,z,y 是基线，精修版在其副本上做活跃集校正。因而两版 ADMM 步数相同。先用 10 维预热。前向时间是 scqpth_solve 的时间，精修版额外计入 polish() 全部开销。反向分别调用作者 scqpth_grad，按种子奇偶交换顺序。每批损失为所有解分量之和，上游梯度全 1。数据生成、参考解、误差计算和 PyTorch 自动求导框架的额外开销均排除在计时外，不能与之前独立的计时直接相减。
- verify.py 在 4 个批次 × 两种容差上核对直接调用与原作者可微层、KKTBox 可微层的 x、dQ 和 dp 均逐元素一致。精修代码没有读取参考解，所有回退都保留在统计中。

## 精修与回退

采用 Qx+p+y=0 的对偶变量符号。通过原版投影点 z 和对偶变量 y 的符号预测活跃项。若变量落在下界且 y<0 则初判为下界活跃，上界且 y>0 则初判为上界活跃。边界位置容差 1e-12。A 为活跃指标集合，F 为自由指标集合，固定活跃变量后用 Cholesky 分解求解

    Q_FF x_F = −p_F − Q_FA x_A

实验一保证 Q 正定，非空主子矩阵也正定。若自由变量越界，将其加入相应的活跃集。若下界处 g=Qx+p 为负或上界处 g 为正，将对应分量释放。每个实例至多 5 轮。活跃集不再变化后设置自由项 y_F=0，活跃项 y_A=−g_A，同时检查可行性、对偶符号及驻点条件。驻点残差与投影梯度残差均须不超过 1e-9，且投影梯度残差不能大于原始值，否则回退。精修成功后 z=x。status 为 accepted、residual、round_limit、factorization 或 nonfinite。residual 包含原版已到机器精度、重算反而略差的情况。

保持反向实现不变。作者的投影导数按 x+y 是否越界选择，含原版正则化 eps=1e-6。对固定的 Q、A 和上游梯度，p 梯度只会因投影导数改变而变，Q 梯度还依赖 x。本实验检验前向精修对原隐式反向的影响，没有用解析参考梯度替换原版梯度，也没有对精修分支逐步求导。

## 参考解和梯度

- 对每个问题独立使用 OSQP，关闭抛光，绝对与相对容差从 1e-10 起。检查驻点、可行性、投影残差及边界距离和乘子能否区分自由与活跃项。若边界判断不明确，加严求解容差至 1e-12 或 2e-13，复核阈值从 1e-8 收紧到 1e-10。ref_margin 是自由变量离边界的距离和活跃乘子绝对值的最小值，作为数值判别参考。所有参考解均需通过检查才可计入。
- 对于稳定活跃集，参考损失 L=sum(x) 的 p 梯度 d_A=0，Q_FF d_F=−1，Q 的对称梯度为 (d xᵀ+x dᵀ)/2。由高精度 OSQP 的乘子确定参考活跃集，使用 SciPy 正定线性求解。verify.py 另外对 16 个问题各做一次对称 Q 方向、一次 p 方向的中心差分，用于抽查解析参考值。具体数值见 finite_difference.csv。不能将边界切换点的梯度视作处处可微。
- OSQP 是数值参考，接近参考精度时不能从相对差异的最后几位判断更准确的一方。pg 为未归一化的无穷范数 ‖x−clip(x−Qx−p,l,h)‖∞，可直接检验盒约束最优性。station 为 ‖Qx+p+y‖∞。violation 为最大越界量。obj_abs 为原始目标与参考目标的绝对差，obj_feas_abs 使用裁剪到可行域的返回值比较。mask_wrong 为反向投影掩码与参考自由/活跃分类不一致的坐标数。

## 文件与统计口径

samples.csv 每行一个问题和容差，时间列为整批耗时，不能在此直接相加。batches.csv 每行一个种子及设置，时间单位为秒。summary.csv 每行一个设置，groups.csv、tolerances.csv、overall.csv 逐步汇总。reference 存储 OSQP 解、乘子、解析 dp、精度检查记录。parts 为断点文件。base_ 与 kkt_ 分别指原始和精修路径。

x、dp 与 dQ 分别表示解、线性项梯度和对称二次项梯度。err 为欧氏或 Frobenius 绝对误差，norm 为参考范数，rel 为相对误差。参考范数为零时单实例相对误差留空并保留绝对误差。pooled 为所有实例误差平方和的平方根除以参考值平方和的平方根，包含零梯度实例。rel_median、rel_p95 等为单实例分位数，batch_median 为每批合并误差的中位数。miss 为至少一个坐标的掩码有误的实例数。extra_pct 为精修时间之和除以原前向时间之和。汇总表中的其余时间是各批次中位数。所有分组均含回退样本。
