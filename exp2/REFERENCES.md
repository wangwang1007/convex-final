# 实验二的方法出处与贡献范围

[论文复现](REPRODUCTION.md) · [推导与检验](report/METHOD.md) · [BibTeX](report/references.bib)

## 前向求解

| 文献 | 已有方法 | 实验二核对的内容 |
|---|---|---|
| [Butler，SCQPTH，2023](https://arxiv.org/pdf/2308.08232)，第 2.3 节式 (13)–(14)、第 4.2 节 | 利用归一化残差比的平方根调整罚参数，设置倍率阈值。 | [固定同一问题](adaptive/RESULTS.md)，替换同批的其他样本，测量触发时刻、罚参数及下一步残差。 |
| [Boyd 等，2011，第 3.4.1 节](https://web.stanford.edu/~boyd/papers/pdf/admm_distr_stats.pdf#page=24) | 改变 $\rho$ 时更新缩放乘子 $u\leftarrow(\rho_{\rm old}/\rho_{\rm new})u$，保持 $y=\rho u$。 | [逐项对照](adaptive/analysis.md) 区分降低阈值和保持乘子连续两种效果。 |
| [Stellato 等，OSQP，2020，第 5.2 节](https://web.stanford.edu/~boyd/papers/pdf/osqp.pdf#page=15) | 改变罚参数会带来矩阵重分解成本。[第 4 节](https://web.stanford.edu/~boyd/papers/pdf/osqp.pdf#page=11)另述基于候选活跃集的解精修。 | 固定阈值、乘子处理和默认反向，交叉比较整批或逐题触发、全量或选择性 LU。[四组结果](ablation/RESULTS.md) 显示分解数下降没有保证时间优势。 |
| [Wohlberg，2017](https://arxiv.org/abs/1704.06209) | 分析残差平衡的尺度敏感性。 | [缩放测试](adaptive/scaling.py) 给每行及两侧边界同乘正数，检查可行集不变时的数值误差。行归一化只作为可选方案。 |

## 反向求导

[SCQPTH 第 3 节式 (17) 后](https://arxiv.org/pdf/2308.08232#page=5) 使用 $(A^\top A)^{-1} A^\top$。该恢复步骤要求满列秩。论文第 2 节讨论过追加单位阵。这里分析未追加单位阵的输入，且 $Q$ 正定，故前向的 $Q+\rho A^\top A$ 可逆。[发布版代码](../exp1/vendor/scqpth/scqpth/scqpth.py#L442-L455) 在反向给 $A^\top A$ 加上正则项。对 $g\in\ker A$，仍有 $A(A^\top A+\epsilon I)^{-1}g=0$。

[两组二维实验](gradient/null_direction.csv) 直接调用原版 SCQPTHNet。保留或删掉不活跃行都能复现正确解与错误导数并存的情况。我们保留 $X(v,p)$ 对 $p$ 的显式依赖，推导相同固定点下的伴随方程，再消去不活跃行。该结果限定于所测试的默认反向，作者仓库还提供了另一条 KKT 路径。

| 文献 | 与本实验的关系 |
|---|---|
| [Blondel 等，NeurIPS 2022](https://papers.neurips.cc/paper_files/paper/2022/hash/228b9279ecf9bbafe582406850c57115-Abstract-Conference.html)，第 2.1 节 | 预印本[第 3 页](https://arxiv.org/pdf/2105.15183#page=3)推导隐式方程的雅可比矩阵，[第 4 页](https://arxiv.org/pdf/2105.15183#page=4)说明如何解转置系统计算向量雅可比积。对应[直接伴随方程](gradient/derivative.py#L21-L33)。 |
| [Pan 等，BPQP，NeurIPS 2024，定理 1 与式 (6)](https://papers.neurips.cc/paper_files/paper/2024/file/8db12f7214d3a1a0c450ba751163e0fd-Paper-Conference.pdf#page=5) | 用活跃约束构造等式约束的反向二次规划。 |
| [Magoon 等，dQP，NeurIPS 2025，第 3.3 节定理 3.1](https://papers.neurips.cc/paper_files/paper/2025/file/9bd9aa8c2326b67321eb1f5f281ba618-Paper-Conference.pdf#page=6) | 在适当的正则条件下利用活跃行和约化 KKT 系统求导。对应 [紧凑解法](report/METHOD.md) 与 [候选活跃集验证](gradient/verified.py)。 |

活跃集求导和 Schur 补已有文献基础。本实验的工作是定位默认路径中的梯度损失，给出可复算的反例，验证两种求导形式的对应关系，并在相同前向状态下测量误差。固定活跃集、活跃行独立及严格乘子符号是局部结论的条件。未证明退化点可微，也未证明逐题触发在任意数据上更快。

## 复现基线

[OptNet，Amos 与 Kolter，2017](https://proceedings.mlr.press/v70/amos17a.html) 对应 QPTH。[Differentiable Convex Optimization Layers，Agrawal 等，2019](https://web.stanford.edu/~boyd/papers/diff_cvxpy.html) 对应 CVXPYLayers。版本、计时范围和作者源码快照见 [复现说明](REPRODUCTION.md)。
