# 参考文献与项目贡献

[项目首页](README.md) · [理论](THEORY.md) · [算法分析](ANALYSIS.md) · [实验讨论](DISCUSSION.md)

这里把论文给出的方法、课程项目实现的改动和支持结论的证据分开列出。文献中的收敛保证需要对应的算法和假设，不能直接移用到不同的实现。

## 1. 原始工作与代码版本

- Andrew Butler (2023). [SCQPTH: An Efficient Differentiable Splitting Method for Convex Quadratic Programming](https://arxiv.org/abs/2308.08232)。[第 2 节](https://arxiv.org/pdf/2308.08232#page=3)给出前向分裂，[第 3 节](https://arxiv.org/pdf/2308.08232#page=5)给出不动点求导，[第 4 节](https://arxiv.org/pdf/2308.08232#page=7)给出三项实验。复现覆盖范围见[首页](README.md)。
- 作者发布的[基准脚本](https://github.com/ipo-lab/scqpth_bench/tree/de33b9f958649bd4b62de710972188eba13d5234)、[SCQPTH](https://github.com/ipo-lab/scqpth/tree/863b73db1a2067520e0fb7b82d71d4dd5eb6e054) 和 [LQP](https://github.com/ipo-lab/lqp_py/tree/ac3065a51c0d95f3c9588b5f6919877dda7c7366) 均链接到固定版本。仓库内的上游文件和许可证见 [exp1/vendor](exp1/vendor/) 与 [exp2/vendor](exp2/vendor/)。

## 2. 凸优化、分裂与加速

| 文献 | 与项目的关系 |
|---|---|
| Boyd & Vandenberghe (2004), [Convex Optimization](https://web.stanford.edu/~boyd/cvxbook/) | 第 4、5 章的凸优化与对偶理论，第 10 章的等式约束系统。对应[理论推导](THEORY.md)。 |
| Boyd, Parikh, Chu, Peleato & Eckstein (2011), [Distributed Optimization and Statistical Learning via the Alternating Direction Method of Multipliers](https://web.stanford.edu/~boyd/papers/admm_distr_stats.html) | 第 3 节的标准两块 ADMM、残差与变罚参数处理。 |
| Walker & Ni (2011), [Anderson Acceleration for Fixed-Point Iterations](https://doi.org/10.1137/10078356X) | 用迭代历史组合不动点更新，是[实验一](exp1/METHOD.md)的算法背景。 |
| Ouyang 等 (2020), [Anderson Acceleration for Nonconvex ADMM Based on Douglas-Rachford Splitting](https://arxiv.org/abs/2006.14539) | 已有工作将 AA 用于分裂方法。本文献中的状态选择和问题假设与本项目不同。 |
| Zhang, O’Donoghue & Boyd, [Globally Convergent Type-I Anderson Acceleration for Non-Smooth Fixed-Point Iterations](https://arxiv.org/abs/1808.03971) | 对照有理论保证的保护与重启方案，说明[本项目收敛性讨论](ANALYSIS.md)的边界。 |
| Stellato 等 (2020), [OSQP: An Operator Splitting Solver for Quadratic Programs](https://web.stanford.edu/~boyd/papers/osqp.html) | 活跃集猜测、解精修和重分解代价。实验一还使用 OSQP 生成独立参考解。 |

## 3. 可微优化层与梯度

| 文献 | 与项目的关系 |
|---|---|
| Amos & Kolter (2017), [OptNet](https://proceedings.mlr.press/v70/amos17a.html) | 可微 QP 层与 QPTH 对照。 |
| Agrawal 等 (2019), [Differentiable Convex Optimization Layers](https://web.stanford.edu/~boyd/papers/diff_cvxpy.html) | 通用可微凸优化层，对应 CVXPYLayers 对照。 |
| Butler & Kwon, [Efficient Differentiable Quadratic Programming Layers: An ADMM Approach](https://arxiv.org/abs/2112.07464) | 盒约束可微 QP 层，对应实验一的 LQP。 |
| Blondel 等 (2022), [Efficient and Modular Implicit Differentiation](https://arxiv.org/abs/2105.15183) | 隐式方程、伴随求解和向量雅可比积。 |
| [实验二专题文献](exp2/REFERENCES.md) · [BibTeX](exp2/report/references.bib) | 包括 BPQP、dQP、残差平衡文献及各自对应的方法和测试。 |

## 4. 决策任务与数据

- Harry Markowitz (1952), [Portfolio Selection](https://traders.berkeley.edu/papers/Markowitz.pdf)。均值与方差之间的权衡构成组合任务的基本模型。行业约束、特征处理和验证集选择见[项目设计](exp3/portfolio/RESULTS.md)。
- [Kenneth R. French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html)。49 个行业组合、Fama-French 五因子和动量因子。仓库提供[处理脚本](exp3/portfolio/prepare_data.py)与[固定输入](exp3/portfolio/data/)。数据文件中的部分因子未用作模型输入，实际特征以[构造代码](exp3/portfolio/run_portfolio.py#L88-L151)为准。

## 5. 本项目做了哪些工作

| 已有方法 | 课程项目的具体改动或核验 | 证据 |
|---|---|---|
| AA 与 ADMM | 适配 SCQPTH 的松弛状态，设置条件启动、参数切换重置与逐样本残差验收 | [实现](exp1/aa/mixing.py) · [预试与正式设置](exp1/aa/README.md) |
| 活跃集与 KKT 精修 | 从 ADMM 终点选择边界，通过乘子符号校正，并与 AA 分开测量 | [精修](exp1/kkt/polish.py) · [消融](exp1/joint/RESULTS.md) |
| 残差平衡与矩阵分解复用 | 区分批内触发、乘子重标定和选择性分解 | [对照设计](exp2/ablation/README.md) · [结果](exp2/ablation/RESULTS.md) |
| 不动点与 KKT 求导 | 用未增广输入定位默认路径丢失的方向，推导保留显式项的等价系统并独立验证 | [反例与推导](exp2/report/METHOD.md) · [验证](exp2/gradient/RESULTS.md) |
| Schur 补与决策聚焦学习 | 推广到一般约束，处理等式投影与退化候选，并评估合成数据和历史行业组合 | [求解器](exp3/solver/aa_kkt_solver.py) · [学习任务](exp3/repro/RESULTS.md) · [回测](exp3/portfolio/RESULTS.md) |

以上贡献的范围是实现、诊断、推导和实证比较。三组没有在同一条训练路径中同时启用所有改动。
