# SCQPTH 实验三复现、一般线性约束推广与真实金融场景验证

本目录（`exp3/`）承接 [exp1](../exp1/README.md) 的盒约束改进工作，完成两项核心任务：

1. **严格复现并扩展论文第 4.3 节（Experiment 3: Learning $p$）**：将 `AA-KKT-SCQPTH` 从盒约束（$A=I$）推广至**一般线性等式与不等式约束** $l \le Ax \le u$，在 $n=100, m\in\{100, 200, 500\}$ 的 100-epoch 端到端训练任务中评估速度、收敛性与可行性。
2. **搭建真实金融数据集端到端应用场景**：基于公开权威数据集 **Kenneth French 49 Industry Portfolios + Fama-French 5 因子与动量因子**（2008–2026，983 周），构建含全额预算等式、单行业上限与 8 大宏观板块集中度约束的可微 Markowitz 投资组合优化层，进行 2021–2026（305 周）严格样本外回测。

[核心算法推广](#核心算法推广) · [实验三复现结果](repro/RESULTS.md) · [真实金融组合结果](portfolio/RESULTS.md) · [快速运行](#快速运行)

---

## 核心结果速览

### 1. 论文实验三（Learning $p$，$n=100$，100 epochs）

| 设置 | 方法 | 均批 ADMM 步数 | 100-Epoch 总耗时 (s) | 相对 QPTH 加速 | 相对 SCQPTH 加速 | 测试最大约束违背量 |
|---|---|---:|---:|---:|---:|---:|
| `m=100, tol=1e-3` | QPTH / SCQPTH / **AA-KKT** | — / 185.3 / **168.8** | 81.68 / 52.94 / 61.57 | 1.33× | 0.86× | `5.6e-16` / `1.5e-3` / **`1.6e-13`** |
| `m=200, tol=1e-3` | QPTH / SCQPTH / **AA-KKT** | — / 216.8 / **152.5** | 373.69 / 88.39 / 94.79 | 3.94× | 0.93× | `0.0` / `5.8e-4` / **`1.1e-13`** |
| `m=500, tol=1e-3` (s=0 同负载) | QPTH / SCQPTH / **AA-KKT** | — / 209.3 / **128.5** | 2740.59 / 265.48 / **211.93** | **12.93×** | **1.25×** | `0.0` / `3.0e-5` / **`8.1e-14`** |
| `m=100, tol=1e-5` | QPTH / SCQPTH / **AA-KKT** | — / 560.5 / **341.5** (-39%) | 55.77 / 50.38 / **39.42** | **1.41×** | **1.28×** (5/5 胜) | `1.6e-15` / `8.6e-6` / **`1.6e-13`** |
| `m=200, tol=1e-5` | QPTH / SCQPTH / **AA-KKT** | — / 704.0 / **202.5** (-71%) | 215.05 / 96.72 / **45.27** | **4.75×** | **2.14×** (3/3 胜) | `3.0e-15` / `1.2e-5` / **`1.0e-13`** |
| `m=500, tol=1e-5` | SCQPTH / **AA-KKT** | 602.4 / **200.9** (-67%) | 199.97 / **125.36** | — | **1.60×** (2/2 胜) | `5.8e-6` / **`8.1e-14`** |

![实验三 ADMM 步数削减与约束可行性](repro/iters_and_feasibility.png)

### 2. 真实金融数据集：Kenneth French 49 行业端到端投资组合（2021–2026 样本外 305 周）

| 方法 | 年化收益 | 年化波动 | 夏普比率 (Sharpe) | 最大回撤 | 周均换手率 | 决策遗憾 (Regret) | 平均预算误差 $|\mathbf{1}^\top w-1|$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Equal-Weight (1/N) | 12.23% | 15.97% | 0.597 | -20.75% | 0.000 | 0.036128 | `6.65e-16` |
| GMVP（最小方差） | 8.56% | 11.58% | 0.485 | -18.57% | 0.141 | 0.036215 | `2.06e-16` |
| Two-Stage (MSE + QP) | 8.17% | 13.56% | 0.405 | -19.84% | 0.595 | 0.036460 | `1.99e-15` |
| DFL-QPTH (`1e-3`, 5 种子) | 9.69% | 14.95% | 0.473 | -20.44% | 0.618 | 0.036362 | `2.03e-16` |
| DFL-SCQPTH (`1e-3`, 5 种子) | 10.24% | 15.44% | 0.498 | -21.40% | 0.733 | 0.036335 | `2.35e-05` |
| **DFL-AA-KKT (`1e-3`, 5 种子)** | **10.15%** | **14.56%** | **0.506** | **-20.17%** | **0.524** | **0.036254** | **`8.12e-06`** |

![真实金融数据集样本外净值曲线](portfolio/wealth_curves.png)

---

## 核心算法推广

实现位于 [solver/aa_kkt_solver.py](solver/aa_kkt_solver.py)，相比 `exp1` 完成了四项面向一般线性约束 $l \le Ax \le u$ 的关键升级：

1. **一般线性约束 Schur 补 KKT 精修（`polish_general_qp`）**：
   - 将等式约束（$|u_i - l_i| \le 10^{-12}$）固定在活跃集 $\mathcal{A}$ 中，对每个样本仅做一次 $Q = LL^\top$ Cholesky 分解，利用 Schur 补 $(A_{\mathcal{A}} Q^{-1} A_{\mathcal{A}}^\top) y_{\mathcal{A}} = A_{\mathcal{A}} x_{\text{unc}} - b_{\mathcal{A}}$ 求解活跃对偶变量与原变量，并按原始-对偶活跃集（PDAS）迭代更新。
   - **退化顶点支持**：针对真实投资组合等同时存在预算等式、盒约束和板块约束时常出现的活跃约束数 $k > n$ 或 $A_{\mathcal{A}}$ 行秩亏缺场景，引入最小二乘回退（`torch.linalg.lstsq`），并统一采用无量纲精确 KKT 残差 $\max(\|Qx+p+A^\top y\|_\infty, \|Ax - \Pi_{[l,u]}(Ax+y)\|_\infty)$ 门控验收。
2. **隐式求导等式约束修正（`scqpth_grad`）**：显式对等式约束行（$|u_i - l_i| \le 10^{-12}$）置投影导数 $D\Pi_i = 0$，保证预算等式约束下反向传播活跃掩码的数学正确性。
3. **上游 Farkas 不可行判据与 `adaptive_rho` 保护**：修正原始 SCQPTH 中 `lb_dy + ub_dy < tol_primal_feas` 缺少负号在紧致可行域上偶发误判不可行的问题；并在自适应罚参数重分解后暂停 AA 一轮、拒绝率过高时自动回退常规 ADMM。
4. **Windows PyTorch 2.x 兼容说明**：记录并规避了 Windows PyTorch 2.7 + oneMKL 多线程下 $n \ge 200$ 批量 LU 异常（统一单线程精确执行），并通过 [solver/qpth_compat.py](solver/qpth_compat.py) 兼容 `qpth==0.0.18`。

---

## 目录导航与快速运行

| 模块 | 文件 | 说明 |
|---|---|---|
| 一般约束求解器 | [solver/aa_kkt_solver.py](solver/aa_kkt_solver.py) · [solver/verify_solver.py](solver/verify_solver.py) | `SCQPTH / AA / KKT / AA-KKT` 统一实现与自检（Clarabel 对照 + 有限差分） |
| 论文实验三复现 | [repro/run_exp3.py](repro/run_exp3.py) · [repro/analyze_exp3.py](repro/analyze_exp3.py) · [repro/RESULTS.md](repro/RESULTS.md) | Section 4.3 `Learning p` 复现、高精度消融与全套图表 |
| 真实金融组合应用 | [portfolio/prepare_data.py](portfolio/prepare_data.py) · [portfolio/run_portfolio.py](portfolio/run_portfolio.py) · [portfolio/analyze_portfolio.py](portfolio/analyze_portfolio.py) · [portfolio/RESULTS.md](portfolio/RESULTS.md) | Kenneth French 49 行业组合端到端 DFL 回测与图表 |

### 快速运行命令（PowerShell）

```powershell
# 1. 运行求解器正确性与梯度自检（约 8 秒）
python exp3/solver/verify_solver.py

# 2. 复现实验三并重绘图表（支持断点续跑）
python exp3/repro/run_exp3.py --m-list 100 200 --tols 1e-3 1e-5 --seeds 0 1 2 --threads 1
python exp3/repro/analyze_exp3.py

# 3. 运行真实金融组合实验并重绘图表（已附带冻结的周度与日度数据）
python exp3/portfolio/run_portfolio.py --tols 1e-3 1e-5 --seeds 0 1 2 3 4 --threads 1
python exp3/portfolio/analyze_portfolio.py
```
