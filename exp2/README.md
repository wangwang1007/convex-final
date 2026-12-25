# SCQPTH 实验二复现与改进

本项目复现 [SCQPTH 论文第 4.2 节](https://arxiv.org/abs/2308.08232) 的一般线性约束二次规划实验。我们研究两个问题。同批的其他问题会改变当前问题的 ADMM 参数吗？当约束矩阵秩亏时，前向解正确能保证反向梯度也正确吗？

[项目首页](../README.md) · [理论推导](../THEORY.md) · [跨实验讨论](../DISCUSSION.md) · [秩亏反例、伴随推导和适用条件](report/METHOD.md) · [快速运行](#快速运行) · [原论文复现](RESULTS.md) · [自适应调参](adaptive/RESULTS.md) · [梯度修正](gradient/RESULTS.md) · [四组消融](ablation/RESULTS.md) · [横向对比](cross/RESULTS.md) · [等精度实验](equal/RESULTS.md)

## 主要结果

论文实验二共计划 880 条求解器计时记录，已完成 **740 条**。10–250 维的 600 条记录齐全。在 250 维、内部容差 1e-3 下，约束数从 250 加到 500 时，QPTH 与 SCQPTH 的中位耗时比从 2.91 增至 8.07。[复现表及高维缺口](RESULTS.md)

**前向调参**　固定迭代步数后，逐题更新罚参数可以消除同批其他样本对该参数的干扰。固定阈值及乘子处理后，选择性分解把重分解矩阵数从 2,592 降到 870（同为逐题触发），耗时由 2.166 秒变为 2.125 秒。[四组消融](ablation/RESULTS.md)

**反向求导**　未参与选型的种子 30–34 生成了 960 道测试题，其中 89 道的约束矩阵不满列秩。固定前向解后，这 89 道题的 $p$ 梯度相对误差中位数从 **0.221 降至 7.39e-15**。在另一组 960 道题上，逐题验证版重试了 10 道，最终 **30 批全部达到相对解误差 1e-5 的要求**。

| 方法 | 达标批次 | 累计耗时（秒） | 解相对误差 | $p$ 梯度相对误差 | $Q$ 梯度相对误差 |
|---|---:|---:|---:|---:|---:|
| SCQPTH | 22/30 | 8.877 | 1.04e-6 | 5.98e-3 | 7.67e-3 |
| 整批调参＋默认反向 | 23/30 | 2.319 | 1.06e-6 | 5.98e-3 | 7.67e-3 |
| 逐题调参＋默认反向 | 29/30 | 2.596 | 3.56e-7 | 5.98e-3 | 7.67e-3 |
| 整批调参＋活跃集验证 | **30/30** | 1.631 | 2.07e-14 | 1.80e-14 | 2.80e-14 |
| **逐题调参＋活跃集验证** | **30/30** | **1.619** | 2.07e-14 | 1.80e-14 | 2.80e-14 |

数据来自 [独立测试汇总](equal/tested_summary.csv) 的 test 组，种子 50–54。误差按批内拼接范数计算后跨批取中位数。达标要求每批 32 道题逐题通过。耗时包含未达标尝试、重试和反向，不能据此计算整体等精度加速倍数。

![秩亏反例与固定前向梯度误差](gradient/rank.png)

### 与论文中其他方法比较

- **相同前向配置**下，紧凑反向用时 0.122 秒，作者默认反向用时 0.340 秒，反向耗时减少 64.1%。对应前向加反向分别为 1.753、1.934 秒。[四条反向路径及其他求解器](cross/RESULTS.md)
- **相同调参阈值和乘子处理**下，逐题缓存方案仅在双方全达标的 6 个设置中的 1 个更快。它能隔离固定步数下的批内调参干扰，速度优势随设置变化。[四组消融](ablation/RESULTS.md)

## 方法与实现

考虑下面的二次规划，其中 $Q$ 正定，$A$ 允许秩亏。

$$
\min_x\quad \tfrac12x^\top Qx+p^\top x
\qquad\text{subject to}\qquad l\le Ax\le u .
$$

1. [自适应调参](adaptive/solver.py) 按单题残差判断是否更新罚参数，重标定乘子，仅重分解发生变化的矩阵。
2. [梯度修正](gradient/derivative.py) 保留解对输入的直接依赖，将固定点伴随方程化为只使用活跃约束的线性系统。
3. [带验证的可微层](gradient/verified.py) 先检查活跃集和最优性条件，必要时收紧容差重试一次。仍无法验证时抛出 `UnstableFace`。

## 快速运行

在仓库根目录打开 PowerShell。复现环境为 Windows、Python 3.9、PyTorch 1.13.1 CPU、双精度、4 线程。建立过环境的电脑可跳过两条 uv 命令。

~~~powershell
cd exp2
uv venv --python 3.9
uv pip install -r requirements.txt -b build.txt
.\.venv\Scripts\python.exe quickstart.py
~~~

[快速示例](quickstart.py) 对 25 和 50 条约束分别测试 25 维问题，检查源码一致性、下游损失及五组输入梯度。它不覆盖已有计时。两组均应出现 `Downstream loss and all input gradients OK` 和 `Checked layer and five gradients OK`。

## 实验导航

| 实验 | 复现说明 | 运行入口 | 结果与原始数据 |
|---|---|---|---|
| 论文实验二 | [数据与环境](REPRODUCTION.md) | [run.py](run.py) | [结果](RESULTS.md) · [逐批记录](results/raw.csv) |
| 自适应调参 | [干预设计](adaptive/README.md) | [intervention.py](adaptive/intervention.py) | [结果](adaptive/RESULTS.md) · [干预记录](adaptive/intervention.csv) |
| 梯度修正 | [反例与求导](gradient/README.md) | [rank_study.py](gradient/rank_study.py) | [结果](gradient/RESULTS.md) · [逐题记录](gradient/rank_cases.csv) |
| 四组消融 | [实验设计](ablation/README.md) | [factorial.py](ablation/factorial.py) | [结果](ablation/RESULTS.md) · [逐批计时](ablation/factor_nominal.csv) |
| 横向对比 | [比较方法](cross/README.md) | [confirmation.py](cross/confirmation.py) | [结果](cross/RESULTS.md) · [逐批记录](cross/confirmation.csv) |
| 等精度补充 | [校准与判据](equal/README.md) | [tested.py](equal/tested.py) | [结果](equal/RESULTS.md) · [逐批记录](equal/tested.csv) |

按 [复现说明](REPRODUCTION.md) 的顺序重建。计时脚本会跳过已完成的记录。重新计时前请在副本中备份对应 CSV。运行 `python check.py` 可在临时副本内复算结果并核验数值，不改动随附数据。

## 复现范围与来源

- 论文复现实测 740/880 条批次，三种方法完整覆盖 10–250 维。高维缺口见 [覆盖表](results/coverage.csv)。原始复现用种子 0–9，梯度测试用 30–34，验证层独立测试用 50–54。
- [原论文](https://arxiv.org/abs/2308.08232) · [作者实验代码](https://github.com/ipo-lab/scqpth_bench/tree/de33b9f958649bd4b62de710972188eba13d5234) · [SCQPTH](https://github.com/ipo-lab/scqpth/tree/863b73db1a2067520e0fb7b82d71d4dd5eb6e054) · [实验二脚本快照](vendor/experiment_2.py)。
- 运行时复用仓库内的 [SCQPTH](../exp1/vendor/scqpth) 与 [实验生成器](../exp1/vendor/scqpth_bench)。结果来自 CPU 上的合成数据，梯度推导假设活跃行独立且活跃集局部稳定。
- [方法出处与贡献范围](REFERENCES.md) · [中文推导与验证](report/METHOD.md) · [英文报告](report/Exp2_B.pdf) · [LaTeX 正文](report/report.tex)
