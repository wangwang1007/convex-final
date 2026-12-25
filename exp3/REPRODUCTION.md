# 实验三 · 运行环境与记录范围

[项目首页](../README.md) · [实验三](README.md) · [合成任务结果](repro/RESULTS.md) · [投资组合结果](portfolio/RESULTS.md)

## 环境

| 项目 | 原实验记录 |
|---|---|
| 系统与处理器 | Windows 11，Intel Core i7-12700H |
| 解释器与框架 | Python 3.11.7，PyTorch 2.7.0+cu128，QPTH 0.0.18 |
| 计算设备与精度 | CPU，`float64`。版本中的 `cu128` 指软件构建版本，本组无 GPU 计时。 |
| 线程与负载 | `--threads 1`，MKL、OpenBLAS、OMP 的线程变量默认设为 1。单进程单线程不排除多进程并发。 |
| 参考解 | 合成任务用 Clarabel 求真实目标最优值，投资组合用 Clarabel 求事后已知收益时的参考解。 |

原实验在 Windows 多线程批量 LU 分解时观察到数值异常，因此选择单线程。QPTH 使用[项目内兼容处理](solver/qpth_compat.py)，当分解状态或主元异常时会正则化后重试。合成任务的 SCQPTH 基线使用[本组的一般约束实现](repro/run_exp3.py#L139-L149)，关闭 AA 和精修。实验一、二的 PyTorch 和 QPTH 版本不同，不能把各目录的秒数直接相除。

## 参考解与源码标注

**实验三的参考求解器是 Clarabel。** 两个任务均调用 [`clarabel_solve_qp`](solver/aa_kkt_solver.py#L671-L719)。函数将绝对间隙、相对间隙和可行性容差设为传入值，再调用 `clarabel.DefaultSolver`。[Goulart 与 Chen 的期刊论文](https://doi.org/10.1007/s12532-026-00320-7)与[官方引用指南所列的预印本](https://arxiv.org/abs/2405.12762)描述了该求解器。

| 任务 | 源码中的旧标注 | 实际调用和用途 |
|---|---|---|
| 合成任务 | [文件头](repro/run_exp3.py#L14)和[测试段注释](repro/run_exp3.py#L260)写有 OSQP，函数名为 `osqp_optimal_objective` | [第 123–135 行](repro/run_exp3.py#L123-L135)调用 Clarabel，按真实线性项求各测试题的最优目标并求和。 |
| 投资组合 | 函数名为 `osqp_solve_portfolio` | [第 170–176 行](portfolio/run_portfolio.py#L170-L176)调用 Clarabel，求[事后参考解及最小方差、两阶段基线](portfolio/run_portfolio.py#L461-L503)。 |

两处均传入 `tol=1e-12`。旧注释和函数名保留在原始代码中。实验一、二使用 OSQP 的独立验证仍按各自记录引用。

## 查看已有数据

| 任务 | 可直接核对的记录 | 覆盖范围 |
|---|---|---|
| 合成任务 | [每次训练](repro/trials.csv) · [每步](repro/epochs.csv) · [汇总](repro/summary.csv) | 101 次训练，每次 100 次小批量更新 |
| 投资组合 | [逐次回测](portfolio/runs.csv) · [训练过程](portfolio/epochs.csv) · [汇总](portfolio/summary.csv) | 37 次 DFL 训练和 3 条基线，训练 25 轮，测试 305 周 |

合成任务同一配置共享训练样本、初始权重及批次序列。以下种子范围含两个端点。

| 约束数 | 容差 | SCQPTH、AA、KKT、AA-KKT | QPTH | 记录数 |
|---:|---|---|---|---:|
| 100 | 两档 | 0–4 | 0–4 | 50 |
| 200 | 两档 | 0–2 | 0–2 | 30 |
| 500 | `1e-3` | 0–2 | 仅 0 | 13 |
| 500 | `1e-5` | 0–1 | 未运行 | 8 |

500 条约束、`1e-3` 的种子 1 存在并发负载差异。种子 0 是该规模唯一能与 QPTH 做同负载比较的记录。投资组合在 `1e-3` 做 5 种 DFL 方法各 5 个种子，在 `1e-5` 做除单独 KKT 外的 4 种方法各 3 个种子。两个任务的 `total_s` 都是训练阶段的求解层前向与损失反向之和，未计优化器更新、验证、测试及数据处理。

## 如需独立复测

以下 PowerShell 命令从仓库根目录执行。实验三使用独立虚拟环境。除明确给出的版本外，原记录没有锁定所有依赖。下面按脚本导入项列出安装示例，PyTorch 使用相同主版本和次版本，具体构建可通过 `torch.__version__` 核对。

```powershell
py -3.11 -m venv exp3\.venv
$python = ".\exp3\.venv\Scripts\python.exe"
& $python -m pip install torch==2.7.0 qpth==0.0.18 numpy scipy pandas matplotlib clarabel scikit-learn
$env:MKL_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
& $python exp3/solver/verify_solver.py
```

### 合成任务

以下各行使用同一个独立输出目录，脚本从该目录的 `parts` 中恢复进度。使用新目录可避免把不同配置的旧记录混入汇总。

```powershell
$run = "exp3/repro/run_exp3.py"
$out = "rerun/learning"
& $python $run --m-list 100 --tols 1e-3 1e-5 --seeds 0 1 2 3 4 --threads 1 --out-dir $out
& $python $run --m-list 200 --tols 1e-3 1e-5 --seeds 0 1 2 --threads 1 --out-dir $out
& $python $run --m-list 500 --tols 1e-3 --seeds 0 1 2 --methods SCQPTH AA KKT AA-KKT --threads 1 --out-dir $out
& $python $run --m-list 500 --tols 1e-3 --seeds 0 --methods QPTH --threads 1 --out-dir $out
& $python $run --m-list 500 --tols 1e-5 --seeds 0 1 --methods SCQPTH AA KKT AA-KKT --threads 1 --out-dir $out
```

### 投资组合

[日度](portfolio/data/ff49_daily_2008_2026.csv.gz)与[周度](portfolio/data/ff49_weekly_2008_2026.csv)输入已附在仓库内。数据来源见 [Kenneth French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html) 和[预处理代码](portfolio/prepare_data.py)。

```powershell
$run = "exp3/portfolio/run_portfolio.py"
$out = "rerun/portfolio"
& $python $run --tols 1e-3 --seeds 0 1 2 3 4 --threads 1 --out-dir $out
& $python $run --tols 1e-5 --seeds 0 1 2 --methods DFL-QPTH DFL-SCQPTH DFL-AA DFL-AA-KKT --threads 1 --out-dir $out
```

[合成任务分析脚本](repro/analyze_exp3.py)与[组合分析脚本](portfolio/analyze_portfolio.py)默认读写各自脚本所在目录。若要分析新输出，可将对应分析脚本复制到新输出目录后运行，避免覆盖仓库附带的图表与汇总。
