# SCQPTH 实验一复现与改进

本项目复现 [SCQPTH 论文第 4.1 节](https://arxiv.org/abs/2308.08232) 的盒约束二次规划实验。我们在原求解器中加入 Anderson 加速（AA）和基于 KKT 条件的解精修，得到 **AA-KKT-SCQPTH**。我们关注两个问题。加速节省的时间能否覆盖精修开销？当各方法都要满足同一解误差上限时，谁更快？

[项目首页](../README.md) · [理论推导](../THEORY.md) · [跨实验讨论](../DISCUSSION.md) · [AA 与 KKT 数学原理、验收条件和局限](METHOD.md) · [快速运行](#快速运行) · [原论文复现](RESULTS.md) · [四方法消融](joint/RESULTS.md) · [五算法对比](cross/RESULTS.md) · [等精度补充实验](equal/RESULTS.md)

## 主要结果

在 320 个配对批次的消融实验中，联合版相比原版减少了 **40.5% 的 ADMM 步数**和 **23.1% 的前向加反向累计耗时**。单独 AA 总耗时最短。联合版多用 2.54% 的时间，纠正了 AA 出现的 135 例活跃集掩码误判。

| 方法 | ADMM 总步数 | 累计耗时（秒） | 解相对误差 | $p$ 梯度相对误差 | $Q$ 梯度相对误差 |
|---|---:|---:|---:|---:|---:|
| SCQPTH | 106,320 | 1,498.17 | 1.21e-3 | 2.55e-2 | 2.76e-2 |
| 仅 AA | 63,270 | **1,123.10** | 9.22e-4 | 3.05e-2 | 2.98e-2 |
| 仅 KKT | 106,320 | 1,527.23 | 3.96e-9 | 4.56e-5 | 2.85e-5 |
| **AA-KKT** | **63,270** | 1,151.62 | **3.96e-9** | **4.56e-5** | **2.85e-5** |

数据来自 [消融实验汇总](joint/overall.csv)。相对误差按所有样本拼接后的范数计算，少数大偏差会影响合并值。精修发生在 ADMM 停止后，额外时间已计入前向，精修轮数单列。

![250 维、种子 0、容差为 1e-5 时的原始与加速 ADMM 收敛轨迹](joint/convergence.png)

### 与论文中其他方法比较

- **相同内部容差**下，联合版在所有共同设置上的合并解误差都更低。按每批总耗时中位数，LQP 在 32 个设置中有 22 个最快，QPTH 有 6 个，联合版有 4 个。[五算法分维度结果](cross/RESULTS.md)
- **相同实际解误差上限**下，联合版在 12 个小规模补充设置中全部达标，其中 8 个在达标方法中用时最短。每个设置要求 5 批共 160 个问题全部通过。只有两个设置的五种算法都达标。双方均达标时，正文组联合版快于 LQP，脚本组则是 LQP 更快。[等精度计时图](equal/equal_accuracy.png)

五算法对比重新计时了完整的 PyTorch 可微层，消融实验计时的是内部求解与求导。两轮数字应在各自表内比较。

## 方法与实现

求解带逐坐标上下界的严格凸二次规划。$Q$ 为正定矩阵，上下界固定。

$$
\min_{l\leq x\leq u}\quad \tfrac{1}{2}x^\top Qx+p^\top x
$$

1. [Anderson 加速](aa/mixing.py) 用近期迭代的残差求解正则化最小二乘问题。若候选点的残差变差，回退到常规 ADMM 结果。
2. [KKT 精修](kkt/polish.py) 预测活跃边界，固定相应坐标，再对自由变量求解线性方程组。精修未通过残差检验时保留原解。
3. [联合可微层](joint/compare.py) 将最终状态送入原版隐式求导函数。本实验的损失为解分量之和，评估对 $Q$ 和 $p$ 的梯度。

## 快速运行

在仓库根目录打开 PowerShell。以下命令使用 Python 3.9 和 uv。原实验环境为 Windows、PyTorch 1.13.1 CPU、双精度、4 线程。

```powershell
cd exp1
uv venv --python 3.9
uv pip install -r requirements.txt -b build.txt
.\.venv\Scripts\python.exe quickstart.py
```

[快速示例](quickstart.py) 在 50 维正文组上求解一批 32 个问题，执行反向传播，并现场生成 OSQP 参考解。它不读取已有实验结果，也不覆盖结果文件。示例输出如下，浮点末位可能因环境不同而变化。

```text
layer                    rel(x)      rel(dp)      rel(dQ)       max PG
SCQPTH                1.920e-04    3.867e-05    9.109e-05    1.545e-03
AA-KKT-SCQPTH         5.259e-10    3.867e-05    4.068e-05    2.953e-14
```

最后一列是最大投影梯度残差。这个例子里两种方法的 $p$ 梯度误差相同，因为精修没有改变用于求导的活跃集掩码。

## 实验导航

| 实验 | 复现说明 | 运行入口 | 结果与原始数据 |
|---|---|---|---|
| 论文实验一 | [数据与环境](REPRODUCTION.md) | [start.py](start.py) | [结果](RESULTS.md) · [脚本组](results/script/raw.csv) · [正文组](results/paper/raw.csv) |
| 单独 AA | [加速策略](aa/README.md) | [bench.py](aa/bench.py) | [结果](aa/RESULTS.md) · [配对数据](aa/paired.csv) |
| 单独 KKT | [精修与参考梯度](kkt/README.md) | [bench.py](kkt/bench.py) | [结果](kkt/RESULTS.md) · [差分检查](kkt/finite_difference.csv) |
| 四方法消融 | [计时设计](joint/README.md) | [compare.py](joint/compare.py) | [结果](joint/RESULTS.md) · [逐批数据](joint/batches.csv) |
| 五算法对比 | [模型和参数](cross/README.md) | [benchmark.py](cross/benchmark.py) | [结果](cross/RESULTS.md) · [各设置汇总](cross/summary.csv) |
| 等精度补充 | [校准与判据](equal/README.md) | [measure.py](equal/measure.py) | [结果](equal/RESULTS.md) · [各设置汇总](equal/summary.csv) |

仓库保留合并后的 CSV、图和分析。逐批断点和可再生成的参考解不随 Git 分发。需要从头复测时，按各目录说明依次执行。先运行 `kkt/reference.py` 生成主实验参考解，等精度实验另需 `equal/refs.py`。原复现与单独 AA 会跳过已有 CSV 中完成的批次，重新计时前请备份并改名相应数据。

## 复现范围与来源

- 正文组 `paper` 使用未缩放的边界。脚本组 `script` 把上下界除以维度 $n$。同维度、同种子的两组共享 $Q,p$。按正文选用 740 维，原图和官方脚本采用 750 维。CVXPYLayers 测至 500 维。
- 主实验使用种子 0 至 9，等精度补充实验另用 10 至 14 做测试。结果限于该盒约束生成器、CPU 环境和指定损失函数，本节未验证 GPU 性能。一般线性约束的独立实验见[实验三](../exp3/README.md)。
- [原论文](https://arxiv.org/abs/2308.08232) · [作者实验代码](https://github.com/ipo-lab/scqpth_bench/tree/de33b9f958649bd4b62de710972188eba13d5234) · [SCQPTH](https://github.com/ipo-lab/scqpth/tree/863b73db1a2067520e0fb7b82d71d4dd5eb6e054) · [LQP](https://github.com/ipo-lab/lqp_py/tree/ac3065a51c0d95f3c9588b5f6919877dda7c7366)
- 上游源码及其各自许可证保存在 [vendor](vendor)。课程项目的主要改动位于 `aa/`、`kkt/` 和 `joint/`，对照实验位于 `cross/` 和 `equal/`。
