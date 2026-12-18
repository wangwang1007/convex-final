# SCQPTH 实验一复现

本机计时结果存放在 results 下。paper 采用论文第 4.1 节的上下界，script 按作者脚本除以 n。两组均按用户选择使用 740，原图 (g) 与原脚本使用 750。不要将本项目的 740 维数据引用为 750 维。本文只复现实验一，不包含改进算法。

## 运行

在本目录打开 PowerShell，首次运行或中断后续跑使用以下命令。不要同时启动两份计时任务。

```powershell
.\.venv\Scripts\python.exe start.py
```

start.py 调用 run.py 逐批追加原始记录，然后用 report.py 汇总和绘图。日志在 benchmark.log。续跑会跳过已有的 (n, exp, seed, solver) 组合。要从头独立复测，请先将 results 改名备份。只重画已有结果可执行以下命令。尚未完成的子图会标示进度。

```powershell
.\.venv\Scripts\python.exe report.py
```

在其他 Windows 电脑上重建环境可使用 Python 3.9 和 uv，在 exp1 目录运行以下命令。保留 vendor 中的本地源码。

```powershell
uv venv --python 3.9
uv pip install -r requirements.txt -b build.txt
```

## 实验方案

- n 取 10、25、50、100、250、500、740、1000，exp 为 3 或 5，容差为 10 的负 exp 次方。每组随机种子为 0 至 9，批量为 32。双精度 CPU。每个种子重新设置 NumPy 和 Torch，确保同规模同种子的不同方法使用相同输入。
- 官方 utils.py 生成 Q、p、I、上下界、G 和 h。Q 为随机矩阵的 Gram 矩阵加 0.01 I，矩阵元素由独立标准正态和伯努利(0.5) 相乘。脚本组直接使用返回值。正文组将上下界乘回 n，并同步重建 h=[-l,u]。两组的 Q、p 一致。
- SCQPTH、LQP、QPTH 在所有规模运行。CVXPYLayers 仅在 n ≤ 500 运行。使用原脚本的控制参数和模型顺序。CVXPYLayers 前向包含 Cholesky 分解，模型构造、数据生成、校验和写盘不计时。反向以全 1 为上游梯度，对 Q 和 p 求导。没有训练、预热、删除离群值或计时校正。
- 每个 raw.csv 应有 600 行数据。forward、backward、total 均为整批 32 个问题的秒数。total 逐批相加后再取中位数。finite 表示输出及 Q、p 梯度均有限，max_violation 为该批最大的上下界违反量，warnings 保存截短的运行警告。有限性不代表满足最优性条件。求解器的停止准则不同。
- 每个 summary.csv 应有 60 行。每项耗时汇总 10 个种子的中位数。后缀 _err 复刻官方绘图函数使用的 1.96 × 样本标准差 / √10，这并非中位数的严格 95% 置信区间。Figure1 与 Figure2 分别对应 1e-3 和 1e-5。误差棒和柱高由实测记录直接计算。
- Windows，AMD Ryzen 7 6800H，Python 3.9.25，Torch 1.13.1 CPU。设置 MKL_NUM_THREADS、OPENBLAS_NUM_THREADS、OMP_NUM_THREADS 为 4，diffcp 保留原生批处理线程策略。用 perf_counter 代替 time.time 提升短计时分辨率。原论文采用 macOS 和 Intel i7。依赖版本见 requirements.txt，qdldl 使用 0.1.9.post1，作者为 0.1.5.post2，实验一未调用 OSQP。build.txt 用于兼容旧 block 包的依赖声明。

## 代码出处

run.py 由作者实验脚本改写，增加参数循环、数据分组、结果校验与断点记录。原始文件与许可保存在 vendor，tree.txt 记录下载的提交号。

- [实验与数据生成](https://github.com/ipo-lab/scqpth_bench/tree/de33b9f958649bd4b62de710972188eba13d5234/experiments)
- [SCQPTH](https://github.com/ipo-lab/scqpth/tree/863b73db1a2067520e0fb7b82d71d4dd5eb6e054)
- [LQP](https://github.com/ipo-lab/lqp_py/tree/ac3065a51c0d95f3c9588b5f6919877dda7c7366)
- [论文第 4.1 节](https://arxiv.org/abs/2308.08232)

## Windows 大规模模型的兼容处理

默认 CVXPY 1.3.0 在 250 维模型编译阶段异常退出。对 250 和 500 维的 CVXPYLayers，sparse_compile.py 直接构造原锥规划的稀疏仿射映射。约束为 h-Gx ≥ 0、z-t ≥ 0、(1+t, 1-t, 2 Q_sqrt x) 属于二阶锥。其余 CVXPY 处理、SCS 求解和 diffcp 求导保持原样。该兼容代码只在模型构造阶段使用，不进入计时。verify_compile.py 对 3、10、25、50、100 维逐项比较原始和替代编译的 A、c 与锥维度，检查结果见 verify.txt。大规模原生编译无法在本机直接对照。
