# SCQPTH 实验二 · 等精度计时与验证

[结果与数据](RESULTS.md) · [环境与完整顺序](../REPRODUCTION.md) · [实验导航](../README.md#实验导航)

## 实验设计

[校准脚本](measure.py) 用种子 0、1 在多个内部容差中选取满足实际解误差目标的配置。早期测试使用种子 10–14，确认测试使用 20–24。[独立测试](tested.py) 另用种子 50–54，固定实际相对解误差目标 1e-5。参考解来自高精度 OSQP。

每批 32 题必须全部达标，每个设置 5 批必须全过才比较速度。验证版从 1e-3 起步，检查候选活跃集并在需要时重试。验证、重试和反向均计时。校准、生成数据和参考解不计时。

## 复现

在 exp2 目录下执行。已有计时记录会被部分脚本复用，重测请使用独立副本。

~~~powershell
$py = ".\.venv\Scripts\python.exe"
& $py equal/measure.py
& $py equal/measure.py --confirm --sizes 25 50 100
& $py equal/tested.py
& $py validation.py
& $py validation_figures.py
~~~
