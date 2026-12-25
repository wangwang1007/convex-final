# SCQPTH 实验二 · 秩亏与梯度修正

[结果与数据](RESULTS.md) · [环境与完整顺序](../REPRODUCTION.md) · [实验导航](../README.md#实验导航)

## 实验设计

当约束只涉及第一个变量时，第二个变量仍直接依赖目标系数。先以二维反例检验，再固定前向解，比较作者默认路径与 [直接、紧凑两条反向路径](derivative.py)。[推导与适用条件](../report/METHOD.md) 给出固定点消元过程。

种子 30–34 作为独立验证，维度取 25、50、100，约束数取 n 或 2n。用 OSQP 与零空间方法独立求参考梯度。另以种子 40 检查五类输入的方向导数。紧凑求导要求活跃行独立，[验证版](verified.py) 在无法确认活跃集时会重试一次。

## 复现

[最小反例](null_direction.csv) 直接调用作者发布的求解层，比较一条约束和两条约束时的导数。另有测试覆盖上下界重合、无穷边界、弱活跃与重复活跃约束。验证版只接受有限且间距超过 1e-10 的双边约束。

在 exp2 目录下执行。已有计时记录会被部分脚本复用，重测请使用独立副本。

~~~powershell
$py = ".\.venv\Scripts\python.exe"
& $py gradient/reference.py
& $py gradient/rank_study.py --large
& $py gradient/check_vjp.py
& $py validation.py
& $py validation_figures.py
~~~
