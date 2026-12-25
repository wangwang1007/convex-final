# SCQPTH 实验二 · 触发范围与分解范围

[结果与数据](RESULTS.md) · [环境与完整顺序](../REPRODUCTION.md) · [实验导航](../README.md#实验导航)

## 实验设计

[早期消融](study.py) 用种子 10–14 选择阈值与乘子重标定方式。种子 20–24 的 [独立测试](holdout.csv) 保留原始八个计时位置中的六种方法，各方法的 order 沿用原始编号。

[四组消融](factorial.py) 固定阈值 2、乘子重标定和默认反向，仅改变触发范围与 LU 分解范围。每个批次采用四种循环顺序，使每种方法各占一次不同计时位置。按批取四次耗时中位数再求和。等精度对照依赖 [校准表](../equal/new_selection.csv)。

## 复现

在 exp2 目录下执行。已有计时记录会被部分脚本复用，重测请使用独立副本。

~~~powershell
$py = ".\.venv\Scripts\python.exe"
& $py ablation/study.py --modes ablation
& $py ablation/study.py --modes holdout
& $py ablation/factorial.py
& $py summarize.py
& $py validation.py
~~~
