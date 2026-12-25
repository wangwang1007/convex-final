# SCQPTH 实验二 · 横向对比

[结果与数据](RESULTS.md) · [环境与完整顺序](../REPRODUCTION.md) · [实验导航](../README.md#实验导航)

## 实验设计

[早期对照](../ablation/study.py) 比较 G3 和三种原始求解器。[独立横评](confirmation.py) 再加入同一逐题前向下的四条反向路径。按种子轮换运行顺序，数据、模型构造和参考解均在计时外。

每批 32 题，种子 30–34，n=25、50、100 且 m=n 或 2n。逐批相加得到累计秒数，误差先按批内拼接范数计算，再跨批取中位数。250 维的补测单列。

## 复现

在 exp2 目录下执行。已有计时记录会被部分脚本复用，重测请使用独立副本。

~~~powershell
$py = ".\.venv\Scripts\python.exe"
& $py ablation/study.py --modes cross --sizes 25 50
& $py cross/confirmation.py --large
& $py validation.py
~~~
