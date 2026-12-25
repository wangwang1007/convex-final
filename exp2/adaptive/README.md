# SCQPTH 实验二 · 自适应参数与缩放

[结果与数据](RESULTS.md) · [环境与完整顺序](../REPRODUCTION.md) · [实验导航](../README.md#实验导航)

## 实验设计

[求解器](solver.py) 保留原始触发方式作对照。逐题方案只让越过阈值的未停止样本更新罚参数。改变参数时可同步调整缩放乘子，保持真实乘子连续。选择性 LU 只重新分解改变参数的样本。

固定 n=25、m=50 和索引 12 的问题，对比复制、混合与其余问题反序。用同一步的残差识别调参干扰，再按正常停止规则比较批量大小。另做行缩放压力测试，约束和上下界同乘一个正数，保持可行域不变。

## 复现

在 exp2 目录下执行。已有计时记录会被部分脚本复用，重测请使用独立副本。

~~~powershell
$py = ".\.venv\Scripts\python.exe"
& $py adaptive/diagnostics.py
& $py adaptive/intervention.py
& $py adaptive/batch_size.py
& $py adaptive/crossover.py
& $py adaptive/scaling.py
& $py adaptive/scaling.py --sizes 25 --seeds 10 11 12 --methods none paper ruiz
~~~
