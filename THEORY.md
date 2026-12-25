# 从凸二次规划到可微求解层

[项目首页](README.md) · [收敛性与计算成本](ANALYSIS.md) · [实验讨论](DISCUSSION.md) · [参考文献](REFERENCES.md)

三个实验共用一个最优性系统。实验一利用它校正近似解，实验二对它求导，实验三用得到的梯度更新预测器。阅读时需要分别判断最优解是否唯一、算法是否收敛以及最优解能否对参数求导。这三件事各有条件。

## 1. 凸性、存在性与唯一性

令 $Q=Q^\top\in\mathbb R^{n\times n}$，$A\in\mathbb R^{m\times n}$，$C=[l,u]$。允许单侧无界，等式行取 $l_i=u_i$。

$$
\min_{x\in\mathbb R^n} f_p(x)=\tfrac12 x^\top Qx+p^\top x
\qquad \text{s.t.}\quad Ax\in C .
$$

可行域是闭半空间和超平面的交，因而闭且凸。目标的 Hessian 为 $Q$，当 $Q\succeq0$ 时问题是凸的。合成问题使用 $Q=L^\top L+\epsilon I$，$\epsilon>0$。于是

$$
v^\top Qv=\|Lv\|_2^2+\epsilon\|v\|_2^2\ge\epsilon\|v\|_2^2,\qquad
f_p(x)\ge\tfrac{\epsilon}{2}\|x\|_2^2-\|p\|_2\|x\|_2.
$$

下界随 $\|x\|_2$ 趋于无穷。因此只要可行域非空，连续目标就能在某个有界闭子水平集内取得最小值。强凸性进一步保证最优解唯一，不要求 $A$ 满列秩。

- **盒约束与随机线性约束。** 实验一取 $A=I$，实验二和实验三合成任务的 $A$ 可以是长方形。随机边界包含零，因此 $x=0$ 可行。
- **投资组合。** 预算约束排除了零向量。所用板块划分下等权组合满足约束，可查[等权基线的最大违背量](exp3/portfolio/summary.csv)。[协方差构造](exp3/portfolio/run_portfolio.py#L137-L144)将半正定的样本协方差与其对角部分作凸组合，再加 $10^{-6}I$，乘以正风险系数后仍正定。

若仅有 $Q\succeq0$，可行域有界且非空时仍能保证最小值存在，唯一性需另证。例如在区间 $[0,1]$ 上最小化常数有无穷多个最优解，在整条实线上最小化 $-x$ 则无有限最优值。

## 2. 拉格朗日对偶与 KKT 条件

下界写成 $l-Ax\le0$，上界写成 $Ax-u\le0$，乘子分别为 $\lambda^-,\lambda^+\ge0$。记有符号乘子 $y=\lambda^+-\lambda^-$。以下先对有限双边不等式书写，缺失的一侧省略，等式改用一个自由乘子。

$$
\mathcal L(x,\lambda^-,\lambda^+)=
f_p(x)+(\lambda^-)^\top(l-Ax)+(\lambda^+)^\top(Ax-u).
$$

当 $Q\succ0$ 时，固定乘子对 $x$ 取极小，得到 $x=-Q^{-1}(p+A^\top y)$。代回即得对偶问题

$$
\max_{\lambda^-,\lambda^+\ge0}
-\tfrac12(p+A^\top y)^\top Q^{-1}(p+A^\top y)
+l^\top\lambda^- - u^\top\lambda^+ .
$$

对本项目的可行线性约束问题，最优点的一阶条件可通过多面体的法锥表示为下列 KKT 条件。反过来，任何满足这些条件的点都是全局最优解。等式行直接要求等式成立，不要求其两侧都有严格松弛。

| 条件 | 双边不等式上的表达 | 检查内容 |
|---|---|---|
| 原始可行 | $l\le Ax\le u$ | 是否越界 |
| 对偶可行 | $\lambda^-,\lambda^+\ge0$ | 乘子方向是否正确 |
| 平稳性 | $Qx+p+A^\top y=0$ | 目标梯度能否由活跃约束的法向量抵消 |
| 互补松弛 | $\lambda_i^-((Ax)_i-l_i)=\lambda_i^+(u_i-(Ax)_i)=0$ | 未触及的边界是否带有非零乘子 |

**从条件到可计算的残差。** 令 $\Pi_C$ 为逐坐标投影。区间内部必须有 $y_i=0$，下界允许 $y_i\le0$，上界允许 $y_i\ge0$，等式行的 $y_i$ 自由。它们与可行性一起等价于 $Ax=\Pi_C(Ax+y)$。因此可检查

$$
R(x,y)=\max\left\{\|Qx+p+A^\top y\|_\infty,\
\|Ax-\Pi_C(Ax+y)\|_\infty\right\}.
$$

这对应[实验三的残差实现](exp3/solver/aa_kkt_solver.py#L113-L135)。实验一令 $A=I$，代入 $y=-(Qx+p)$ 即得[投影梯度残差](exp1/kkt/polish.py#L7-L9)。数值上残差受问题尺度影响，不能直接把残差阈值当成相对解误差。

## 3. 用 ADMM 分开二次目标与区间投影

引入 $z=Ax$，令指示函数 $\iota_C(z)$ 在 $C$ 内为零，在外为正无穷。采用约束 $Ax-z=0$，罚参数 $\rho>0$，增广拉格朗日函数为

$$
\mathcal L_\rho(x,z,y)=f_p(x)+\iota_C(z)+y^\top(Ax-z)
+\tfrac{\rho}{2}\|Ax-z\|_2^2.
$$

记缩放乘子 $s=y/\rho$。对最后两项配方，得到 $\tfrac{\rho}{2}\|Ax-z+s\|_2^2-\tfrac{\rho}{2}\|s\|_2^2$。固定其他变量依次极小化，再更新乘子，便得到标准两块 ADMM。

$$
\begin{aligned}
(Q+\rho A^\top A)x^{k+1}&=-p+\rho A^\top(z^k-s^k),\\
z^{k+1}&=\Pi_C(Ax^{k+1}+s^k),\\
s^{k+1}&=s^k+Ax^{k+1}-z^{k+1}.
\end{aligned}
$$

第一行来自二次子问题的一阶条件。第二行是在盒内寻找最近点，所以只需逐坐标截断。第三行累积原始可行性误差。在标准固定参数形式下，常用原始残差 $Ax^{k+1}-z^{k+1}$ 和对偶残差 $\rho A^\top(z^{k+1}-z^k)$ 的范数检查进度。

**从教科书公式到代码。** [实验一主循环](exp1/aa/paired_solver.py#L267-L326)还包含变量缩放、近端项、松弛和罚参数调整。在迭代坐标中，近端项 $\tfrac{\sigma}{2}\|x-x^k\|^2$ 使第一行左侧矩阵增加 $\sigma I$、右侧增加 $\sigma x^k$。两项在不动点相抵。若更换 $\rho$ 且要保持 $y$ 连续，应令 $s_{\rm new}=(\rho_{\rm old}/\rho_{\rm new})s_{\rm old}$。[实验二](exp2/adaptive/analysis.md)专门区分了重标定和触发策略的影响。

## 4. 同一个活跃系统，前向求解与反向求导

取所有等式行和当前活跃的不等式行组成 $B$，相应边界记为 $b$。先假设 $Q\succ0$、$B$ 满行秩且活跃面局部稳定。对不等式，严格互补和非活跃行有正松弛为这种稳定性提供充分条件。

$$
K=\begin{bmatrix}Q&B^\top\\ B&0\end{bmatrix},\qquad
K\begin{bmatrix}x^\star\\y_B^\star\end{bmatrix}
=\begin{bmatrix}-p\\b\end{bmatrix}.
$$

**为什么可逆？** 若 $Qv+B^\top w=0$ 且 $Bv=0$，左乘 $v^\top$ 得 $v^\top Qv=0$，故 $v=0$。再由 $B^\top w=0$ 和行独立性得 $w=0$。这也说明不能仅凭 $Q$ 正定就断言任意活跃系统都可逆。

**前向精修。** ADMM 给出候选活跃集。实验一将边界变量固定，只解自由坐标。实验三消去原变量，求解 Schur 补系统 $(BQ^{-1}B^\top)y_B=-b-BQ^{-1}p$。两者都需要核对剩余不等式及乘子符号。猜错活跃集时，解出等式系统仍可能违反原问题的 KKT 条件。

**反向传播。** 固定 $Q,A,l,u$，只扰动 $p$。设损失仅通过 $x^\star$ 依赖 $p$，上游梯度为 $g=\nabla_x\ell$。对上述方程微分并解伴随系统，

$$
K\begin{bmatrix}\delta x\\\delta y_B\end{bmatrix}
=\begin{bmatrix}-\delta p\\0\end{bmatrix},\qquad
K^\top\begin{bmatrix}d\\w\end{bmatrix}
=\begin{bmatrix}-g\\0\end{bmatrix}.
$$

将第一式左乘 $(d^\top,w^\top)$，再用第二式消去伴随变量，得到 $g^\top\delta x=d^\top\delta p$，故 $\nabla_p\ell=d$。若损失还显式依赖 $p$，需再加相应偏导。这里求的是局部最优解映射的导数，未对有限步 ADMM 或活跃集选择过程逐步求导。[实验二的完整推导](exp2/report/METHOD.md)从不动点得到同一系统，并给出了其余参数的导数。

**一个最小例子。** 对 $x\ge0$ 最小化 $\tfrac12 x^2+px$，有 $x^\star(p)=\max(0,-p)$。当 $p<0$ 时导数为 $-1$，当 $p>0$ 时为 0。在 $p=0$ 处解唯一，左右导数却不同。这个例子解释了为何很小的解误差也可能造成明显的梯度误差。

下一步可读[加速稳定性与复杂度](ANALYSIS.md)，或直接查看[零空间反例和跨实验讨论](DISCUSSION.md)。理论依据见[凸优化、ADMM 与隐式求导文献](REFERENCES.md)。
