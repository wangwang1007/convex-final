from pathlib import Path
from statistics import median, stdev
import csv, math,zipfile
lines=['# SCQPTH 实验一复现结果','',
'共 1,200 次批量计时，每批 32 个问题。下表为 10 个种子的总耗时中位数，单位为秒。粗体为同一行中耗时最短的方法。740 和 1000 维未运行 CVXPYLayers。','',
'## 与论文第 4.1 节对照','',
'500 维、容差 0.001 时，论文给出的 LQP、SCQPTH、QPTH、CVXPYLayers 总时间依次为 0.30、1.35、6.40、27.80 秒。脚本组和正文组均复现了这一排序。脚本组 QPTH 的耗时约为 SCQPTH 的 5.72 倍，正文组约为 1.08 倍。不同机器上的绝对时间不宜直接比较。','',
'脚本组中，LQP 在 16 个规模与容差组合中的 15 个最快，例外是 10 维高精度。论文提到 10 维 QPTH 最快，本机 10 维低精度由 LQP 领先。正文组在高精度 740 和 1000 维出现不同排序，SCQPTH 最快。1000 维高精度下，正文组 LQP 耗时约 155 秒，脚本组约 1.17 秒。差异集中在前向求解，未记录迭代数，无法断定是否触达迭代上限。','',
'所有输出及 Q、p 梯度均为有限值。有限性和计时结果不能证明收敛或梯度正确。每批约束违反量见原始数据。硬件、线程、Windows 编译兼容处理和 740 维选取见 [运行说明](README.md)。','']
for mode,title in [('script','官方脚本组，上下界除以 n'),('paper','论文正文组，上下界不缩放')]:
 d=Path('results')/mode
 rows=list(csv.DictReader((d/'raw.csv').open()))
 ss=list(csv.DictReader((d/'summary.csv').open()))
 assert len(rows)==600 and len(ss)==60
 lines += ['## '+title,'']
 for e in [3,5]:
  j=1 if e==3 else 2
  lines+= [f'### 图 {j}　容差 10⁻'+('³' if e==3 else '⁵'),'','| 维度 | SCQPTH | LQP | QPTH | CVXPYLayers |','|---:|---:|---:|---:|---:|']
  for n in [10,25,50,100,250,500,740,1000]:
   vals=[]
   for k in ['SCQPTH','LQP','QPTH','Cvxpylayers'][:4 if n<=500 else 3]:
    g=[r for r in rows if int(r['n'])==n and int(r['exp'])==e and r['solver']==k]
    assert sorted(int(r['seed']) for r in g)==list(range(10)) and all(r['finite']=='1' for r in g)
    s,=[r for r in ss if int(r['n'])==n and float(r['tol'])==10**-e and r['solver']==k]
    for key in ['forward','backward','total']:
     v=[float(r[key]) for r in g]
     assert math.isclose(median(v),float(s[key])) and math.isclose(stdev(v)*1.96/math.sqrt(10),float(s[key+'_err']),abs_tol=1e-12)
    vals.append(median(v))
   lines.append('| '+str(n)+' | '+' | '.join([f'**{v:.4f}**' if v==min(vals) else f'{v:.4f}' for v in vals]+['—']*(4-len(vals)))+' |')
  lines+=['',f'![图 {j}](results/{mode}/Figure{j}.png)','']
Path('RESULTS.md').write_text('\n'.join(lines),encoding='utf8')
with zipfile.ZipFile('../SCQPTH-Experiment1.zip','w',zipfile.ZIP_DEFLATED) as z:
 for p in list(Path('vendor').rglob('*'))+list(Path('results').rglob('*'))+list(map(Path,'README.md RESULTS.md run.py report.py start.py sparse_compile.py verify_compile.py verify.txt requirements.txt build.txt package_results.py benchmark.log'.split())):
  if p.is_file() and '__pycache__' not in p.parts:z.write(p,'exp1/'+p.as_posix())
with zipfile.ZipFile('../SCQPTH-Experiment1.zip') as z:
 assert z.testzip() is None
 print(len(z.namelist()),'files verified')
