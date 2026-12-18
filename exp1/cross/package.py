"""Create a self-contained copy of the benchmark code and records."""
from pathlib import Path
import zipfile
here=Path(__file__).resolve().parent
root=here.parent
archive=root.parent/'AA-KKT-SCQPTH-vs-Paper-Experiment1.zip'
files=[root/p for p in 'run.py sparse_compile.py verify_compile.py verify.txt README.md requirements.txt build.txt'.split()]
for pattern in ['*.csv','*.md','*.png','*.pdf','*.log','*.ps1','*.py','parts/*.csv']:
    files.extend(here.glob(pattern))
for folder,items in [('joint','compare.py batches.csv README.md'),('aa','mixing.py paired_solver.py'),('kkt','common.py bench.py polish.py reference.py verify.py finite_difference.csv README.md')]:
    files.extend(root/folder/p for p in items.split())
files.extend((root/'kkt'/'reference').glob('*.npz'))
files.extend(p for p in (root/'vendor').rglob('*') if p.is_file() and '.git' not in p.parts and '__pycache__' not in p.parts)
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
    for p in sorted(set(files)):z.write(p,p.relative_to(root.parent))
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None
    assert sum(p.startswith('exp1/cross/parts/') for p in z.namelist())==1520
    assert sum(p.startswith('exp1/kkt/reference/') for p in z.namelist())==160
    for k,count in [('summary',152),('batches',1520),('samples',48640),('comparisons',120)]:
        assert len(z.read('exp1/cross/'+k+'.csv').splitlines())==count+1
    for p in ['README.md','RESULTS.md','speedup.png','accuracy.png','time.png','benchmark.py']:
        assert z.getinfo('exp1/cross/'+p).file_size>0
    print('verified',len(z.namelist()),'files',archive.stat().st_size,'bytes')
