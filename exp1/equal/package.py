"""Package measured data and the source dependencies of this small experiment."""
from pathlib import Path
import zipfile,csv
here=Path(__file__).resolve().parent
root=here.parent
archive=root.parent/'AA-KKT-SCQPTH-Equal-Accuracy.zip'
files=[root/p for p in 'run.py sparse_compile.py verify_compile.py verify.txt README.md requirements.txt build.txt'.split()]
for pattern in ['*.csv','*.md','*.png','*.pdf','*.log','*.err','*.ps1','*.py','parts/*.csv','checks/*.csv','reference/*.npz']:
    files.extend(here.glob(pattern))
for folder,items in [('cross','benchmark.py batches.csv README.md'),('joint','compare.py README.md'),('aa','mixing.py paired_solver.py'),('kkt','common.py bench.py polish.py reference.py verify.py finite_difference.csv README.md')]:
    files.extend(root/folder/p for p in items.split())
for n in (100,250,500):
    for mode in ('script','paper'):
        for i in [0,1]:
            files.append(root/'kkt'/'reference'/f'{n}-{mode}-{i}.npz')
files.extend(p for p in (root/'vendor').rglob('*') if p.is_file() and '.git' not in p.parts and '__pycache__' not in p.parts)
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
    for p in sorted(set(files)):z.write(p,p.relative_to(root.parent))
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None
    batches=sum(p.startswith('exp1/equal/parts/') for p in z.namelist())
    assert sum(p.startswith('exp1/equal/reference/') for p in z.namelist())==30
    assert sum(p.startswith('exp1/kkt/reference/') for p in z.namelist())==12
    for k,count in [('summary',60),('batches',300),('selection',60),('comparisons',48),('samples',batches*32)]:
        assert len(z.read('exp1/equal/'+k+'.csv').splitlines())==count+1
    for p in ['README.md','RESULTS.md','equal_accuracy.png','equal_accuracy.pdf','measure.py']:
        assert z.getinfo('exp1/equal/'+p).file_size>0
    print('verified',len(z.namelist()),'files',archive.stat().st_size,'bytes')
