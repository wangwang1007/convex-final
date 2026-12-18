"""Package the complete ablation, including raw batches and independent references."""
import zipfile, csv
from pathlib import Path
here=Path(__file__).resolve().parent
root=here.parent
archive=root.parent/'AA-KKT-SCQPTH-Experiment1.zip'
files=[root/'requirements.txt',root/'build.txt']
for pattern in ('*.md','*.py','*.csv','*.pdf','*.png','*.log','*.ps1','parts/*.csv'):
    files.extend(here.glob(pattern))
for folder in ('scqpth','scqpth_bench'):
    files.extend(p for p in (root/'vendor'/folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts and '.git' not in p.parts)
for folder,items in [('aa','mixing.py paired_solver.py paired.csv README.md'),('kkt','common.py reference.py polish.py bench.py verify.py finite_difference.csv batches.csv README.md')]:
    files.extend(root/folder/name for name in items.split())
files.extend((root/'kkt'/'reference').glob('*.npz'))
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
    for p in sorted(set(files)):
        z.write(p,p.relative_to(root.parent))
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None
    assert sum(p.startswith('exp1/joint/parts/') for p in z.namelist())==320
    assert sum(p.endswith('.npz') and '/kkt/reference/' in p for p in z.namelist())==160
    for k,count in [('summary',128),('batches',1280),('samples',40960),('comparisons',96)]:
        assert len(z.read('exp1/joint/'+k+'.csv').splitlines())==count+1
    for name in ['RESULTS.md','README.md','anomaly_fd.csv','compare.py','accuracy.png','convergence.png','speed_total.png']:
        assert z.getinfo('exp1/joint/'+name).file_size>0
    print('verified',len(z.namelist()),archive.stat().st_size)
