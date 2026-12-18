from pathlib import Path
import sys,subprocess,os,datetime
os.chdir(Path(__file__).resolve().parent)
with open('benchmark.log','a',encoding='utf8') as f:
    def call(script):
        print(datetime.datetime.now(),script,file=f,flush=True)
        return subprocess.call([sys.executable,'-u',script],stdout=f,stderr=f)
    rc=call('run.py')
    status=call('report.py')
    print(datetime.datetime.now(),'exit codes',rc,status,file=f)
sys.exit(rc or status)
