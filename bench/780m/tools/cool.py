"""Log the two package sensors, with a quiet period before releasing the next length."""
from pathlib import Path
import time,os,json,datetime,sys,signal
def find(name):
    for f in Path('/sys/class/hwmon').glob('hwmon*/name'):
        if f.read_text().strip()==name: return f.parent/'temp1_input'
    raise RuntimeError(name)
gpu,cpu=map(find,['amdgpu','k10temp'])
def values():
    return float(gpu.read_text())/1000,float(cpu.read_text())/1000
def cool(label,log):
    t=time.monotonic()
    low=0
    with open(log,'a') as f:
        while True:
            g,c=values()
            sec=time.monotonic()-t
            low=(low+1) if g<=55 and c<=60 else 0
            ok=sec>=30 and low>=3
            print(json.dumps(dict(test=label,time=datetime.datetime.now().astimezone().isoformat(),sec=sec,gpu=g,cpu=c,ready=ok)),file=f,flush=True)
            if ok:return
            time.sleep(2)
if __name__=='__main__':
    cool(sys.argv[1],sys.argv[2])
