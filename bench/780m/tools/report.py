"""Compare the two profiles at fixed cache layout. Only read data, never execute answers."""
import json, sys
from pathlib import Path

def read(file):
    rows={}
    for line in Path(file).read_text().splitlines():
        r=json.loads(line)
        if r.get('event','code')!='code':continue
        key=(r['bits'],r['task'],r['repeat'])
        assert key not in rows and len(r['pred'])==r['d']+1 and r['eos']
        rows[key]=r
    return rows

a,b=map(read,sys.argv[1:])
assert a.keys()==b.keys()
for cache in ('8p','16'):
    keys=[key for key in a if key[0]==cache]
    assert len(keys)==6
    def total(src,k):return sum(src[i][k] for i in keys)
    def rate(src):return total(src,'d')/total(src,'decode_s')
    same=sum(a[i]['pred']==b[i]['pred'] for i in keys)
    assert all(a[i]['ids']==b[i]['ids'] for i in keys)
    print(f"KV{cache}  identical {same}/6  accepted {total(b,'accepted')}/{total(b,'proposed')}")
    for src in (a,b):
        print(f"  {src[keys[0]]['job']:5s}  {rate(src):.2f} tok/s  {total(src,'total_s')/2:.3f} s per trio")
    if same!=len(keys):print('Output mismatch. Review the generated sequences before interpreting timings.')
