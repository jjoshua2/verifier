"""Verification-only replay of frozen MPS submissions with fixed, distinct seeds."""
from pathlib import Path
import json, sys, subprocess, hashlib, base64, gzip
def get(url, name, expected):
    subprocess.run(['curl', '--proto', '=https', '--proto-redir', '=https', '--retry', '4', '-fsSL', '-o', name, url], check=True)
    with open(name,'rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==expected, name

def run(x):
    n=int(x['pr'])
    get(x['weights'], 'state.h5', x['sha'])
    get("https://raw.githubusercontent.com/quantum-many-body-leaderboard/quantum-many-body-leaderboard/"+x["instancefile"][2]+"/"+x["instancefile"][3], "instance.json",x["instancefile_digest"])
    assert json.loads(Path('instance.json').read_text())['instance_id']==x['instance']
    d=Path('records')/str(n)
    code=subprocess.call([sys.executable,'run_pair.py','--instance-file','instance.json','--mps','state.h5',
                          '--seeds',str(20270000+n),str(20280000+n),'--dir',str(d)])
    for p in sorted(d.glob("*.json")):
        data=base64.b64encode(gzip.compress(p.read_bytes(),mtime=0)).decode()
        for j in range(0,len(data),4000):
            print("CARD",n,p.name,j,data[j:j+4000],flush=True)
    for p in sorted(d.glob("*.log")):
        print(p,p.read_text()[-1200:])
    for p in (d/'first.json',d/'second.json'):
        if p.exists():
            c=json.loads(p.read_text())
            print(p, c.get('cost',{}).get('spin_sampling'), c.get('sampling'), c.get('variance_skipped'), flush=True)
    if code: return False
    entry=json.loads((d/'entry.json').read_text())
    print("VERDICT",n,entry['verified'],entry['energy_per_site'],entry['problems'],flush=True)
    return entry['verified']
bad=[]
for x in json.loads(Path('mps-replay.json').read_text()):
    if x['group'] != int(sys.argv[1]):continue
    try:
        print("START",x['pr'],x['instance'],flush=True)
        if not run(x):bad.append(x['pr'])
    except Exception as exc:
        print("Failed",x["pr"],exc,flush=True)
        bad.append(x['pr'])
if bad:sys.exit('Inspect '+str(bad))
