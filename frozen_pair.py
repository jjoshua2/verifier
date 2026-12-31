"""Re-evaluate the frozen states from the December 31 research-index official snapshot."""
import base64, gzip, hashlib, json, math, pathlib, subprocess, sys
P=pathlib.Path
pr=sys.argv[1]
row=json.loads(P('mixed-records.json').read_text())[pr]
parent=P('original')
parent.mkdir(exist_ok=True)
for name,(url,sha) in row['source'].items():
    path=parent/name
    subprocess.run(['curl','--proto','=https','--proto-redir','=https','--retry','4','-fsSL','-o',str(path),url],check=True)
    if hashlib.sha256(path.read_bytes()).hexdigest()!=sha:
        raise SystemExit('digest mismatch '+name)
if json.loads((parent/'instance.json').read_text())['instance_id']!=row['instance']:
    raise SystemExit('wrong instance')
print('Original result',row['reference'],flush=True)
d=P("receipt")
code=subprocess.call([sys.executable,'run_pair.py','--instance-file','original/instance.json',
                      '--state','jax:original/state.py:build','--params','original/params.npz',
                      '--seeds',str(20290000+int(pr)),str(20300000+int(pr)),'--dir',str(d),'--plain','--max-hours','2.65'])
for path in sorted(d.glob('*.json')):
    data=base64.b64encode(gzip.compress(path.read_bytes(),mtime=0)).decode()
    for i in range(0,len(data),4000):
        print('CARD',pr,path.name,i,data[i:i+4000],flush=True)
for path in sorted(d.glob("*.log")):
    print(path,path.read_text()[-1600:])
if code:
    sys.exit(code)
e=json.loads((d/'entry.json').read_text())
prior=row['reference']
z=(e['energy_per_site']-float(prior['energy']))/math.hypot(e['sigma_per_site'],float(prior['sigma']))
print('Comparison with previous official measurement, combined standard errors',z,flush=True)
