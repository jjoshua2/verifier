"""Re-evaluate the frozen states from the December 31 research-index official snapshot."""
import base64, gzip, hashlib, json, math, pathlib, subprocess, sys
P=pathlib.Path
import os
import numpy as np
from qrec_verify import heg_kernels as hk, research as R

pr=sys.argv[1]
if pr != "495" or os.environ.get("GITHUB_RUN_ATTEMPT") != "1" or P("receipt").exists():
    raise SystemExit("only one fresh 495 attempt")
if R.source_digest() != "3ed2ca8b3f551ffc489cb9070847cacaa5750ce34fb511013160ed021c9bbd15":
    raise SystemExit("wrong verifier")
if len(os.sched_getaffinity(0)) < 4 or hk.available() or os.environ.get("OMP_NUM_THREADS") != "4":
    raise SystemExit("need four CPU threads, AVX-512 and g++")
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
inst=json.loads((parent/'instance.json').read_text())
with np.load(parent/'params.npz', allow_pickle=False) as blob:
    kernel, reason = hk.automatic(inst, dict(blob))
if kernel is None or kernel.name != "capped3d" or kernel.describe()["sources_sha256"] != (
        "59524b08b321274e66676b2c24bac885bc24294c809ee6d3befe59c6f1ded90c"):
    raise SystemExit(f"capped3d unavailable: {reason}")
print("Preflight only, full sampler cross-checks required",kernel.describe(),flush=True)
print('Original result',row['reference'],flush=True)
d=P("receipt")
code=subprocess.call([sys.executable,'run_pair.py','--instance-file','original/instance.json',
                      '--state','jax:original/state.py:build','--params','original/params.npz',
                      '--seeds',str(20290000+int(pr)),str(20300000+int(pr)),'--chunk-size','4','--dir',str(d)])
for path in sorted(d.glob('*.json')):
    if path.stem not in {"plan", "first", "second", "summary", "entry"}:
        continue
    data=base64.b64encode(gzip.compress(path.read_bytes(),mtime=0)).decode()
    for i in range(0,len(data),4000):
        print('CARD',pr,path.name,i,data[i:i+4000],flush=True)
for path in sorted(d.glob("*.log")):
    print(path,path.read_text()[-1600:])
if code:
    sys.exit(code)
e=json.loads((d/'entry.json').read_text())
print("Evidence",e.get("evidence"),"verified",e.get("verified"),"accelerated",e.get("accelerated_pair"),
      "unreliable",e.get("unreliable_sigma_seeds"),flush=True)
