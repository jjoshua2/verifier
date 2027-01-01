"""Re-evaluate the frozen states from the December 31 research-index official snapshot."""
import base64, gzip, hashlib, json, math, pathlib, subprocess, sys
P=pathlib.Path
import os
pr="17"
stage=sys.argv[1]
d=P("receipt")
if os.environ.get("GITHUB_RUN_ATTEMPT") != "1" or stage not in ("first", "second"):
    raise SystemExit("one attempt only")
if stage == "first" and d.exists():
    raise SystemExit("fresh directory required")
if stage == "second":
    if sorted(p.name for p in d.iterdir()) != ["first.json", "plan.json"]:
        raise SystemExit("expected only the first public score and plan")
    for key in ("first", "plan"):
        if hashlib.sha256((d/(key+".json")).read_bytes()).hexdigest() != os.environ[key.upper()+"_SHA"]:
            raise SystemExit("handoff changed")
from qrec_verify import research as R
if R.source_digest() != "c1117cc4556c0ef971a74cd15aa19d87a7aaa1cac1c232415f6e3dfaac3a8842":
    raise SystemExit("unexpected verifier source")
row=json.loads(P('flagged-inputs.json').read_text())[pr]
parent=P('original')
parent.mkdir(exist_ok=True)
for name,(url,sha) in row['source'].items():
    path=parent/name
    subprocess.run(['curl','--proto','=https','--proto-redir','=https','--retry','4','-fsSL','-o',str(path),url],check=True)
    if hashlib.sha256(path.read_bytes()).hexdigest()!=sha:
        raise SystemExit('digest mismatch '+name)
if json.loads((parent/'instance.json').read_text())['instance_id']!=row['instance']:
    raise SystemExit('wrong instance')
print('Earlier research estimate',row['reference'],flush=True)
os.environ["QMBL_BUILD_DIR"]=str(P("build").absolute())
P("build").mkdir(exist_ok=True)
extra=["--pause-after-first"] if stage == "first" else []
code=subprocess.call([sys.executable,'run_pair.py','--instance-file','original/instance.json',
                      '--state',row["framework"]+":original/state.py:"+row["entry"],'--params','original/params.npz',
                      '--seeds',str(20310000+int(pr)),str(20320000+int(pr)),'--dir',str(d),'--max-hours','5.25','--chunk-size','8',*extra])
for path in sorted(d.glob('*.json')):
    if path.stem not in {"plan", "first", "second", "entry", "summary"}:
        continue
    data=base64.b64encode(gzip.compress(path.read_bytes(),mtime=0)).decode()
    for i in range(0,len(data),4000):
        print('CARD',pr,path.name,i,data[i:i+4000],flush=True)
for path in sorted(d.glob("*.log")):
    print(path,path.read_text()[-1600:])
if stage == "first":
    if code != 75 or (d/"summary.json").exists() or (d/"second.json").exists():
        raise SystemExit("first did not reach a clean pause")
    with open(os.environ["GITHUB_OUTPUT"], "a") as out:
        for key in ("first", "plan"):
            print(key+"="+hashlib.sha256((d/(key+".json")).read_bytes()).hexdigest(), file=out)
    sys.exit(0)
if code:
    sys.exit(code)
e=json.loads((d/'entry.json').read_text())
print("Evidence",e.get("evidence"),"verified",e.get("verified"),"accelerated",e.get("accelerated_pair"),"unreliable",e.get("unreliable_sigma_seeds"),flush=True)
