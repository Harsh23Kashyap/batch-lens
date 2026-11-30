"""Check release identity and independently recount all 32 saved summary groups."""
import json,statistics,math
from build_upgrade import ROOT,OUT,evidence,render,sha
seals=json.loads((ROOT/'experiments/regression-review-v2/original-file-seals.json').read_text())
for row in seals['files']: assert sha((ROOT/row['path']).read_bytes())==row['sha256'],row['path']
manifest=json.loads((OUT/'manifest.json').read_text())['files']
assert set(manifest)=={str(p.relative_to(OUT)) for p in OUT.rglob('*') if p.is_file() and p.name!='manifest.json'}
for n,digest in manifest.items():assert sha((OUT/n).read_bytes())==digest,n
raw=(OUT/'evidence.json').read_bytes();assert json.loads(raw)==evidence();assert (OUT/'index.html').read_text()==render(raw)
assert (OUT/'review.js').read_bytes()==(ROOT/'ui-src/review.js').read_bytes()
rows=json.loads((ROOT/'results/scores.json').read_text());anchors={r['id']:r for r in rows if r['method']=='singleton'};assert len(rows)==1088 and len(anchors)==64
for g in evidence()['groups']:
 selected=[r for r in rows if r['side']==g['side'] and r['method']==g['method']];v=sorted(abs(r['scores'][g['probe']]-anchors[r['id']]['scores'][g['probe']]) for r in selected);assert len(v)==128
 pos=(len(v)-1)*.95;lo=math.floor(pos);p95=v[lo]+(v[math.ceil(pos)]-v[lo])*(pos-lo)
 expected={'mean':statistics.mean(v),'median':statistics.median(v),'p95':p95,'max':max(v),'flips':sum((r['scores'][g['probe']]>.5)!=(anchors[r['id']]['scores'][g['probe']]>.5) for r in selected)}
 for key,value in expected.items():assert abs(g[key]-value)<1e-12,(g,key)
print(f'Validated {len(manifest)+1} release files, 32 groups, 4096 scheduled score comparisons and {len(seals["files"])} original seals.')
