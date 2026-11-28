import json,sys,time
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModel
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from run import load_probes,probe_scores
sample=json.loads((ROOT/'results/sample-manifest.json').read_text())
inputs=json.loads((ROOT/'source/selected-inputs.json').read_text())
byid={r['id']:r for r in inputs}
items=[byid[k] for k in sample['schedules']['hash'][:8]]
model_path=(ROOT/'analysis/model-path.txt').read_text().strip()
probes=load_probes()
torch.set_num_threads(1)
reports=[]
for dtype in [torch.float16,torch.bfloat16]:
    print('Diagnostic dtype',dtype,flush=True)
    model=AutoModel.from_pretrained(model_path,dtype=dtype,attn_implementation='eager',local_files_only=True).to('mps').eval()
    for mode in ['singleton','right-unmasked','right-masked','left-unmasked','left-masked']:
        rows=[items[0]] if mode=='singleton' else items
        left=mode.startswith('left')
        width=max(r['length'] for r in rows)
        ids=np.full((len(rows),width),sample['tokenizer']['pad_token_id'],dtype=np.int64)
        mask=np.zeros_like(ids)
        for i,r in enumerate(rows):
            start=width-r['length'] if left else 0
            ids[i,start:start+r['length']]=r['tokens'];mask[i,start:start+r['length']]=1
        args={'input_ids':torch.from_numpy(ids).to('mps'),'use_cache':False,'return_dict':True}
        if mode=='singleton' or mode.endswith('-masked'):
            args.update(attention_mask=torch.from_numpy(mask).to('mps'),position_ids=torch.from_numpy(np.maximum(mask.cumsum(1)-1,0)).to('mps'))
        with torch.inference_mode(): h=model(**args).last_hidden_state.float().cpu().numpy()
        last=np.array([np.flatnonzero(r)[-1] for r in mask])
        vectors=h[np.arange(len(rows)),last]
        out={'dtype':str(dtype),'mode':mode,'ids':[r['id'] for r in rows],'hidden_shape':list(h.shape),'nonfinite_hidden':int((~np.isfinite(h)).sum()),'nonfinite_last_real':int((~np.isfinite(vectors)).sum()),'nonfinite_last_column':int((~np.isfinite(h[:,-1])).sum()),'score_nonfinite':{k:int((~np.isfinite(probe_scores(vectors,v))).sum()) for k,v in probes.items()}}
        reports.append(out);print(json.dumps(out),flush=True)
        (ROOT/'analysis/numerical-diagnostic.json').write_text(json.dumps(reports,indent=2)+'\n')
        del h,args,vectors
    del model
    torch.mps.empty_cache()
