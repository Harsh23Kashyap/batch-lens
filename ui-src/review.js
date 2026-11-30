(() => {
  'use strict';
  const methods = ['released','masked-last','unmasked-real','stable'];
  const names = ['Released call shape','Mask + last position','No mask + real token','Mask + real token'];
  const probes = ['gsm8k','math','aime','knowlogic'];
  const limitations = 'Recorded BF16/MPS outcomes from one model and 64 repeated subjects; not accuracy, calibration, hardware equivalence, safe acceptance or early-exit saving. Original FP16 run failed. Reader limits are post-run, separate from the frozen primary.';
  const $ = id => document.getElementById(id);
  let data = null, loading = false;
  const fmt = n => n === 0 ? '0' : n.toFixed(6);
  function limits() { return {mean:Number($('mean').value),max:Number($('max').value),flips:Number($('flips').value)}; }
  function valid() {const l=limits();return ['mean','max','flips'].every(k=>$(k).value.trim()!==''&&Number.isFinite(l[k]))&&l.mean>=0&&l.mean<=1&&l.max>=0&&l.max<=1&&Number.isInteger(l.flips)&&l.flips>=0&&l.flips<=128;}
  function selected() { return data.groups.filter(g=>($('side').value==='both'||g.side===$('side').value)&&($('probe').value==='all'||g.probe===$('probe').value)); }
  function failures(g,l) {return [g.mean>l.mean?'mean':null,g.max>l.max?'maximum':null,g.flips>l.flips?'flips':null].filter(Boolean);}
  function summaries(groups,l) {return methods.map((method,i)=>{const rows=groups.filter(g=>g.method===method);return {method,name:names[i],groups:rows.length,passing:rows.filter(g=>!failures(g,l).length).length,worst_mean:Math.max(...rows.map(g=>g.mean)),worst_max:Math.max(...rows.map(g=>g.max)),most_flips:Math.max(...rows.map(g=>g.flips))};});}
  function render() {
    if (!data||!$('rows')) return;
    const okay=valid(),l=limits(),groups=selected(),summary=summaries(groups,l);
    $('export-json').disabled=$('export-md').disabled=!okay;
    const passed=summary.filter(g=>g.groups===g.passing);
    $('decision').textContent=!okay?'Enter valid limits: drift 0–1, flips an integer 0–128.':passed.length?`${passed.length} of 4 adapters pass every selected group. This screens only the saved run.`:'No adapter passes every selected group. Inspect the failed conditions or change your limits.';
    $('rows').innerHTML=summary.map(g=>`<tr><th scope="row">${g.name}</th><td>${okay?g.passing+' / '+g.groups:'Check limits'}</td><td>${fmt(g.worst_mean)}</td><td>${fmt(g.worst_max)}</td><td>${g.most_flips}</td></tr>`).join('');
    $('groups').innerHTML=groups.map(g=>`<tr><th scope="row">${g.side} / ${g.probe} / ${names[methods.indexOf(g.method)]}</th><td>${fmt(g.mean)}</td><td>${fmt(g.max)}</td><td>${g.flips} / ${g.n}</td><td>${okay?(failures(g,l).join(', ')||'Meets limits'):'Check limits'}</td></tr>`).join('');
  }
  function packet() {const l=limits(),groups=selected();return {task:'Post-run regression review over recorded BF16 outcomes',evidence_sha256:document.querySelector('meta[name="evidence-sha256"]').content,source_hashes:data.source_hashes,scope:{padding:$('side').value,probe:$('probe').value,subjects:64,schedules:2,evaluations_per_group:128},reader_limits:l,adapters:summaries(groups,l),groups:groups.map(g=>({...g,failed_conditions:failures(g,l)})),reader_note:$('note').value,original_primary:data.primary,original_fp16_status:'failed',limitations};}
  function download(kind) {
    if(!data||!valid())return;
    const p=packet();let text;
    if(kind==='json')text=JSON.stringify(p,null,2)+'\n';
    else text='# Batch Lens regression memo\n\n'+p.task+'\n\nEvidence SHA-256: '+p.evidence_sha256+'\n\nScope: '+JSON.stringify(p.scope)+'\n\nReader limits: '+JSON.stringify(p.reader_limits)+'\n\n'+p.adapters.map(g=>`- ${g.name}: ${g.passing}/${g.groups} groups pass; worst mean ${g.worst_mean}; worst maximum ${g.worst_max}; most flips/group ${g.most_flips}`).join('\n')+'\n\n## Selected groups\n\n'+p.groups.map(g=>`- ${g.side}/${g.probe}/${g.method}: mean ${g.mean}; max ${g.max}; flips ${g.flips}/${g.n}; ${g.failed_conditions.join(', ')||'meets limits'}`).join('\n')+'\n\n## Reader note\n\n'+p.reader_note+'\n\n## Boundary\n\n'+limitations+'\n\nFrozen BF16 primary: '+p.original_primary.status+'. Original FP16: failed.\n';
    const blob=new Blob([text],{type:kind==='json'?'application/json':'text/markdown;charset=utf-8'}),url=URL.createObjectURL(blob),a=document.createElement('a');a.href=url;a.download='batch-regression-memo.'+(kind==='json'?'json':'md');a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);$('status').textContent='Regression memo downloaded.';
  }
  function mount() {if(!data||$('ui-content').isContentEditable)return;['side','probe','mean','max','flips'].forEach(k=>$(k).disabled=false);render();}
  async function load() {
    if(loading)return;loading=true;$('retry').hidden=true;$('status').textContent='Loading saved evidence…';
    try {
      const r=await fetch('evidence.json',{signal:AbortSignal.timeout(15000)});if(!r.ok)throw Error('Evidence request failed.');const raw=await r.arrayBuffer();if(raw.byteLength>150000)throw Error('Unexpected evidence size.');
      const hash=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',raw)),b=>b.toString(16).padStart(2,'0')).join('');if(hash!==document.querySelector('meta[name="evidence-sha256"]').content)throw Error('Evidence hash mismatch.');
      const parsed=JSON.parse(new TextDecoder().decode(raw));if(!Array.isArray(parsed.groups)||parsed.groups.length!==32)throw Error('Incomplete evidence.');
      const seen=new Set();for(const g of parsed.groups){const key=[g.side,g.probe,g.method].join('/');if(!['right','left'].includes(g.side)||!probes.includes(g.probe)||!methods.includes(g.method)||seen.has(key)||g.n!==128||!['mean','median','p95','max','flips'].every(k=>Number.isFinite(g[k])&&g[k]>=0)||g.max>1||g.flips>128||!Number.isInteger(g.flips))throw Error('Invalid saved group.');seen.add(key);}
      data=parsed;mount();$('status').textContent='Verified saved evidence loaded.';
    } catch(error) {$('decision').textContent='Saved evidence could not be verified.';$('status').textContent=error.name==='TimeoutError'?'Evidence loading timed out. Retry when connected.':'Evidence unavailable or invalid. Retry loading the saved file.';$('retry').hidden=false;}
    finally {loading=false;}
  }
  document.addEventListener('click',e=>{
    if($('ui-content').isContentEditable)return;
    const id=e.target.closest('button')?.id;
    if(e.target.closest('a[href="#review"]'))$('review-details').open=true;
    if(id==='theme'){document.documentElement.classList.toggle('dark');$('theme').textContent=document.documentElement.classList.contains('dark')?'Light view':'Dark view';}
    if(id==='reset'){['mean','max'].forEach(k=>$(k).value='.01');$('flips').value='0';render();}
    if(id==='export-json')download('json');if(id==='export-md')download('md');if(id==='retry')load();
  });
  document.addEventListener('input',e=>{if(['mean','max','flips'].includes(e.target.id))render();});
  document.addEventListener('change',e=>{if(['side','probe'].includes(e.target.id)){$('note').value='';render();}});
  document.addEventListener('ui-content-restored',mount);
  load();
})();
