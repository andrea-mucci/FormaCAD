const {fields,zones,regions}=DATA;
const names=['Base','Center','Pair','Four'];
const locations=['The base is centered in X and Y.','On the center axis.','At positive and negative quarter spans along the chosen axis.','At all combinations of positive and negative quarter spans in X and Y.'];
const label=k=>fields[k]?.[0]??'None';
const args=k=>fields[k]?.slice(1)??[];
const copy=o=>JSON.parse(JSON.stringify(o));
function parse(r){
  if(!r||!Array.isArray(r.values)||!r.values.length||r.values.length>9||!r.values.every(v=>Number.isFinite(v)&&v>=.1&&v<=1000)||!Array.isArray(r.tokens))throw Error('Open a proposal with one to nine measurements and an ordered recipe.');
  let i=0;
  const ops=zones.map((zone,z)=>{
    let op=zone.includes(r.tokens[i])?r.tokens[i++]:'';
    if(!op&&!z)throw Error('Choose a proposal with a plate or disk.');
    const refs=args(op).map(()=>{
      const t=r.tokens[i++];
      if(typeof t!=='string'||!/^@[0-8]$/.test(t)||+t[1]>=r.values.length)throw Error('Invalid dimension reference.');
      return +t[1];
    });
    return {op,refs};
  });
  if(i!==r.tokens.length)throw Error('Unexpected operation or dimension reference.');
  return {ops,values:r.values.slice()};
}
function tokens(m){return m.ops.flatMap(o=>o.op?[o.op,...o.refs.map(i=>'@'+i)]:[])}
function uses(m,i){
  return m.ops.flatMap(({op,refs},z)=>refs.flatMap((j,k)=>i===j?[names[z]+' '+args(op)[k].toLowerCase()]:[]));
}
function shapeOf(m){
  const disk=m.ops[0].op==='disk',nums=o=>o.refs.map(i=>m.values[i]);
  const a=nums(m.ops[0]),w=a[0],d=disk?w:a[1],h=a[a.length-1],features=[];
  m.ops.slice(1).forEach(({op,refs},i)=>{
    if(!op)return;
    const [size,z=h]=nums({refs}),kind=['boss','xposts','yposts','studs'].includes(op)?'raised':op==='pocket'?'blind':'through';
    const xs=[-w/4,w/4],ys=[-d/4,d/4];
    const centers=i===0?[[0,0]]:i===2?xs.flatMap(x=>ys.map(y=>[x,y])):op.startsWith('x')?xs.map(x=>[x,0]):ys.map(y=>[0,y]);
    for(const [x,y] of centers)features.push({x,y,size,z,kind,square:op==='square'});
  });
  return {w,d,h,disk,features};
}
function errors(m){
  const issues=[];
  if(m.values.some(v=>!Number.isFinite(v)||v<.1||v>1000))return ['Use dimensions from 0.1 to 1000 mm.'];
  m.values.forEach((_,i)=>{if(!uses(m,i).length)issues.push('Assign or remove unused @'+i+'.')});
  if(m.ops.some(o=>o.refs.some(i=>!Number.isInteger(i)||i<0||i>=m.values.length)))return [...issues,'Assign each missing dimension.'];
  const {w,d,h,disk,features}=shapeOf(m),gap=.005;
  for(let i=0;i<features.length;i++){
    const f=features[i],r=f.size/2+gap,dx=Math.abs(f.x),dy=Math.abs(f.y);
    if(f.kind==='blind'&&h-f.z<=.01)issues.push('Leave more than 0.01 mm under the pocket.');
    const inside=disk?(f.square?Math.hypot(dx+r,dy+r):Math.hypot(dx,dy)+r)<w/2-gap:dx+r<w/2-gap&&dy+r<d/2-gap;
    if(!inside)issues.push('Increase edge clearance or reduce feature size.');
    for(const b of features.slice(0,i)){
      const t=b.size/2+gap,q=f.square?r:b.square?t:0;
      if(Math.hypot(Math.max(0,Math.abs(b.x-f.x)-q),Math.max(0,Math.abs(b.y-f.y)-q))<=r+t-q)issues.push('Separate overlapping features or increase clearance.');
    }
  }
  return [...new Set(issues)];
}
function reviewed(m,source){
  const issues=errors(m);if(issues.length)throw Error(issues.join(' '));
  return {prompt:source.prompt??source.text??'',tokens:tokens(m),values:m.values.slice(),reviewed_in_editor:true,geometry_verified:false,
    original:{tokens:source.tokens,values:source.values}};
}
function changeOp(m,z,op){
  const old=m.ops[z],prev=args(old.op),available=old.refs.slice();
  const refs=args(op).map((arg,k)=>{
    let i=prev.indexOf(arg);
    if(i<0&&z===0&&k===0)i=0;
    if(i<0&&z!==0&&k===0)i=0;
    return available[i]??-1;
  });
  m.ops[z]={op,refs};
}
function removeSlot(m,i){
  if(uses(m,i).length)throw Error('Reassign every use before removing this dimension.');
  m.values.splice(i,1);
  for(const o of m.ops)o.refs=o.refs.map(j=>j>i?j-1:j);
}
let source=DATA.initial,m=parse(source);
function options(choices,selected){return choices.map(([k,v])=>`<option value="${esc(k)}" ${k===selected?'selected':''}>${esc(v)}</option>`).join('')}
function dimensionOptions(selected){
  return options([[-1,'Choose dimension'],...m.values.map((v,i)=>[i,'@'+i+' · '+(v??'—')+' mm'])],selected);
}
function refresh(){
  el('confirm').checked=false;
  el('save').disabled=true;
  el('added').disabled=m.values.length>=9;
  const issues=errors(m);
  el('confirm').disabled=issues.length>0;
  el('status').innerHTML=issues.length?notice(issues.join(' ')):notice('Ready for review. Run the CAD exporter to check the solid.',true);
  el('preview').innerHTML=m.values.every(v=>v>=.1&&v<=1000)&&m.ops.every(o=>o.refs.every(i=>i>=0))?drawing(shapeOf(m)):notice('Complete the dimensions to see the projections.');
  el('program').textContent=tokens(m).join(' ').replaceAll('@-1','?');
  m.values.forEach((_,i)=>{
    const list=uses(m,i);
    el('usage'+i).textContent=(list.length>1?'Linked · ':'')+(list.join(' · ')||'Unused');
    el('remove'+i).disabled=!!list.length;
  });
  m.ops.forEach(({refs},z)=>refs.forEach((i,k)=>{el('ref'+z+k).innerHTML=dimensionOptions(i)}));
}
function evidence(r){
  if(!r.local)return '';
  const local=r.local;
  const status=local.error?'The clause parser declined. The previous model supplied this proposal. '+local.error:
    r.agreement?'Both parsers proposed the same recipe. Check each assignment.':'The two parsers disagree. Compare their original assignments before choosing.';
  const prior=Array.isArray(r.previous)?'<p>Previous model &nbsp; <code>'+esc(r.previous.join(' '))+'</code></p>':'';
  const phrases=Array.isArray(local.clauses)?'<ol>'+local.clauses.map(c=>'<li>'+esc(c)+'</li>').join('')+'</ol>':'';
  const unknown=Array.isArray(local.unknown)&&local.unknown.length?'<p>Unfamiliar terms · '+esc(local.unknown.join(', '))+'</p>':'';
  const links=Array.isArray(local.links)?'<details><summary>Original feature assignments and sources</summary><ul>'+local.links.map(l=>'<li>'+esc(label(l.operation))+' · '+esc(l.role)+' → <code>'+esc(l.slot)+'</code> · '+esc(l.source)+'</li>').join('')+'</ul></details>':'';
  return notice(status)+unknown+prior+phrases+links;
}
function paint(){
  const notes=Array.isArray(source.issues)?source.issues:[],prompt=source.prompt||source.text||'No request text was supplied. Check against the original specification.';
  el('app').innerHTML=`<div class="card"><div class="tag">Original request</div><p>${esc(prompt)}</p>${notes.length?notice('Original model concerns · '+notes.join(' ')):''}${evidence(source)}<details><summary>Original assignments</summary><p><code>${esc(source.tokens.join(' '))}</code></p><p>${source.values.map((v,i)=>'<span class="chip">@'+i+' = '+v+' mm</span>').join(' ')}</p>${source.text?'<p>'+esc(source.text)+'</p>':''}</details></div>
  <div class="grid"><div class="sticky"><section class="card"><div class="tag">Live drawing</div><h2>Check the shape</h2><div id="preview"></div></section>
  <section class="card"><h2>Save your correction</h2><code id="program"></code><div id="status" aria-live="polite"></div>
  <label><input type="checkbox" id="confirm">I checked the operations, sizes and shared dimensions.</label>
  <p class="muted">The preview checks basic spacing. It cannot verify intent or produce a CAD solid. Previous edit commands are omitted because dimension numbers can change.</p>
  <div class="row"><button class="primary" id="save">Download reviewed.json</button><button id="reset">Reset proposal</button></div>
  <details><summary>Build the editable FreeCAD part</summary><p>Place reviewed.json in the project folder. Run this command there with an unused output directory.</p><code>.venv/bin/python -m cadbench.hybrid --recipe reviewed.json --output runs/reviewed</code></details></section></div>
  <div><section class="card"><div class="tag">01 / Dimensions</div><h2>Set values in millimetres</h2>
  <p class="muted">Changing a shared value updates every linked feature. To separate one, add a dimension and select it below. Removing an unused dimension renumbers later entries.</p>
  ${m.values.map((v,i)=>`<div class="field"><div class="row"><label for="v${i}"><code>@${i}</code></label><input style="flex:1;width:100px" id="v${i}" aria-label="Dimension ${i} in mm" type="number" min="0.1" max="1000" step="any" value="${v??''}"><button class="small" id="remove${i}" aria-label="Remove unused dimension ${i}">Remove</button></div><small id="usage${i}"></small></div>`).join('')}
  <button id="added">+ Add dimension</button></section>
  <section class="card"><div class="tag">02 / Features</div><h2>Assign dimensions</h2>
  <p class="muted">Use the same number wherever a dimension must stay linked. Separate entries remain independently editable even when their values match.</p>
  ${m.ops.map(({op,refs},z)=>`<div class="field"><label>${regions[z]}<select id="op${z}">${options((z?['',...zones[z]]:zones[z]).map(k=>[k,label(k)]),op)}</select></label>${op?'<small>'+locations[z]+'</small>':''}<div class="fields">${refs.map((i,k)=>`<label>${args(op)[k]}<select aria-label="${regions[z]} ${args(op)[k]}" id="ref${z}${k}"></select></label>`).join('')}</div></div>`).join('')}</section></div></div>`;
  m.values.forEach((_,i)=>{
    el('v'+i).oninput=e=>{m.values[i]=Number.isFinite(e.target.valueAsNumber)?e.target.valueAsNumber:null;refresh()};
    el('remove'+i).onclick=()=>{removeSlot(m,i);paint()};
  });
  m.ops.forEach(({refs},z)=>{
    el('op'+z).onchange=e=>{changeOp(m,z,e.target.value);paint();el('op'+z).focus()};
    refs.forEach((_,k)=>{el('ref'+z+k).onchange=e=>{refs[k]=Number(e.target.value);refresh()}});
  });
  el('added').onclick=()=>{m.values.push(null);paint();el('v'+(m.values.length-1)).focus()};
  el('reset').onclick=()=>{if(confirm('Discard changes and restore the original proposal?')){m=parse(source);paint()}};
  el('confirm').onchange=()=>{el('save').disabled=!el('confirm').checked||!!errors(m).length};
  el('save').onclick=()=>{if(el('confirm').checked)download('reviewed.json',JSON.stringify(reviewed(m,source),null,2)+'\n','application/json')};
  refresh();
}
el('tools').innerHTML='<button id="open" style="color:#162e40">Open another proposal</button><input id="file" type="file" accept=".json,application/json" hidden>';
el('open').onclick=()=>el('file').click();
el('file').onchange=async e=>{
  const file=e.target.files[0];if(!file)return;
  try{
    const candidate=JSON.parse(await file.text()),next=parse(candidate);
    if(confirm('Replace the current proposal and discard unsaved changes?')){source=candidate;m=next;paint();el('fatal').textContent=''}
  }catch(err){el('fatal').textContent='Could not open proposal. '+err.message}
  finally{e.target.value=''}
};
paint();
