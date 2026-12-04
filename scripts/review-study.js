let index=0;
const answers=DATA.map(()=>''),authorPattern=/^[A-Za-z0-9_-]{3,32}$/;
function required(card){
  return [...new Map(card.parts.flatMap(p=>p.fields.map(f=>[f.group,f.value]))).values()];
}
function exactMillimetres(number,unit){
  const [whole,fraction='']=String(number).split('.');
  let scale=fraction.length,amount=BigInt(whole+fraction);
  if(unit==='cm')amount*=10n;
  else if(unit!=='mm'){amount*=254n;scale++}
  while(scale&&amount%10n===0n){amount/=10n;scale--}
  return String(amount)+'e-'+scale;
}
function checkAnswer(card,prompt){
  if(!prompt.trim())return '';
  if(prompt.length>1500)return 'Shorten this request to 1,500 characters.';
  const values=[];
  if(/[-+]\s*[0-9]/.test(prompt))return 'Use positive spans and describe positions in words.';
  const rest=prompt.replace(/(?<![\w.+@\/-])([0-9]+(?:\.[0-9]+)?)\s*(mm|cm|inches|inch|in)\b/gi,(_,v,u)=>{
    values.push(exactMillimetres(v,u.toLowerCase()));return ' ';
  });
  if(/[^a-z\s.,;:()-]/i.test(rest))return 'Use English words, plain punctuation and a unit on each measurement. Spell out feature counts and fractions.';
  const target=required(card).map(v=>exactMillimetres(v,'mm')).sort();
  values.sort();
  if(values.length!==target.length||values.some((v,i)=>v!==target[i]))return 'Include each independent measurement exactly once. Use the displayed mm values if a conversion rounds.';
  return '';
}
function responseRows(author,confirmed){
  if(!authorPattern.test(author)||!confirmed)throw Error('Enter a study alias and confirm both statements.');
  const records=[];
  DATA.forEach((card,i)=>{
    const prompt=answers[i].trim();
    if(!prompt)return;
    if(checkAnswer(card,prompt))throw Error('Check the measurements on '+card.id+'.');
    records.push({id:card.id,author_id:author,prompt,human_authored:true,consent_local_evaluation:true});
  });
  if(!records.length)throw Error('Write at least one description.');
  return records;
}
el('app').innerHTML=`<section class="card"><div class="tag">Voluntary human evaluation</div>
<h2>How would you ask a designer to make this part?</h2>
<p>Write an original English request in your own words. Work without AI, example prompts or help from another writer. Describe the shape, locations relative to the center and which dimensions must stay linked as the part changes. Include the quantities of features in words.</p>
<p>Use each independent measurement once, in any order, with an explicit decimal unit such as mm or cm. Repeated letters indicate a single shared control. Explain those links in words. Leave out the letters and the design ID. Use plain punctuation and spell out fractions.</p>
<p class="muted">You can skip any design or stop at any time. Leave skipped answers blank. This page keeps drafts only while it stays open. Download before closing. Nothing is sent automatically. Avoid names, contact details and confidential information.</p></section>
<div class="row between" style="margin-bottom:16px"><button id="prev">← Previous</button><label>Design <select id="pick" style="width:auto"></select></label><button id="next">Next →</button></div>
<div class="grid"><section class="card"><div id="drawing"></div></section><div>
<section class="card"><h2>Design requirements</h2><p class="muted">All measurements are in millimetres. Matching letters identify dimensions that change together.</p><div id="requirements"></div></section>
<section class="card"><label for="answer">Your description</label><textarea id="answer" maxlength="1500" autocomplete="off" spellcheck="false" placeholder="Write the request as you would normally ask it."></textarea><div id="feedback" aria-live="polite"></div><p class="muted">The form checks measurements. Only you can check that the description conveys the intended features and links.</p></section></div></div>
<section class="card"><h2>Download your contributions</h2>
<p>Use the same anonymous study alias for all of your answers. Choose 3–32 letters, digits, underscores or hyphens. Avoid identifying information.</p>
<label>Study alias <input id="alias" maxlength="32" autocomplete="off" placeholder="Anonymous alias"></label>
<p><label><input id="human" type="checkbox">I wrote these descriptions myself without AI assistance.</label></p>
<p><label><input id="consent" type="checkbox">I voluntarily allow the project owner to evaluate these answers locally and report aggregate results. This permission excludes model training and public release of my text.</label></p>
<p class="muted">The download contains each answered design ID, your alias, the description and these two confirmations. Inspect it before deciding whether to share the file privately with the project owner. To withdraw before sharing, close this page and delete your download.</p>
<div class="row"><button class="primary" id="save">Download answers</button><span id="progress" role="status"></span></div></section>`;
const alias=()=>el('alias').value.trim(),confirmed=()=>el('human').checked&&el('consent').checked;
function refresh(){
  let n=0,bad=0;
  DATA.forEach((card,i)=>{
    const filled=!!answers[i].trim(),error=checkAnswer(card,answers[i]);
    if(filled)n++;
    if(error)bad++;
    el('pick').options[i].textContent=(i+1)+' / '+DATA.length+' · '+card.id+(error?' · check':filled?' · written':'');
  });
  const error=checkAnswer(DATA[index],answers[index]);
  el('feedback').innerHTML=error?notice(error):answers[index].trim()?notice('Measurements present. Check the meaning and links before sharing.',true):'';
  el('progress').textContent=n+' of '+DATA.length+' written'+(bad?' · '+bad+' need measurement changes':'')+(!authorPattern.test(alias())?' · Enter an alias':'')+(!confirmed()?' · Confirm both statements to download':'');
  el('save').disabled=!n||!!bad||!authorPattern.test(alias())||!confirmed();
}
function show(i){
  index=i;
  const card=DATA[i];
  el('pick').value=String(i);el('prev').disabled=i===0;el('next').disabled=i===DATA.length-1;
  el('drawing').innerHTML=drawing(card.shape);
  el('requirements').innerHTML=card.parts.map(p=>`<div class="field"><h3>${esc(p.name)}</h3><p>${esc(p.placement)}</p>${p.fields.map(f=>`<span class="chip">${esc(f.group)} · ${esc(f.label)} ${f.value} mm</span>`).join('')}</div>`).join('');
  el('answer').value=answers[i];refresh();
}
el('pick').innerHTML=DATA.map((_,i)=>'<option value="'+i+'"></option>').join('');
el('pick').onchange=e=>show(Number(e.target.value));
el('prev').onclick=()=>show(index-1);el('next').onclick=()=>show(index+1);
el('answer').oninput=e=>{answers[index]=e.target.value;el('human').checked=false;el('consent').checked=false;refresh()};
for(const id of ['alias','human','consent'])el(id).oninput=refresh;
el('save').onclick=()=>download('descriptions-'+alias()+'.jsonl',responseRows(alias(),confirmed()).map(r=>JSON.stringify(r)).join('\n')+'\n','application/x-ndjson');
show(0);
