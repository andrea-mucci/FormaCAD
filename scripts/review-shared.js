const el=id=>document.getElementById(id);
const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const notice=(text,good=false)=>'<div class="'+(good?'good':'notice')+'">'+esc(text)+'</div>';
function download(name,text,type){
  const a=document.createElement('a'),url=URL.createObjectURL(new Blob([text],{type}));
  a.href=url;a.download=name;document.body.appendChild(a);a.click();a.remove();
  setTimeout(()=>URL.revokeObjectURL(url),30000);
}
function drawing(shape){
  // Top and front projections share the same scale. Hidden cuts appear dashed in front view.
  const {w,d,h,disk,features}=shape;
  const top=Math.max(0,...features.filter(f=>f.kind==='raised').map(f=>f.z));
  const s=Math.min(380/w,320/(d+h+top)),cx=250,cy=64+d*s/2;
  const x=cx-w*s/2,y=64,bottom=y+d*s+74+(top+h)*s,front=bottom-h*s;
  const colors={raised:'#36a38d',through:'#fff',blind:'#ffbc72'};
  const labels={raised:'Raised',through:'Through',blind:'Blind cut'};
  const line=(x1,y1,x2,y2,extra='')=>`<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" ${extra}/>`;
  const text=(x,y,t,anchor='middle')=>`<text x="${x}" y="${y}" text-anchor="${anchor}" stroke="none" fill="#183b51">${esc(t)}</text>`;
  const rect=(x,y,w,h,fill,extra='')=>`<rect x="${x}" y="${y}" width="${w}" height="${h}" fill="${fill}" ${extra}/>`;
  const circle=(x,y,r,fill)=>`<circle cx="${x}" cy="${y}" r="${r}" fill="${fill}"/>`;
  const body='#c2d9e4';
  let g=text(15,22,'TOP','start')+text(cx,42,(disk?'Ø ':'')+w+' mm')+
    line(x,52,x+w*s,52)+line(x,47,x,57)+line(x+w*s,47,x+w*s,57)+
    (disk?circle(cx,cy,w*s/2,body):rect(x,y,w*s,d*s,body))+
    line(cx,y-2,cx,y+d*s+4,'stroke="#819aaa" stroke-dasharray="6 5"')+
    line(x-4,cy,x+w*s+4,cy,'stroke="#819aaa" stroke-dasharray="6 5"')+
    text(481,cy+5,'+X','end')+text(cx+8,y+16,'+Y','start')+
    text(cx,y+d*s+23,'Y span '+d+' mm')+
    text(15,y+d*s+49,'FRONT','start')+rect(x,front,w*s,h*s,body);
  for(const f of features){
    const X=cx+f.x*s,Y=cy-f.y*s,r=f.size*s/2,fill=colors[f.kind];
    const tip=labels[f.kind]+' · X '+f.x+' mm · Y '+f.y+' mm · '+(f.square?'side ':'diameter ')+f.size+' mm · '+(f.kind==='raised'?'height ':'depth ')+f.z+' mm';
    g+='<g><title>'+esc(tip)+'</title>'+(f.square?rect(X-r,Y-r,2*r,2*r,fill):circle(X,Y,r,fill))+'</g>';
  }
  // Identical projections of front and rear features coincide.
  for(const f of features){
    const X=cx+f.x*s,r=f.size*s/2;
    if(f.kind==='raised')g+=rect(X-r,front-f.z*s,2*r,f.z*s,colors.raised);
    else g+=rect(X-r,front,2*r,f.z*s,'none','stroke-dasharray="4 3" stroke-width="1.1"');
  }
  g+=text(cx,bottom+24,'Base thickness '+h+' mm'+(top?'   ·   Total '+Number((h+top).toPrecision(12))+' mm':''));
  const legend=Object.keys(colors).filter(k=>features.some(f=>f.kind===k)).map(k=>`<span style="--dot:${colors[k]}">${labels[k]}</span>`).join('');
  return `<figure><svg viewBox="0 0 500 ${bottom+38}" role="img" aria-label="Top and front projections, with positive Y upwards in the top view"><g font-family="system-ui,sans-serif" font-size="14" stroke="#31546c" stroke-width="1.5">${g}</g></svg><div class="legend">${legend}</div><figcaption class="muted">Dashed front outlines show hidden cuts. Features can overlap in projection. Hover over a feature in the top view for its coordinates.</figcaption></figure>`;
}
