function select(item){
 row=item;
 [...$('parts').children].forEach((b,i)=>b.setAttribute('aria-pressed',examples[i]===row));
 $('height').value=50;refresh();reset();
}
for(const item of examples){const b=document.createElement('button');b.textContent=item.name;b.onclick=()=>select(item);$('parts').append(b)}
for(let i=0;i<3;i++){
 const c=$('c'+i);let start;
 c.onpointerdown=e=>{if(!cut){c.setPointerCapture(e.pointerId);start=[e.clientX,e.clientY,+$('yaw').value,+$('tilt').value]}};
 c.onpointermove=e=>{if(!cut&&c.hasPointerCapture(e.pointerId))view(start[2]-(e.clientX-start[0])*.55,start[3]+(e.clientY-start[1])*.55)};
}
$('mode').onchange=refresh;
$('solid').onclick=()=>display(false);$('slice').onclick=()=>display(true);
$('front').onclick=()=>view(0,0);$('top').onclick=()=>view(0,90);$('reset').onclick=reset;
$('yaw').oninput=$('tilt').oninput=$('height').oninput=draw;
select(examples[0]);display(false);
