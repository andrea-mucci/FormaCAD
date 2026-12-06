$('protected').textContent=!d?'Unavailable':!row.protected?'No stable probes':d.matched+' of '+row.protected+' checks passed';
if(d)$('ranking').textContent+=d.eligible?' · eligible':' · excluded';
if(row.parents)$('note').textContent+=' The model sampled eight smaller cells in each of '+row.parents.toLocaleString()+' selected grid cells.';
const byVolume=row[row.overlap_only];
if(byVolume && row.overlap_only!==row.selected)$('note').textContent+=' Predicted volume overlap alone favoured '+byVolume.label.toLowerCase()+'.';
if(row.meshing==='absolute')$('note').textContent+=' The refined loft passed after remeshing the same STEP faces at 0.01 mm deflection. Select it in the right panel to inspect it.';
else if(!row.curved)$('note').textContent+=' The refined loft was unavailable for this example.';
