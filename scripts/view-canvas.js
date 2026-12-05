const colors=[[91,133,152],[210,133,62],[29,154,132]];
let row,parts,center,scale,low,high,cut=false,frame;
function raster(ctx,m,color){
 const w=640,h=510,im=ctx.createImageData(w,h),depth=new Float32Array(w*h).fill(-Infinity);
 const a=+$('yaw').value*Math.PI/180,e=+$('tilt').value*Math.PI/180,c=Math.cos(a),s=Math.sin(a),u=Math.cos(e),v=Math.sin(e);
 const p=m.vertices.map(q=>{
   const x=(q[0]-center[0])*scale,y=(q[1]-center[1])*scale,z=(q[2]-center[2])*scale,d=s*x-c*y;
   return [w/2+c*x+s*y,h/2-u*z+v*d,u*d+v*z];
 });
 for(let k=0;k<m.faces.length;k+=3){
   const A=p[m.faces[k]],B=p[m.faces[k+1]],C=p[m.faces[k+2]];
   const x=B[0]-A[0],y=B[1]-A[1],z=B[2]-A[2],X=C[0]-A[0],Y=C[1]-A[1],Z=C[2]-A[2];
   const nx=y*Z-z*Y,ny=z*X-x*Z,nz=x*Y-y*X;
   if(nz>=-1e-10)continue;
   const light=.37+.82*Math.max(0,(.39*nx+.72*ny-.57*nz)/Math.hypot(nx,ny,nz)),rgb=color.map(t=>light*t+10);
   const l=Math.max(0,Math.floor(Math.min(A[0],B[0],C[0]))),r=Math.min(w-1,Math.ceil(Math.max(A[0],B[0],C[0])));
   const top=Math.max(0,Math.floor(Math.min(A[1],B[1],C[1]))),bottom=Math.min(h-1,Math.ceil(Math.max(A[1],B[1],C[1])));
   for(let j=top;j<=bottom;j++)for(let i=l;i<=r;i++){
     const dx=i+.5-A[0],dy=j+.5-A[1],b=(dx*Y-dy*X)/nz,d=(x*dy-y*dx)/nz;
     if(b<0||d<0||b+d>1)continue;
     const q=j*w+i,t=A[2]+b*z+d*Z;
     if(t<=depth[q])continue;
     depth[q]=t;im.data[4*q]=rgb[0];im.data[4*q+1]=rgb[1];im.data[4*q+2]=rgb[2];im.data[4*q+3]=255;
   }
 }
 ctx.putImageData(im,0,0);
}
function section(ctx,m,color,z){
 // Count horizontal ray crossings directly. Half-open intervals avoid duplicate vertex hits.
 const rows=Array.from({length:510},()=>[]);
 for(let k=0;k<m.faces.length;k+=3){
   const hits=[];
   for(let i=0;i<3;i++){
     const a=m.vertices[m.faces[k+i]],b=m.vertices[m.faces[k+(i+1)%3]];
     if((a[2]>z)===(b[2]>z))continue;
     const t=(z-a[2])/(b[2]-a[2]);
     hits.push([320+(a[0]+t*(b[0]-a[0])-center[0])*scale,255-(a[1]+t*(b[1]-a[1])-center[1])*scale]);
   }
   if(hits.length!==2)continue;
   const [a,b]=hits.sort((x,y)=>x[1]-y[1]);
   for(let j=Math.max(0,Math.ceil(a[1]-.5));j<510&&j+.5<b[1];j++)
     rows[j].push(a[0]+(b[0]-a[0])*(j+.5-a[1])/(b[1]-a[1]));
 }
 ctx.fillStyle='rgb('+color.join(',')+')';
 rows.forEach((xs,j)=>{xs.sort((a,b)=>a-b);for(let i=1;i<xs.length;i+=2)ctx.fillRect(xs[i-1],j,xs[i]-xs[i-1],1)});
}
function draw(){
 cancelAnimationFrame(frame);frame=requestAnimationFrame(()=>{
   const z=low+(high-low)*(+$('height').value/100+1e-7);
   $('level').textContent=z.toFixed(2)+' mm · looking down from above';
   parts.forEach((m,i)=>{
     const ctx=$('c'+i).getContext('2d');ctx.clearRect(0,0,640,510);
     if(m)cut?section(ctx,m,colors[i],z):raster(ctx,m,colors[i]);
   });
 });
}
function view(y,t){$('yaw').value=((y+540)%360+360)%360-180;$('tilt').value=Math.max(-90,Math.min(90,t));draw()}
function reset(){view(23,row.key==='holder'||row.key==='cup'?52:18)}
function display(value){
 cut=value;$('solid').setAttribute('aria-pressed',!cut);$('slice').setAttribute('aria-pressed',cut);
 $('rotate').hidden=cut;$('cut').hidden=!cut;draw();
}
