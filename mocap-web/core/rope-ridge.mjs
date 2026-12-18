// A tether can bend and the wrist center is not its actual anchor. Score
// continuous thin ridges, not individual dark pixels on an assumed chord.
export function curvedRopeCue(img,hand,curve){
 const {width:w,height:h,data:d}=img;
 if(!d||!hand||curve?.length<3)return null;
 const aw=hand.x*w-.5, ah=hand.y*h-.5;
 const lum=(x,y)=>{const i=(y*w+x)*4;return (54*d[i]+183*d[i+1]+19*d[i+2])>>8};
 function branch([u,v]){
  const dx=u*w-.5-aw,dy=v*h-.5-ah,L=Math.hypot(dx,dy),nx=-dy/L,ny=dx/L;
  if(!(L>=.08*w&&L<=.49*w))return null;
  const n=Math.max(14,Math.min(34,Math.ceil(L*.7))), px=new Float32Array(n),py=new Float32Array(n);
  const half=Math.round(Math.max(8,w*.055)),stride=half*2+1,pitch=Math.max(2,w*.016);
  const memory=new Float32Array(n*stride);
  for(let j=0;j<n;j++){
   const s=.18+.63*j/(n-1); px[j]=aw+dx*s;py[j]=ah+dy*s;
   for(let q=-half;q<=half;q++){
    const cx=px[j]+nx*q,cy=py[j]+ny*q;
    if(cx<4||cy<4||cx>w-5||cy>h-5)continue;
    const read=(off)=>lum(Math.round(cx+off*nx),Math.round(cy+off*ny));
    const center=read(0),side=Math.min(read(-pitch),read(pitch));
    const c=side-center;
    memory[j*stride+q+half]=c>=8?Math.min(1,(c-7)/29):0;
   }
  }
  let best={score:0,visible:0,span:0};
  const k=w/192;
  for(const start of [-9,-6,-3,0,3,6,9])for(const end of [-5,-2,0,2,5])for(const bow of [-8,-5,-2,0,2,5,8]){
   let run=0,maxRun=0,score=0,visible=0,covered=[0,0,0];
   for(let j=0;j<n;j++){
    const s=.18+.63*j/(n-1),q=Math.round(k*((1-s)*start+s*end+4*s*(1-s)*bow));
    const v=Math.abs(q)<=half?memory[j*stride+q+half]:0;
    score+=v;
    if(v>=.22){visible++;run++;maxRun=Math.max(run,maxRun);covered[Math.min(2,Math.floor(j*3/n))]++;}
    else run=0;
   }
   const span=Math.min(...covered)/(n/3);
   const z=.7*score/n+.19*span+.11*maxRun/n;
   if(z>best.score)best={score:z,visible:visible/n,span,run:maxRun/n,length:L};
  }
  return best;
 }
 const ends=[branch(curve[0]),branch(curve.at(-1))];
 if(ends.some(x=>!x))return {ends,choice:null};
 const a=+(ends[1].score>ends[0].score),b=1-a;
 const p=ends[a],q=ends[b];
 return {ends,choice:p.score>=.26&&p.score-q.score>=.13&&p.span>=.22&&p.visible>=.47?a:null};
}
// Current-frame evidence for a thin red cord. A dark ceiling edge is
// not enough: the center must be redder than both immediately adjacent sides.
export function redCordCue(img,hand,ends) {
 const {width:w,height:h,data:d}=img;
 if(!d||!hand||ends?.length!==2||w<32||h<32)return null;
 const ax=hand.x*w-.5,ay=hand.y*h-.5;
 function branch([u,v]){
  const dx=u*w-.5-ax,dy=v*h-.5-ay,len=Math.hypot(dx,dy);
  if(!(len>=.075*w&&len<=.52*w))return null;
  const nx=-dy/len,ny=dx/len,half=Math.max(6,Math.round(w*.075)),pitch=Math.max(2,w*.014);
  const stride=1+2*half,n=Math.max(16,Math.min(33,Math.ceil(len*.64))),mem=new Float32Array(n*stride);
  const loc=(x,y)=>(Math.round(x)+Math.round(y)*w)*4;
  const lum=i=>(54*d[i]+183*d[i+1]+19*d[i+2])/256;
  const red=i=>((1.2*d[i]-.9*d[i+1]-.3*d[i+2]))/Math.max(38,lum(i));
  for(let j=0;j<n;j++){
   const s=.17+.72*j/(n-1),x=ax+dx*s,y=ay+dy*s;
   for(let k=-half;k<=half;k++){
    const a=x+k*nx,b=y+k*ny;
    if(a<pitch+1||b<pitch+1||a>=w-pitch-1||b>=h-pitch-1)continue;
    const m=loc(a,b),ls=loc(a-pitch*nx,b-pitch*ny),rs=loc(a+pitch*nx,b+pitch*ny);
    const contrast=Math.min(lum(ls),lum(rs))-lum(m),chroma=red(m)-Math.max(red(ls),red(rs));
    if(contrast>=3&&red(m)>=.11&&chroma>=.035)
      mem[j*stride+k+half]=Math.min(1,(contrast+6)/35)*Math.min(1,(chroma-.025)/.16);
   }
  }
  const widthFactor=w/192;
  let best={score:0,visible:0,early:0,middle:0,late:0,run:0,contrast:0};
  for(const from of [-10,-7,-4,-1,2,5,8,11])for(const to of [-7,-4,-2,0,2,4,7])for(const bow of [-10,-6,-3,0,3,6,10]){
   let run=0,long=0,sum=0,visible=0;const passed=[0,0,0],count=[0,0,0];
   for(let j=0;j<n;j++){
    const s=.17+.72*j/(n-1),k=Math.round(widthFactor*((1-s)*from+s*to+4*s*(1-s)*bow));
    const z=Math.min(2,Math.floor(j*3/n)),p=Math.abs(k)<=half?mem[j*stride+k+half]:0;
    count[z]++;sum+=p;
    if(p>=.17){run++;long=Math.max(run,long);passed[z]++;visible++;}else run=0;
   }
   const [early,middle,late]=passed.map((v,i)=>v/count[i]);const span=Math.min(early,middle,late);
   const score=.64*sum/n+.20*span+.10*long/n+.06*late;
   if(score>best.score)best={score,visible:visible/n,early,middle,late,run:long/n,contrast:sum/n};
  }
  return best;
 }
 const a=branch(ends[0]),b=branch(ends[1]);return [a,b];
}
