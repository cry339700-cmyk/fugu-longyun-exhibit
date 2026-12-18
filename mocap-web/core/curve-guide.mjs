// Curved guide: keep the proven position/orientation admission filter, but
// retain a denoised ordered centerline in image space instead of a rigid line.
import {createStraightGuide, measureStraightLine} from './straight-guide.mjs';
const clamp=(v,a,b)=>Math.max(a,Math.min(b,v));
const N=12;
function resample(p){
 const lengths=[0];for(let i=1;i<p.length;i++)lengths.push(lengths[i-1]+Math.hypot(p[i][0]-p[i-1][0],p[i][1]-p[i-1][1]));
 const total=lengths.at(-1);if(total<1e-6)return null;
 let j=1;return Array.from({length:N},(_,i)=>{const d=total*i/(N-1);while(j<p.length-1&&lengths[j]<d)j++;
 const a=(d-lengths[j-1])/Math.max(1e-9,lengths[j]-lengths[j-1]);return p[j-1].map((v,k)=>v+(p[j][k]-v)*a);});
}
export function createCurveGuide(){
 const axis=createStraightGuide();let shape=null,last=-Infinity,aspect=0,lastHand=null,observedHead=null,observedCurve=null;
 const reset=()=>{axis.reset();shape=null;last=-Infinity;aspect=0;lastHand=null;observedHead=null;observedCurve=null;};
 function update(curve,hand,w,h,now,marker=null,headHint=null,arcTether=false,keepOrder=false){
  if(w>0&&h>0&&aspect&&Math.abs(h/w-aspect)>.001)reset();
  const line=axis.update(curve,hand,w,h,now,arcTether);if(!line)return null;
  const fit=measureStraightLine(curve,w,h);if(fit.reason!=='measured')return null;
  const ratio=h/w;aspect=ratio;
  const start=[line[0][0],line[0][1]*ratio],end=[line.at(-1)[0],line.at(-1)[1]*ratio];
  const length=Math.hypot(end[0]-start[0],end[1]-start[1]);
  const ux=(end[0]-start[0])/length,uy=(end[1]-start[1])/length;
  // Endpoint identity follows a continuous wrist (or the last head), not a PCA axis. A
  // ribbon can swing from one side of a stationary hand to the other: its
  // principal axis flips by 180 degrees, but its head has not changed identity.
  let raw=fit.p.map(p=>p.slice());
  const currentHand=hand&&Number.isFinite(hand.x)&&Number.isFinite(hand.y)?[hand.x,hand.y*ratio]:null;
  const handContinuous=currentHand&&(!lastHand||now-last>300||Math.hypot(currentHand[0]-lastHand[0],currentHand[1]-lastHand[1])<Math.max(.12,(now-last)/1000*5));
  const markerPoint=marker&&marker.source==='blue-white-current-pixels'&&marker.now===now&&marker.count>=2&&Number.isFinite(marker.point?.x)&&Number.isFinite(marker.point?.y)?[marker.point.x,marker.point.y*ratio]:null;
  const hint=headHint?.source==='red-current-marker-continuity'&&headHint.now===now&&Number.isFinite(headHint.point?.x)&&Number.isFinite(headHint.point?.y)?[headHint.point.x,headHint.point.y*ratio]:null;
  const reference=markerPoint || hint || (handContinuous?currentHand:shape&&now-last<300?shape[0]:null);
  lastHand=currentHand;
  if(keepOrder){}           // 第六轮:识别已经定好了哪头是龙头(整条龙身),不再按离手远近翻
  else if(reference){
   const distance=p=>Math.hypot(p[0]-reference[0],p[1]-reference[1]);
   if(distance(raw.at(-1))+1e-6<distance(raw[0]))raw.reverse();
  }else if((raw.at(-1)[0]-raw[0][0])*ux+(raw.at(-1)[1]-raw[0][1])*uy<0)raw.reverse();
  let q=resample(raw);if(!q)return null;
  observedHead=[q[0][0],q[0][1]/ratio];
  // Two local binomial passes remove the geodesic-bin zigzags without flattening
  // broad arcs or S bends. Convex averages cannot overshoot the observed path.
  for(let pass=0;pass<2;pass++)q=q.map((p,i)=>i===0||i===N-1?p:p.map((v,k)=>(q[i-1][k]+2*v+q[i+1][k])/4));
  observedCurve=q.map(([x,y])=>[x,y/ratio]); // current pixels, no temporal filter
  // Smooth ordered points in image coordinates. A PCA-local shape combined
  // with a separately smoothed axis rotates old bends into new observations;
  // when that axis reverses it can move the head without any image motion.
  // This filter preserves the measured arc, with no synthetic axis rotation.
  const dt=clamp((now-last)/1000,.001,.1);
  if(!shape||now-last>900)shape=q;
  else {
   const change=Math.max(...q.map((p,i)=>Math.hypot(p[0]-shape[i][0],p[1]-shape[i][1])));
   const tau=clamp(.05/(1+change/dt),.010,.05),a=1-Math.exp(-dt/tau);
   shape=shape.map((p,i)=>{const dx=q[i][0]-p[0],dy=q[i][1]-p[1];
    const k=Math.min(a,5*dt/Math.max(1e-9,Math.hypot(dx,dy)));return [p[0]+dx*k,p[1]+dy*k];});
  }
  last=now;return shape.map(([x,y])=>[x,y/ratio]);
 }
 return {update,reset,get observedHead(){return observedHead;},get observedCurve(){return observedCurve;},get reason(){return axis.reason;},get diagnostics(){return axis.diagnostics;}};
}
