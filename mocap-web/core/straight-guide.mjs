// A directed, collinear guide. All distances are in image-width units, time in ms.
const wrap=a=>Math.atan2(Math.sin(a),Math.cos(a));
const clamp=(x,a,b)=>Math.max(a,Math.min(b,x));
// Pure geometry admission shared by tracking and hand-selection evidence.
export function measureStraightLine(curve,w,h) {
 if(!Array.isArray(curve)||curve.length<3||!(w>0&&h>0))return {reason:'invalid'};
 const ratio=h/w;
    const p=curve.filter(p=>Array.isArray(p)&&p.length>=2&&p.slice(0,2).every(Number.isFinite)&&p[0]>=0&&p[0]<=1&&p[1]>=0&&p[1]<=1).map(p=>[p[0],p[1]*ratio]);
    if(p.length<3)return {reason:'invalid'};
    let cx=0,cy=0;for(const [x,y] of p){cx+=x/p.length;cy+=y/p.length;}
    let xx=0,xy=0,yy=0;for(const [x,y] of p){xx+=(x-cx)**2;xy+=(x-cx)*(y-cy);yy+=(y-cy)**2;}
    const anis=Math.hypot(xx-yy,2*xy)/Math.max(xx+yy,1e-9);
    if(anis<.30)return {reason:'ambiguous'};
    let angle=.5*Math.atan2(2*xy,xx-yy),ux=Math.cos(angle),uy=Math.sin(angle);
    const pr=p.map(([x,y])=>(x-cx)*ux+(y-cy)*uy).sort((a,b)=>a-b);
    const trim=p.length>=10?1:0,lo=pr[trim],hi=pr[p.length-1-trim],len=hi-lo;
    if(len<.035)return {reason:'short'};
    cx+=(lo+hi)*.5*ux;cy+=(lo+hi)*.5*uy;
 return {reason:'measured',p,cx,cy,angle,ux,uy,len,ratio};
}
export function createStraightGuide() {
  let state=null, measured=null, pending=null, time=-Infinity, aspect=0, reason='empty', diagnostics=null, directionVote=null;
  const reset=()=>{state=null;measured=null;pending=null;time=-Infinity;aspect=0;reason='empty';diagnostics=null;directionVote=null;};
  const points=(s,ratio)=>Array.from({length:12},(_,i)=>{const t=(i/11-.5)*s.len;return [s.cx+Math.cos(s.angle)*t,(s.cy+Math.sin(s.angle)*t)/ratio];});
  function update(curve,hand,w,h,now,arcTether=false) {
    reason='invalid';diagnostics=null;
    if(!Array.isArray(curve)||curve.length<3||!(w>0&&h>0)||!Number.isFinite(now)||now<=time)return null;
    const ratio=h/w;if(aspect&&Math.abs(aspect-ratio)>.001)reset();aspect=ratio;
    const fit=measureStraightLine(curve,w,h);
    if(fit.reason!=='measured'){reason=fit.reason;return null;}
    let {p,cx,cy,angle,ux,uy,len}=fit;
    const dt=measured?clamp((now-time)/1000,.001,.2):0;
    // Preserve directed rotation, including crossing +/-90deg. Compare to the last
    // measurement, NOT the deliberately smoothed output (which made fast motion lock out).
    const predicted=measured?measured.angle+measured.va*Math.min(dt,.08):angle;
    const validHand=hand&&Number.isFinite(hand.x)&&Number.isFinite(hand.y);
    const handAlong=validHand?(hand.x-cx)*ux+(hand.y*ratio-cy)*uy:0;
    const handNear=validHand?Math.min(Math.hypot(hand.x-cx+ux*len/2,hand.y*ratio-cy+uy*len/2),Math.hypot(hand.x-cx-ux*len/2,hand.y*ratio-cy-uy*len/2)):Infinity;
    const anchored=validHand&&handNear<.45&&Math.abs(handAlong)>len*.2;
    if(anchored){if(handAlong>0)angle+=Math.PI;}
    else if(measured&&now-time<900){if(Math.cos(angle-predicted)<0)angle+=Math.PI;}
    else if(validHand){if(handAlong>0)angle+=Math.PI;}
    else if((p[0][0]-cx)*ux+(p[0][1]-cy)*uy>0)angle+=Math.PI;
    // The wrist runs at a different cadence from the dragon image. Near a fast
    // crossing, one stale wrist can pick the far end of the same observed shape.
    // Keep axis continuity without rejecting that image; reverse identity only
    // after 100 ms of consistent hand evidence. A source/hand reset clears votes.
    if(anchored&&measured&&now-time<150&&Math.abs(wrap(angle-predicted))>Math.PI/2){
      const coherent=directionVote&&now-directionVote.at<150&&Math.abs(wrap(angle-directionVote.angle))<.65;
      directionVote={angle,at:now,since:coherent?directionVote.since:now};
      if(now-directionVote.since<100)angle+=Math.PI;
    }else directionVote=null;
    const next={cx,cy,len,angle};
    if(measured){
      const move=Math.hypot(cx-measured.cx,cy-measured.cy),turn=Math.abs(wrap(angle-measured.angle));
      const residual=Math.hypot(cx-measured.cx-measured.vx*Math.min(dt,.08),cy-measured.cy-measured.vy*Math.min(dt,.08));
      // A clipped frame must not make a return to the established length an outlier.
      // Only hand-anchored observations can use the slowly changing reference.
      const lengthReference=anchored?Math.max(measured.len,state.len):measured.len;
      const jump=len>lengthReference*2.8||len<measured.len*.28||(!anchored&&((move>Math.max(.16,dt*5)&&residual>.12)||turn>Math.max(1.15,dt*18)));
      const contested=jump||(!anchored&&pending&&Math.hypot(cx-pending.cx,cy-pending.cy)<.14);
      // Direct ordering of a fresh broad curve can rescue this outlier after
      // wrist contamination. Keep the normal axis direction and short-shape
      // rejection. No extra detection is emitted without current pixels.
      const arcRescue=!!(contested&&arcTether&&len>=measured.len*.28);
      diagnostics={anchored,move,turn,residual,ratio:len/measured.len,dt,jump,arcRescue};
      let reacquired=false;
      if(contested&&!arcRescue){
        const coherent=pending&&Math.hypot(cx-pending.cx,cy-pending.cy)<.14&&Math.abs(wrap(angle-pending.angle))<.65&&now-pending.at<300;
        pending={...next,at:now,count:coherent?pending.count+1:1};
        if(pending.count<3){reason='outlier';return null;}
        reacquired=true;pending=null;
      }else pending=null;
      const speed=move/dt,omega=turn/dt;
      // Fast genuine motion gets a short time constant; a nearly stationary dragon
      // retains stronger denoising. No unbounded prediction of the physics targets.
      const tau=clamp(.065/(1+speed*1.8+omega*.12),.012,.065),a=1-Math.exp(-dt/tau),al=1-Math.exp(-dt/.10);
      const dx=cx-state.cx,dy=cy-state.cy,d=Math.hypot(dx,dy),limit=Math.min(a,d>0?(reacquired?Math.min(dt,.06)*1.4:dt*5)/d:a);
      state.cx+=dx*limit;state.cy+=dy*limit;
      state.angle+=clamp(wrap(angle-state.angle)*a,-dt*18,dt*18);
      state.len+=clamp((len-state.len)*al,-dt*3,dt*3);
      const v=1-Math.exp(-dt/.06);
      next.vx=measured.vx+(clamp((cx-measured.cx)/dt,-5,5)-measured.vx)*v;
      next.vy=measured.vy+(clamp((cy-measured.cy)/dt,-5,5)-measured.vy)*v;
      next.va=measured.va+(clamp(wrap(angle-measured.angle)/dt,-18,18)-measured.va)*v;
    }else{state={...next};next.vx=next.vy=next.va=0;}
    measured=next;time=now;reason='measured';return points(state,ratio);
  }
  return {update,reset,get reason(){return reason;}, get diagnostics(){return diagnostics;}};
}
