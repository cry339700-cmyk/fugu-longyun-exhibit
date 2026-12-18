// Numeric A/B diagnostics, not part of the pose/dragon control loop.
// All image/world points are short-lived memory only. Public output contains
// durations, angle, normalized gaps and counts, never positions or pixels.
const hypot=Math.hypot,finite=Number.isFinite;
const vector=(a,b)=>[b.x-a.x,b.y-a.y];
const dot=(a,b)=>a[0]*b[0]+a[1]*b[1];
const length=a=>hypot(a[0],a[1]);
const m=(n)=>finite(n)?Math.round(n):null;
export function createReversalAudit(report=()=>{}){
 let vision=[],render=[],pending=[],lastInput=-Infinity,lastRender=-Infinity,lastEvent=-Infinity,lastGood=null,missing=0,generation=null;
 function reset(){
  vision=[];render=[];pending=[];lastInput=lastRender=lastEvent=-Infinity;lastGood=null;missing=0;generation=null;
 }
 function cameraMatch(a,b){
  return Math.abs(a.a-b.a)<.12*Math.max(Math.abs(a.a),1e-4)&&
    Math.abs(a.c-b.c)<.12*Math.max(Math.abs(a.c),1e-4)&&a.a*b.a>0&&a.c*b.c>0&&
    Math.abs(a.b-b.b)<.075&&Math.abs(a.d-b.d)<.075;
 }
 function findTurn(q){
  if(q.length!==5)return null;
  const [a,b,c,d,e]=q,ratio=c.ratio;
  if(!q.every(x=>Math.abs(x.ratio-ratio)<.002&&cameraMatch(x.cam,c.cam)))return null;
  const times=q.slice(1).map((x,i)=>x.t-q[i].t);
  if(times.some(t=>t<12||t>68)||e.t-a.t>215)return null;
  const h=vector(a,c),k=vector(c,e),normH=length(h),normK=length(k);
  const v1=normH/(c.t-a.t)*1000,v2=normK/(e.t-c.t)*1000;
  if(Math.min(normH,normK)<.045||Math.min(v1,v2)<.67||Math.max(v1,v2)>5.5)return null;
  const cos=dot(h,k)/(normH*normK);
  if(cos>-.70)return null;
  // Two real observations in each direction; a one-frame outlier or a
  // wholesale endpoint swap-and-back is not a verified reversal pattern.
  const coherent=(p,q,v,N)=>dot(vector(p,q),v)/N>=.009&&length(vector(p,q))<=.20;
  if(!coherent(a,b,h,normH)||!coherent(b,c,h,normH)||!coherent(c,d,k,normK)||!coherent(d,e,k,normK))return null;
  return {t:c.t,ratio,angle:Math.acos(Math.max(-1,Math.min(1,cos)))*180/Math.PI,
    u:[h[0]/normH,h[1]/normH],v1,v2,cam:c.cam,visionEnd:e.t,wrist:c.wrist,wristChanged:q.some(v=>v.wrist!==c.wrist)};
 }
 function image({t,raw,cam,w,h,context='default',wrist='unknown'}){
  if(!finite(t))return;
  if(context!==generation){reset();generation=context;}
  if(t<=lastInput)return;lastInput=t;
  if(!raw||!cam||raw.length<2||!raw.every(finite)||!(w>0&&h>0)||
    ![cam.a,cam.b,cam.c,cam.d].every(finite)||Math.min(Math.abs(cam.a),Math.abs(cam.c))<.04){
    if(lastGood&&t-lastGood.t<800)missing++;
    vision=[];return;
  }
  const x=raw[0],y=raw[1]*h/w,v={t,x,y,ratio:h/w,wrist,cam:{a:cam.a,b:cam.b,c:cam.c,d:cam.d}};
  if(lastGood&&missing&&t-lastGood.t<=480&&t-lastGood.t>=45) {
    const delta=hypot(x-lastGood.x,y-lastGood.y),s=delta/(t-lastGood.t)*1000;
    // Counts are explicit visual dropouts between detections, not inferred
    // reversals nor a claim that the physical dragon remained in view.
    if(delta>=.030&&s>=.36&&s<=5.5)
      report({kind:'moving-gap',at:m(t),gapMs:m(t-lastGood.t),missing,bridgeSpeedWidthPerSec:Math.round(s*100)/100});
  }
  missing=0;lastGood=v;vision.push(v);if(vision.length>5)vision.shift();
  const turn=findTurn(vision);
  if(!turn||turn.t-lastEvent<160)return;lastEvent=turn.t;
  pending.push(turn);
 }
 function applied({t,p,headAxisDeg=0}){
  if(!finite(t)||t<=lastRender)return;
  lastRender=t;
  if(p&&p.every(finite))render.push({t,x:p[0],y:p[1],angle:headAxisDeg});
  else render.push({t});
  while(render.length&&t-render[0].t>650)render.shift();
  while(pending.length&&t-pending[0].t>=280)finish(pending.shift());
 }
 function finish(e){
  let trace=render.filter(r=>r.t>=e.t-125&&r.t<=e.t+275);
  const sampleCount=trace.length, missingTrace=trace.some(r=>r.x==null);
  const span=trace.at(-1)?.t-trace[0]?.t;
  const usable=!missingTrace&&sampleCount>=10&&span>=248;
  let onset=null,big=0,step=0,lastPositive=null,retreat=0,start=null,last=null,armed=false;
  if(usable)for(const line of trace){
    const xy=(e.cam.a*line.x+e.cam.b)*e.u[0]+(e.cam.c*line.y+e.cam.d)*e.ratio*e.u[1];
    const p={t:line.t,x:xy};
    if(finite(line.angle)&&line.t>=e.t-24)big=Math.max(big,line.angle);
    if(last&&line.t>=e.t-24){
      const dt=line.t-last.t;
      if(dt>=7&&dt<=40)step=Math.max(step,Math.abs(p.x-last.x));
    }
    if(last){
      const dt=p.t-last.t,dx=p.x-last.x;
      if(dt>=7&&dt<=47){
        if(dx>.004){armed=true;lastPositive=p.t;retreat=0;start=null;}
        else if(armed&&dx<-.003&&p.t>=e.t-45){
          start??=last.t;
          retreat-=dx;
          if(onset===null&&retreat>=.021&&p.t-start>=20&&p.t-lastPositive<=205)onset=start;
        }else if(dx>=-.003&&dx<=.004&&start!==null&&p.t-start>72){retreat=0;start=null;}
      } else {armed=false;retreat=0;start=null;}
    }
    last=p;
  }
  report({kind:'measured-reversal',at:m(e.t),angleDeg:m(e.angle),inWidthPerSec:Math.round(e.v1*100)/100,
    outWidthPerSec:Math.round(e.v2*100)/100,proofMs:m(e.visionEnd-e.t),wrist:e.wrist,wristChanged:e.wristChanged,
    modelSamples:sampleCount,modelEvaluation:!usable?'insufficient-output':onset===null?'response-not-seen':'response-seen',
    responseLagMs:onset===null?null:m(onset-e.t),peakHeadAxisDeg:usable?m(big):null,
    peakAlongSwingStepPermille:usable?m(step*1000):null});
 }
 return {image,applied,reset};
}
