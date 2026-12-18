const clamp=(x,a,b)=>Math.max(a,Math.min(b,x));
const dot=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
const cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
const norm=a=>Math.hypot(...a);
const unit=a=>{const n=norm(a);return n>1e-10?a.map(x=>x/n):null;};
const alpha=(cut,dt)=>1/(1+1/(2*Math.PI*cut*dt));
const between=(a,b)=>{
 const c=cross(a,b),s=norm(c),d=clamp(dot(a,b),-1,1);
 if(s>1e-9)return {axis:c.map(x=>x/s),angle:Math.atan2(s,d)};
 if(d>=0)return {axis:[0,0,1],angle:0};
 const fallback=unit(cross(a,Math.abs(a[0])<.8?[1,0,0]:[0,1,0]));
 return {axis:fallback,angle:Math.PI};
};
const rotate=(u,a,theta)=>{
 const c=Math.cos(theta),s=Math.sin(theta),axu=cross(a,u),d=dot(a,u)*(1-c);
 return u.map((x,i)=>x*c+axu[i]*s+a[i]*d);
};
const defs=[[11,13,[15,17,19,21]],[13,15,[17,19,21]],[12,14,[16,18,20,22]],[14,16,[18,20,22]]];
// Experimental: filter unit bone directions on S2; predict their rotations.
// Does not change capture timestamps or add output-frame buffering.
export class ArmDirectionFilter {
 // capFree:另一只(不握龙的)手臂也按握龙手的上限外推(最多 25 ms)。原来最多 120 ms,外推量跟着识别结果新旧忽大忽小,手一跳一跳;离线重放里收紧后没测出变慢
 // tune(core 的 HANFU_ARM_TUNE,null = 原来的常数):mc / beta 握龙手臂截止频率、cmc / cbeta 另一只(calm)、dc 速度估计的截止频率、
 // cap / capG、fcap / fcapG 两只手臂的外推上限(秒 / 识别间隔的倍数)
 constructor(){this.capFree=false;this.calmFree=false;this.heldSide=null;this.tune=null;this.reset();}
 reset(){this.states=defs.map(()=>null);}
 update(p,vis,t){
  for(let k=0;k<defs.length;k++){
   const [a,b]=defs[k],d=[0,1,2].map(j=>p[b*3+j]-p[a*3+j]),len=norm(d),raw=unit(d);
   if(!raw||!Number.isFinite(t)||!raw.every(Number.isFinite))continue;
   const old=this.states[k],dt=old?t-old.t:0;
   if(!old||dt<=0||dt>.5){this.states[k]={u:raw,raw,t,gap:1/30,axis:[0,0,1],omega:0,deriv:0,held:false,allow:false,heldFor:0,lastDt:1/30,omegaV:[0,0,0],accV:[0,0,0],accTrust:0,len};continue;}
   old.gap+=(dt-old.gap)*.2;
   if(Math.min(vis[a]??1,vis[b]??1)<.35){
    old.heldFor+=dt;old.omega*=.5;old.omegaV=old.omegaV.map(x=>x*.5);old.accV.fill(0);old.accTrust=0;old.t=t;old.held=true;old.allow=false;
    if(old.heldFor>=.5){const e=between(old.u,raw);old.u=unit(rotate(old.u,e.axis,e.angle*alpha(.8,dt)));old.raw=raw;}
    continue;
   }
   old.heldFor=0;
   const observed=between(old.raw,raw),error=between(old.u,raw);
   const rawSpeed=observed.angle*len/dt;
   const T=this.tune;
   old.deriv+=(rawSpeed-old.deriv)*alpha(T?T.dc:4,dt);
   // calmFree:不握龙那只手臂的方向平滑加重(它不牵动龙;识别里这只手臂的肘 / 腕点跳得厉害,前臂一帧甩 30° 以上)
   const calm=this.calmFree&&this.heldSide&&(k<2?'L':'R')!==this.heldSide;
   const amount=calm?alpha(T?T.cmc+T.cbeta*Math.abs(old.deriv):0.6+1.5*Math.abs(old.deriv),dt):alpha(T?T.mc+T.beta*Math.abs(old.deriv):1.4+10*Math.abs(old.deriv),dt);
   const next=rotate(old.u,error.axis,error.angle*amount),step=between(old.u,next);
   const omega=step.axis.map(x=>x*step.angle/dt);
   const acceleration=omega.map((x,j)=>(x-old.omegaV[j])/((dt+old.lastDt)*.5));
   const nextA=norm(acceleration),previousA=norm(old.accV);
   // Differentiation magnifies landmark jitter. Only extrapolate acceleration
   // when two adjacent estimates agree in direction and comparable magnitude.
   old.accTrust=nextA>1e-8&&previousA>1e-8?Math.max(0,dot(acceleration,old.accV)/(nextA*previousA))*Math.min(nextA,previousA)/Math.max(nextA,previousA):0;
   old.accV=acceleration;old.lastDt=dt;
   old.omegaV=omega;old.u=unit(next);old.raw=raw;old.axis=step.axis;old.omega=step.angle/dt;
   old.allow=!old.held&&observed.angle<Math.PI/2;old.held=false;old.len=len;old.t=t;
  }
 }
 apply(filtered,out,t,now=t-.02,heldSide=null){
  this.heldSide=heldSide;
  if(!Number.isFinite(t)||!Number.isFinite(now))return out;
  for(let k=0;k<defs.length;k++){
   const state=this.states[k];if(!state)continue;
   const [parent,child,rest]=defs[k],a=parent*3,b=child*3;
   const len=Math.hypot(filtered[b]-filtered[a],filtered[b+1]-filtered[a+1],filtered[b+2]-filtered[a+2]);
   if(!Number.isFinite(len)||len<1e-5)continue;
   const rate=clamp((.066-state.gap)/.033,0,1);
   // Spherical extrapolation needs a fresh pair. Preserve the legacy path
   // exactly at low capture rates or beyond two observed sample intervals.
   const age=Math.max(0,now-state.t),start=Math.min(state.gap+.020,1.5*state.gap),end=2*state.gap;
   const confidence=clamp((end-age)/Math.max(end-start,1e-6),0,1);
   const weight=state.held?0:(rate*rate*(3-2*rate))*(confidence*confidence*(3-2*confidence));
   if(weight<1e-9)continue;
   const v=state.omega*state.len,speed=clamp((v-.2)/.4,0,1);
   const selected=heldSide===(k<2?'L':'R');
   const T=this.tune,ahead=clamp(t-state.t,0,T?(selected?Math.min(T.cap,state.gap*T.capG):this.capFree?Math.min(T.fcap,state.gap*T.fcapG):.12):selected||this.capFree?Math.min(.025,state.gap*.5):.12)*rate*speed*speed*(3-2*speed);
   // More than a quarter-turn ahead is not identifiable from one direction pair.
   const accRate=selected?0:clamp((.042-state.gap)/.008,0,1);
   let turnV=state.omegaV.map(x=>x*ahead);
   let accel=state.accV.map(x=>x*.5*ahead*(ahead+state.lastDt)*accRate*state.accTrust);
   const axial=dot(accel,state.u);accel=accel.map((x,j)=>x-state.u[j]*axial);
   const accLen=norm(accel),limit=.6*norm(turnV)+.004/Math.max(state.len,.05);
   if(accLen>limit)accel=accel.map(x=>x*limit/accLen);
   turnV=turnV.map((x,j)=>x+accel[j]);
   const turnLen=norm(turnV),theta=state.allow?Math.min(Math.PI/2,turnLen):0;
   const axis=turnLen>1e-10?turnV.map(x=>x/turnLen):state.axis;
   const u=rotate(state.u,axis,theta),legacy=[0,1,2].map(j=>out[b+j]-out[a+j]),legacyLen=norm(legacy),legacyU=unit(legacy);
   const turn=legacyU?between(legacyU,u):null;
   const mixed=turn?rotate(legacyU,turn.axis,turn.angle*weight):u;
   const radius=legacyLen*(1-weight)+len*weight;
   const delta=[0,1,2].map(j=>out[a+j]+mixed[j]*radius-out[b+j]);
   for(const i of [child,...rest])for(let j=0;j<3;j++)out[i*3+j]+=delta[j];
  }
  return out;
 }
}

// Preserve torso orientation and limb lengths while a single strong 2D arm
// remains visible. 3D depth is carried from the last real pose, not estimated
// from a flipped torso or projected to self-adjust camera calibration.
export function refineObservedArm(world,image,a,c,isRight,mirror,amount=.60) {
  if(!image||!Number.isFinite(a+c)||Math.abs(a)<.14||Math.abs(c)<.08||!(amount>0&&amount<=1))return false;
  const i0=isRight?12:11, i1=i0+2,i2=i0+4, j0=mirror?(isRight?11:12):i0;
  const obs=[image[j0],image[j0+2],image[j0+4]];
  if(obs.some((p,i)=>!p||!Number.isFinite(p[0]+p[1])||!(p[3]>[.61,.59,.62][i])||p[0]<.018||p[0]>.982||p[1]<.018||p[1]>.982))return false;
  // Keep a clear shoulder–elbow–wrist projection; a nearly end-on bone has
  // no reliable 2D direction, even if the detector labeled it confidently.
  const descriptors=[];
  for(let k=0;k<2;k++){
    const [lo,hi]=k?[i1,i2]:[i0,i1];
    const diff=[0,1,2].map(j=>world[3*hi+j]-world[3*lo+j]),len=norm(diff);
    if(!(len>.11&&len<.60))return false;
    const x=(obs[k+1][0]-obs[k][0])/a,y=(obs[k+1][1]-obs[k][1])/c;
    let size=Math.hypot(x,y);
    if(!(size>len*.22&&size<len*1.48))return false;
    const clip=Math.min(1,.97*len/size);size*=clip;
    const z=Math.sign(diff[2]||1)*Math.sqrt(Math.max(0,len*len-size*size));
    const previous=unit(diff),measured=unit([x*clip,y*clip,z]);
    if(!previous||!measured)return false;
    const angle=between(previous,measured);
    if(angle.angle>2.05)return false;
    const next=rotate(previous,angle.axis,Math.min(.88,angle.angle*amount));
    descriptors.push([hi,next.map((p,j)=>p*len-diff[j])]);
  }
  for(const [idx,delta] of descriptors){
    for(const i of [idx,...(idx===i1?[i2,i2+2,i2+4,i2+6]:[i2+2,i2+4,i2+6])])for(let j=0;j<3;j++)world[3*i+j]+=delta[j];
  }
  return true;
}
