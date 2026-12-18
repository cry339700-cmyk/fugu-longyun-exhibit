import { corroborateAppearance } from './identity-guard.mjs';
import { redCordCue } from './thin-tether.mjs';
import { spawn } from 'node:child_process';
import { performance } from 'node:perf_hooks';
const freshMs=78;
export function admitHead(observation, prev){
  const {leads,meta:q}=observation;const {w,h,t,grip,scale,rope,original,reason}=q;
  if(!leads.length||!grip||!scale||!prev||prev.meta.key!==q.key)return null;
  const [x,y,v]=leads[0];
  if(v/32<.82||(leads.length>1&&(v-leads[1][2])/32<.08))return null;
  const xx=grip[0]*w, yy=grip[1]*h;
  const dist=Math.hypot(x-xx,y-yy)/w;
  if(dist<scale*.21||dist>scale*(rope+.49))return null;
  const dt=(t-prev.meta.t)/1000, before=prev.leads[0];
  if(!before||dt<.012||dt>.078||before[2]/32<.78||
     Math.hypot(before[0]-x,before[1]-y)>Math.min(w*.13,w*(.028+1.35*dt)))return null;
  if(original){
   const ox=original[0]*w,oy=original[1]*h;
   if(Math.hypot(ox-xx,oy-yy)/w>scale*.32||Math.hypot(ox-x,oy-y)<w*.072)return null;
  }else if(!['ambiguous','outlier','short'].includes(reason))return null;
  return [x/w,y/h];
}
// A still red object, or a lingering piece of cloth after occlusion, must
// not become a new fast-motion identity just because its model score is high.
export function hasLocalRedMotion(current,prev,normalized){
 if(!normalized||!prev?.img||!current?.img)return false;
 const {width:w,height:h,data:a}=current.img,b=prev.img.data;
 if(prev.img.width!==w||prev.img.height!==h||!a||!b)return false;
 const x=Math.round(normalized[0]*w),y=Math.round(normalized[1]*h);
 let sum=0,count=0;
 const redness=(p,i)=>Math.max(0,p[i]-Math.max(p[i+1],p[i+2]));
 for(let yy=Math.max(0,y-7);yy<Math.min(h,y+8);yy++)
  for(let xx=Math.max(0,x-7);xx<Math.min(w,x+8);xx++){
   const i=4*(yy*w+xx),a0=redness(a,i),b0=redness(b,i);
   if(Math.max(a0,b0)<=35)continue;
   sum+=Math.abs(a0-b0);count++;
  }
 return count>=18&&sum>=18*count;
}
// Current image must expose an actual thin tether, not just the ribbon end.
// Two appearance frames plus independent narrow-line evidence let this branch
// disagree with the nearest-wrist rule during a turn.
export function admitHeadWithTether(sample,prev,readCord=redCordCue){
 const {leads,meta:q}=sample;
 const {w,h,t,grip,scale,rope,original,reason}=q;
 if(!sample.img||!prev||q.key!==prev.meta.key||reason!=='measured'||
    !grip||!original||!leads.length||!scale)return null;
 const [x,y,v]=leads[0], dt=(t-prev.meta.t)/1000;
 if(v<22||!(dt>=.012&&dt<=.078))return null;
 const p=[x/w,y/h], confDist=(a,b)=>Math.hypot(a[0]-b[0],(a[1]-b[1])*h/w);
 if(confDist(p,original)<.065)return null;
 const m=confDist(p,grip)/scale;
 if(m<.16||m>rope+.22)return null;
 const coherent=prev.leads.slice(0,3).some(a=>a[2]>=18&&Math.hypot(a[0]-x,a[1]-y)<=Math.min(.11*w,w*(.032+1.5*dt)));
 if(!coherent)return null;
 const hand={x:grip[0],y:grip[1]};
 const compare=readCord(sample.img,hand,[p,original]);
 const hit=compare?.[0],old=compare?.[1];
 if(!hit||hit.score<.33||hit.visible<.50||hit.free<.48||Math.min(hit.early,hit.middle,hit.late)<.27||hit.score-(old?.score??0)<.17)return null;
 const twin=leads[1];
 // A similarly plausible appearance at a different position is only a rival
 // if its own pixels also show a tether from this same wrist.
 if(twin&&twin[2]>=v-4){
   const other=readCord(sample.img,hand,[[twin[0]/w,twin[1]/h],original])?.[0];
   if(other&&Math.min(other.early,other.middle,other.late)>=.22&&other.score>=hit.score-.12)return null;
 }
 return p;
}

export function coherentTether(point,meta,prior){
 if(!point||!prior||meta.key!==prior.key)return false;
 const dt=meta.t-prior.t;
 if(dt<12||dt>75)return false;
 const move=Math.hypot(point[0]-prior.point[0],(point[1]-prior.point[1])*meta.h/meta.w);
 return move<=.045+dt*.00068;
}
export class LatestHeadWorker {
  busy=null; pending=null; generation=0; last=-Infinity; ended=false;
  previous=null; tether=null; identity=null; buffer='';
  stats={runs:0,valid:0,admitted:0,superseded:0,expired:0,noMotion:0,identityWait:0,cordAccepted:0,failures:0};
  constructor(path,{clock,deliver,error=()=>{},spawnProcess=spawn,deadlineMs=freshMs,timeoutMs=320,ropeSecond=false,identityGuard=false}){
   this.ropeSecond=ropeSecond;this.identityGuard=identityGuard;this.clock=clock;this.deliver=deliver;this.error=error;this.deadlineMs=deadlineMs;this.timeoutMs=timeoutMs;
   this.worker=spawnProcess(path,[],{stdio:['pipe','pipe','ignore']});
   this.worker.on('error',e=>this.fail(e));this.worker.on('exit',(code)=>{if(!this.ended)this.fail(Error('worker exit '+code));});
   this.worker.stdin.on('error',e=>this.fail(e));
   this.worker.stdout.setEncoding('utf8').on('data',s=>this.read(s));
  }
  reset(){
   this.generation++;this.pending=null;this.previous=null;this.tether=null;this.identity=null;this.last=-Infinity;
  }
  accept(img,meta){
   const {width:w,height:h,data}=img??{};
   const {t,grip,scale,rope}=meta;
   const clockAge=this.clock()-t;
   if(this.ended||!Number.isFinite(t)||t<=this.last||w!==192||!Number.isInteger(h)||h<32||h>768||
      data?.length!==4*w*h||!grip||!grip.every(Number.isFinite)||!Number.isFinite(scale)||scale<.065||
      !Number.isFinite(rope)||rope<=0||!Number.isFinite(clockAge)||clockAge< -25||clockAge>this.deadlineMs)return false;
   this.last=t;
   const p={img,meta:{...meta,w,h},gen:this.generation,posted:performance.now()};
   if(this.busy){if(this.pending)this.stats.superseded++;this.pending=p;return true;}
   this.send(p);return true;
  }
  send(j){
   if(this.ended||j.gen!==this.generation||this.clock()-j.meta.t>this.deadlineMs){this.stats.expired++;return;}
   this.busy=j;this.stats.runs++;
   const {w,h,grip,scale,rope}=j.meta;const b=Buffer.allocUnsafe(28);
   b.writeUInt16LE(w,0);b.writeUInt16LE(h,2);
   b.writeDoubleLE(grip[0]*w,4);b.writeDoubleLE(grip[1]*h,12);
   b.writeDoubleLE(Math.max(.18,Math.min(.39,scale*(rope+.50)))*w,20);
   const bytes=Buffer.from(j.img.data.buffer,j.img.data.byteOffset,j.img.data.byteLength);
   this.worker.stdin.cork();this.worker.stdin.write(b);this.worker.stdin.write(bytes);this.worker.stdin.uncork();
   this.timer=setTimeout(()=>this.fail(Error('head worker deadline')),this.timeoutMs);
   this.timer.unref?.();
  }
  read(s){
   if(this.ended)return;
   this.buffer+=s;
   if(this.buffer.length>16384){this.fail(Error('unexpected head worker output size'));return;}
   let i;while(!this.ended&&(i=this.buffer.indexOf('\n'))>=0){
    const line=this.buffer.slice(0,i); this.buffer=this.buffer.slice(i+1);
    try{this.result(JSON.parse(line));}catch(e){this.fail(e);}
   }
  }
  result(d){
   const j=this.busy;
   if(!j||!Array.isArray(d.leads)||d.leads.length>5||!Number.isFinite(d.us)||!Number.isInteger(d.n)||
      d.leads.some(p=>p.length!==3||!p.every(Number.isInteger)||p[0]<0||p[0]>=j.meta.w||p[1]<0||p[1]>=j.meta.h||p[2]<0||p[2]>32))
    throw Error('unexpected head worker reply');
   this.busy=null;clearTimeout(this.timer);
   if(j.gen===this.generation){
    const age=this.clock()-j.meta.t;
    if(age>=-12&&age<=this.deadlineMs){
     this.stats.valid++;
     const sample={meta:j.meta,img:j.img,leads:d.leads,computeMs:d.us/1000, age,turnMs:performance.now()-j.posted};
     const prior=this.previous;
     let point=admitHead(sample,prior);
     if(point&&!hasLocalRedMotion(sample,prior,point)){this.stats.noMotion++;point=null;}
     if(point){
       const prior=this.identity;
       this.identity={key:sample.meta.key,t:sample.meta.t,point};
       if(this.identityGuard&&!corroborateAppearance(point,sample.meta,sample.img,prior,redCordCue)){this.stats.identityWait++;point=null;}
       this.tether=null;
     }else if(this.ropeSecond){
       const candidate=admitHeadWithTether(sample,prior);
       const p=candidate&&hasLocalRedMotion(sample,prior,candidate)?candidate:null;
       if(coherentTether(p,sample.meta,this.tether)){
        sample.kind='thin-tether';this.stats.cordAccepted++;point=p;
       }
       this.tether=p?{point:p,t:sample.meta.t,key:sample.meta.key}:null;
     }else this.tether=null;
     this.previous=sample;
     if(point)this.stats.admitted++;
     this.deliver(sample,point);
    }else this.stats.expired++;
   }
   const n=this.pending;this.pending=null;if(n)this.send(n);
  }
  close(){
   if(this.ended)return;
   this.ended=true;this.reset();this.busy=null;clearTimeout(this.timer);
   if(this.worker.exitCode==null&&!this.worker.killed)this.worker.kill();
  }
  fail(e){if(!this.ended){this.stats.failures++;this.close();this.error(e);}}
}
