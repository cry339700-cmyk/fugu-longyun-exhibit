// Unity's monotonic clock is the reference. A camera capture timestamp is
// intentionally not accepted here: it includes variable time already spent
// waiting for pixels, inference or resampling before the message was sent.
export class BridgeClock {
 constructor(){this.offset=null;this.lastReference=-Infinity;this.lastPulse=-Infinity;this.pulses=0;this.resyncs=0;this.r=[];this.pending=null;}
 now(local,epochFallback){return this.offset==null?epochFallback:local+this.offset;}
 observeLegacy(unitySend,local){
  if(this.pulses||!Number.isFinite(unitySend)||!Number.isFinite(local)||unitySend<this.lastReference)return;
  const v=unitySend-local;this.lastReference=unitySend;
  if(this.offset==null||Math.abs(v-this.offset)>110)this.offset=v;
  else this.offset+=.05*(v-this.offset);
 }
 observePulse(unitySend,local){
  if(!Number.isFinite(unitySend)||!Number.isFinite(local)||unitySend<=this.lastPulse)return;
  const v=unitySend-local;
  this.lastPulse=unitySend;
  if(!this.pulses++){
   this.offset=v;this.r=[{t:local,v}];this.pending=null;return;
  }
  // The first packet can sit in the startup queue while models initialize.
  // During bootstrap a newer, less-delayed pulse gives a strict lower bound
  // on the offset, so use it rather than taking seconds to crawl forward.
  if(this.pulses<=5&&v>this.offset){
   this.offset=v;this.r=[{t:local,v}];this.pending=null;return;
  }
  if(Math.abs(v-this.offset)>110){
   // A lone queued pulse must not move time backwards. Three consecutive
   // pulse observations agreeing on an epoch can re-anchor on wake.
   let p=this.pending;
   if(!p||local-p.t>700||Math.abs(v-p.v)>19)p={n:0,v,t:local};
   p.n++;p.t=local;p.v=Math.max(p.v,v);this.pending=p;
   if(p.n>=3){
    this.offset=p.v;this.r=[{t:local,v:p.v}];this.pending=null;this.resyncs++;
   }
   return;
  }
  this.pending=null;
  this.r.push({t:local,v});
  while(this.r.length>1&&(local-this.r[0].t>1450||this.r.length>8))this.r.shift();
  // Queuing only lowers the observed offset. Use the least-delayed sample
  // in the short window and avoid a one-frame step on minor queue variation.
  const best=Math.max(...this.r.map(x=>x.v));
  this.offset+=Math.max(-2,Math.min(2,.28*(best-this.offset)));
 }
}
