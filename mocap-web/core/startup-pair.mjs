// Use real RGB and causal body captures only. A single matching wrist
// cannot make old colour evidence bind an uninitialized dragon.
export class StartupPair {
 constructor(){this.reset();}
 reset(){this.key=null;this.start=this.last=this.pose=-Infinity;this.count=0;this.poses=0;this.p=null;}
 observe({key,t,pose,head,aspect,relativeToGrip}, span=700) {
   if(!Array.isArray(head)||head.length!==2||!head.every(x=>Number.isFinite(x)&&x>=0&&x<=1)||!relativeToGrip||!Number.isFinite(t)||!Number.isFinite(pose)||pose>t||
      t-pose>100||!Number.isFinite(aspect)||!(aspect>0)||t<=this.last){
      this.reset();return false;
   }
   if(this.key!==key||t-this.last>145||pose<this.pose)this.reset();
   if(this.p&&Math.hypot(head[0]-this.p[0],(head[1]-this.p[1])*aspect)>.25)this.reset();
   if(this.key==null){this.key=key;this.start=t;}
   if(pose>this.pose)this.poses++;
   this.pose=pose;this.last=t;this.count++;this.p=head;
   return this.poses>=6&&this.count>=9&&t-this.start>=span;
 }
}
