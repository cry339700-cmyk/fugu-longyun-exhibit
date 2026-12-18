import { Vector3, Quaternion, Matrix4 } from 'three';

// Keep the diagnostic predicate and the actual admission decision identical.
export function gripEvidence(lm,wrist,t,now) {
  if(!lm) return 'missing-pose';
  if(!Number.isFinite(t)||!Number.isFinite(now)||now<t||now-t>145) return 'stale-pose';
  const elbow=lm[wrist-2],hand=lm[wrist];
  const point=(p)=>p&&Number.isFinite(p[0]+p[1]);
  const inside=(p)=>p[0]>=.008&&p[0]<=.992&&p[1]>=.008&&p[1]<=.992;
  if(!point(hand)||!point(elbow)) return 'missing-joint';
  if(!inside(hand)) return 'wrist-at-edge';
  if(!inside(elbow)) return 'elbow-at-edge';
  if(!(hand[3]>=.53)) return 'wrist-low-confidence';
  if(!(elbow[3]>=.42)) return 'elbow-low-confidence';
  return Math.hypot(hand[0]-elbow[0],hand[1]-elbow[1])>=.010?'usable':'collapsed-forearm';
}
export function observedGrip(lm,wrist,t,now) {
  return gripEvidence(lm,wrist,t,now)==='usable';
}

export class WristDrive {
  constructor({continuousHandoff=false,angularRate=12,rejoinSpeed=2.8,finalOnly=false}={}) {
    this.continuousHandoff=continuousHandoff;this.finalOnly=finalOnly;this.angularRate=angularRate;this.rejoinSpeed=rejoinSpeed;
    this.poseQ=new Quaternion();this.targetQ=new Quaternion();this.basis=new Matrix4();
    this.x=new Vector3();this.y=new Vector3();this.z=new Vector3();
    this.next={pos:new Vector3(),axis:new Vector3(),up:new Vector3()};
    this.target={pos:new Vector3(),axis:new Vector3(),up:new Vector3()};
    this.delta=new Vector3();this.followLost=0;this.reset();
  }
  reset() { this.side=null;this.have=false;this.lost=false;this.pending=null;this.rejoining=false;this.approach=false;this.raw=null;this.mode='none'; }
  copy(g) {
    this.target.pos.copy(g.pos);this.target.axis.copy(g.axis);this.target.up.copy(g.up);
  }
  asRotation(frame,q) {
    const {x,y,z}=this;
    y.copy(frame.axis).normalize();z.copy(frame.up).addScaledVector(y,-frame.up.dot(y));
    if(z.lengthSq()<1e-8){
      z.set(Math.abs(y.x)<.9?1:0,Math.abs(y.x)<.9?0:1,0);
      z.addScaledVector(y,-z.dot(y));
    }
    z.normalize();x.crossVectors(y,z).normalize();
    return q.setFromRotationMatrix(this.basis.makeBasis(x,y,z));
  }
  choose(side,valid,t,dt,g) {
    if(this.side!==side){this.reset();this.side=side;}
    this.raw=null;
    if(!valid) {
      this.lost=this.have;this.pending=null;this.rejoining=false;this.approach=false;
      this.mode=this.have?'held':'none';
      // followLost(m/s,0 = 关):看不清手腕时握把跟向人物手骨推算的位置,不冻结在原地(否则手在动、龙挂在半空不动)
      if(this.have&&this.followLost>0&&g){
        const h=Math.min(.05,Math.max(0,dt)),a=1-Math.exp(-h/.08);
        this.target.pos.add(this.delta.subVectors(g.pos,this.target.pos).clampLength(0,this.followLost*h));
        this.target.axis.lerp(g.axis,a).normalize();this.target.up.lerp(g.up,a).normalize();
      }
      return this.have?this.target:null;
    }
    if(!this.have){this.have=true;this.copy(g);this.raw=g;this.mode='live';return g;}
    const jump=this.target.pos.distanceTo(g.pos);
    if(this.lost){
      const needsOrientation=this.continuousHandoff&&
        this.asRotation(this.target,this.poseQ).angleTo(this.asRotation(g,this.targetQ))>.50;
      if(jump>.10||needsOrientation){
        if(this.pending==null || t-this.pending>125)this.pending=t;
        if(t<=this.pending){this.mode='held';return this.target;}
        this.rejoining=true;
      }
      this.lost=false;this.pending=null;
    }
    if(this.rejoining){
      // A far reacquisition needs two capture samples. Walk back to the
      // measured anchor instead of adding a full hand displacement in one tick.
      const h=Math.min(.05,Math.max(0,dt));
      if(this.continuousHandoff&&this.finalOnly&&!this.approach){
        // Do not slow the existing interpolation unless it is about to snap.
        const n=this.next,a=1-Math.exp(-h/.06);
        n.pos.copy(this.target.pos).add(this.delta.subVectors(g.pos,this.target.pos).clampLength(0,2.8*h));
        n.axis.copy(this.target.axis).lerp(g.axis,a).normalize();
        n.up.copy(this.target.up).lerp(g.up,a).normalize();
        if(n.pos.distanceTo(g.pos)>.045||n.axis.dot(g.axis)<.94){
          this.copy(n);this.mode='rejoining';return this.target;
        }
        this.approach=true;
      }
      if(this.continuousHandoff) {
        this.target.pos.add(this.delta.subVectors(g.pos,this.target.pos).clampLength(0,this.rejoinSpeed*h));
        const a=this.asRotation(this.target,this.poseQ),b=this.asRotation(g,this.targetQ);
        a.rotateTowards(b,this.angularRate*h);
        this.target.axis.set(0,1,0).applyQuaternion(a);
        this.target.up.set(0,0,1).applyQuaternion(a);
        this.mode='rejoining';
        // Never sneak the remaining translation/rotation into the final
        // step. Release only once this same bounded motion reaches live.
        if(this.target.pos.distanceTo(g.pos)>1e-6||a.angleTo(b)>1e-5)return this.target;
      } else {
        this.target.pos.add(this.delta.subVectors(g.pos,this.target.pos).clampLength(0,2.8*h));
        const a=1-Math.exp(-h/.06);
        this.target.axis.lerp(g.axis,a).normalize();
        this.target.up.lerp(g.up,a).normalize();
        this.mode='rejoining';
        if(this.target.pos.distanceTo(g.pos)>.045||this.target.axis.dot(g.axis)<.94)return this.target;
      }
      this.rejoining=false;this.approach=false;
    }
    this.copy(g);this.raw=g;this.mode='live';return g;
  }
}
