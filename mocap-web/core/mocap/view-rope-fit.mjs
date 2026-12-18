import { Vector3 } from "three";

// Rendering only. Keep the photographed target conditional, then fit the
// distal display tether without stretching individual links or changing PBD.
export class ViewRopeFit {
  constructor(){
    this.path=[];
    this.length=[];
    this.vector=new Vector3();
    this.u=new Vector3();
    this.v=new Vector3();
    this.a=new Vector3();
    this.b=new Vector3();
    this.end=new Vector3();
    this.link=new Vector3(); this.xRendered=new Vector3();this.yRendered=new Vector3();
    this.baseRenderedA=new Vector3();this.baseRenderedB=new Vector3();
  }
  fit(src, first, oldHead, newHead, segment, shortLink, clearance, limit, error=.003, glue=null, ease=0){
    const N=src.length-1;
    if(!(N>first+3&&segment>0&&shortLink>0))return null;
    const pole=this.link.subVectors(oldHead,src[N]);
    const oldLen=pole.length();
    if(!(oldLen>1e-6))return null;
    const fixed=src[first];
    const linkLen=Math.max(oldLen,shortLink*.87);
    const end=this.end.copy(newHead).addScaledVector(pole,-linkLen/oldLen);
    let reach=0;
    for(let i=first;i<=N;i++){
      (this.path[i]??=new Vector3()).copy(src[i]);
      if(i!==first){
        this.length[i]=Math.max(segment,src[i].distanceTo(src[i-1]));
        reach+=this.length[i];
      }
    }
    if(fixed.distanceTo(end)>reach+.0007)return null;
    const v=this.vector, x=this.path;
    // Warm start a distributed translation instead of a sharp local bend.
    v.subVectors(end,x[N]);
    for(let i=first+1;i<=N;i++)x[i].addScaledVector(v,(i-first)/(N-first));
    for(let k=0;k<6;k++){
      x[N].copy(end);
      for(let i=N-1;i>=first;i--){
        v.subVectors(x[i],x[i+1]);const t=v.length();
        if(t<1e-8)return null;
        x[i].copy(x[i+1]).addScaledVector(v,this.length[i+1]/t);
      }
      x[first].copy(fixed);
      for(let i=first+1;i<=N;i++){
        v.subVectors(x[i],x[i-1]);const t=v.length();
        if(t<1e-8)return null;
        x[i].copy(x[i-1]).addScaledVector(v,this.length[i]/t);
      }
      if(x[N].distanceTo(end)<=error*.55)break;
    }
    if(x[N].distanceTo(end)>error)return null;
    x[N].copy(end);
    // No missed inter-link body contacts. A moved knot only counts if its
    // whole affected set of display segments is as clear as the old rope.
    for(let i=first+1;i<=N+1;i++){
      const oldA=src[i-1],oldB=i<=N?src[i]:oldHead;
      const a=x[i-1],b=i<=N?x[i]:newHead;
      if(i<=N&&b.distanceTo(oldB)>limit)return null;
      if(b.distanceTo(a)>(i<=N?this.length[i]:Math.max(oldLen,shortLink))+.0023)return null;
      const g0=glue&&i-1<ease?(1-(i-1)/ease)**2:0,g1=glue&&i<ease?(1-i/ease)**2:0;
      const ba=this.baseRenderedA.copy(oldA), bb=this.baseRenderedB.copy(oldB);
      const na=this.xRendered.copy(a), nb=this.yRendered.copy(b);
      if(g0){ba.addScaledVector(glue,g0);na.addScaledVector(glue,g0);}
      if(g1){bb.addScaledVector(glue,g1);nb.addScaledVector(glue,g1);}
      if(na.distanceTo(nb)>Math.max(ba.distanceTo(bb),i<=N?this.length[i]:Math.max(oldLen,shortLink))+.0032)return null;
      for(const f of [.25,.5,.75,1]){
        const baseline=clearance(this.u.lerpVectors(ba,bb,f),.009);
        const candidate=clearance(this.v.lerpVectors(na,nb,f),.009);
        if(candidate<Math.min(0,baseline)-.0007)return null;
      }
    }
    return this.path;
  }
}
