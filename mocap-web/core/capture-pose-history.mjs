// Used by the RGB detector only when a newer body result has overtaken a
// still-usable RGB packet. No interpolation and no prediction.
export class CapturePoseHistory {
  constructor() {this.items=[];this.next=0;}
  clear() {this.items.length=0;this.next=0;}
  push(t,w,h,lm,cam) {
    if(!Number.isFinite(t)||!(w>0&&h>0)||!Number.isFinite(w+h))return false;
    const n=this.items.length;
    if(n&&t<=this.items[(this.next+7)%8].t)return false;
    this.items[this.next]={t,w,h,lm,cam:{...cam}};
    this.next=(this.next+1)%8;
    return true;
  }
  find(t,w,h,maxAge=100) {
    if(!Number.isFinite(t)||!(w>0&&h>0))return null;
    for(let i=0;i<this.items.length;i++){
      const p=this.items[(this.next+7-i)%8];
      if(p.t>t)continue;
      // A missing-person frame at or before the RGB capture is a barrier.
      // Do not skip it to revive the previous person.
      return t-p.t<=maxAge&&Math.abs(p.w/p.h-w/h)<=.011&&p.lm&&p.cam.ok?p:null;
    }
    return null;
  }
}
