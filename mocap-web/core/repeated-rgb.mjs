// Exact repeated transport RGB is not new visual evidence. This does not
// infer motion from noise or use a perceptual threshold. The color detector
// receives unchanged images on nonduplicate captures, including a one-byte
// marker detail change. Own the temporary snapshot: TCP buffers can be reused.
// Three 30 Hz source intervals avoid treating occasional decoder/USB
// duplicates as a freeze. The buffer has to be byte-for-byte unchanged.
// This is a wall-clock threshold, not a frame-count threshold.
export const FREEZE_MS=100;
export class RepeatedRGB {
  constructor() { this.reset(); }
  reset() {
    this.lastTime=-Infinity;this.since=-Infinity;this.w=this.h=this.mw=this.mh=0;
    this.rgb=null;this.bands=null;
  }
  check({now,w,h,img,markerImg}) {
    if(!Number.isFinite(now)||now<=this.lastTime)return {outOfOrder:true,repeated:false,age:0};
    // No carry across an explicit source reset or prolonged interruption;
    // compare the full detector input, including optional marker detail.
    const m=markerImg, rgb=img.data, bands=m?.bands??null, keep=now-this.lastTime<=140;
    const same=keep&&this.w===w&&this.h===h&&this.W===img.width&&this.H===img.height&&
      this.mw===(m?.width??0)&&this.mh===(m?.height??0)&&this.rgb?.length===rgb.length&&
      this.rgb.equals(rgb)&&(!bands||this.bands?.equals(bands));
    this.lastTime=now;
    if(same){const age=now-this.since;return {outOfOrder:false,repeated:age>=FREEZE_MS,age};}
    this.since=now;this.w=w;this.h=h;this.W=img.width;this.H=img.height;
    this.mw=m?.width??0;this.mh=m?.height??0;
    if(this.rgb?.length!==rgb.length)this.rgb=Buffer.allocUnsafe(rgb.length);
    this.rgb.set(rgb);
    if(bands){if(this.bands?.length!==bands.length)this.bands=Buffer.allocUnsafe(bands.length);this.bands.set(bands);}
    else this.bands=null;
    return {outOfOrder:false,repeated:false,age:0};
  }
}
