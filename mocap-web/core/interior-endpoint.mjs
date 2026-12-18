const px=(a,b,k)=>Math.hypot(a[0]-b[0],(a[1]-b[1])*k);
export function connectedExtension(track,wide,wrist,ratio,reach,cfg={}) {
 if(!track||!wide||!wrist||!(ratio>0)||track.parts?.length!==1||wide.parts?.length!==1||
    !(wide.len>=track.len*(cfg.growth??1.12)))return null;
 const [a,b]=[wide.curve[0],wide.curve.at(-1)],h=[wrist.x,wrist.y];
 const da=px(a,h,ratio),db=px(b,h,ratio);
 const newCurve=da<=db?wide.curve:wide.curve.slice().reverse();
 const p=newCurve[0],q=newCurve.at(-1),small=track.curve;
 const [s,t]=px(small[0],h,ratio)<=px(small.at(-1),h,ratio)?
    [small[0],small.at(-1)]:[small.at(-1),small[0]];
 const near=Math.min(da,db),diff=Math.abs(da-db),grow=px(s,p,ratio),tail=px(t,q,ratio);
 if(!(near>=.021&&near<=reach+.056&&diff>=Math.max(cfg.margin??.048,near*.48)&&
      grow>=(cfg.delta??.029)&&grow<=.15&&tail<=(cfg.tail??.048)))return null;
 const interior=newCurve.slice(Math.floor(newCurve.length*.14),Math.ceil(newCurve.length*.74));
 if(!interior.length)return null;
 const middle=Math.min(...interior.map(z=>px(z,s,ratio)));
 if(middle>Math.min(.04,grow*.48))return null;
 // The validated case is a rising tip on the same elongated body path,
 // above both the palm and the wrist-proximal interior seed. A fold behind
 // the body is not a reason to flip the endpoint identity.
 const up=(s[1]-p[1])*ratio;
 if(cfg.risingOnly===true&&(!(up>=.056&&(h[1]-p[1])*ratio>=.044)||
       Math.abs(p[0]-s[0])>up*.81+.011))return null;
 return {p,q,near,diff,grow,tail,middle,curve:newCurve,len:wide.len};
}
export function extensionContinues(a,b,ratio){
 if(!a||!b||a.key!==b.key||!(b.t-a.t>=17&&b.t-a.t<=55))return false;
 return px(a.p,b.p,ratio)<=.074&&px(a.q,b.q,ratio)<=.105&&
   b.len/a.len>=.66&&b.len/a.len<=1.46;
}
