/**
 * Only publish a new appearance identity after successive geometrically
 * plausible votes. This is not a delay on the camera/pose/body path.
 */
export function corroborateAppearance(point,meta,img,earlier,tether){
 if(!point)return false;
 const original=meta.original;
 const hOverW=meta.h/meta.w;
 // If the geometric tracker has no current point, but this appearance
 // already passed frame-to-frame and motion gates, a clearly exposed cord
 // can recover it immediately. A coloured blob by itself cannot.
 if(!original&&meta.reason==='ambiguous'){
  const hand={x:meta.grip[0],y:meta.grip[1]};
  const k=tether(img,hand,[point,meta.grip])?.[0];
  if(k&&k.score>=.58&&k.visible>=.58&&Math.min(k.early,k.middle,k.late)>=.36)return true;
 }
 if(original&&Math.hypot(point[0]-original[0],(point[1]-original[1])*hOverW)>.18){
  const hand={x:meta.grip[0],y:meta.grip[1]};
  const a=tether(img,hand,[point,original])?.[0];
  if(!a||a.score<.30||a.visible<.46)return false;
 }
 if(!earlier||earlier.key!==meta.key||meta.t-earlier.t<12||meta.t-earlier.t>76)return false;
 return Math.hypot(point[0]-earlier.point[0],(point[1]-earlier.point[1])*hOverW)<=.11;
}
