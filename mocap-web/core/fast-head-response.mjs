// Same-time captured head/wrist samples only. Geometry needs to agree across
// four distinct captures. This merely bypasses part of the head's two filters;
// it never extrapolates or steers body/rope, changes depth or reacquisition.
export function agreeSwing(samples,ratio){
 if(samples.length!==4||!(ratio>0))return null;
 const v=[];
 for(let i=1;i<4;i++){
  const a=samples[i-1],b=samples[i],ms=b.t-a.t;
  const s=Math.abs(b.cam.a),k=Math.abs(b.cam.c);
  if(!(ms>=15&&ms<=56&&s>=.09&&k>=.07&&
      b.area/a.area>=.69&&b.area/a.area<=1.46&&b.len/a.len>=.69&&b.len/a.len<=1.46&&
      Math.abs(b.cam.a-a.cam.a)/s<=.16&&Math.abs(b.cam.c-a.cam.c)/k<=.16&&
      Math.hypot(b.cam.b-a.cam.b,(b.cam.d-a.cam.d)*ratio)<=.049))return null;
  const dx=b.p[0]-a.p[0],dy=(b.p[1]-a.p[1])*ratio;
  const hx=b.wrist[0]-a.wrist[0],hy=(b.wrist[1]-a.wrist[1])*ratio;
  const dist=Math.hypot(dx,dy),vel=dist/s/(ms/1000),rel=Math.hypot(dx-hx,dy-hy);
  if(!(dist>=.015&&dist<=.112&&vel>=1.5&&vel<=13.5&&rel>=dist*.35&&
      Math.hypot(hx,hy)<=.055))return null;
  v.push([dx/dist,dy/dist,vel]);
 }
 for(let i=1;i<3;i++)if(v[i][0]*v[i-1][0]+v[i][1]*v[i-1][1]<.836)return null;
 const b=samples[3];
 return {t:b.t,raw:b.p,cam:b.cam,direction:v[2].slice(0,2)};
}
