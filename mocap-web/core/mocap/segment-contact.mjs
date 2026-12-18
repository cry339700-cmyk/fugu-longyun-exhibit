// Capsule-centreline contact: conservative broad phase and allocation-free
// vector scratch storage. Each dragon owns a separate, non-recursive solver.
export function createSegmentSeparator(V3, clamp) {
  const segU=new V3(),segV=new V3(),segW=new V3(),segQ=new V3(),segOther=new V3();
  function separateSegments(a,b,c,d, radius, wa,wb,wc,wd) {
    // Conservative AABB broad phase. Separated axis intervals prove that the
    // segment distance exceeds the contact radius; bent/intersecting pairs
    // still use the original closest-point calculation below.
    const margin=radius+1e-12;
    if(Math.max(a.x,b.x)+margin<Math.min(c.x,d.x) || Math.max(c.x,d.x)+margin<Math.min(a.x,b.x) ||
       Math.max(a.y,b.y)+margin<Math.min(c.y,d.y) || Math.max(c.y,d.y)+margin<Math.min(a.y,b.y) ||
       Math.max(a.z,b.z)+margin<Math.min(c.z,d.z) || Math.max(c.z,d.z)+margin<Math.min(a.z,b.z))return;
    const u=segU.subVectors(b,a), v=segV.subVectors(d,c), w=segW.subVectors(a,c);
    const A=u.dot(u), B=u.dot(v), C=v.dot(v), D=u.dot(w), E=v.dot(w);
    if(A<1e-10 || C<1e-10) return;
    const den=A*C-B*B;
    let s=den>1e-12 ? clamp((B*E-C*D)/den,0,1) : 0;
    let t=clamp((B*s+E)/C,0,1);
    s=clamp((B*t-D)/A,0,1); t=clamp((B*s+E)/C,0,1);
    const q=segQ.copy(a).addScaledVector(u,s).sub(segOther.copy(c).addScaledVector(v,t));
    const l=q.length(); if(l>=radius) return;
    if(l<1e-8) {q.crossVectors(u,v);if(q.lengthSq()<1e-10)q.set(1,0,0);q.normalize();} else q.divideScalar(l);
    const weights=[wa*(1-s),wb*s,wc*(1-t),wd*t];
    const denom=wa*(1-s)**2+wb*s*s+wc*(1-t)**2+wd*t*t;
    if(denom<1e-8)return;
    const correction=Math.min(radius-l,.035)/denom;
    a.addScaledVector(q,weights[0]*correction);b.addScaledVector(q,weights[1]*correction);
    c.addScaledVector(q,-weights[2]*correction);d.addScaledVector(q,-weights[3]*correction);
  }

  return separateSegments;
}
