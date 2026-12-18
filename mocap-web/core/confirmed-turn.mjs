// Current optical evidence, no prediction. The 4 segments are two coherent
// incoming observations followed by two coherent outgoing observations.
export function confirmedTurn(q, ratio) {
 if(q.length!==5||!Number.isFinite(ratio)||ratio<=0)return null;
 const [a,b,c,d,e]=q,cam=c.camera;
 if(!cam||Math.min(Math.abs(cam.a),Math.abs(cam.c))<.07)return null;
 if(!q.every(x=>x.p?.length===2&&x.p.every(Number.isFinite)&&
   x.p[0]>.035&&x.p[0]<.965&&x.p[1]>.025&&x.p[1]<.975&&x.camera&&
   Math.abs(x.camera.a-cam.a)<.16*Math.abs(cam.a)&&
   Math.abs(x.camera.c-cam.c)<.16*Math.abs(cam.c)&&
   Math.abs(x.camera.b-cam.b)<.045&&Math.abs(x.camera.d-cam.d)<.045&&
   x.area>=.006&&x.area>=c.area*.31&&x.area<=c.area*3.1))return null;
 if(e.t-a.t>215||q.slice(1).some((x,i)=>x.t-q[i].t<12||x.t-q[i].t>62))return null;
 const sub=(a,b)=>[b.p[0]-a.p[0],(b.p[1]-a.p[1])*ratio];
 const mag=(a)=>Math.hypot(...a), dot=(a,b)=>a[0]*b[0]+a[1]*b[1];
 const inVec=sub(a,c),outVec=sub(c,e),u=mag(inVec),v=mag(outVec);
 if(Math.min(u,v)<.060||dot(inVec,outVec)>-.68*u*v)return null;
 const inSpeed=1000*u/(c.t-a.t),outSpeed=1000*v/(e.t-c.t);
 if(Math.min(inSpeed,outSpeed)<.72||Math.max(inSpeed,outSpeed)>5.3)return null;
 const match=(d,w,s)=>dot(d,w)/s>.013&&mag(d)<.185;
 if(!match(sub(a,b),inVec,u)||!match(sub(b,c),inVec,u)||!match(sub(c,d),outVec,v)||!match(sub(d,e),outVec,v))return null;
 return {t:e.t,turnAt:c.t,image:e.p,camera:e.camera,dir:outVec.map(x=>x/v),ratio,kind:'confirmed-turn'};
}
