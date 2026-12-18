// Preserve exactly the legacy low-resolution body. The optional trailing
// plane is produced from the same camera frame; do not use another timestamp.
export function decodeDragonImage(b) {
 if(!b||b.length<20)return null;
 const now=b.readDoubleLE(0),w=b.readFloatLE(8),h=b.readFloatLE(12),W=b.readUInt16LE(16),H=b.readUInt16LE(18);
 if(!(w>0&&h>0&&W>0&&H>0&&W<=1024&&H<=1024)||!Number.isFinite(now)||!Number.isFinite(w)||!Number.isFinite(h))return null;
 const end=20+W*H*4;
 if(b.length<end)return null;
 const img={data:b.subarray(20,end),width:W,height:H};
 let markerImg;
 if(b.length>=end+4){
  const mw=b.readUInt16LE(end),mh=b.readUInt16LE(end+2);
  if(mw>0&&mh>0&&mw<=640&&mh<=640&&b.length===end+4+mw*mh&&Math.abs(mw/mh-w/h)<=.085)
   markerImg={bands:b.subarray(end+4),width:mw,height:mh};
 }
 return {now,w,h,img,markerImg};
}

// In windowed transport the clock is monotonic; do not infer staleness
// from wall-clock time or an unfitted clock during source startup.
export function dragonCaptureExpired(capture, now, synchronized, maxAge=126) {
  return synchronized && Number.isFinite(capture) && Number.isFinite(now) && now - capture > maxAge;
}
