// A current-frame, unoriented cloth observation. Does not decide which
// endpoint is the head, change the primary point timeline or create pixels.
const clamp=(x,a,b)=>Math.min(b,Math.max(a,x));
const turn=x=>Math.atan2(Math.sin(x),Math.cos(x));
const dist=(a,b)=>Math.hypot(a[0]-b[0],a[1]-b[1]);
function pigment(r,g,b) {
  return r>=76&&r-g>=Math.max(27,r*.32)&&r-b>=Math.max(38,r*.37)&&g-b<=.81*(r-g);
}
export function observedLoop(img,raw,prior,hand,scale,now,prev,face,compactAllowed=false){
  const open=compactAllowed==="open";
  const w=img?.width,h=img?.height,p=img?.data,orig=raw?.curve;
  if(!p||!orig||orig.length<(open?11:13)||!(w>=64&&h>=48)||p.length!==w*h*4||!prior?.curve||
     !hand||!Number.isFinite(hand.x+hand.y)||!Number.isFinite(scale)||scale<=.08||
     !(now-prior.t>=14&&now-prior.t<=134)||!prev||prev.w!==w||prev.h!==h||
     !(now-prev.t>=12&&now-prev.t<=72)||prev.p.length!==p.length||
     !(raw.area>=(open?.009:.015)&&raw.area<=(open?.067:.10))||
     !(raw.area>=prior.area*(open?.50:.35)&&raw.area<=prior.area*(open?1.72:2.6))||
     !(raw.len/scale>=.90&&raw.len/scale<=4.4)||
     !(raw.parts?.length>=1&&raw.parts.length<=2)||
     raw.parts.some(q=>q.still>.58||q.rgb[0]-q.rgb[1]<(open?40:47)||q.rgb[0]-q.rgb[2]<(open?53:61)))return null;
  if(open&&(!(raw.parts.length===1&&raw.parts[0].still<=.43&&raw.len>=.127&&
      now-prior.t<=85&&now-prev.t<=51&&orig.length>=11)))return null;
  const asp=h/w;
  const q=orig.map(([x,y])=>[x,y*asp]),old=prior.curve.map(([x,y])=>[x,y*asp]);
  if(!q.every(x=>x.every(Number.isFinite)))return null;
  const a=q.map(x=>x[0]),b=q.map(x=>x[1]);
  const xmin=Math.min(...a),xmax=Math.max(...a),ymin=Math.min(...b),ymax=Math.max(...b);
  const dx=xmax-xmin,dy=ymax-ymin;
  const narrow=Math.min(dx,dy),wide=Math.max(dx,dy);
  // Only reached as fallback after legacy loop admission has failed.
  const compact=compactAllowed===true&&narrow>=.098&&narrow<.154&&wide<=.19&&
    narrow>=wide*.69&&raw.parts.length===1&&raw.area>=.017&&raw.area<=.032&&
    raw.parts[0].still<=.335&&orig.length>=14&&now-prior.t<=104&&now-prev.t<=54;
  if(compactAllowed===true&&!compact)return null;
  if(open){
    if(wide<.102||wide>.40||narrow<.027)return null;
  }else if(narrow<(compact?.098:.125)||narrow<wide*.53)return null;
  const cx=(xmin+xmax)*.5,cy=(ymin+ymax)*.5,hx=hand.x,hy=hand.y*asp;
  if(Math.hypot(hx-cx,hy-cy)>(open?.205:compact?.185:.25)||
     Math.min(...q.map(i=>Math.hypot(i[0]-hx,i[1]-hy)))>(open?.082:compact?.068:.115))return null;
  const theta=q.map(p=>Math.atan2(p[1]-cy,p[0]-cx));
  const sum=theta.slice(1).reduce((a,b,i)=>a+turn(b-theta[i]),0),total=theta.slice(1).reduce((a,b,i)=>a+Math.abs(turn(b-theta[i])),0);
  if(!open&&(Math.abs(sum)<(compact?4.36:4.55)||Math.abs(sum)<total*(compact?.83:.89)||
     total>7.1||dist(q[0],q.at(-1))>(compact?.45:.63)*raw.len))return null;
  // Proximity is independent of orientation and doesn't assign a seam.
  const carry=q.filter(p=>old.some(v=>dist(p,v)<(open?.080:.088))).length;
  if(carry<q.length*(open?.68:compact?.86:.53))return null;
  const rgb=(data,j)=>pigment(data[j],data[j+1],data[j+2]);
  const dots=[];let changes=0;
  for(const [x,y] of q){
    const ix=clamp(Math.round(x*w-.5),2,w-3),iy=clamp(Math.round(y*w-.5),2,h-3);
    let best=null,bt=Infinity,moving=0;
    for(let dy=-2;dy<=2;dy++)for(let dx=-2;dx<=2;dx++){
      const d2=dx*dx+dy*dy;if(d2>(open?5:6))continue;
      const px=ix+dx,py=iy+dy,z=4*(py*w+px);
      if(!rgb(p,z))continue;
      if(face&&((px/w-face.x)/face.rx)**2+((py/w-face.y)/face.ry)**2<1)continue;
      if(!rgb(prev.p,z)||Math.abs(p[z]-p[z+1]-prev.p[z]+prev.p[z+1])>=35)moving++;
      if(d2<bt){bt=d2;best=[(px+.5)/w,(py+.5)/h];}
    }
    if(best&&moving>=2)changes++;
    dots.push(best);
  }
  if(changes<Math.ceil((open?.28:compact?.27:.20)*q.length))return null;
  const hasPixel=(x,y)=>{
    const a=clamp(Math.floor(x*w),1,w-2),b=clamp(Math.floor(y*h),1,h-2);
    for(let v=-1;v<=1;v++)for(let u=-1;u<=1;u++)
      if(rgb(p,4*((b+v)*w+a+u)))return true;
    return false;
  };
  const connected=(a,b)=>{
    const n=Math.max(2,Math.ceil(Math.hypot((a[0]-b[0])*w,(a[1]-b[1])*h)/2));
    for(let i=1;i<n;i++){
      const k=i/n;
      if(!hasPixel(a[0]+(b[0]-a[0])*k,a[1]+(b[1]-a[1])*k))return false;
    }
    return true;
  };
  let span=[],longest=[];
  for(const p of dots){
    if(!p)span=[];
    else {
      if(span.length&&(Math.hypot(p[0]-span.at(-1)[0],(p[1]-span.at(-1)[1])*asp)>.075||!connected(span.at(-1),p)))span=[];
      span.push(p);if(span.length>longest.length)longest=span.slice();
    }
  }
  if(longest.length<Math.max(open?8:compact?8:9,Math.ceil(q.length*(open?.56:compact?.50:.52))))return null;
  const length=longest.slice(1).reduce((s,p,i)=>s+Math.hypot(p[0]-longest[i][0],(p[1]-longest[i][1])*asp),0);
  if(length<(open?.12:compact?.185:.27))return null;
  return {points:longest,turn:sum,support:longest.length/q.length,changes,compact,open};
}
