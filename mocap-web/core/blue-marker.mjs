// Experimental current-pixel blue + white-border fiducial detector.
// Coordinates use image width units for distances. No extrapolated detections.
export function createBlueMarker(){
 let mask=new Uint8Array(0),queue=new Int32Array(0);
 let lastTime=-Infinity,pending=null;const reset=()=>{lastTime=-Infinity;pending=null;};
 function detect(img,now,ends=[],region=null,smearEnabled=!!region?.blur){
  if(!Number.isFinite(now)||now<=lastTime)return null;
  const gap=now-lastTime;lastTime=now;if(gap>250)pending=null;
  const {width:W,height:H,data:d,bands}=img;
  if(!(W>0&&H>0)||(bands?bands.length!==W*H:!d||d.length<W*H*4)){pending=null;return null;}
  const pixels=W*H;
  if(mask.length!==pixels){mask=new Uint8Array(pixels);queue=new Int32Array(pixels);}else mask.fill(0);
  const candidates=[];
  // Only a compact, bordered label can establish a physical identity.
  const blur=region?.blur;
  const isWhite=i=>{
   if(bands)return bands[i]===2;
   const j=i*4,r=d[j],g=d[j+1],b=d[j+2],mn=Math.min(r,g,b);
   return mn>160&&Math.max(r,g,b)-mn<55;
  };
  for(let i=0;i<mask.length;i++){
   if(bands){mask[i]=bands[i]===1?1:0;continue;}
   const r=d[i*4],g=d[i*4+1],b=d[i*4+2],mx=Math.max(r,g,b),mn=Math.min(r,g,b),delta=mx-mn;
   if(mx<80||delta<mx*.55||mx!==b)continue;
   const hue=240+60*(r-g)/Math.max(delta,1);
   if(hue>=200&&hue<=255)mask[i]=1;
  }
  for(let s=0;s<mask.length;s++){
   if(mask[s]!==1)continue;let head=0,tail=1,x0=W,y0=H,x1=0,y1=0,sx=0,sy=0;
   mask[s]=2;queue[0]=s;
   while(head<tail){
    const i=queue[head++],x=i%W,y=Math.floor(i/W);sx+=x+.5;sy+=y+.5;x0=Math.min(x0,x);x1=Math.max(x1,x);y0=Math.min(y0,y);y1=Math.max(y1,y);
    // Preserve right/left/down/up visit order without allocating four arrays
    // for every blue pixel (including large clothing/background components).
    if(x+1<W&&mask[i+1]===1){mask[i+1]=2;queue[tail++]=i+1;}
    if(x>0&&mask[i-1]===1){mask[i-1]=2;queue[tail++]=i-1;}
    if(y+1<H&&mask[i+W]===1){mask[i+W]=2;queue[tail++]=i+W;}
    if(y>0&&mask[i-W]===1){mask[i-W]=2;queue[tail++]=i-W;}
   }
   const bw=x1-x0+1,bh=y1-y0+1;
   if(tail<5||tail>W*H*.015)continue;
   const x=sx/tail,y=sy/tail,bboxAspect=bw/bh;
   let sharp=bboxAspect>=.5&&bboxAspect<=2&&tail/(bw*bh)>=.45;
   // Width-normalized centroid of the exposure, not an extrapolation.
   // A single filled blue strip must have white on BOTH rotating long edges.
   const point={x:x/W,y:y/H},area=tail/(W*H);
   let smear=false,white=0,valid=0;
   if(smearEnabled) {
    let xx=0,xy=0,yy=0;
    for(let i=0;i<tail;i++){const q=queue[i],X=q%W+.5-x,Y=Math.floor(q/W)+.5-y;xx+=X*X;xy+=X*Y;yy+=Y*Y;}
    const disc=Math.hypot(xx-yy,2*xy),l1=(xx+yy+disc)/(2*tail),l2=(xx+yy-disc)/(2*tail);
    const scale=Math.sqrt(12*l2),major=Math.sqrt(12*l1);
    // A rotated strip can have an almost square bounding box. Do not let
    // it bypass the rail check or establish a cold lock as a sharp label.
    if(major>=2.05*Math.max(scale,1e-6))sharp=false;
    if(!sharp&&blur && area>=blur.area*.65&&area<=blur.area*2.1){
     const move=Math.hypot(x-blur.p[0]*W,y-blur.p[1]*H)/W,previousGap=now-blur.t;
     if(previousGap>0&&previousGap<=80&&move>=.013&&move<=Math.min(.18,.03+previousGap*.0032)&&
        scale>=2.55&&major/scale>=2.05&&major/scale<=3.7&&tail>major*scale*.69){
      const a=.5*Math.atan2(2*xy,xx-yy),dx=Math.cos(a),dy=Math.sin(a),nx=-dy,ny=dx;
      let supported=0;
      for(const s of [-.28,-.14,0,.14,.28]){
       const X=x+dx*s*major,Y=y+dy*s*major;
       let rails=0;
       for(const sign of [-1,1]){
        let found=false,outer=false;
        const border=Math.max(3.7,scale*.96);
        for(let r=scale*.5+.15;r<=scale*.5+border;r+=.35){
         const u=Math.floor(X+nx*r*sign),v=Math.floor(Y+ny*r*sign);
         if(u<0||u>=W||v<0||v>=H)break;
         const i=v*W+u;
         if(isWhite(i)){if(r<=scale*.5+Math.max(2.1,scale*.59))found=true;}
         else if(found&&mask[i]!==2){outer=true;break;}
        }
        // A white wall beginning where the blue tape ends is not a
        // bounded white strip; reject rather than promote a second label.
        if(found&&outer)rails++;
       }
       if(rails===2)supported++;
      }
      if(supported>=4){smear=true;white=supported;valid=5;}
     }
    }
   }
   if(!sharp&&!smear)continue;
   // Follow each observed blue boundary rather than assuming a circular ring.
   // The printed label is a rotated square: its white border is not at one
   // fixed ellipse radius, especially after downsampling.
   if(!smear)for(let k=0;k<16;k++){
    const a=k*Math.PI/8,dx=Math.cos(a),dy=Math.sin(a);let edge=-1;
    for(let rr=0;rr<=Math.max(bw,bh);rr+=.5){
      const xx=Math.floor(x+dx*rr),yy=Math.floor(y+dy*rr);
      if(xx<x0||xx>x1||yy<y0||yy>y1)break;
      if(mask[yy*W+xx]===2)edge=rr;
    }
    if(edge<0)continue;
    let sampled=false,foundWhite=false;
    // Pixel integration moves the apparent blue edge by a fraction of a pixel.
    // Inspect the small expected white band, not one rounded sample location.
    for(let offset=.5;offset<=Math.max(1.5,Math.min(bw,bh)*.35);offset+=.5){
      const rr=edge+offset,xx=Math.floor(x+dx*rr),yy=Math.floor(y+dy*rr);
      if(xx<0||yy<0||xx>=W||yy>=H)continue;sampled=true;
      if(bands){if(bands[yy*W+xx]===2){foundWhite=true;break;}continue;}
      const i=(yy*W+xx)*4,mx=Math.max(d[i],d[i+1],d[i+2]),mn=Math.min(d[i],d[i+1],d[i+2]);
      if(mn>160&&mx-mn<55){foundWhite=true;break;}
    }
    if(sampled)valid++;if(foundWhite)white++;
   }
   if(!smear&&(valid<12||white/valid<.55))continue;
   const near=ends.length?Math.min(...ends.map(p=>Math.hypot(point.x-p[0],(point.y-p[1])*H/W))):0;
   if(near>.10)continue;
   if(region){
     const ratio=H/W;
     const corridor=region.points.some(p=>Math.hypot(point.x-p[0],(point.y-p[1])*ratio)<=region.radius);
     if(!corridor||Math.hypot(point.x-region.hand.x,(point.y-region.hand.y)*ratio)>region.reach)continue;
   }
   candidates.push({point,area,white:white/valid,near,...(smear?{smear:true}:{})});
  }
  if(candidates.length!==1){pending=null;return null;} // Ambiguity is not an identity cue.
  const c=candidates[0],dt=pending?(now-pending.at)/1000:0;
  const coherent=pending&&dt>0&&dt<=.15&&Math.hypot(c.point.x-pending.point.x,(c.point.y-pending.point.y)*H/W)<=Math.max(.05,dt*8)
    &&c.area/pending.area>.2&&c.area/pending.area<5;
  // A smear never starts a marker lock or reacquires it after a gap.
  if(c.smear&&(!coherent||pending?.count<2)){pending=null;return null;}
  const count=coherent?pending.count+1:1,start=coherent?pending.start:now;
  pending={...c,at:now,count,start};
  return count>=2&&now-start>=25?{...c,now,count,source:'blue-white-current-pixels'}:null;
 }
 return {detect,reset};
}
