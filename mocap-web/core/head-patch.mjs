// Short-horizon image evidence. Templates are structured color samples around
// a previously accepted raw (not extrapolated or smoothed) head endpoint.
export function createHeadPatch(){
 let W=0,H=0,stamp=-Infinity,priorStamp=-Infinity,a=new Uint8Array(),b=new Uint8Array(),tpl=null;
 function reset(){stamp=priorStamp=-Infinity;tpl=null;}
 function feed(img,t){
  if(!Number.isFinite(t)||t<=stamp)return false;
  const {width:w,height:h,data}=img;
  if(!w||!h||!data||data.length<w*h*4)return false;
  if(w!==W||h!==H){reset();W=w;H=h;a=new Uint8Array(W*H);b=new Uint8Array(W*H);}
  priorStamp=stamp;stamp=t;[a,b]=[b,a];
  for(let i=0,j=0;i<a.length;i++,j+=4){
   const r=data[j],g=data[j+1],blue=data[j+2],red=Math.min(r-g,r-blue);
   a[i]=r>=59&&red>=.25*r&&g-blue<.78*(r-g)?red:0;
  }
  return true;
 }
 function remember(p,t){
  if(stamp!==t||!p)return;
  const x=Math.round(p[0]*W-.5),y=Math.round(p[1]*H-.5),ss=Math.max(1,Math.round(W/175));
  const offsets=[];let strong=0,ampl=0,upper=0,left=0,right=0;
  for(let v=-4;v<=4;v++)for(let u=-4;u<=4;u++){
   const dx=u*ss,dy=v*ss,j=y+dy,i=x+dx;
   if(i<0||i>=W||j<0||j>=H)continue;
   const c=a[j*W+i]; offsets.push({dx,dy,c});if(c>=38){strong++;ampl+=c;upper+=v<0;left+=u<0;right+=u>=0;}
  }
  // Need both an actual recognizable red patch and surrounding context.
  if(strong>=10&&strong<offsets.length*.82&&strong<=70&&upper+left+right>strong)
   tpl={t,x,y,offsets,strong,base:ampl/strong};
  else tpl=null;
 }
 function find(f,t,arms,face){
  if(!tpl||!f||stamp!==t||t-tpl.t<=0||t-tpl.t>106||t-priorStamp>85)return null;
  const aspect=H/W;
  const toPx=([x,y])=>[x*W-.5,y*H-.5];
  const [px,py]=toPx(f.pred),[qx,qy]=toPx(f.current),[hx,hy]=toPx([f.hand.x,f.hand.y]);
  const r=Math.min(W*.17,f.radius*W),reach=Math.min(W*.35,(f.reach+.058)*W);
  const veto=(x,y)=>{
   const u=x/W,v=y/W;
   if(face&&((u-face.x)/face.rx)**2+((v-face.y)/face.ry)**2<1)return true;
   for(const [p,q] of arms){
    const ax=q[0]-p[0],ay=(q[1]-p[1])*aspect,dx=u-p[0],dy=v-p[1]*aspect;
    const z=Math.min(1,Math.max(0,(ax*dx+ay*dy)/(ax*ax+ay*ay||1)));
    if(Math.hypot(dx-z*ax,dy-z*ay)<.032)return true;
   }
   return false;
  };
  function score(x,y){
   const move=Math.min(Math.hypot(x-px,y-py),Math.hypot(x-qx,y-qy)+.027*W);
   if(move>r||Math.hypot(x-hx,y-hy)>reach||Math.hypot(x-hx,y-hy)<.015*W||veto(x,y))return null;
   let ta=0,ca=0,tc=0,phot=0,tracked=0,seen=0,touched=0,change=0;
   for(const {dx,dy,c} of tpl.offsets){
    const u=x+dx,v=y+dy;if(u<0||u>=W||v<0||v>=H)continue;
    const z=v*W+u,q=a[z];
    seen++;ta+=c*c;ca+=q*q;tc+=c*q;
    if(c>=38){tracked++;if(q>=25){touched++;phot+=q;if(q>b[z]+10)change++;}}
   }
   if(seen<tpl.offsets.length*.62||tracked<tpl.strong*.60||touched<.61*tracked||change<.43*touched||
      phot/touched<Math.max(28,tpl.base*.30)||ta*ca<1)return null;
   const similarity=tc/Math.sqrt(ta*ca);
   if(similarity<.79)return null;
   return {x,y,score:similarity-.10*move/r+.037*change/touched};
  }
  const x1=Math.max(0,Math.floor(Math.min(px,qx)-r)),x2=Math.min(W-1,Math.ceil(Math.max(px,qx)+r));
  const y1=Math.max(0,Math.floor(Math.min(py,qy)-r)),y2=Math.min(H-1,Math.ceil(Math.max(py,qy)+r));
  const coarse=[];
  for(let y=y1;y<=y2;y+=2)for(let x=x1;x<=x2;x+=2){const p=score(x,y);if(p)coarse.push(p);}
  // A thin patch can fall between two coarse pixels; always evaluate the
  // neighborhoods around both physically supported hypotheses at full pitch.
  for(const [cx,cy] of [[px,py],[qx,qy]])for(let oy=-2;oy<=2;oy++)for(let ox=-2;ox<=2;ox++){
   const x=Math.round(cx)+ox,y=Math.round(cy)+oy;
   if(x<0||x>=W||y<0||y>=H)continue;
   const hit=score(x,y);if(hit)coarse.push(hit);
  }
  coarse.sort((a,b)=>b.score-a.score);
  if(!coarse.length)return null;
  let best=coarse[0];
  for(let j=0;j<Math.min(3,coarse.length);j++)for(let oy=-1;oy<=1;oy++)for(let ox=-1;ox<=1;ox++){
   const x=coarse[j].x+ox,y=coarse[j].y+oy;
   if(x<0||x>=W||y<0||y>=H)continue;
   const p=score(x,y);if(p&&p.score>best.score)best=p;
  }
  const rival=coarse.find(p=>Math.hypot(best.x-p.x,best.y-p.y)>Math.max(5,W*.038));
  if(best.score<.79||rival&&best.score-rival.score<.055)return null;
  return {point:[(best.x+.5)/W,(best.y+.5)/H],score:best.score};
 }
 return {reset,feed,remember,find};
}
