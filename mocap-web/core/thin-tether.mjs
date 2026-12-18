export function redCordCue(img,hand,ends) {
 const {width:w,height:h,data:d}=img;
 if(!d||!hand||ends?.length!==2||w<32||h<32)return null;
 const ax=hand.x*w-.5,ay=hand.y*h-.5;
 function branch([u,v]){
  const dx=u*w-.5-ax,dy=v*h-.5-ay,len=Math.hypot(dx,dy);
  if(!(len>=.075*w&&len<=.52*w))return null;
  const nx=-dy/len,ny=dx/len,half=Math.max(6,Math.round(w*.075)),pitch=Math.max(2,w*.014),wide=Math.max(3.5,w*.029);
  const stride=1+2*half,n=Math.max(16,Math.min(33,Math.ceil(len*.64))),mem=new Float32Array(n*stride), clean=new Float32Array(n*stride);
  const loc=(x,y)=>(Math.round(x)+Math.round(y)*w)*4;
  const lum=i=>(54*d[i]+183*d[i+1]+19*d[i+2])/256;
  const red=i=>((1.2*d[i]-.9*d[i+1]-.3*d[i+2]))/Math.max(38,lum(i));
  const fabric=i=>d[i]-d[i+1]>24&&d[i]-d[i+2]>43||
    d[i]>=117&&d[i+1]>=89&&d[i+1]-d[i+2]>38;
  for(let j=0;j<n;j++){
   const s=.17+.72*j/(n-1),x=ax+dx*s,y=ay+dy*s;
   for(let k=-half;k<=half;k++){
    const a=x+k*nx,b=y+k*ny;
    if(a<wide+2||b<wide+2||a>=w-wide-2||b>=h-wide-2)continue;
    const m=loc(a,b),ls=loc(a-pitch*nx,b-pitch*ny),rs=loc(a+pitch*nx,b+pitch*ny);
    const contrast=Math.min(lum(ls),lum(rs))-lum(m),chroma=red(m)-Math.max(red(ls),red(rs));
    if(contrast>=3&&red(m)>=.11&&chroma>=.035){
      const pos=j*stride+k+half;
      mem[pos]=Math.min(1,(contrast+6)/35)*Math.min(1,(chroma-.025)/.16);
      clean[pos]=(+!fabric(loc(a-wide*nx,b-wide*ny))+ +!fabric(loc(a+wide*nx,b+wide*ny)))/2;
    }
   }
  }
  const widthFactor=w/192;
  let best={score:0,visible:0,early:0,middle:0,late:0,run:0,contrast:0,free:0};
  for(const from of [-10,-7,-4,-1,2,5,8,11])for(const to of [-7,-4,-2,0,2,4,7])for(const bow of [-10,-6,-3,0,3,6,10]){
   let run=0,long=0,sum=0,visible=0,unpaved=0;const passed=[0,0,0],count=[0,0,0];
   for(let j=0;j<n;j++){
    const s=.17+.72*j/(n-1),k=Math.round(widthFactor*((1-s)*from+s*to+4*s*(1-s)*bow));
    const z=Math.min(2,Math.floor(j*3/n)),p=Math.abs(k)<=half?mem[j*stride+k+half]:0;
    count[z]++;sum+=p;
    if(p>=.17){run++;long=Math.max(run,long);passed[z]++;visible++;
       unpaved+=clean[j*stride+k+half];
    }else run=0;
   }
   const [early,middle,late]=passed.map((v,i)=>v/count[i]);const span=Math.min(early,middle,late);
   const score=.64*sum/n+.20*span+.10*long/n+.06*late;
   if(score>best.score)best={score,visible:visible/n,early,middle,late,run:long/n,contrast:sum/n,free:unpaved/(visible||1)};
  }
  return best;
 }
 const a=branch(ends[0]),b=branch(ends[1]);return [a,b];
}
