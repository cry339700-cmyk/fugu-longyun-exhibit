const distance=(a,b,k)=>Math.hypot(a[0]-b[0],(a[1]-b[1])*k);
const point=p=>Array.isArray(p)&&p.length>=2&&Number.isFinite(p[0])&&Number.isFinite(p[1]);
// Classify a collapsed in-frame red ribbon segment, not a missing dragon.
// This is only a possibility until a unique current-image patch supports
// the same head. Do not infer a target from extrapolation alone.
export function fragmentMismatch(track,prior,ratio,age){
 if(!Number.isFinite(ratio)||ratio<.3||ratio>2.2||!(age>=16&&age<=58)||
    track?.parts?.length!==1||track.headHint||track.headMarker||!point(prior?.raw)||
    !(prior.len>=.15&&prior.area>=.005&&track.len>=.09&&track.len<prior.len*.65&&
       track.area>=prior.area*.37&&track.area<prior.area*.73))return null;
 const a=track.curve?.[0],b=track.curve?.at(-1);
 if(!point(a)||!point(b)||distance(a,b,ratio)<.034||
    Math.min(distance(a,prior.raw,ratio),distance(b,prior.raw,ratio))<.051||
    Math.max(distance(a,prior.raw,ratio),distance(b,prior.raw,ratio))<.100)return null;
 return {a,b,old:prior.raw,ratio};
}
export function provedFragmentHead(f,hit,hand,reach){
 const p=hit?.point,k=f?.ratio;
 if(!f||!point(p)||!(hit.score>=.925)||!hand||!Number.isFinite(reach)||
    p[0]<.012||p[0]>.988||p[1]<.012||p[1]>.988)return null;
 const move=distance(p,f.old,k);
 if(move<.009||move>.070||distance(p,[hand.x,hand.y],k)>reach+.025||
    Math.min(distance(p,f.a,k),distance(p,f.b,k))<Math.max(.080,move+.050))return null;
 return p;
}
