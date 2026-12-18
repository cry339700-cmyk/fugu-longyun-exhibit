// Geodesic yaw on the plane perpendicular to the rigid head axis.
// A normalized vector lerp stalls at antipodal targets; a signed angular
// update has a defined path and preserves the prior turn sense near 180 deg.
export function noseHeadingStep(cosine,sine,dt,rate,speed,state,maxRate=4*Math.PI){
 if(!(dt>0)||![cosine,sine,dt,rate,speed,maxRate].every(Number.isFinite))return 0;
 const x=Math.max(0,Math.min(1,(speed-.25)/1.25)),gain=x*x*(3-2*x);
 let angle=Math.atan2(sine,cosine);
 if(Math.abs(angle)>Math.PI*11/12){
   const direction=state.sign||Math.sign(sine)||1;
   angle=Math.abs(angle)*direction;
 }else if(Math.abs(angle)>.025)state.sign=Math.sign(angle);
 const step=angle*(1-Math.exp(-dt*Math.max(0,rate)*gain)),budget=Math.max(0,maxRate)*dt;
 return Math.max(-budget,Math.min(budget,step));
}
