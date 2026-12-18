import {confirmedTurn} from './confirmed-turn.mjs';
import {OpticalDisplayReady} from './optical-display-ready.mjs';
import {connectedExtension,extensionContinues} from './interior-endpoint.mjs';
import {agreeSwing} from './fast-head-response.mjs';
import {fragmentMismatch,provedFragmentHead} from './fragment-head.mjs';
import {CapturePoseHistory} from './capture-pose-history.mjs';
import {StartupPair} from './startup-pair.mjs';
import {redCordCue as thinRedCordCue} from './thin-tether.mjs';
import {observedLoop} from './loop-ribbon.mjs';
// 无界面核心:把网页版 hanfu.js 里“识别结果 → 人物骨骼 + 龙”的调度逻辑搬到这里,不依赖浏览器。
// 真正干活的四个文件(mocap/hanfu-avatar.js、dragon.js、dragon-track.js、live-core.js)是网页版原样拷过来的(tools/sync-core.sh),
// 这里只负责把它们串起来,所有时间都由调用方传入(now,毫秒),所以同样的输入一定得到同样的输出(可以和网页版逐帧对照)。
//
// 用法:
//   const core = await createCore();
//   core.onPose({ t, now, w, h, lm, wl })          人体识别结果:t = 这一帧的采集时刻,now = 结果到达时刻(毫秒,同一个时钟)
//   core.onHands({ t, now, hands: [{ lm, wl }] })   手部识别结果(整幅画面里找到的手,最多两只)
//   core.onDragonImage({ now, w, h, img })          缩小到 192 宽的画面(img = { data: RGBA, width, height }),用来按颜色找真龙
//   const f = core.frame(now)                       每个画面帧调一次,返回 Float32Array:每个节点 10 个数 + 绳子点(和 unity-stream.js 同一格式)
import {curvedRopeCue,redCordCue} from './rope-ridge.mjs';
import fs from "node:fs";
import { ArmDirectionFilter, refineObservedArm } from "./arm-direction.mjs";
import { WristDrive, observedGrip, gripEvidence } from "./wrist-drive.mjs";
import { measureStraightLine } from "./straight-guide.mjs";
import { createHeadPatch } from "./head-patch.mjs";
import { createBlueMarker } from "./blue-marker.mjs";
import { createCurveGuide } from "./curve-guide.mjs";
import { createIdle, createPresence, poseQuality, createCalibration, measureBody } from "./mocap/presence.mjs";
import { createStylizer, bodyFrame, ARMS } from "./mocap/stylize.mjs";
import { createMoveLibrary, solveArm, MOVES } from "./mocap/moves.mjs";
import { makeRig, fusePose } from "./triangulate.mjs";
import path from "node:path";
import { fileURLToPath } from "node:url";

// GLTFLoader 在 Node 里解析 glb 需要的两个小垫片(贴图不用,给个空壳)
globalThis.self ??= globalThis;
globalThis.createImageBitmap ??= async () => ({ width: 2, height: 2, close() {} });
const THREE = await import("three");
const { GLTFLoader } = await import("three/addons/loaders/GLTFLoader.js");
const { Avatar } = await import("./mocap/hanfu-avatar.js");
const { buildDragon } = await import("./mocap/dragon.js");
// 龙的物理默认用 Rapier(@dimforge/rapier3d-compat,WASM);HANFU_RAPIER=0 或加载失败 → 原来的 Verlet(逐字节不变)。
// 2026-11-18 实拍重放 34 分钟:显示龙头抖动 1.9 → 1.7 mm、绳子持平且更顺;参考舞龙样本龙形误差 4.7 → 3.6、龙身穿进人体的帧 92% → 27%。
// 代价:核心每帧多约 1.6 ms(单独的 node 进程,不占渲染)
let RAPIER = null;
if (process.env.HANFU_RAPIER !== "0") { try { RAPIER = (await import("@dimforge/rapier3d-compat")).default; await RAPIER.init(); console.log("RAPIER " + RAPIER.version() + " dragon physics"); } catch (e) { console.error("RAPIER init failed, using Verlet: " + e.message); RAPIER = null; } }
import { SILK, applySilk } from "./mocap/silk.mjs";
import { TurnTracker, applyHyp } from "./mocap/turn-track.mjs";
const { createDragonTracker, faceExclusion } = await import("./mocap/dragon-track.js");
const { JointFilter, GROUPS } = await import("./mocap/live-core.js");
const { InputGuard, GripStabilizer, PROP_DEFAULTS } = await import("./mocap/prop-stabilizer.mjs");

const HERE = path.dirname(fileURLToPath(import.meta.url));
async function loadGLB(file) {
  const b = fs.readFileSync(file);
  return await new GLTFLoader().parseAsync(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength), "");
}

class OneEuro {
  constructor(mc = 1.5, beta = 0.6) { this.mc = mc; this.beta = beta; this.x = null; this.dx = 0; this.t = 0; }
  static a(c, dt) { return 1 / (1 + 1 / (2 * Math.PI * c) / dt); }
  f(v, t) {
    if (this.x == null || t <= this.t) { this.x = v; this.t = t; return v; }
    const dt = t - this.t; this.t = t;
    this.dx += ((v - this.x) / dt - this.dx) * OneEuro.a(1, dt);
    this.x += (v - this.x) * OneEuro.a(this.mc + this.beta * Math.abs(this.dx), dt);
    return this.x;
  }
}
const SWAP = (() => { const m = Array.from({ length: 33 }, (_, i) => i); [[1, 4], [2, 5], [3, 6], [7, 8], [9, 10]].forEach(([a, b]) => { m[a] = b; m[b] = a; }); for (let i = 11; i < 33; i += 2) { m[i] = i + 1; m[i + 1] = i; } return m; })();
const CAM_BONE = { 0: "head", 11: "upper_arm_L", 12: "upper_arm_R", 13: "forearm_L", 14: "forearm_R", 15: "hand_L", 16: "hand_R", 23: "thigh_L", 24: "thigh_R", 25: "shin_L", 26: "shin_R", 27: "foot_L", 28: "foot_R" };

// Match video observations with less lag without changing camera tracking or
// extrapolating missing measurements. Keep the rope and the cloth physical.
const DEMO_HEAD = Object.freeze({gain:1.12,smooth:.024});
export function demoHeadResponse(allowed,isVideo,age) {
  return allowed&&isVideo&&Number.isFinite(age)&&age>=0&&age<=72?DEMO_HEAD:null;
}

// A bent or U-shaped ribbon may have an undecidable principal-axis hand
// projection while its measured ends have an unambiguous tether ordering.
export function arcTetherEvidence(raw,hand,ratio,scale,rope) {
  const p=raw?.parts?.[0], c=raw?.curve;
  if(!hand||!p?.rgb||raw.parts.length!==1||!Array.isArray(c)||c.length<7||p.still>.42||
     raw.area<.009||!(scale>.08)||raw.len/scale<.97||raw.len/scale>3.25||
     p.rgb[0]-p.rgb[1]<29||p.rgb[0]-p.rgb[2]<48) return false;
  const hd=a=>Math.hypot(a[0]-hand.x,(a[1]-hand.y)*ratio);
  const a=c[0],b=c.at(-1),l=hd(a),r=hd(b);
  const bend=Math.hypot(a[0]-b[0],(a[1]-b[1])*ratio)/raw.len;
  return bend<.89&&Math.abs(l-r)/scale>.25&&Math.min(l,r)/scale>.17&&Math.min(l,r)/scale<rope+.28;
}
export function sampleNearWrongGrip(raw,previous,hand,ratio,scale,age,isFresh) {
  const p=raw?.parts?.[0], a=raw?.curve?.[0], b=raw?.curve?.at(-1);
  if(!p||!a||!b||!hand||!previous?.p||!previous?.area||!isFresh||
    !(scale>.08)||raw.area>.0055||raw.area>previous.area*.27||
    !(age>=19&&age<=53)||raw.len/scale>.56) return false;
  const dist=(a,b)=>Math.hypot(a[0]-b[0],(a[1]-b[1])*ratio)/scale;
  const g=[hand.x,hand.y];
  return Math.min(dist(a,g),dist(b,g))<.22&&
     Math.max(dist(a,g),dist(b,g))<.52&&
     Math.min(dist(a,previous.p),dist(b,previous.p))>.44;
}

const ARC_HEAD_RESPONSE=Object.freeze({gain:1.30,smooth:.012});
export function recentArcHead(measured,filtered,age) {
  if(!measured||!filtered||!Number.isFinite(age)||age<0||age>=58||
     ![...measured,...filtered].every(Number.isFinite))return null;
  const blend=.65*Math.min(1,(58-age)/18);
  // Interpolate only between two views of the SAME current observation. Never
  // estimate a target after an image has failed or is no longer fresh.
  return [filtered[0]+(measured[0]-filtered[0])*blend,filtered[1]+(measured[1]-filtered[1])*blend];
}
export function chooseClippedCordHead(raw,img,hand,ratio,scale,reach) {
  if(!raw?.curve?.length||!hand||!(scale>.08)||raw.parts?.length!==1||
     raw.parts[0].still>.56||raw.len/scale<.11||raw.len/scale>.65||
     !(raw.area>=.0018&&raw.area<=.026))return null;
  const rgb=raw.parts[0].rgb;
  if(!rgb||rgb[0]-rgb[1]<33||rgb[0]-rgb[2]<43)return null;
  const ends=[raw.curve[0],raw.curve.at(-1)];
  const edge=([x,y])=>[x,1-x,y*ratio,(1-y)*ratio];
  const border=ends.map(edge).map(a=>Math.min(...a));
  const i=+(border[1]>border[0]),b=1-i;
  if(border[i]<.051||border[b]>.026)return null;
  const dist=([x,y])=>Math.hypot(x-hand.x,(y-hand.y)*ratio);
  const near=dist(ends[i]),far=dist(ends[b]);
  if(near/scale<.15||near/scale>reach+.19||(far-near)/scale<.12)return null;
  const cue=redCordCue(img,hand,ends),a=cue?.[i],rival=cue?.[b];
  if(!a||a.score<.32||a.visible<.48||Math.min(a.early,a.middle,a.late)<.18||
     a.score-(rival?.score??0)<.097)return null;
  return {p:ends[i],edge:edge(ends[b]).indexOf(border[b]),score:a.score};
}

export function verifyClippedAdvance(next,previous,t,ratio) {
  return !!(next?.p&&previous?.p&&previous.edge===next.edge&&t-previous.t>=14&&t-previous.t<=68&&
    Math.hypot(next.p[0]-previous.p[0],(next.p[1]-previous.p[1])*ratio)<=.16);
}

// A single connected ribbon can start near the hand in its MIDDLE.
 // Its second graph sweep supplies both real silhouette tips. Fresh wrist
 // evidence, bounded rope reach and several connected framewise observations
 // are required before treating just one tip as measured.
export function diameterHeadCandidate(raw,hand,aspect,scale,rope){
  const q=raw?.diameter, p=raw?.parts?.[0], c=q?.curve;
  if(!p||raw.parts.length!==1||!hand||!(scale>.12)||!(aspect>0)||!(rope>.1)||
     raw.area<.031||p.still>.37||p.rgb[0]-p.rgb[1]<44||p.rgb[0]-p.rgb[2]<62||
     !c||c.length<10||q.len/scale<1.0||q.len/scale>3.6)return null;
  const dst=(a,b)=>Math.hypot(a[0]-b[0],(a[1]-b[1])*aspect);
  const a=c[0],b=c.at(-1),da=dst(a,[hand.x,hand.y]),db=dst(b,[hand.x,hand.y]);
  const head=da<=db?a:b;
  if(Math.abs(da-db)/scale<.105||Math.min(da,db)/scale>rope+.195||
     Math.min(da,db)/scale<.16||head[0]<.027||head[0]>.973||head[1]<.02||head[1]>.98)return null;
  return {p:head,ratio:aspect,len:q.len,area:raw.area,wrist:[hand.x,hand.y]};
}
export function coherentDiameterTip(a,b,c){
  if(!a||!b||!c||c.t-b.t<15||c.t-b.t>65||b.t-a.t<15||b.t-a.t>65||
     Math.abs(a.ratio-c.ratio)>.001||Math.abs(b.ratio-c.ratio)>.001)return false;
  const ratio=c.ratio;
  const dx=b.p[0]-a.p[0],dy=(b.p[1]-a.p[1])*ratio,ex=c.p[0]-b.p[0],ey=(c.p[1]-b.p[1])*ratio;
  const ab=Math.hypot(dx,dy),bc=Math.hypot(ex,ey);
  const lo=.030,hi=.195;
  if(ab<lo||bc<lo||ab>hi||bc>hi||dx*ex+dy*ey<.28*ab*bc)return false;
  return Math.max(a.len,b.len,c.len)<1.55*Math.min(a.len,b.len,c.len)&&
         Math.max(a.area,b.area,c.area)<1.65*Math.min(a.area,b.area,c.area);
}

export function primaryEndpointStuck(previousTip,lastTip,previousFull,lastFull,wrist,ratio){
  const a=previousFull?.raw,b=lastFull?.raw;
  if(!previousTip||!lastTip||!a||!b||!wrist||previousTip.t!==previousFull.t||lastTip.t!==lastFull.t)return false;
  // Only displace a guide already shown to be stuck inside the detected
  // silhouette while the actual end continues travelling on that silhouette.
  const dst=(p,q)=>Math.hypot(p[0]-q[0],(p[1]-q[1])*ratio);
  if(dst(a,b)>.065||dst(previousTip.p,lastTip.p)<.075||
     dst(a,previousTip.p)<.18||dst(b,lastTip.p)<.22||
     Math.min(previousTip.area,lastTip.area)<.047)return false;
  return true;
}

// Full admission can still accept a stale-looking interior point. Require
// three independent current silhouettes, two previously stuck main samples,
// and increasing position separation before using a head-only observation.
export function admittedEndpointStillStuck(previousTip,tip,previousRaw,currentRaw,ratio){
  if(!previousTip?.p||!tip?.p||!previousRaw||!currentRaw||!(ratio>0))return false;
  const dst=(a,b)=>Math.hypot(a[0]-b[0],(a[1]-b[1])*ratio);
  const last=dst(previousRaw,previousTip.p),current=dst(currentRaw,tip.p);
  return current>=.35&&current-last>=.047&&dst(previousRaw,currentRaw)<=.043&&
         Math.min(previousTip.area,tip.area)>=.050;
}

// A slow/late tick alone is not proof of a missing camera image. This
// admits a new optical measurement only when the two sides of a short
// timing gap independently agree in direction, speed and red shape.
export function coherentDiameterAcrossGap(a,b,c,joining=false){
  if(!a?.p||!b?.p||!c?.p||!(c.ratio>0)||
    Math.abs(a.ratio-c.ratio)>.001||Math.abs(b.ratio-c.ratio)>.001)return false;
  const t0=b.t-a.t,t1=c.t-b.t,short=Math.min(t0,t1),long=Math.max(t0,t1);
  if(!(short>=20&&short<=52&&long>=56&&long<=107)||
    (!joining&&(t1!==long||long<1.5*short||long>3.6*short)))return false;
  const x=b.p[0]-a.p[0],y=(b.p[1]-a.p[1])*c.ratio;
  const u=c.p[0]-b.p[0],v=(c.p[1]-b.p[1])*c.ratio;
  const l0=Math.hypot(x,y),l1=Math.hypot(u,v),rel=(l1/t1)/(l0/t0);
  if(!(Math.min(l0,l1)>=.059&&Math.max(l0,l1)<=.263&&
      rel>=.54&&rel<=1.55&&x*u+y*v>=.70*l0*l1))return false;
  return Math.min(a.area,b.area,c.area)>=.048&&
    Math.max(a.area,b.area,c.area)<=1.39*Math.min(a.area,b.area,c.area)&&
    Math.max(a.len,b.len,c.len)<=1.39*Math.min(a.len,b.len,c.len);
}

export function gapMidpointProof(a,b,c,fullA,fullB,fullC) {
  if(!fullA?.raw||!fullB?.raw||!fullC?.raw||a?.t!==fullA.t||
    b?.t!==fullB.t||c?.t!==fullC.t||!coherentDiameterAcrossGap(a,b,c))return false;
  const d=(p,q)=>Math.hypot(p[0]-q[0],(p[1]-q[1])*c.ratio);
  const before=d(fullA.raw,a.p), old=d(fullB.raw,b.p), now=d(fullC.raw,c.p);
  // Briefly missing RGB grants no motion. The last two primary endpoints
  // must actually lag inside the red body, after earlier tip agreement.
  return before<=.092&&old>=.188&&now>=.350&&now-old>=.080&&
      d(fullB.raw,fullC.raw)<=.043&&d(fullA.raw,fullB.raw)>=.067;
}

// A tethered end can reverse screen-X while its angle around the wrist
// keeps advancing. Check independently measured, wrist-relative angles;
// never interpolate or extrapolate an RGB observation for the missing slot.
export function diameterWristArc(a,b,c){
  if(!a?.wrist||!b?.wrist||!c?.wrist||!(c.ratio>0)||
     Math.abs(a.ratio-c.ratio)>.001||Math.abs(b.ratio-c.ratio)>.001)return false;
  const t0=b.t-a.t,t1=c.t-b.t;
  if(!(Math.min(t0,t1)>=19&&Math.max(t0,t1)>=57&&Math.max(t0,t1)<=100&&t0+t1<=164)||
     Math.min(a.area,b.area,c.area)<.047||
     Math.max(a.area,b.area,c.area)>1.54*Math.min(a.area,b.area,c.area)||
     Math.max(a.len,b.len,c.len)>1.49*Math.min(a.len,b.len,c.len))return false;
  const vs=[a,b,c].map(q=>[q.p[0]-q.wrist[0],(q.p[1]-q.wrist[1])*c.ratio]);
  const radius=vs.map(v=>Math.hypot(...v));
  if(!radius.every(r=>r>=.108&&r<=.395)||
     Math.max(...radius)>2.25*Math.min(...radius)||
     Math.abs(radius[0]-radius[1])/t0>.00245||
     Math.abs(radius[1]-radius[2])/t1>.00245)return false;
  const signed=(v,w)=>Math.atan2(v[0]*w[1]-v[1]*w[0],v[0]*w[0]+v[1]*w[1]);
  const x=signed(vs[0],vs[1]),y=signed(vs[1],vs[2]);
  if(x*y<=0||Math.min(Math.abs(x),Math.abs(y))<.155||
     Math.max(Math.abs(x),Math.abs(y))>.88)return false;
  const u=Math.abs(x)/t0,v=Math.abs(y)/t1;
  return Math.min(u,v)>=.00325&&Math.max(u,v)<=.020&&v/u>=.36&&v/u<=2.55;
}

export function arcGapMidpointProof(a,b,c,first,last,raw){
  if(!first?.raw||!last?.raw||!raw||a?.t!==first.t||b?.t!==last.t||
     !diameterWristArc(a,b,c))return false;
  const d=(p,q)=>Math.hypot(p[0]-q[0],(p[1]-q[1])*c.ratio);
  const before=d(a.p,first.raw),old=d(b.p,last.raw),next=d(c.p,raw);
  return before<=.095&&old>=.185&&next>=.347&&next-old>=.071&&
    d(last.raw,raw)<=.042&&d(first.raw,last.raw)>=.065;
}

// Main path can suddenly attach to a fold while the optical endpoint
// continues its previously agreed swing. Treat the first such reversal
// as evidence only if both independent tips agreed with two earlier mains.
export function earlyTipIdentity(a,b,c,fa,fb,fc) {
  if(!fa?.raw||!fb?.raw||!fc?.raw||
     fa.t!==a?.t||fb.t!==b?.t||fc.t!==c?.t||!coherentDiameterTip(a,b,c))return false;
  const v=(p,q)=>[q[0]-p[0],(q[1]-p[1])*c.ratio];
  const d=(p,q)=>Math.hypot(...v(p,q));
  const u=v(fa.raw,fb.raw), n=v(fb.raw,fc.raw), t=v(b.p,c.p);
  const U=Math.hypot(...u),N=Math.hypot(...n),T=Math.hypot(...t),dot=(x,y)=>x[0]*y[0]+x[1]*y[1];
  return Math.min(a.area,b.area)>=.047&&c.area>=.054&&d(fa.raw,a.p)<.084&&d(fb.raw,b.p)<.084&&
         d(fc.raw,c.p)>=.214&&U>=.058&&N>=.075&&
         dot(u,t)>=.68*U*T&&dot(n,t)<=-.43*N*T;
}
export function earlyTipContinues(a,b,c,previous,current,backupAt) {
  if(!previous?.raw||!current?.raw||!Number.isFinite(backupAt)||
     b?.t!==backupAt||!coherentDiameterTip(a,b,c)||current.t!==c.t||previous.t!==b.t)return false;
  const d=(p,q)=>Math.hypot(p[0]-q[0],(p[1]-q[1])*c.ratio);
  const x=d(previous.raw,b.p),y=d(current.raw,c.p);
  return x>=.214&&y>=.288&&y-x>=.053&&d(previous.raw,current.raw)<.046&&Math.min(b.area,c.area)>=.054;
}

export async function createCore(o = {}) {
  const dir = o.models || path.join(HERE, "models");
  // 选项 = 网页上的那些开关(默认值和网页一致)
  const opt = Object.assign({ mirror: true, holdHand: "R", natural: true, stableHoldingArm: true, walk: true, jump: process.env.HANFU_JUMP !== "0", propStable: process.env.HANFU_PROP_STABLE !== "0", propFilter: process.env.HANFU_PROP_FILTER !== "0", dragonCap: true, armDistractor: true, autoSize: true, handKeep: 650, paused: false, blueMarker: false, bodyLen: 2.2 }, o.options || {});

  // ---- 人物与甩龙(和 hanfu.js 同样的参数)
  // 人物:默认福珑儿(R12.1,avatar2/scripts/export_fulonger.py 从 .blend 导出,发顶 1.63 m);HANFU_AVATAR=hanfu → 旧的汉服少女。
  // Unity 启动 core 时按场景里显示的人物设这个变量(AvatarSwitch.cs),两边用同一个 glb,骨骼名一一对应
  const AV = process.env.HANFU_AVATAR === "hanfu" || !fs.existsSync(path.join(dir, "fulonger.glb")) ? "hanfu" : "fulonger";
  const gA = await loadGLB(path.join(dir, `${AV}.glb`)), J = JSON.parse(fs.readFileSync(path.join(dir, `${AV}-joints.json`), "utf8"));
  const AVM = (() => { try { return JSON.parse(fs.readFileSync(path.join(dir, `${AV}-model.json`), "utf8")); } catch { return {}; } })();
  const root = gA.scene; root.updateMatrixWorld(true);
  const avatar = new Avatar(root, J, AVM);
  console.log(`AVATAR ${AV} bones=${avatar.order.length} follow=${avatar.followSet.size}`);
  const SPRING = { upper_arm: { f: 9, z: 0.62 }, forearm: { f: 9, z: 0.55 }, hand: { f: 8, z: 0.5 }, shoulder: { f: 4, z: 0.7 },
                   chest: { f: 3.6, z: 0.62 }, spine: { f: 3.2, z: 0.66 }, neck: { f: 3, z: 0.6 }, head: { f: 3, z: 0.55 }, hips: { f: 4.5, z: 0.8 } };
  avatar.holdGrip = 0.9;
  avatar.maxHipRoll = 14 * Math.PI / 180;
  avatar.maxHipYaw = 40 * Math.PI / 180;       // 身体最多转 40°(面向镜头表演)
  if (process.env.HANFU_TURN !== "0") avatar.neckMax = 65 * Math.PI / 180;
  if (process.env.HANFU_ARM_TWIST !== "0") avatar.twistClamp = 30 * Math.PI / 180;   // 手臂拧转限幅(HANFU_ARM_TWIST=0 关),见 hanfu-avatar.js clampTwist   // 开转身跟踪时:头相对胸最多转 65°(背身时 lite 的脸是猜的,头会被算成拧到身后)
  avatar.criticalSpring=true;
  // 第八轮「转身抽搐」:torsoNoJump(HANFU_TORSO_NOJUMP=0 关)躯干 / 头误差大时不再一步追六成;fingerLocal(HANFU_FINGER_LOCAL=0 关)手指跟着平滑后的手掌
  avatar.torsoNoJump = process.env.HANFU_TORSO_NOJUMP !== "0";
  avatar.fingerLocal = process.env.HANFU_FINGER_LOCAL !== "0";
  // 第九轮「还在抽搐」(HANFU_STEADY9=0 全关;各项单独关:HANFU_LEG_SPRING / HANFU_SPINE2_SPRING / HANFU_SHOULDER_NOJUMP / HANFU_ARM_CRIT / HANFU_ROOT_SPRING / HANFU_HAIR_STEADY = 0)
  //   腿:临界阻尼二阶 6 Hz(以前一阶追目标,转身时识别的腿一帧跳 50–86°,速度跟着突变);福珑儿脊柱中节 spine_2 加弹簧(以前没有,比上下两节快,躯干一转中段先折);
  //   锁骨:不再「误差 > 69° 一步追六成」;握龙手臂:临界阻尼,看不清 / 转身时频率最多降 20%;人物整体水平位置:二阶跟随;头发:变步长子步 + 平滑跟头 + 脸边发丝更硬
  const ST9 = (k) => process.env.HANFU_STEADY9 !== "0" && process.env[k] !== "0";
  if (ST9("HANFU_LEG_SPRING")) { const ls = { f: 6, z: 1 }; Object.assign(SPRING, { thigh: ls, shin: ls, foot: ls }); }
  if (ST9("HANFU_SPINE2_SPRING")) Object.assign(SPRING, { spine_2: { f: 3.4, z: 0.64 }, chest_2: { f: 3.6, z: 0.62 } });   // 汉服少女躯干 5 节,chest_2 同样没弹簧
  avatar.shoulderNoJump = ST9("HANFU_SHOULDER_NOJUMP");
  avatar.hairSteady = ST9("HANFU_HAIR_STEADY");
  const ARM9 = ST9("HANFU_ARM_CRIT"), ROOT9 = ST9("HANFU_ROOT_SPRING");
  // 第十一轮「先把人的动作跟上」(HANFU_FOLLOW11=0 全关;单独关:HANFU_ROOT_FAST / HANFU_ARM_LEAD = 0),见 ROOT9 和 ARM_LEAD 两处
  const F11 = (k) => process.env.HANFU_FOLLOW11 !== "0" && process.env[k] !== "0";
  const ROOT11 = F11("HANFU_ROOT_FAST"), ARM_LEAD = F11("HANFU_ARM_LEAD") ? { prev: new Float64Array(99), v: new Float64Array(99), ok: false } : null;
  // 第七轮:按客户视频训练的手臂滤波参数(HANFU_ARM_TUNE=0 关;只在防抖滤波开着时用)。诊断和训练见 ~/dragon-recover/turn/patch_arm7.py
  // ad = 手臂方向滤波(arm-direction.mjs tune);styOff = 哪只手臂不过风格化弹簧;hold / free = 握龙 / 另一只手臂的骨骼弹簧;jcm / jcb = 关节滤波 calm 那只手臂的截止频率
  const ARMT = process.env.HANFU_ARM_TUNE !== "0" ? { ad: { mc: 3.021, beta: 1.531, dc: 8.578, cap: 0.035, capG: 1.418, cmc: 3.678, cbeta: 2.558, fcap: 0.075, fcapG: 0.537 },
      styOff: "both", armSpring: null, hold: { f: 5.858, z: 0.774 },
      free: { upper_arm: { f: 6.615, z: 1.1082999999999998 }, forearm: { f: 6.615, z: 1.12825 }, hand: { f: 5.88, z: 1.1425 } }, jcm: 1.367, jcb: 11.225 } : null;
  avatar.springFn = (n) => {
    if(!opt.natural)return undefined;
    const kind=n.replace(/_[LR]$/, "");
    if(opt.stableHoldingArm&&avatar.hold[n.slice(-1)]&&/^(upper_arm|forearm|hand)$/.test(kind)){
      // 第九轮 HANFU_ARM_CRIT:临界阻尼(z = 1 走闭式解,速度连续),这只手臂的不可靠程度 u(转身 / 肘腕看不清,见 spinArms)越高频率越低,最多 −20%
      if (ARM9 && ARMT && PROP.on()) { const u = SPINARM.u[n.slice(-1) === "L" ? 0 : 1]; return { f: ARMT.hold.f * (1 - 0.2 * u), z: 1 }; }
      return ARMT&&PROP.on()?ARMT.hold:{f:8,z:1};
    }
    return ARMT&&PROP.on()&&ARMT.free[kind]||SPRING[kind];
  };
  const LEAD = { extra: 0.04 };
  // 第十轮:不握龙那只手臂的目标在两次识别之间摊开(HANFU_FREE_ARM_EASE=0 关),见 frame() 里 FREE_EASE
  const FREE_EASE = process.env.HANFU_FREE_ARM_EASE !== "0" ? { jt: null, at: 0, T: 0.033, O: new Float64Array(99), raw: new Float64Array(99), ok: false } : null;
  const armDirection = new ArmDirectionFilter();
  const jf = new JointFilter(33, 0.12), Pbuf = new Float64Array(99), Ppred = new Float64Array(99);
  // 道具防抖层(见 mocap/prop-stabilizer.mjs)。opt.propStable = false(HANFU_PROP_STABLE=0)→ 整层不参与,和以前完全一样;
  // opt.propFilter = false(HANFU_PROP_FILTER=0)→ 只关掉滤波部分(输入防跳、手臂死区、握把平滑),物理部分照常,对比用
  const propCfg = (() => { try { return JSON.parse(process.env.HANFU_PROP_GUARD_JSON || "{}"); } catch { return {}; } })();   // 调参对比用
  const PROP = { guard: new InputGuard(propCfg), grip: new GripStabilizer(propCfg), on: () => opt.propStable !== false && opt.propFilter !== false,
                 raw: new THREE.Vector3(), smooth: new THREE.Vector3(), rawOk: false };
  // 物理部分(propStable 开):抗弯 bodyStiff 0.03(消掉静止时龙尾 6 Hz 的小弹跳;0.15 在 app 里舞动时龙头加速度比原样高约 25%,0.03 基本持平;迭代翻倍也能消,但碰撞计算跟着翻倍、核心每帧慢近 3 倍)、
  // 静止入睡、最大速度、握龙手臂不和龙头挤。HANFU_PROP_PHYSICS=0 → 只关掉物理部分。切换时整组改回原值;外面手动改过的参数(测试 / HANFU_DRAGON_P)不覆盖
  const PROP_PHYS = { on: { bodyStiff: 0.03, restSleep: 8, maxSpeed: 18, ignoreHoldArm: 4 }, off: { bodyStiff: 0, restSleep: 0, maxSpeed: 0, ignoreHoldArm: 0 }, state: null };
  if (process.env.HANFU_PROP_PHYS_JSON) try { Object.assign(PROP_PHYS.on, JSON.parse(process.env.HANFU_PROP_PHYS_JSON)); } catch (e) { console.error("HANFU_PROP_PHYS_JSON: " + e.message); }   // 调参对比用
  function propPhysSync() {
    const on = opt.propStable !== false && process.env.HANFU_PROP_PHYSICS !== "0";
    if (PROP_PHYS.state === on) return;
    if (PROP_PHYS.state == null) for (const k in PROP_PHYS.on) if (!(k in PROP_PHYS.off)) PROP_PHYS.off[k] = dragon.params[k];   // 覆盖里多出来的参数:原值就是关时的值
    const from = PROP_PHYS[PROP_PHYS.state ? "on" : "off"], to = PROP_PHYS[on ? "on" : "off"];
    for (const k in to) if (PROP_PHYS.state == null ? dragon.params[k] === PROP_PHYS.off[k] || dragon.params[k] === undefined : dragon.params[k] === from[k]) dragon.params[k] = to[k];
    PROP_PHYS.state = on;
  }
  // 手臂 / 腿的预测(滤波开时):腿不再往前推;手臂方向由 armDirection 预测(opt.natural),关节滤波就不再给手臂往前推;另一只手的方向外推也收到 25 ms。关掉滤波 → 两处都回到原样
  // 调参用(HANFU_JF_JSON,不设 = 原样):{"arm":{"mc":..,"beta":..},"torso":{..},"leg":{..},"armMc":..,"armDead":..,"calmMc":..,"calmBeta":..}
  const JF_OVERRIDE = (() => { try { return JSON.parse(process.env.HANFU_JF_JSON || "null"); } catch (e) { console.error("HANFU_JF_JSON: " + e.message); return null; } })();
  if (JF_OVERRIDE) for (const g of ["arm", "torso", "leg"]) if (JF_OVERRIDE[g]) Object.assign(GROUPS[g], JF_OVERRIDE[g]);
  // 第十二轮(HANFU_FOLLOW12=0 全关;单独关 HANFU_LEG_FAST / HANFU_GROUND_FAST = 0):腿的关节滤波截止 ×5(后面有临界阻尼弹簧兜着)、贴地 12 → 20 /s
  const F12 = (k) => process.env.HANFU_FOLLOW12 !== "0" && process.env[k] !== "0";
  if (F12("HANFU_LEG_FAST") && !(JF_OVERRIDE && JF_OVERRIDE.leg)) Object.assign(GROUPS.leg, { mc: 6, beta: 12.5 });
  const GROUND_RATE = F12("HANFU_GROUND_FAST") ? 20 : 12;
  function propFilterSync() { propFilterSync0(); if (JF_OVERRIDE) for (const k of ["armMc", "armDead", "calmMc", "calmBeta"]) if (JF_OVERRIDE[k] != null) jf[k] = JF_OVERRIDE[k]; }
  function propFilterSync0() { const on = PROP.on(); jf.armDead = on ? 0.004 : 0; jf.armMc = on ? 1.0 : null; jf.armLead = on && opt.natural ? 0 : null; armDirection.capFree = on && !!opt.natural; armDirection.calmFree = on; jf.legLead = on ? 0 : null; jf.calm = on ? ({ R: [13, 15, 17, 19, 21], L: [14, 16, 18, 20, 22] })[side()] || null : null; avatar.stableJoints = on; jf.interpSlow = on; wristDrive.followLost = on ? 6 : 0;
    armDirection.tune = on && ARMT ? ARMT.ad : null; if (ARMT) { jf.calmMc = on ? ARMT.jcm : 0.5; jf.calmBeta = on ? ARMT.jcb : 2; }
    // 龙身识别目标的平滑 0.035 → 0.1 秒(滤波开时):识别曲线每帧在抖,龙身被一下下拽。离线重放:龙身中段高频抖动 12.9 → 8.0 mm、龙头加速度中位 46 → 40,
    // 龙头跟真龙的误差不变(龙头另有自己的平滑)。只在还是两个默认值之一时改,手动调过的不覆盖
    if (!FOLLOW && !GUIDE_X && (GUIDE.smooth === 0.035 || GUIDE.smooth === 0.1)) GUIDE.smooth = on ? 0.1 : 0.035; }
  const gD = await loadGLB(path.join(dir, "dragon.glb")), rig = JSON.parse(fs.readFileSync(path.join(dir, "dragon-rig.json"), "utf8"));
  const dragon = buildDragon(gD, rig, { rapier: RAPIER, renderClearanceAudit:opt.renderClearanceAudit===true,U: 0.13, bodyK: opt.bodyLen, guideLift: 0.85, guideFront: 0.03, renderSmooth: 4, rollAlign: 4, renderRope: false,
    radialTension: o.options?.tetherDamping === false ? null : { onset: .995, end: 1.07, gain: 1 } });
  applySilk(dragon.params, SILK);
  const scene = new THREE.Scene(); scene.add(avatar.root); scene.add(dragon.group);
  const wristDrive = new WristDrive({continuousHandoff:opt.continuousHandoff,angularRate:opt.handoffRate,rejoinSpeed:opt.handoffSpeed,finalOnly:opt.handoffFinalOnly});
  const grip = { pos: new THREE.Vector3(), axis: new THREE.Vector3(), up: new THREE.Vector3() };
  const gripS = { pos: new THREE.Vector3(), axis: new THREE.Vector3(0, 1, 0), up: new THREE.Vector3(0, 0, 1), v: new THREE.Vector3(), ok: false };

  // ---- 状态(名字和 hanfu.js 一样,方便对照)
  const S = { fps: 0, lastDet: 0, handsSeen: 0, lastLm: null, lastLmAt: -Infinity, lastWH: null, posePacketAt: null, bodySampleAt: null, bodyGate: "no-packet" };
  const T = { P: Array.from({ length: 33 }, () => new THREE.Vector3()), vis: new Array(33).fill(0), hands: { L: null, R: null }, ok: false, t: 0 };
  const HP = { L: Array.from({ length: 21 }, () => new THREE.Vector3()), R: Array.from({ length: 21 }, () => new THREE.Vector3()) };
  const fHand = { L: Array.from({ length: 63 }, () => new OneEuro(2.5, 1)), R: Array.from({ length: 63 }, () => new OneEuro(2.5, 1)) };
  const lastSeen = { L: 0, R: 0 };
  const GUIDE = { k: 0.04, smooth: 0.035, arc: "metric", minLen: 0.4, curveSmooth: 0, lead: 0, lag: 0, maxLead: 0, confirm: 700, keep: 1500 };
  // 3D 龙跟上真龙(HANFU_DRAGON_FOLLOW=0 → 旧参数):以前每子步拉 4%、目标再平滑 0.1 秒,3D 龙比识别到的真龙慢约 125 ms、
  // 形状也贴不上(样本视频 8 段录制:覆盖误差中位 30 px)。现在每子步拉 15%、平滑 0.03 秒,每一节目标做「位置 + 速度」滤波(ab:
  // 来一次识别按速度推到现在再修正,两次识别之间按滤过的速度往前走,不再一级一级跳),牵引修正的 30% 保留成速度(guideMomentum:
  // 甩龙的动量带到没识别到的后半截)。结果:慢约 50 ms、覆盖误差 16 px;代价是龙身高频抖动中位 2 → 6 mm。HANFU_GUIDE_JSON 可临时改
  const FOLLOW = process.env.HANFU_DRAGON_FOLLOW !== "0";
  // 第二轮:目标在两次识别之间走 Hermite 平滑曲线(晚 33 ms,外面那层平滑减到 0.015 秒)、识别曲线末端 0.25 m 渐弱、刚出曲线的节点按预测再顶 0.12 秒
  if (FOLLOW) { Object.assign(GUIDE, { k: 0.15, smooth: 0.015, ab: [0.5, 0.2], abLead: 0.08, abDelay: 0.033, fade: 0.25, abHold: 0.12 }); dragon.params.guideMomentum = 0.3; }
  // 显示用龙身最后加 30 ms 时间平滑(HANFU_DRAGON_SMOOTH=0 关):龙身帧级抖动中位 1.9 → 0.9 mm(和改之前一样),覆盖误差 13 → 16 px
  if (process.env.HANFU_DRAGON_SMOOTH !== "0") dragon.params.displayTau = 0.03;
  // 第三轮「动起来怪」(HANFU_DRAGON_SHAPE=0 关,见 mocap/dragon.js 的 displayKeepLen / displayCap / abHeadOnly):
  // 显示抹平 4 → 1 遍并恢复节长(不再挤成手风琴)、龙身牵引目标整条曲线一样平滑(不再逐节预测打折)、α-β 只给龙头(不延迟、往前推 33 ms)、
  // 显示不限追赶速度。3 段录制:和真龙严重偏离(双向 >40 px)的帧 50% → 37%、覆盖误差 16.6 → 13 px、显示龙身有节被挤到一半以下的帧 23% → 0.4%;
  // 代价:龙头帧级抖动 95 分位 7.9 → 9.7 mm(龙身、龙尾基本不变),贴地 10.6% → 12%
  if (process.env.HANFU_DRAGON_SHAPE !== "0") {
    Object.assign(dragon.params, { renderSmooth: 1, displayKeepLen: true, displayCap: 100 });
    if (FOLLOW) Object.assign(GUIDE, { abHeadOnly: true, smooth: 0.03, abDelay: 0, abLead: 0.033 });
  }
  // 第四轮:识别没覆盖到的后半截沿末端方向延伸、碰地贴地铺(HANFU_DRAGON_TAIL=0 关,见 mocap/dragon.js 的 tail)
  if (process.env.HANFU_DRAGON_TAIL !== "0") Object.assign(GUIDE, { tail: "line", tailW: 0.35, tailBase: 0.25, tailSmooth: 0.08, tailFloor: 0, tailFloorMode: "clamp" });
  // 第五轮:龙身不挡福珑儿的脸(HANFU_DRAGON_FACE=0 关;=target 只推牵引目标、不推显示;见 mocap/dragon.js 的 faceClear)
  if (process.env.HANFU_DRAGON_FACE !== "0") Object.assign(dragon.params, { faceClear: 0.03, faceClearView: process.env.HANFU_DRAGON_FACE !== "target" });
  // 第六轮(见 mocap/dragon-track.js 的 span、mocap/dragon.js 的 handleClearRate / showSmoothAxis / headAcc / faceHead / ropeFace):
  //   整条龙身 + 哪头是龙头(HANFU_DRAGON_SPAN=0 关);杆子方向限速(HANFU_DRAGON_STICK=0 关,含避让限速、画出来的杆子用平滑方向);
  //   龙头目标限加速度(HANFU_DRAGON_HEADACC=0 关);龙头和绳子不挡脸(HANFU_DRAGON_FACEHEAD=0 关)
  const SPAN = { on: process.env.HANFU_DRAGON_SPAN !== "0", reach: 0.25, tol: 0.15, contMax: 0.35, contRatio: 0.5, margin: 0.2, contMs: 200 };
  const STK = process.env.HANFU_DRAGON_STICK !== "0" ? { kp: 30, maxVel: 20, maxAcc: 300 } : null;
  if (STK) Object.assign(dragon.params, { handleClearRate: 6, showSmoothAxis: true });
  const TUNE = process.env.HANFU_DRAGON_TUNE !== "0";   // 第六轮训练出的参数(见 patch_dragon6.py 第 5 项)
  if (process.env.HANFU_DRAGON_HEADACC !== "0") dragon.params.headAcc = TUNE ? { w: 37, amax: 175, vmax: 10 } : { w: 60, amax: 250, vmax: 10 };
  if (TUNE) {
    Object.assign(GUIDE, { k: 0.16, smooth: 0.015, abLead: 0.035, ab: [0.61, 0.084], tailW: 0.27, tailSmooth: 0.11, fade: 0.08 });
    Object.assign(dragon.params, { displayTau: 0.045, guideMomentum: 0.32 });
  }
  // 第十三轮「手里的龙跟上」(HANFU_DRAGON_FOLLOW13=0 关 → 逐字节回第十二轮):
  //   ① 显示用龙身的时间平滑从一阶 45 ms 改成两级 20 ms 串联(见 mocap/dragon.js 的 displayStages):细碎抖动(6–30 Hz)多放过约 13%,
  //      甩动(约 2 Hz)延迟 33 → 25 ms,甩圈半径只缩 6%(原来缩 13%,再靠节长恢复撑回去);
  //   ② 龙头目标限加速度放回第六轮训练前的 ω60 / 250 m/s²(训练值 ω37 / 175 在客户视频快甩时把龙头拖后)。
  //   5 份录制重放:和真龙偏离的帧 58.5 → 52.4%、>80 px 22.3 → 19.3%;客户视频显示龙身前段比真龙晚 105 → 75 ms;
  //   代价:龙头 / 龙身 / 龙尾 60 帧口径抖动 +5 / +9 / +11%,龙尾大跳、挡脸不变。
  //   试过不用的:「位置 + 速度」预测(2–3 Hz 放大 1.4–1.6 倍,龙身被甩长 10%)、刚体转动预测(抖动 +70%)、按速度自适应(同样偏离下抖动更大)
  if (process.env.HANFU_DRAGON_FOLLOW13 !== "0") {
    if (process.env.HANFU_DRAGON_SMOOTH !== "0") Object.assign(dragon.params, { displayTau: 0.02, displayStages: 2 });
    if (process.env.HANFU_DRAGON_HEADACC !== "0") dragon.params.headAcc = { w: 60, amax: 250, vmax: 10 };
  }
  if (process.env.HANFU_DRAGON_FACE !== "0" && process.env.HANFU_DRAGON_FACEHEAD !== "0") Object.assign(dragon.params, { faceHead: { hk: 1.5, pad: 0.04 }, facePhys: { hk: 1, pad: 0.02 }, faceViewBody: { bk: 1, pad: 0.02 }, faceChain: { hold: 0.04, split: 60 }, ropeFace: { pad: 0.02, ends: 2 } });
  const GUIDE_X = (() => { try { return JSON.parse(process.env.HANFU_GUIDE_JSON || "null"); } catch { return null; } })();
  if (GUIDE_X) Object.assign(GUIDE, GUIDE_X);   // arc 见 dragon.js;minLen:认到的“龙”短于这么多米就不采用
  const curveGuide = createCurveGuide(), blueMarker=createBlueMarker(), headPatch=createHeadPatch();
  const DT = { tr: createDragonTracker(), curve: null, t: 0, guide: null, far: false, size: "", lastRes: null, recover: null };
  const CAM = { ok: false, a: 1, b: 0, c: -1, d: 0, aspect: 16 / 9 };
  // 画面 ↔ 人物世界的映射(主要给龙用:真龙曲线换到 3D、龙长 / 绳长估计、龙头检测)。HANFU_DRAGON_CAM=0 → 原来 13 个关节横、纵分别拟合。
  // 原拟合在福珑儿(大头 Q 版:身子短、肩胯相对宽)上得出横 156、纵 199 像素/米(汉服少女 114 / 111),真龙在 3D 里竖着被压扁、整体偏低;
  // 侧身时关节在画面里横向挤在一起,拟合斜率还会翻号,整条真龙左右镜像到十几米外(样本视频约 1.5% 的识别帧)。
  // 现在:比例横竖一样 = lite 米制比例(躯干世界长 / 画面长,同 noteRoot)× 人物头顶高 / 表演者身高(一键校准的公式,最近 300 帧中位数);
  // 左右方向只看镜像开关;位置锚在握龙的手腕(画面里舞者握龙的手腕 = 人物握龙的手),龙和手接得上、形状不变形。手腕看不清时按关节重心对齐
  const DCAM = { on: process.env.HANFU_DRAGON_CAM !== "0", mPerH: null, hgt: [], H: 1.63, n: 0, top: null,
    floor: process.env.HANFU_DRAGON_CAM !== "0" && process.env.HANFU_DRAGON_FLOOR !== "0", vf: null, yh: null };
  // 分段映射(真龙曲线换到 3D 用;HANFU_DRAGON_FLOOR=0 关):握龙的手以上照上面的横竖等比;手以下从「手」到「舞者脚底」线性压到
  // 「人物的手」到「龙身贴地时节点中心的高度」,比脚底更低的(躺在地上、离镜头更近)压在这个高度。福珑儿手离地近,不压的话舞者脚边的真龙
  // 落在 3D 地面以下:龙身后半截够不着目标、贴地拖着抄近路(样本视频 3 段录制:龙身贴地 34% → 13%)
  function dragonUnproject(cam) {
    const yh = DCAM.yh, vf = DCAM.vf;
    if (!DCAM.floor || yh == null || vf == null) return null;
    const yf = (dragon.params.floor ?? 0.018) + (dragon.params.bodyRadius ?? 0.11), vh = cam.c * yh + cam.d;
    if (!(vf > vh + 0.03) || !(yh > yf + 0.05)) return null;
    return (u, v) => [(u - cam.b) / cam.a, v <= vh ? (v - cam.d) / cam.c : Math.max(yf, yh - (v - vh) / (vf - vh) * (yh - yf))];
  }
  const poseHistory=new CapturePoseHistory(), startupPair=new StartupPair();
  const delayDepthRaw=Number(process.env.HANFU_DELAY_DEPTH??1);
  const delayDepth=Number.isFinite(delayDepthRaw)?Math.max(0,Math.min(1,delayDepthRaw)):1;
  let delayedPose=false, coldPose=false, resumePose=false, delayedFrame=null, delayedW=0, delayedH=0;
  const poseAid=()=>opt.capturePosePair&&opt.wristGuard&&!opt.videoDemo&&!opt.paused;
  const savedCamera={};
  function withCapturePose(q, fn) {
    const latest={lm:S.lastLm,t:S.lastLmAt};
    Object.assign(savedCamera,CAM);
    S.lastLm=q.lm;S.lastLmAt=q.t;
    Object.assign(CAM,q.cam);delayedPose=true;
    try{return fn();}
    finally {
      S.lastLm=latest.lm;S.lastLmAt=latest.t;Object.assign(CAM,savedCamera);
      delayedPose=false;
    }
  }
  const SZ = { body: [], gap: [], t: 0, bk: null, rk: null, set: 0 };
  // 龙身 / 绳长自动(平滑版,HANFU_DRAGON_SIZE=0 → 旧的每 2 秒跳 15%):每 2 秒定一次目标(龙身取识别长度的 p95),每帧往目标靠(时间常数 2 秒,
  // 第一次 0.7 秒),按分段映射换到世界里量。以前一级一级跳、每跳一次所有节长同时变,龙尾被扯一下;从 2.2 收到目标要半分钟;
  // 取 p80 时龙身偏短(约 1.3 m),尾巴常落在识别曲线末端、跟着末端的噪声抖
  const SZC = { on: process.env.HANFU_DRAGON_SIZE !== "0", pct: process.env.HANFU_DRAGON_TUNE !== "0" ? 0.83 : 0.95, tau: 2 };   // 第六轮训练:95 → 83 分位
  const ARM2D = { k: 0.75 };
  const ROOT = { x: 0, z: 0, tx: 0, tz: 0, y: 0, d0: null };
  // ---- 第一阶段:在场判断 / 待机动作 / T 字校准(见 mocap/presence.mjs)。opt.idle = false 时整套不参与,行为和以前完全一样
  const IDLE = (() => { try { return createIdle(JSON.parse(fs.readFileSync(new URL("./idle/idle-motion.json", import.meta.url), "utf8"))); } catch (e) { console.log("IDLE_DISABLED " + e.message); return null; } })();
  const PRES = createPresence(), CAL = createCalibration();
  const v33 = () => Array.from({ length: 33 }, () => [0, 0, 0]);
  const IDL = { mp: v33(), idle: v33(), live: v33(), out: v33(), shown: null, t: 0, side: "R", hasLive: false, hip: null, hipAt: -Infinity, w: 1, jumps: 0, proportions: null };
  const TB = { P: Array.from({ length: 33 }, () => new THREE.Vector3()), vis: new Array(33).fill(1), hands: { L: null, R: null }, ok: true, t: 0 };
  const NOHANDS = { L: null, R: null };
  // ---- 第二阶段:动作库(识别 + 混合标准动作)→ 动作增强。只作用在实时姿态上;都关掉时实时姿态原样进重定向
  const MOVE = createMoveLibrary();
  let STY = null, styMirror = null;
  const STO = { on: true, amp: 1.15, follow: 0.5, sway: 0.4 };
  const TS = { P: Array.from({ length: 33 }, () => new THREE.Vector3()), vis: T.vis, hands: T.hands, ok: true, t: 0 };
  const LA = v33(), _mv = new THREE.Vector3();
  function stylizer() {
    if (!IDLE) return null;
    if (!STY || styMirror !== opt.mirror) { const keep = STY ? STY.O : null; STY = createStylizer(idleToBody(IDLE.stand, v33())); styMirror = opt.mirror; if (keep) Object.assign(STY.O, keep); }
    return STY;
  }
  // 返回实际送进重定向的实时姿态(T 或 TS)
  function enhanceLive(now, dt, hs) {
    const moveOn = MOVE.O.on && !!hs, styOn = STO.on && stylizer() != null;
    if (!moveOn && !styOn) { MOVE.S.applied = 0; return T; }
    for (let i = 0; i < 33; i++) T.P[i].toArray(LA[i]);
    if (moveOn) {
      // 识别看龙头:龙头相对肩中点,换到人物模型的身体坐标系(世界坐标,上一帧的骨骼)
      const bw = (n) => avatar.bones[n].getWorldPosition(_mv).toArray();
      const shL = bw("upper_arm_L"), shR = bw("upper_arm_R"), hpL = bw("thigh_L"), hpR = bw("thigh_R");
      // “前”取朝屏幕(+z)的一侧:鼻尖参考点放在 +z(展台上体验者基本面朝屏幕)
      const WF = bodyFrame(Object.assign([], { 11: shL, 12: shR, 23: hpL, 24: hpR, 0: [0, 0, 1], 7: [0, 0, 0], 8: [0, 0, 0] }));
      const A = dragon.state.A, head = WF.toL([A.x - WF.sh[0], A.y - WF.sh[1], A.z - WF.sh[2]]);
      if (dragon.state.inited) MOVE.observe(head, 0.8, now / 1000, dt);
      const a = ARMS[hs === "R" ? 1 : 0], F = bodyFrame(LA);
      const lu = Math.hypot(...[0, 1, 2].map((k) => LA[a.e][k] - LA[a.s][k])), lf = Math.hypot(...[0, 1, 2].map((k) => LA[a.w][k] - LA[a.e][k]));
      MOVE.noteWrist(F.toL([LA[a.w][0] - F.sh[0], LA[a.w][1] - F.sh[1], LA[a.w][2] - F.sh[2]]), dt);
      const tg = MOVE.target(0.8, 0.3);
      // 评分用的“动作规范度”:原始手臂和完全按标准动作解出来的手臂比关节角度(上臂方向夹角、肘弯角之差,平均差 50° 记 0 分)
      if (tg) {
        const tw0 = F.toW(tg.pos), goal0 = [0, 1, 2].map((k) => F.sh[k] + tw0[k]);
        const [Es, Ws] = solveArm(LA[a.s], LA[a.e], goal0, lu, lf);
        const ang = (u, v) => { const lu2 = Math.hypot(...u), lv2 = Math.hypot(...v); return Math.acos(Math.max(-1, Math.min(1, (u[0] * v[0] + u[1] * v[1] + u[2] * v[2]) / Math.max(lu2 * lv2, 1e-9)))) * 180 / Math.PI; };
        const sub3 = (x, y) => [x[0] - y[0], x[1] - y[1], x[2] - y[2]];
        const dUpper = ang(sub3(LA[a.e], LA[a.s]), sub3(Es, LA[a.s]));
        const dElbow = Math.abs(ang(sub3(LA[a.s], LA[a.e]), sub3(LA[a.w], LA[a.e])) - ang(sub3(LA[a.s], Es), sub3(Ws, Es)));
        const fit = Math.max(0, 1 - (dUpper + dElbow) / 2 / 50);
        MOVE.S.fit = MOVE.S.fit == null ? fit : MOVE.S.fit + (fit - MOVE.S.fit) * (1 - Math.exp(-dt / 0.3));
      }
      // 稳定模式(防抖开)下动作库只评分,不拉手臂:动作判断一切换,握龙手就被 IK 拽过去,肘朝向也会翻(离线重放:握龙前臂大转 52 → 15 次)
      if (tg && tg.w > 0.01 && !PROP.on()) {
        const tw = F.toW(tg.pos), goal = [0, 1, 2].map((k) => LA[a.w][k] + (F.sh[k] + tw[k] - LA[a.w][k]) * tg.w);
        const W0 = LA[a.w].slice(), [E, W] = solveArm(LA[a.s], LA[a.e], goal, lu, lf);
        for (const i of a.h) for (let k = 0; k < 3; k++) LA[i][k] += W[k] - W0[k];
        LA[a.e] = E; LA[a.w] = W;
      }
    } else MOVE.S.applied = 0;
    if (styOn) { STY.stable = PROP.on(); if (ARMT) { STY.armOff = PROP.on() ? ARMT.styOff : null; STY.armSpring = PROP.on() ? ARMT.armSpring : null; STY.holdK = hs === "R" ? 1 : hs === "L" ? 0 : -1; } }
    const out = styOn ? STY.apply(LA, dt) : LA;
    for (let i = 0; i < 33; i++) TS.P[i].fromArray(out[i]);
    TS.vis = T.vis; TS.hands = T.hands; TS.t = T.t;
    return TS;
  }
  function idleToBody(src, out) {                          // MediaPipe 世界坐标 → 人物空间(和 poseCore 里的换算完全一样)
    const m = opt.mirror;
    for (let i = 0; i < 33; i++) { const p = src[m ? SWAP[i] : i]; out[i][0] = m ? -p[0] : p[0]; out[i][1] = -p[1]; out[i][2] = -p[2]; }
    return out;
  }
  function applyCalibration(r) {
    // 识别模型量出来的“胯点”和模型的大腿根定义不同,真人比例不能直接和模型比。先和同一个识别模型量过的参考人(动作样本里的舞者站姿)比,
    // 得到“这个人比一般人手长 / 腿长多少”,再把这个倍数用到模型上。没有参考数据时退回和模型直接比。
    const a = IDLE ? measureBody(IDLE.stand) : avatar.bodyMetrics(), clamp = (x) => Math.min(1.15, Math.max(0.85, x));
    const arm = clamp((r.arm / r.torso) / (a.arm / a.torso)), leg = clamp((r.leg / r.torso) / (a.leg / a.torso));
    avatar.setProportions(arm, leg); IDL.proportions = { arm: +arm.toFixed(3), leg: +leg.toFixed(3) };
    console.log("TCALIB " + JSON.stringify({ measured: Object.fromEntries(Object.entries(r).map(([k, v]) => [k, +(+v).toFixed(3)])), reference: Object.fromEntries(Object.entries(a).map(([k, v]) => [k, +v.toFixed(3)])), applied: IDL.proportions }));
  }
  const VFOV = THREE.MathUtils.degToRad(45);
  const _pp = new THREE.Vector3();
  const projectToImage = (p) => [CAM.a * p.x + CAM.b, CAM.c * p.y + CAM.d];
  // 龙的识别结果多久算过期:平时 0.25 秒;识别慢的时候(两次识别隔得久)放宽到 2.5 个识别间隔,最长 0.7 秒 —— 不然识别一慢牵引就断,龙掉到地上
  const guideFresh = () => Math.min(700, Math.max(250, 2500 / Math.max(S.fps, 1)));

  // ---- 拿龙的手:holdHand = "auto" 时自动判断(也可以固定成 "R" / "L",或 "" 不拿)
  // 依据:① 甩龙的手腕动得多(画面里手腕的速度,换算成米/秒,约 1.5 秒的平均);② 认到的龙身离哪只手腕近。
  // 另一只手的分数持续 1 秒明显更高(1.5 倍以上且多 0.4)才换,换完 3 秒内不再换,避免两只手来回跳
  const HOLD = { side: "R", spd: { L: 0, R: 0 }, near: { L: 0, R: 0 }, prev: null, prevT: 0, since: null, lastSw: -1e9, switches: 0, visual: null };
  const side = () => (opt.holdHand === "auto" ? HOLD.side : opt.holdHand);
  const wristOf = (s) => ((s === "R") !== opt.mirror ? 16 : 15);
  const visualHoldOnly = () => opt.wristGuard && opt.dragonCap && opt.holdHand==="auto";
  const holdScore = (s) => HOLD.spd[s] + 1.2 * HOLD.near[s];
  // A new dragon image must not be anchored or sized against an old pose.
  // Use the pose CAPTURE time (not result arrival), on every wrist consumer.
  // Missing wrists leave geometric tracking active; they provide no identity evidence.
  function dragonWrist(now, sideName=side(), confidence=.3) {
    const age=now-S.lastLmAt, p=S.lastLm?.[wristOf(sideName)];
    if(!Number.isFinite(age)||age<0||age>200||!p||!(p[3]>confidence)
       ||!Number.isFinite(p[0])||!Number.isFinite(p[1])) return null;
    return {x:p[0],y:p[1]};
  }

  function noteHoldMotion(lm, w, h, now) {
    if (opt.holdHand !== "auto" || !lm || visualHoldOnly()) return;
    const perM = CAM.ok && Math.abs(CAM.a) > 0.05 ? Math.abs(CAM.a) : 0.3, P = HOLD.prev, dt = (now - HOLD.prevT) / 1000;
    HOLD.prev = lm; HOLD.prevT = now;
    if (!P || dt <= 0 || dt > 0.3) return;
    const k = 1 - Math.exp(-dt / 1.5);
    for (const s of ["L", "R"]) {
      const i = wristOf(s); if (lm[i][3] < 0.5 || P[i][3] < 0.5) continue;
      const v = Math.min(6, Math.hypot(lm[i][0] - P[i][0], (lm[i][1] - P[i][1]) * h / w) / perM / dt);
      HOLD.spd[s] += (v - HOLD.spd[s]) * k;
    }
    decideHold(now);
  }
  function noteHoldDragon(r, w, h, now, dt) {
    if (opt.holdHand !== "auto" || !r || !CAM.ok || Math.abs(CAM.a) < 0.05) return;
    const d = {};
    for (const s of ["L", "R"]) { const hand=dragonWrist(now,s,.5); if(!hand) return; d[s] = Math.min(...r.curve.map((c) => Math.hypot(c[0] - hand.x, (c[1] - hand.y) * h / w))) / Math.abs(CAM.a); }
    const k = 1 - Math.exp(-dt / 1.0);
    for (const s of ["L", "R"]) { const o = s === "L" ? "R" : "L", hit = d[s] < 0.7 && d[s] + 0.25 < d[o] ? 1 : 0; HOLD.near[s] += (hit - HOLD.near[s]) * k; }
  }
  function commitHold(target,now) {
    headPatch.reset();DT.clippedHead=DT.clippedProof=null;DT.wrongGripAt=null;DT.fullHead=DT.prevFullHead=DT.partial=DT.markerTrack=DT.markerHead=null;
    HOLD.side=target;HOLD.since=null;HOLD.lastSw=now;HOLD.switches++;HOLD.visual=null;
    dragon.reset();curveGuide.reset();gripS.ok=false;DT.curve=null;DT.guide=null;DT.since=null;DT.recover=null;
  }
  // In real-prop camera mode, a waving free hand is not a transfer. Count
  // independent RGB confirmations with a fresh, visible receiving forearm.
  // A tail crossing the free hand doesn't win while either end still agrees
  // with the established hand (unless a real head marker identifies the end).
  function visualHold(r,shapeOK,w,h,now) {
    const cur=HOLD.side,other=cur==="L"?"R":"L", perM=Math.abs(CAM.a);
    const visible=(name)=>observedGrip(S.lastLm,wristOf(name),S.lastLmAt,now)?dragonWrist(now,name,.5):null;
    const receiving=visible(other), previous=visible(cur);
    if(!r||!shapeOK||!CAM.ok||perM<=.05||!receiving)return (HOLD.visual=null,false);
    const mark=r.headMarker?.now===now?r.headMarker.point:null;
    const ends=mark?[[mark.x,mark.y]]:[r.curve[0],r.curve.at(-1)];
    const distance=(hand)=>Math.min(...ends.map(([x,y])=>Math.hypot(x-hand.x,(y-hand.y)*h/w)/perM));
    const d=distance(receiving), prior=previous?distance(previous):Infinity;
    const recent=DT.curve&&now-DT.t<GUIDE.keep;
    const inside=d<Math.min((previous||mark) ? .62 : .34,dragon.sizes().rope*(dragon.params.ropeK||1)+.25);
    if(!inside||prior<d+.28||(!previous&&!mark&&recent))return (HOLD.visual=null,false);
    let evidence=HOLD.visual;
    const type=mark?'marker':previous?'compare':'single';
    if(!evidence||evidence.type!==type||now-evidence.last>145)HOLD.visual=evidence={start:now,last:now,n:1,type};
    else {evidence.last=now;evidence.n++;}
    const span=type==='marker'?230:type==='compare'?360:720;
    if(evidence.n<5||now-evidence.start<span||now-HOLD.lastSw<2500)return false;
    commitHold(other,now);return true;
  }
  function decideHold(now) {
    const cur = HOLD.side, oth = cur === "R" ? "L" : "R", a = holdScore(cur), b = holdScore(oth);
    if (b > a * 1.5 + 0.4) { if (HOLD.since == null) HOLD.since = now; } else HOLD.since = null;
    if (HOLD.since != null && now - HOLD.since > 1000 && now - HOLD.lastSw > 3000
        && (!opt.wristGuard || observedGrip(S.lastLm,wristOf(oth),S.lastLmAt,now))) {
      commitHold(oth,now);
    }
  }

  // The head can still be in frame when the fabric is occluded. Only a
  // current, pigment-qualified fragment near both the established trajectory
  // and a fresh holding wrist can guide head motion. Never renew the full
  // body track, infer missing fabric, resize or choose a different hand.
  function notePartialHead(r,hand,w,h,now) {
    const cur=DT.fullHead,prev=DT.prevFullHead, age=now-DT.t, scale=Math.abs(CAM.a);
    if(!r||!r.parts?.length||!cur||!prev||!hand||!CAM.ok||scale<=.05||
       !observedGrip(S.lastLm,wristOf(side()),S.lastLmAt,now)||age<=0||age>103||
       cur.t-prev.t<15||cur.t-prev.t>95||r.len/scale<.18) return;
    const aspect=h/w, dx=cur.p[0]-prev.p[0],dy=(cur.p[1]-prev.p[1])*aspect;
    const speed=Math.hypot(dx,dy)/(cur.t-prev.t);
    if(speed<.00065)return;
    const lead=Math.min(2.8,age/(cur.t-prev.t));
    const px=cur.p[0]+dx*lead,py=cur.p[1]*aspect+dy*lead;
    const reach=dragon.sizes().rope*(dragon.params.ropeK||1);
    const cs=[r.curve[0],r.curve.at(-1)].map(p=>{
      const gap=Math.hypot(p[0]-hand.x,(p[1]-hand.y)*aspect)/scale;
      const error=Math.hypot(p[0]-px,p[1]*aspect-py);
      return {p,gap,error};
    }).filter(x=>x.gap<reach+.16&&x.gap>.09&&x.error<Math.min(.155,.07+age*.0008));
    cs.sort((a,b)=>a.error-b.error);
    if(!cs.length)return;
    const p=cs[0].p;
    if(!DT.guide||!cur.camera||Math.abs(CAM.c)<.05)return;
    if(cs.length>1 && cs[1].error-cs[0].error<.014 &&
      Math.hypot(cs[0].p[0]-cs[1].p[0],(cs[0].p[1]-cs[1].p[1])*aspect)>.10)return;
    const q=cur.camera;
    const u=(p[0]-CAM.b)/CAM.a*q.a+q.b, v=(p[1]-CAM.d)/CAM.c*q.c+q.d;
    DT.partial={t:now,p:[u,v],image:p.slice()};
  }

  // A masked/blurred marker does not make genuine red pixels disappear.
  // Require an accepted marker+cloth lock first, then use only a unique
  // freshly measured endpoint consistent with its short trajectory.
  function markerBridge(r,hand,w,h,now) {
    const t=DT.markerTrack;
    if(!opt.markerFallback||!opt.redPigment||!t||t.smear||!r?.curve||r.curve.length<3||
      !t.p||now<=t.t||now-t.t>108||now-t.blue>340||!CAM.ok||!hand)return null;
    const aspect=h/w, age=now-t.t, perM=Math.abs(CAM.a);
    const distance=(a,b)=>Math.hypot(a[0]-b[0],(a[1]-b[1])*aspect);
    if(perM<.05||r.len/perM<GUIDE.minLen)return null;
    const previous=t.p, older=t.prev;
    let predicted=previous,speed=0;
    if(older&&t.t>t.prevT&&t.t-t.prevT<=95) {
      const v=distance(previous,older), k=Math.min(1.7,age/(t.t-t.prevT),.17/Math.max(v,1e-8));
      predicted=[previous[0]+(previous[0]-older[0])*k,previous[1]+(previous[1]-older[1])*k];
      speed=v/(t.t-t.prevT);
    }
    const reach=dragon.sizes().rope*(dragon.params.ropeK||1);
    const gate=Math.min(.25,.072+age*(.0014+Math.min(.0018,speed*.65)));
    const points=[r.curve[0],r.curve.at(-1)].map((p,i)=>({
      p,i, last:distance(p,previous),guess:distance(p,predicted),grip:distance(p,[hand.x,hand.y])/perM,
    })).map(x=>({...x,score:Math.min(x.guess,x.last+.030)})).sort((a,b)=>a.score-b.score);
    const [good,rival]=points;
    if(good.last>gate+.02||good.score>gate||good.grip>reach+.19||
       (rival.grip<=reach+.19&&rival.score-good.score<.042))return null;
    // Reuse the normal capture clock and admissions. Reordering only gives
    // the selected end to proximity/shape tests; it doesn't claim blue pixels.
    return {...r,curve:good.i?r.curve.slice().reverse():r.curve,
      headHint:{point:{x:good.p[0],y:good.p[1]},now,source:'red-current-marker-continuity'}};
  }
  function noteMarkerTrack(r,now){
    if(r.headMarker||r.headHint){
      const point=(r.headMarker||r.headHint).point, old=DT.markerTrack;
      if(!r.headMarker&&!old)return;
      DT.markerTrack={p:[point.x,point.y],t:now,blue:r.headMarker?now:old.blue,
        anchor:r.headMarker?now:old.anchor,area:r.headMarker?r.headMarker.area:old.area,
        prev:old?.p,prevT:old?.t,fallback:!!r.headHint};
    }
  }

  // This region is permitted only after a verified blue+cloth association.
  // A fast reversal may track either near the last location or its short
  // forward forecast; a far blue object must not prevent tracking the label.
  function markerRegion(now,w,h,hand) {
    const t=DT.markerTrack;
    if(!opt.markerFallback||!t||!DT.curve||!hand||!CAM.ok||
       now-t.anchor>660||now<=t.t||now-t.t>172)return null;
    const age=now-t.t,aspect=h/w,scale=Math.abs(CAM.a);
    if(!(scale>.05))return null;
    const points=[t.p];
    if(t.prev&&t.t>t.prevT&&t.t-t.prevT<=105) {
      const x=t.p[0]-t.prev[0],y=t.p[1]-t.prev[1],d=Math.hypot(x,y*aspect);
      const v=Math.min(1,age/(t.t-t.prevT),.095/Math.max(d,1e-8));
      if(d>.012)points.push([t.p[0]+x*v,t.p[1]+y*v]);
    }
    const reach=(dragon.sizes().rope*(dragon.params.ropeK||1)+.22)*scale;
    return {points,radius:age>120?.14:Math.min(.219,.069+.0019*age),hand,reach,
      blur:opt.markerSmear&&now-t.anchor<=240 ? {p:t.p,t:t.t,area:t.area} : null};
  }

  const currentClippedHead=now=>opt.dragonCap&&opt.clippedCord&&!opt.blueMarker&&DT.clippedHead&&
    DT.clippedHead.t===DT.inputT&&now>=DT.inputT&&now-DT.inputT<=52?DT.clippedHead:null;
  const currentMarkerHead=now=>opt.dragonCap&&opt.blueMarker&&opt.markerFallback&&DT.markerHead&&
    now>=DT.markerHead.t&&now-DT.markerHead.t<=66?DT.markerHead:null;
  function noteMarkerHead(marker,hand,w,h,now){
    const t=DT.markerTrack, perM=Math.abs(CAM.a);
    if(!opt.markerFallback||!t||!DT.curve||!hand||!CAM.ok||perM<.05||Math.abs(CAM.c)<.05||
       !observedGrip(S.lastLm,wristOf(side()),S.lastLmAt,now)||now<=t.t||now-t.t>172||now-t.anchor>660||
       !marker||marker.now!==now||marker.count<2||marker.source!=='blue-white-current-pixels'||
       !(marker.area/t.area>=.45&&marker.area/t.area<=2.2))return false;
    const p=[marker.point.x,marker.point.y],aspect=h/w,age=now-t.t;
    const distance=(a,b)=>Math.hypot(a[0]-b[0],(a[1]-b[1])*aspect);
    const reach=dragon.sizes().rope*(dragon.params.ropeK||1);
    // Reappearing alone after several lost samples requires a stronger match
    // than an adjacent sample; waiting must not expand the candidate search.
    if(age>120&&(marker.white<.68||marker.area/t.area<.63||marker.area/t.area>1.60||
       distance(p,t.p)>.14))return false;
    if(distance(p,t.p)>Math.min(.235,.080+age*.0020)||
       distance(p,[hand.x,hand.y])/perM>reach+.16)return false;
    const {a,b,c,d}=CAM;
    DT.markerHead={t:now,image:p,camera:{a,b,c,d},g:{time:now/1000,headOnly:p,aspect:w/h,
      project:q=>[a*q.x+b,c*q.y+d],scale:[a,c],k:GUIDE.k,smooth:GUIDE.smooth}};
    // Do not renew sharp evidence or change learned size with a smear.
    DT.markerTrack={...t,p,t:now,blue:marker.smear?t.blue:now,prev:t.p,prevT:t.t,
      fallback:false,smear:!!marker.smear,area:marker.smear?t.area:marker.area};
    DT.marker=marker;
    return true;
  }

  // ---- 龙的动作捕捉(画面里按颜色找真龙)
  function onDragonTrack({ now, w, h, r, allowInitialBind = true }) {            // r = 颜色识别的结果(可以为 null)
    DT.trackDiagnostics=null;
    // Replay/duplicate image results are not independent observations.
    if (!Number.isFinite(now) || (DT.inputT != null && now <= DT.inputT)) return;
    DT.inputT = now;
    const alternate=r?.alternateCandidate;
    if(alternate&&(!r.curve||(r.sameComponent&&DT.curve&&!dragonWrist(now)&&
        Math.min(...[r.curve[0],r.curve.at(-1)].map(([x,y])=>
          Math.hypot(x-DT.curve[0][0],(y-DT.curve[0][1])*h/w)))>.20)))r=null;
    const lengthOK=(x)=>!x||!CAM.ok||x.len/Math.max(Math.abs(CAM.a),1e-6)>=GUIDE.minLen;
    const validShape=(x)=>x&&measureStraightLine(x.curve,w,h).reason==='measured';
    let longEnough=lengthOK(r),shapeOK=validShape(r);
    const transfer=alternate||r;
    const handTransfer=transfer?.headHint?null:transfer;
    const switched=visualHoldOnly()&&!delayedPose&&visualHold(lengthOK(handTransfer)?handTransfer:null,alternate?validShape(alternate):shapeOK,w,h,now);
    if(delayedPose&&visualHoldOnly())HOLD.visual=null;
    if(switched&&alternate){r=alternate;longEnough=true;shapeOK=true;}
    if(alternate&&!switched&&!r){
      DT.trackReason="awaiting-hand-transfer";
      DT.since=null;DT.recover=null;DT.trT=now;
      return;
    }
    const wi = wristOf(side()), hand = dragonWrist(now);
    let near = true;
    if(switched && r && hand && !r.headMarker) {
      const d=([x,y])=>Math.hypot(x-hand.x,(y-hand.y)*h/w);
      if(d(r.curve.at(-1))<d(r.curve[0]))r={...r,curve:r.curve.slice().reverse()};
    }
    if (r && hand && CAM.ok && Math.abs(CAM.a) > 0.05) {
      const z = dragon.sizes(), dM = Math.hypot(r.curve[0][0] - hand.x, (r.curve[0][1] - hand.y) * h / w) / Math.abs(CAM.a);
      near = dM < z.rope * (dragon.params.ropeK || 1) + 0.35;
    }
    const demoArc=opt.demoArcReacquire&&opt.videoDemo&&!switched&&!opt.blueMarker;
    const arm=demoArc&&CAM.ok&&hand&&now-S.lastLmAt>=0&&now-S.lastLmAt<=118&&
      observedGrip(S.lastLm,wristOf(side()),S.lastLmAt,now);
    if(arm&&sampleNearWrongGrip(r,DT.fullHead,hand,h/w,Math.abs(CAM.a),now-DT.t,arm)){
      // Don't let a distinctly separate red sliver around the wrist replace
      // the tethered shape. A retained guide is not a current observation.
      DT.since=null;DT.recover=null;DT.trT=now;DT.trackReason='wrist-distractor';DT.wrongGripAt=now;return;
    }
    const arcTether=!!(arm&&near&&DT.curve&&now-DT.t<165&&DT.wrongGripAt!=null&&
      now>DT.wrongGripAt&&now-DT.wrongGripAt<=224&&
      arcTetherEvidence(r,hand,h/w,Math.abs(CAM.a),dragon.sizes().rope*(dragon.params.ropeK||1)));
    DT.far = !!(r && !near);
    // 连续认到 0.7 秒才算数(中间不能断);算数之后 1.5 秒内再认到就直接接着用。
    // 实测(摄像头前没有龙,70 秒):颜色识别零星地把别的东西当成龙 37 次,每次 1–10 个结果,
    // 3D 龙被一下一下拽过去(龙身节点四分之一的帧在翻转),自动量的龙身长度也被带偏(2.2 → 1.32)
    // A round red blob rejected as a guide must not accumulate hand-switch
    // evidence either. Geometry only: a genuine dragon beside the OTHER hand
    // remains eligible, even though current-hand proximity rejects its guide.
    if(!visualHoldOnly())noteHoldDragon(longEnough && shapeOK ? r : null, w, h, now, Math.min(0.3, Math.max(0, (now - (DT.trT || now)) / 1000))); DT.trT = now;
    const ok = !!(r && near && longEnough), tn = now;
    if (!ok) DT.since = null; else if (DT.since == null || tn - DT.okT > 400) DT.since = tn;
    if (ok) DT.okT = tn;
    // Keep cold-start confirmation strict. After an established dragon was
    // hidden, five new geometric observations over >=160 ms can reacquire it.
    // A missing/stale wrist, wrong hand, shape rejection, or gap breaks this
    // evidence; no stale image is promoted to a new detection.
    const warm = ok && shapeOK && DT.curve && tn-DT.t >= GUIDE.keep && tn-DT.t < 6000
      && CAM.ok && hand && tn-S.lastLmAt >= 0 && tn-S.lastLmAt <= 200;
    if (warm) {
      if (!DT.recover || tn-DT.recover.last > 150)
        DT.recover = {start:tn,last:tn,count:1};
      else { DT.recover.last=tn; DT.recover.count++; }
    } else DT.recover = null;
    const reacquired = DT.recover && DT.recover.count >= 5 && tn-DT.recover.start >= 160;
    let coldReady=false;
    if(coldPose){
      if(ok&&shapeOK&&hand&&allowInitialBind){
        coldReady=startupPair.observe({
          key:opticalKey(),t:now,pose:S.lastLmAt,head:r.curve[0],aspect:h/w,
          relativeToGrip:Math.hypot(r.curve[0][0]-hand.x,(r.curve[0][1]-hand.y)*h/w)
             <=(dragon.sizes().rope*(dragon.params.ropeK||1)+.22)*Math.abs(CAM.a)
        },GUIDE.confirm);
      }else startupPair.reset();
    }
    const sure = (allowInitialBind||switched) && ok &&
      (coldPose?coldReady:resumePose?reacquired:
         (switched || tn - DT.since >= GUIDE.confirm || (DT.curve && tn - DT.t < GUIDE.keep) || reacquired));
    DT.trackReason=!allowInitialBind?'waiting-initial-wrist':!r?'no-raw':!near?'far':!longEnough?'short':!sure?'confirm':'candidate';
    if(opt.redPigment&&!opt.blueMarker&&opt.partialHead!==false&&r&&near&&!longEnough)notePartialHead(r,hand,w,h,now);
    if (sure) {
      const curved = curveGuide.update(r.curve, hand, w, h, now, opt.blueMarker ? (r.headMarker || null) : null,r.headHint,arcTether,!!r.span?.why);
      DT.trackReason=curveGuide.reason;DT.trackDiagnostics=curveGuide.diagnostics;
      if (!curved) return;
      r = { ...r, curve: curved };
      noteMarkerTrack(r,now);
      // Size calibration shares the exact admission gate with the guide: rejected
      // red blobs must never stretch the physical rope/dragon behind the scenes.
      if(!delayedPose&&CAM.ok&&!r.headHint&&!r.interiorExtended)noteDragonSize(r,wi,w,h,now);
      // A detection and its inverse projection must share one immutable camera.
      // fitCamera may update CAM between image arrivals; mixing a live project()
      // with cached scale injects a phantom translation into the physical target.
      const camera = { a: CAM.a, b: CAM.b, c: CAM.c, d: CAM.d }, unproject = dragonUnproject(camera);
      DT.dmap = unproject ? [camera.c * DCAM.yh + camera.d, DCAM.yh, DCAM.vf, (dragon.params.floor ?? 0.018) + (dragon.params.bodyRadius ?? 0.11)] : null;
      if(coldPose)DT.startupPairedAt=now;
      if(resumePose)DT.resumePairedAt=now;
      DT.prevFullHead=DT.fullHead; DT.fullHead={p:r.curve[0],raw:curveGuide.observedHead,area:r.area,len:r.len,t:tn,camera};DT.partial=DT.markerHead=null;
      // A burst of confidently-tracked frames after a gap should not give
      // the physics a one-tick shove. Measurements and overlays update now;
      // only the restoring force recovers over a few render ticks.
      const oldResume=DT.guide?.resume;
      const resume=opt.resumeMs&&DT.curve&&tn-DT.t>=opt.resumeGap&&tn-DT.t<=(opt.resumeGapMax??Infinity)?tn:oldResume;
      const priorResume=DT.guide?.causalResume;
      const expiredReturn=DT.expiredRebindPending===true;
      if(expiredReturn){DT.expiredReboundAt=tn;DT.expiredRebindPending=false;}
      const causalResume=(resumePose||expiredReturn)?{capture:tn,began:null}:
        (priorResume&&tn>=priorResume.capture&&tn-priorResume.capture<=225?priorResume:null);
      DT.curve = r.curve; DT.t = tn; DT.guide = { resume, causalResume, pairedPose:delayedPose, depthTrust:delayedPose?delayDepth:1, fastArcHead:curveGuide.diagnostics?.arcRescue?curveGuide.observedHead:null, time: tn / 1000, curve: r.curve, aspect: w / h, project: p => [camera.a*p.x+camera.b, camera.c*p.y+camera.d], scale: [camera.a, camera.c], k: GUIDE.k, maxD: 0.4, smooth: GUIDE.smooth, arc: GUIDE.arc, curveSmooth: GUIDE.curveSmooth, lead: GUIDE.lead, lag: GUIDE.lag, maxLead: GUIDE.maxLead, unproject, ab: GUIDE.ab, abLead: GUIDE.abLead, abDelay: GUIDE.abDelay, fade: GUIDE.fade, abHold: GUIDE.abHold,
        abHeadOnly: GUIDE.abHeadOnly, holdOut: GUIDE.holdOut, tail: GUIDE.tail, tailW: GUIDE.tailW, tailBase: GUIDE.tailBase, tailSmooth: GUIDE.tailSmooth,
        tailFloor: GUIDE.tailFloor, tailFloorMode: GUIDE.tailFloorMode, tailMax: GUIDE.tailMax }; DT.lastRes = r; }
  }
  // Previously resolved head/tail identity is mandatory for the small-motion
  // branch; a stationary background or an already jumping endpoint can't bind.
  function previousAnchorContinuity(a,b,ratio){
    if(!b?.raw||a.t-b.t<14||a.t-b.t>71)return false;
    return Math.hypot(a.raw[0]-b.raw[0],(a.raw[1]-b.raw[1])*ratio)<=.099;
  }
  let lastLoopRGB=null, loopPixels=new Uint8Array();
  function updateSwingHead(now,w,h,hand,receivedAt){
    DT.swingHead=null;
    if(!opt.fastHeadResponse||opt.paused||opt.blueMarker||delayedPose||
       DT.fullHead?.t!==now||DT.partial?.t===now||
       DT.guide?.causalResume||Number.isFinite(DT.guide?.resume)&&now-DT.guide.resume<140||
       !hand||!CAM.ok||now-S.lastLmAt<0||now-S.lastLmAt>76||
       (Number.isFinite(receivedAt)&&(receivedAt-now< -2||receivedAt-now>66))||
       !observedGrip(S.lastLm,wristOf(side()),S.lastLmAt,now)) {
      DT.swingTrail=null;return;
    }
    const head=DT.fullHead,g=DT.guide;
    const key=opticalKey(), prior=DT.swingTrail;
    if(!head.raw||!head.camera||!g?.curve||Math.hypot(head.raw[0]-hand.x,(head.raw[1]-hand.y)*h/w)>
       (dragon.sizes().rope*(dragon.params.ropeK||1)+.15)*Math.abs(head.camera.a)){
      DT.swingTrail=null;return;
    }
    const part=prior?.key===key&&now>prior.samples.at(-1)?.t?prior.samples:[];
    part.push({t:now,p:head.raw,area:head.area,cam:head.camera,len:head.len,wrist:[hand.x,hand.y]});
    if(part.length>4)part.shift();
    DT.swingTrail={key,samples:part};
    const good=agreeSwing(part,h/w);
    if(!good)return;
    const from=g.curve[0],dx=(good.raw[0]-from[0])/good.cam.a,dy=(good.raw[1]-from[1])/good.cam.c;
    if(Math.hypot(dx,dy)>.225||(good.raw[0]-from[0])*good.direction[0]+(good.raw[1]-from[1])*h/w*good.direction[1]<-.004)
      return; // do not make a second correction in the opposite direction
    DT.swingHead={...good,key,ratio:h/w};
  }
  function noteConfirmedTurn(now,w,h,hand,receivedAt){
    // Confirm a direction from actual matched measurements, even if earlier
    // poses were used for some of them. Never bridge a reinitialisation.
    if(delayedPose&&(!opt.confirmedTurnPairedHistory||coldPose||resumePose||
       (DT.guide?.causalResume&&now-DT.guide.causalResume.capture<=175))){
      DT.turnVisual=null;return;
    }
    if(!opt.confirmedTurnView||opt.blueMarker||opt.paused||!opt.wristGuard||opt.videoDemo)return;
    const t=DT.turnVisual;
    const key=opticalKey();
    const ready=DT.fullHead?.t===now&&CAM.ok&&hand&&now-S.lastLmAt<=95&&
      observedGrip(S.lastLm,wristOf(side()),S.lastLmAt,now);
    if(!ready){DT.turnVisual=null;return;}
    const latest=DT.fullHead,rope=dragon.sizes().rope*(dragon.params.ropeK||1);
    const raw=latest.raw,ratio=h/w;
    if(!raw||Math.hypot(raw[0]-hand.x,(raw[1]-hand.y)*ratio)>(rope+.20)*Math.abs(CAM.a)){
      DT.turnVisual=null;return;
    }
    const ex=t?.key===key&&now>t.t? t : {key, trail:[],cue:null};
    ex.t=now;
    ex.trail.push({t:now,p:raw,camera:latest.camera,area:latest.area,paired:delayedPose,age:receivedAt-now});
    if(ex.trail.length>5)ex.trail.shift();
    const cue=confirmedTurn(ex.trail,ratio);
    if(cue){
      const pairedTrail=ex.trail.some(q=>q.paired);
      const ages=ex.trail.map(q=>q.age);
      const stable=!pairedTrail||(ages.every(v=>Number.isFinite(v)&&v>=-2&&v<=78)&&Math.max(...ages)-Math.min(...ages)<=23);
      ex.cue=stable?{...cue,pairedTrail,proofAt:now}:null;
    }
    // No advance from a single disagreeing sample after the proven stop.
    // It ends this transient, letting the same constrained display decay.
    else if(ex.cue&&now>ex.cue.t){
      const dt=now-ex.cue.t,prev=ex.cue.image;
      const dx=raw[0]-prev[0],dy=(raw[1]-prev[1])*ratio;
      const aligned=dx*ex.cue.dir[0]+dy*ex.cue.dir[1];
      if(dt<=64&&aligned>=.011&&Math.hypot(dx,dy)<.15)
        ex.cue={...ex.cue,t:now,image:raw,camera:latest.camera};
      else ex.cue=null;
      if(ex.cue&&now-ex.cue.turnAt>145)ex.cue=null;
    }
    DT.turnVisual=ex;
  }
  function noteRepeatedDragonInput(now) {
    if(!opt.dragonCap||!side()||!Number.isFinite(now)||(DT.inputT!=null&&now<=DT.inputT))return false;
    // Tick the input clock so status says held, never measured, but do
    // not renew track, wrist, marker lock or any 3D driving observation.
    DT.inputT=now;DT.trackDiagnostics=null;DT.trackReason="repeated-input";DT.turnVisual=DT.interiorLast=DT.interiorAudit=DT.interiorDisplay=null;
    DT.foregroundProof=null;DT.ribbonPreview=null;DT.loopRibbon=null;
    return true;
  }
  function expireOpticalGuide(now){
    DT.expiredPairAt=now;DT.expiredRebindPending=true;
    DT.curve=null;DT.guide=null;DT.t=0;DT.lastRes=null;DT.since=null;DT.okT=0;DT.recover=null;
    DT.fullHead=DT.prevFullHead=DT.markerHead=DT.markerTrack=DT.partial=DT.clippedHead=DT.clippedProof=null;
    DT.opticHead=DT.foregroundProof=DT.turnVisual=DT.ribbonPreview=DT.loopRibbon=null;
    DT.diameterTip=DT.previousDiameterTip=null;DT.diameterArmed=false;
    DT.diameterGapAt=DT.diameterGapArcAt=DT.earlyTipAt=DT.wrongGripAt=null;
    lastLoopRGB=null;curveGuide.reset();headPatch.reset();startupPair.reset();HOLD.visual=null;
    // No source/body reset: preserve physical inertia, held side, rope size,
    // RGB static-background memory and the monotonic capture clock.
  }
  function onDragonImage(sample) {
    delayedFrame=null;
    const {now,w,h}=sample;
    // Do not let a delayed RGB packet change body/wrist state. Only its
    // optical calculation gets the newest eligible *earlier* pose.
    if(opt.captureExpiredPair&&opt.captureColdPair&&poseAid()&&!opt.blueMarker&&DT.curve&&
        Number.isFinite(now)&&now-DT.t>=6000&&(DT.inputT==null||now>DT.inputT)&&
        (S.lastLmAt>now||S.posePacketAt>now))expireOpticalGuide(now);
    const cold=opt.captureColdPair&&!DT.curve;
    const recent=DT.curve&&now>=DT.t&&now-DT.t<=175;
    const returning=opt.captureResumePair&&DT.curve&&now-DT.t>=GUIDE.keep&&now-DT.t<6000;
    if(poseAid()&&(recent||cold||returning)&&!opt.blueMarker&&
       (S.lastLmAt>now||S.posePacketAt>now)) {
      const q=poseHistory.find(now,w,h);
      if(q&&observedGrip(q.lm,wristOf(side()),q.t,now)&&
          Math.abs(q.cam.a)>.05&&Math.abs(q.cam.c)>.05){
        delayedFrame=now;delayedW=w;delayedH=h;
        coldPose=!!cold;resumePose=!!returning;
        try{return withCapturePose(q,()=>processDragonImage(sample));}
        finally{coldPose=resumePose=false;}
      }
    }
    if(opt.captureColdPair&&!DT.curve)startupPair.reset();
    return processDragonImage(sample);
  }
  function processDragonImage({ now, w, h, img, markerImg, receivedAt }) {
    if (!opt.dragonCap || !side()) return;
    const priorRGB=lastLoopRGB;
    const hand = dragonWrist(now), age=now-DT.t;
    // With a briefly missing wrist, search near the last measured dragon head,
    // not the image centre. This seed is NOT hand evidence and is never used
    // for hand switching or rope calibration. Current pixels must still pass
    // the normal shape/proximity/continuity admission filters.
    const seed = hand || (DT.curve && age>=0 && age<=150
      ? {x:DT.curve[0][0],y:DT.curve[0][1]} : null);
    const tag=opt.blueMarker?blueMarker.detect(markerImg||img,now,[],markerRegion(now,w,h,hand),opt.markerSmear===true):null;
    const marker=tag?.smear?null:tag; // no blue-seeded body or recalibration from a smear
    const bridge=opt.blueMarker&&opt.markerFallback&&!marker&&DT.markerTrack&&now-DT.markerTrack.blue<=340;
    const remembered=bridge&&now>DT.markerTrack.t&&now-DT.markerTrack.t<=108?{x:DT.markerTrack.p[0],y:DT.markerTrack.p[1]}:null;
    const markerSeed=marker?.point || remembered || seed;
    const poseAge=now-S.lastLmAt;
    const useArmGuard=opt.armDistractor&&(!opt.blueMarker||bridge)&&Number.isFinite(poseAge)&&poseAge>=0&&poseAge<=100;
    const armSegments=useArmGuard?[[11,13],[13,15],[12,14],[14,16]].flatMap(([i,j])=>{
      const a=S.lastLm?.[i],b=S.lastLm?.[j];
      return a?.[3]>.5&&b?.[3]>.5&&Number.isFinite(a[0])&&Number.isFinite(a[1])&&Number.isFinite(b[0])&&Number.isFinite(b[1])?[[a,b]]:[];
    }):[];
    const face=(!opt.blueMarker||bridge)&&opt.redPigment&&opt.faceReject!==false&&poseAge>=0&&poseAge<=110 ? faceExclusion(S.lastLm,h/w) : null;
    const other=side()==="R"?"L":"R", perM=Math.abs(CAM.a);
    const alternateHand=!delayedPose&&visualHoldOnly()&&!opt.blueMarker&&CAM.ok&&observedGrip(S.lastLm,wristOf(other),S.lastLmAt,now)
      ?dragonWrist(now,other,.5):null;
    const primaryRadius=alternateHand?Math.min(.34,Math.max(.09,perM*(dragon.sizes().rope*(dragon.params.ropeK||1)+.22))):0;
    const alternateRadius=Math.min(.34,Math.max(.055,perM*.56));
    let patch=null;
    const usePatch=opt.redHeadPatch&&opt.redPigment&&!opt.blueMarker;
    const preparePatch=usePatch||opt.fragmentProof&&opt.videoDemo&&!opt.blueMarker;
    if(preparePatch&&DT.curve&&age>=0&&age<=107&&headPatch.feed(img,now)&&hand&&CAM.ok&&
       perM>.065&&Math.abs(CAM.c)>.05&&observedGrip(S.lastLm,wristOf(side()),S.lastLmAt,now)){
      const a=DT.fullHead,b=DT.prevFullHead,dt=a&&b&&a.t-b.t;
      if(a?.raw&&b?.raw&&age>0&&dt>=16&&dt<=98) {
        const ap=a.raw,bp=b.raw,vx=(ap[0]-bp[0])/dt,vy=(ap[1]-bp[1])/dt;
        const speed=Math.hypot(vx,vy*h/w);
        if(speed>=.00055&&speed<.0085){
          const lead=Math.min(age,50,.16/speed);
          patch={current:ap,pred:[ap[0]+vx*lead,ap[1]+vy*lead],hand,
            radius:Math.min(.165,.066+.00093*age),reach:(dragon.sizes().rope*(dragon.params.ropeK||1)+.18)*perM};
        }
      }
    }
    const retryRibbon=opt.ribbonRetry&&opt.previewSync&&opt.videoDemo&&
      !opt.blueMarker&&!alternateHand&&hand&&CAM.ok&&perM>.08&&
      age>=14&&age<=105&&poseAge>=0&&poseAge<=90&&DT.fullHead?.raw&&
      observedGrip(S.lastLm,wristOf(side()),S.lastLmAt,now)?{
        minLength:Math.max(.24,GUIDE.minLen*perM),
        maxLength:2.7*perM,reach:(dragon.sizes().rope*(dragon.params.ropeK||1)+.095)*perM,
        margin:.14*perM,maxMove:Math.min(.25,.068+age*.0033),previous:DT.fullHead.raw,
      }:null;
    const tipEnabled=opt.diameterHead&&!opt.blueMarker&&CAM.ok&&!!hand&&DT.fullHead&&
       now>=DT.t&&now-DT.t<=142&&observedGrip(S.lastLm,wristOf(side()),S.lastLmAt,now);
    const anchor=DT.fullHead,proof=DT.foregroundProof;
    const cordWeak=!!(opt.foregroundCord&&anchor&&age<=153&&now>S.lastLmAt&&
      now-S.lastLmAt<=85&&gripEvidence(S.lastLm,wristOf(side()),S.lastLmAt,now)==='elbow-low-confidence'&&
      previousAnchorContinuity(anchor,DT.prevFullHead,h/w));
    const foreground=opt.foregroundRescue&&!opt.paused&&!opt.blueMarker&&!!opt.redPigment&&hand&&CAM.ok&&
      perM>.068&&Math.abs(CAM.c)>.05&&anchor?.raw&&anchor.area>.0048&&now>anchor.t&&age<=185&&
      (observedGrip(S.lastLm,wristOf(side()),S.lastLmAt,now)||cordWeak)?{
        cordRequired:cordWeak,area:anchor.area,lastHead:proof&&proof.t===DT.inputT?proof.image:anchor.raw,
        reach:Math.min(.438,perM*(dragon.sizes().rope*(dragon.params.ropeK||1)+.23)),
        maxMove:Math.min(.155,.027+age*.004), minLength:Math.max(.125,GUIDE.minLen*perM),
        cord:opt.foregroundCord&&age<=155&&previousAnchorContinuity(anchor,DT.prevFullHead,h/w)
          ?(a,b)=>thinRedCordCue(img,hand,[a,b]):null
      }:null;
    const interiorCurve=opt.interiorCurve&&!opt.blueMarker&&!opt.paused&&!delayedPose&&hand&&CAM.ok&&perM>.09&&
      age>=15&&age<=95&&(!Number.isFinite(receivedAt)||(receivedAt-now>=-2&&receivedAt-now<=63))&&
      observedGrip(S.lastLm,wristOf(side()),S.lastLmAt,now);
    // 第六轮:整条龙身 + 哪头是龙头(上一次认到的龙头,200 ms 内有效)
    const fh=DT.fullHead,span=SPAN.on&&hand&&CAM.ok&&perM>.05&&!opt.blueMarker?{hand,perM,reach:dragon.sizes().rope*(dragon.params.ropeK||1)+SPAN.reach,tol:SPAN.tol,
      contMax:SPAN.contMax,contRatio:SPAN.contRatio,margin:SPAN.margin,prev:fh?.raw&&now-fh.t>=0&&now-fh.t<=SPAN.contMs?fh.raw:null}:null;
    let r=DT.tr.track(img,markerSeed,{now,foreground,armSegments,face,interiorCurve,ribbonRetry:retryRibbon,diameter:!!tipEnabled,pigment:opt.blueMarker&&!bridge?null:opt.redPigment,alternateHand,primaryRadius,alternateRadius,armRadius:Math.max(.03,Math.min(.055,perM*.09)),span});
    if(process.env.HANFU_RAWDIAG)DT.rawDiag={t:now,curve:r?.curve?r.curve.map(q=>[+q[0].toFixed(4),+q[1].toFixed(4)]):null,hand:hand?[+hand.x.toFixed(4),+hand.y.toFixed(4)]:null,
      len:r?.len,span:r?.span||null,perM:Math.abs(CAM.a),rope:dragon.sizes().rope*(dragon.params.ropeK||1)};   // 诊断(帧日志 raw 字段)
    DT.marker=null;
    if(marker&&r){
      const distance=Math.hypot(r.curve[0][0]-marker.point.x,(r.curve[0][1]-marker.point.y)*h/w);
      if(distance<=.10){r={...r,headMarker:marker};DT.marker=marker;}
      else r=null; // A distant blue object must not relocate a red guide.
    }
    if(opt.blueMarker&&!DT.marker)r=bridge&&!tag?.smear?markerBridge(r,hand,w,h,now):null;
    // Keep accumulating independent geometric evidence, but do not bind an
    // anonymous room edge to the performer before a valid current wrist/body
    // mapping exists. Established tracks retain brief-occlusion continuity.
    const needsInitialAnchor = !DT.curve || now-DT.t >= 6000;
    const allowInitialBind = !needsInitialAnchor ||
      !!(CAM.ok && hand && (!visualHoldOnly()||observedGrip(S.lastLm,wristOf(side()),S.lastLmAt,now)));
    const priorFull=DT.fullHead,previousFull=DT.prevFullHead,tipSide=side();
    const trackInputBefore=DT.inputT;
    if(process.env.DRAGON_LOCAL_FRAGMENT_AUDIT==="1"){
      DT.preRaw=r;DT.diagHand=hand;DT.diagComps=DT.tr.debug.comps;DT.diagRope=dragon.sizes().rope*(dragon.params.ropeK||1);
    }
    DT.interiorAudit=DT.interiorDisplay=null;
    if(opt.interiorCurve){
      let ext=null;
      if(interiorCurve&&r?.interiorCurve&&allowInitialBind&&!r.foregroundRescue&&!r.headHint&&!r.headMarker&&trackInputBefore<now){
        const rope=dragon.sizes().rope*(dragon.params.ropeK||1);
        const m=connectedExtension(r,r.interiorCurve,hand,h/w,perM*rope,opt.interiorCfg);
        const dOther=alternateHand&&m?Math.hypot(alternateHand.x-m.p[0],(alternateHand.y-m.p[1])*h/w):Infinity;
        if(m&&(!alternateHand||(!r.alternateCandidate&&dOther>=m.near+Math.max(.038,perM*.15)&&dOther>m.near*1.27))){
          ext={...m,t:now,key:opticalKey()};
          const yes=extensionContinues(DT.interiorLast,ext,h/w);
          DT.interiorAudit={...m,confirmed:yes};
          if(yes&&opt.interiorApply!==false)DT.interiorDisplay={...ext,camera:{a:CAM.a,b:CAM.b,c:CAM.c,d:CAM.d}};
        }
      }
      DT.interiorLast=ext;
    }
    DT.fragmentGate=null;
    const fragment=opt.fragmentProof&&patch&&allowInitialBind&&!delayedPose&&!r?.alternateCandidate&&
      !r?.foregroundRescue&&!r?.interiorExtended&&trackInputBefore<now&&priorFull?.camera&&poseAge>=0&&poseAge<=75
      ?fragmentMismatch(r,priorFull,h/w,age):null;
    const rescuedFragment=fragment?provedFragmentHead(fragment,headPatch.find(patch,now,armSegments,face),hand,patch.reach):null;
    if(rescuedFragment){
      DT.fragmentGate={t:now,point:rescuedFragment,fragment:fragment.a,distance:Math.hypot(rescuedFragment[0]-fragment.old[0],(rescuedFragment[1]-fragment.old[1])*h/w)};
      // Do not admit the disconnected cloth as a complete new body or calibrate
      // the rope with it. Measured head is applied via the existing partial path.
      r=null;
    }
    // A fallback curve contains present RGB, but isn't promoted to full
    // solver history. Otherwise a one-frame rescue can move later rebounds.
    const foregroundCurve=r?.foregroundRescue?r:null;
    if(foregroundCurve)r=null;
    onDragonTrack({now,w,h,r,allowInitialBind});
    if(trackInputBefore!==now&&DT.inputT===now)noteConfirmedTurn(now,w,h,hand,receivedAt);
    if(trackInputBefore!==now&&DT.inputT===now){
      DT.foregroundProof=null;
      if(foregroundCurve&&allowInitialBind&&tipSide===side()&&DT.trackReason==='no-raw'&&
          measureStraightLine(foregroundCurve.curve,w,h).reason==='measured'){
        const {a,b,c,d}=CAM;
        DT.foregroundProof={t:now,image:foregroundCurve.liveHead,raw:foregroundCurve.curve,cord:foregroundCurve.foregroundCord||null,camera:{a,b,c,d}};
      }
    }
    if(trackInputBefore!==now&&DT.inputT===now){
      // A second color candidate can genuinely be visible yet not trustworthy as
      // a physics constraint. Keep this measurement in the preview layer only.
      DT.ribbonPreview=allowInitialBind&&DT.t!==now&&r?.retryRibbonCurve
        ?{t:now,points:r.retryRibbonCurve}:null;
      DT.loopRibbon=null;
      if(opt.unorientedLoop&&opt.previewSync&&!opt.blueMarker&&DT.t!==now&&(DT.trackReason==='ambiguous'||(opt.visibleSpan&&DT.trackReason==='outlier'))&&
        allowInitialBind&&hand&&poseAge>=0&&poseAge<=107&&CAM.ok&&DT.guide){
        const ref={t:DT.t,area:DT.fullHead?.area,curve:curveGuide.observedCurve};
        const loop=(DT.trackReason==='ambiguous'?(observedLoop(img,r,ref,hand,perM,now,priorRGB,face)||
          (opt.compactLoop===true?observedLoop(img,r,ref,hand,perM,now,priorRGB,face,true):null)):null)||
          (opt.visibleSpan===true&&!delayedPose&&trackInputBefore<now&&now-DT.t<=85&&
           (!(Number.isFinite(receivedAt))||(receivedAt-now>=-2&&receivedAt-now<=62))&&
           !r?.headHint&&!r?.alternateCandidate&&
           observedGrip(S.lastLm,wristOf(side()),S.lastLmAt,now)
            ?observedLoop(img,r,ref,hand,perM,now,priorRGB,face,'open'):null);
        if(loop)DT.loopRibbon={...loop,t:now,hand:side()};
      }
      if(opt.unorientedLoop&&opt.previewSync&&!opt.blueMarker){
        if(loopPixels.length!==img.data.length)loopPixels=new Uint8Array(img.data.length);
        loopPixels.set(img.data);
        lastLoopRGB={w:img.width,h:img.height,p:loopPixels,t:now};
      }
    }
    if(opt.blueMarker&&opt.markerFallback&&tag&&DT.t!==now){
      if(!allowInitialBind||DT.inputT!==now||!noteMarkerHead(tag,hand,w,h,now))DT.marker=null;
    }else if(!allowInitialBind&&DT.t!==now)DT.marker=null;
    if(opt.foldedRope&&opt.redPigment&&!opt.blueMarker&&allowInitialBind&&trackInputBefore!==now&&DT.inputT===now&&DT.trackReason==='ambiguous')
      recoverFoldedHead(r,hand,w,h,now,img,armSegments,face);
    if(preparePatch&&DT.t===now&&DT.fullHead?.raw){
      headPatch.feed(img,now);
      headPatch.remember(DT.fullHead.raw,now);
    }else if((usePatch||rescuedFragment)&&patch&&DT.trackReason==="no-raw"&&allowInitialBind&&DT.inputT===now&&DT.fullHead?.camera){
      const rescued=rescuedFragment?{point:rescuedFragment}:headPatch.find(patch,now,armSegments,face);
      if(rescued) {
        // Only fresh visible pixels can temporarily steer the head. Do not
        // advance the full-shape clock, identity, sizing or blue-marker state.
        const p=rescued.point,c=DT.fullHead.camera;
        DT.partial={t:now,image:p,p:[(p[0]-CAM.b)/CAM.a*c.a+c.b,(p[1]-CAM.d)/CAM.c*c.c+c.d],source:rescuedFragment?"red-fragment-head":"red-patch"};
      }
    }
    if(trackInputBefore!==now&&DT.inputT===now){
      const prior=DT.diameterTip,before=DT.previousDiameterTip;
      const tip=tipEnabled&&tipSide===side()?diameterHeadCandidate(r,hand,h/w,perM,dragon.sizes().rope*(dragon.params.ropeK||1)):null;
      if(tip){tip.t=now;DT.previousDiameterTip=prior;DT.diameterTip=tip;}
      else DT.diameterTip=DT.previousDiameterTip=null;
      const tGood=tip&&coherentDiameterTip(before,prior,tip);
      const newlyStuck=tGood&&primaryEndpointStuck(before,prior,previousFull,priorFull,hand,h/w);
      const acceptedWrong=opt.diameterAccepted&&DT.t===now&&newlyStuck&&
        admittedEndpointStillStuck(prior,tip,priorFull?.raw,DT.fullHead?.raw,h/w);
      const gapWrong=opt.diameterAccepted&&opt.diameterGap&&DT.t===now&&
        gapMidpointProof(before,prior,tip,previousFull,priorFull,DT.fullHead);
      const followsGap=opt.diameterAccepted&&opt.diameterGap&&DT.diameterArmed&&
        DT.partial?.source==='red-diameter-ends'&&DT.partial.t===prior?.t&&
        Number.isFinite(DT.diameterGapAt)&&now-DT.diameterGapAt<=108&&
        coherentDiameterAcrossGap(before,prior,tip,true);
      const arcEligible=opt.diameterAccepted&&opt.diameterGapArc&&DT.partial?.t!==now&&!!tip;
      const rawEndpoint=DT.t===now?DT.fullHead?.raw:r?.curve?.[0];
      const arcStale=arcEligible&&!acceptedWrong&&!gapWrong&&
        (DT.t===now||DT.trackReason==='outlier')&&
        arcGapMidpointProof(before,prior,tip,previousFull,priorFull,rawEndpoint);
      const arcFollowing=arcEligible&&DT.trackReason==='outlier'&&DT.diameterArmed&&
        DT.partial?.source==='red-diameter-ends'&&DT.partial.t===prior?.t&&
        now-prior.t<=100&&diameterWristArc(before,prior,tip);
      const early=opt.videoDemo&&opt.earlyTipSwing&&opt.diameterAccepted&&DT.t===now&&!!tGood&&
        (earlyTipIdentity(before,prior,tip,previousFull,priorFull,DT.fullHead)||
          earlyTipContinues(before,prior,tip,priorFull,DT.fullHead,DT.earlyTipAt));
      if((DT.t===now&&!acceptedWrong&&!gapWrong&&!arcStale&&!early)||!tip){DT.diameterArmed=false;DT.diameterGapAt=null;DT.diameterGapArcAt=null;DT.earlyTipAt=null;}
      const normalDiameter=(acceptedWrong||gapWrong||DT.trackReason==='outlier')&&
         (tGood||gapWrong||followsGap)&&(DT.diameterArmed||newlyStuck||gapWrong);
      if((normalDiameter||arcStale||arcFollowing||early)&&DT.partial?.t!==now&&
         DT.fullHead?.camera&&Math.abs(CAM.c)>.05){
        if(gapWrong)DT.diameterGapAt=now;
        if(early)DT.earlyTipAt=now;
        if(!normalDiameter&&(arcStale||arcFollowing))DT.diameterGapArcAt=now;
        DT.diameterArmed=true;
        const p=tip.p,c=DT.fullHead.camera;
        DT.partial={t:now,image:p,p:[(p[0]-CAM.b)/CAM.a*c.a+c.b,(p[1]-CAM.d)/CAM.c*c.c+c.d],
          source:'red-diameter-ends'};
        if(opt.videoDemo){
          const {a,b,c,d}=CAM;
          DT.partial.g={time:now/1000,headOnly:p,aspect:w/h,
            project:v=>[a*v.x+b,c*v.y+d],scale:[a,c],
            k:early&&!acceptedWrong&&!gapWrong?.043:DT.diameterGapArcAt===now?.056:.065,smooth:.021};
        }
      }
      if(DT.t===now)DT.clippedHead=DT.clippedProof=null;
      else noteClippedHead(r,hand,w,h,now,img,armSegments,face);
      updateSwingHead(now,w,h,hand,receivedAt);
    }
  }
  function recoverFoldedHead(r,hand,w,h,now,img,arms,face){
    // A folded valid ribbon may not have a useful principal axis. A visible
    // cord can disambiguate its head without admitting the entire shape.
    const last=DT.fullHead,age=now-DT.t,scale=Math.abs(CAM.a),ratio=h/w;
    if(!last?.raw||!last.camera||!DT.guide||!r?.parts?.length||!hand||!CAM.ok||scale<=.08||
       Math.abs(CAM.c)<=.05||age<14||age>88||now-S.lastLmAt>95||
       r.len/scale<.78||!observedGrip(S.lastLm,wristOf(side()),S.lastLmAt,now))return;
    const dir=curvedRopeCue(img,hand,r.curve);
    if(dir?.choice==null)return;
    const p=r.curve[dir.choice?r.curve.length-1:0],distance=(a,b)=>Math.hypot(a[0]-b[0],(a[1]-b[1])*ratio),
          reach=dragon.sizes().rope*(dragon.params.ropeK||1);
    const wristGap=distance(p,[hand.x,hand.y])/scale;
    if(wristGap<.18||wristGap>reach+.14||distance(p,last.raw)>Math.min(.235,.060+age*.0037)||
       p[0]<.012||p[0]>.988||p[1]<.012||p[1]>.988)return;
    if(face&&((p[0]-face.x)/face.rx)**2+((p[1]-face.y)/face.ry)**2<=1)return;
    for(const [a,b] of arms){
       const x=b[0]-a[0],y=(b[1]-a[1])*ratio,u=p[0]-a[0],v=(p[1]-a[1])*ratio;
       const t=Math.max(0,Math.min(1,(x*u+y*v)/(x*x+y*y||1)));
       if(Math.hypot(u-x*t,v-y*t)<.023)return;
    }
    const c=last.camera;
    const q=[(p[0]-CAM.b)/CAM.a*c.a+c.b,(p[1]-CAM.d)/CAM.c*c.c+c.d];
    DT.partial={t:now,image:p.slice(),p:q,source:"red-folded-tether"};
  }
  function noteClippedHead(r,hand,w,h,now,img,armSegments,face) {
    const age=now-DT.t, scale=Math.abs(CAM.a), ratio=h/w;
    if(!opt.clippedCord||opt.blueMarker||DT.t===now||!DT.curve||
       (DT.trackReason!=='short'&&DT.trackReason!=='outlier')||!hand||!CAM.ok||
       !observedGrip(S.lastLm,wristOf(side()),S.lastLmAt,now)||Math.abs(CAM.c)<.05||
       age<170||age>530||DT.partial?.t===now)return;
    const hit=chooseClippedCordHead(r,img,hand,ratio,scale,dragon.sizes().rope*(dragon.params.ropeK||1));
    if(!hit)return;
    const p=hit.p;
    if(face&&((p[0]-face.x)/face.rx)**2+((p[1]*ratio-face.y)/face.ry)**2<=1)return;
    for(const [a,b] of armSegments) {
      const x=b[0]-a[0],y=(b[1]-a[1])*ratio,u=p[0]-a[0],v=(p[1]-a[1])*ratio;
      const t=Math.max(0,Math.min(1,(u*x+v*y)/(x*x+y*y||1)));
      if(Math.hypot(u-x*t,v-y*t)<.028)return;
    }
    const before=DT.clippedProof, proof={...hit,t:now};
    DT.clippedProof=proof;
    if(!verifyClippedAdvance(hit,before,now,ratio))return;
    const {a,b,c,d}=CAM;
    // This is a separate head-only observation. Never create or resize a
    // complete body track based on clipped cloth.
    DT.clippedHead={image:p,t:now,source:'red-clipped-cord',g:{time:now/1000,headOnly:p,aspect:w/h,project:q=>[a*q.x+b,c*q.y+d],
      scale:[a,c],k:.020,smooth:.027}};
  }
  function noteDragonSize(r, wi, w, h, now) {
    const perM = Math.abs(CAM.a), hand = dragonWrist(now,side(),.5);
    if (perM < 0.05) return;
    const un = SZC.on ? dragonUnproject(CAM) : null;   // 分段映射在用时按换到世界里的长度量(和牵引分配一致)
    let Lr = r.len / perM;
    if (un) { Lr = 0; let q0 = un(r.curve[0][0], r.curve[0][1]); for (let i = 1; i < r.curve.length; i++) { const q1 = un(r.curve[i][0], r.curve[i][1]); Lr += Math.hypot(q1[0] - q0[0], q1[1] - q0[1]); q0 = q1; } }
    SZ.body.push(Lr); if (SZ.body.length > 600) SZ.body.shift();
    if (hand) { const c = r.curve[0], g = Math.hypot(c[0] - hand.x, (c[1] - hand.y) * h / w) / perM; SZ.gap.push(g); if (SZ.gap.length > 600) SZ.gap.shift(); }
    if (now - SZ.t < 2000 || SZ.body.length < 60 || !opt.autoSize) return; SZ.t = now;
    const q = (a, p) => a.slice().sort((x, y) => x - y)[Math.floor(a.length * p)];
    const z = dragon.sizes(), Lb = q(SZ.body, 0.8);
    const bk = THREE.MathUtils.clamp((Lb / z.seg - 1) / (z.nb - 2), 1.2, 4);
    if (SZC.on) SZ.bk = THREE.MathUtils.clamp((q(SZ.body, SZC.pct) / z.seg - 1) / (z.nb - 2), 1.2, 4);   // 只定目标,每帧慢慢靠过去(见 frame)
    else if (Math.abs(bk - dragon.params.bodyK) > 0.1 * dragon.params.bodyK) dragon.params.bodyK += (bk - dragon.params.bodyK) * 0.15;
    if (SZ.gap.length >= 60) { const rk = THREE.MathUtils.clamp(q(SZ.gap, 0.5) / z.rope, 0.6, 3);
      if (SZC.on) SZ.rk = rk; else if (Math.abs(rk - dragon.params.ropeK) > 0.1 * dragon.params.ropeK) dragon.params.ropeK += (rk - dragon.params.ropeK) * 0.15; }
    DT.size = `龙身 ${(Lb).toFixed(1)} m · 绳 ${(z.rope * dragon.params.ropeK).toFixed(2)} m`;
  }
  function fitCamera(lm, w, h, wl) {
    const xs = [], us = [], ys = [], vs = [];
    for (const i of [0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]) {
      const j = opt.mirror ? SWAP[i] : i, bone = avatar.bones[CAM_BONE[i]]; if (lm[j][3] < 0.6 || !bone) continue;
      bone.getWorldPosition(_pp); if (i === 0) _pp.y += avatar.noseAboveHead;   // 鼻尖比头骨高多少(汉服少女 9 cm;福珑儿头大,约 21 cm)
      xs.push(_pp.x); ys.push(_pp.y); us.push(lm[j][0]); vs.push(lm[j][1]);
    }
    if (xs.length < 5) return;
    const fit = (X, Y) => { const n = X.length, mx = X.reduce((a, b) => a + b) / n, my = Y.reduce((a, b) => a + b) / n; let sxy = 0, sxx = 0; for (let k = 0; k < n; k++) { sxy += (X[k] - mx) * (Y[k] - my); sxx += (X[k] - mx) ** 2; } const a = sxx > 1e-6 ? sxy / sxx : 0; return [a, my - a * mx]; };
    let [a, b] = fit(xs, us), [c, d] = fit(ys, vs);
    if (Math.abs(a) < 0.05 || Math.abs(c) < 0.05) return;
    let kAnchor = null;
    if (DCAM.on && wl) {
      if (Math.min(lm[11][3], lm[12][3], lm[23][3], lm[24][3]) >= 0.5) {
        const hx = (lm[23][0] + lm[24][0]) / 2, hy = (lm[23][1] + lm[24][1]) / 2, sx = (lm[11][0] + lm[12][0]) / 2, sy = (lm[11][1] + lm[12][1]) / 2;
        const Limg = Math.hypot((sx - hx) * w / h, sy - hy);
        const Lw = Math.hypot(wl[11][0] + wl[12][0] - wl[23][0] - wl[24][0], wl[11][1] + wl[12][1] - wl[23][1] - wl[24][1], wl[11][2] + wl[12][2] - wl[23][2] - wl[24][2]) / 2;
        if (Limg > 0.04 && Lw > 0.2) { const m = Lw / Limg; DCAM.mPerH = DCAM.mPerH == null ? m : DCAM.mPerH + (m - DCAM.mPerH) * 0.1; }
        const hb = measureBody(wl).height;
        if (hb > 1.0 && hb < 2.3) { DCAM.hgt.push(hb); if (DCAM.hgt.length > 300) DCAM.hgt.shift();
          if (DCAM.hgt.length >= 30 && ++DCAM.n % 30 === 0) DCAM.H = THREE.MathUtils.clamp(DCAM.hgt.slice().sort((p, q) => p - q)[DCAM.hgt.length >> 1], 1.3, 2.0); }
      }
      if (DCAM.mPerH != null) {
        DCAM.top ??= avatar.model?.hair_top ?? avatar.model?.top ?? 1.672;          // 人物头顶高(福珑儿 1.30;汉服少女 1.672)
        const s = DCAM.top / DCAM.H, ci = -1 / (DCAM.mPerH * s), ai = (opt.mirror ? -1 : 1) * Math.abs(ci) * h / w;   // 每个人物米 = 多少画面高 / 画面宽(像素横竖一样)
        const sd = side(), j = sd ? wristOf(sd) : -1, hb = sd ? avatar.bones[`hand_${sd}`] : null;
        if (hb && j >= 0 && lm[j][3] >= 0.6) { hb.getWorldPosition(_pp); b = lm[j][0] - ai * _pp.x; d = lm[j][1] - ci * _pp.y; kAnchor = 0.6; DCAM.yh = _pp.y; }
        // 舞者脚底在画面里的高度(看得见的脚踝 / 脚跟 / 脚尖里最低的那个),平滑
        let vfoot = -1; for (const i of [27, 28, 29, 30, 31, 32]) if (lm[i][3] >= 0.5) vfoot = Math.max(vfoot, lm[i][1]);
        if (vfoot > 0) DCAM.vf = DCAM.vf == null ? vfoot : DCAM.vf + (vfoot - DCAM.vf) * 0.3;
        else { const mean = (A) => A.reduce((p, q) => p + q, 0) / A.length; b = mean(us) - ai * mean(xs); d = mean(vs) - ci * mean(ys); }
        a = ai; c = ci;
      }
    }
    const k = CAM.ok ? 0.3 : 1, kb = CAM.ok && kAnchor != null ? kAnchor : k;
    CAM.a += (a - CAM.a) * k; CAM.b += (b - CAM.b) * kb; CAM.c += (c - CAM.c) * k; CAM.d += (d - CAM.d) * kb; CAM.ok = true; CAM.aspect = w / h;
  }
  // 杆子朝向(HANFU_STICK_AIM=0 关):有新鲜的真龙识别时,杆子转向「手 → 真龙龙头目标」(画面平面里转 85%;前后深度保留手骨的)。
  // 以前杆子方向全靠人物手骨朝向,lite 的手腕朝向不准:样本视频里 3D 杆子和「手 → 真龙起点」夹角中位 100°、58% 的帧反着,
  // 牵引又被「绳长包络」限在 3D 杆头附近,龙头够不着真龙,龙身落到另一边。现在夹角中位 39°、反着的 18%
  const STICK = { on: process.env.HANFU_STICK_AIM !== "0", w: 0.85, dir: new THREE.Vector3(), q: new THREE.Quaternion(), ax: new THREE.Vector3() };
  function aimStick(gr, now) {
    const g = DT.guide;
    if (!(opt.dragonCap && g && g.curve && DT.curve && now - DT.t < guideFresh() && CAM.ok)) return;
    let tx, ty; const h = dragon.state.headTarget;
    if (h) { tx = h.x; ty = h.y; }                                  // 滤过的龙头目标(上一帧)
    else { const c0 = g.curve[0], p0 = g.project({ x: 0, y: 0 }); tx = (c0[0] - p0[0]) / g.scale[0]; ty = (c0[1] - p0[1]) / g.scale[1]; }
    const dx = tx - gr.pos.x, dy = ty - gr.pos.y, L = Math.hypot(dx, dy);
    if (!(L >= 0.06 && L <= 1.2)) return;
    const az = THREE.MathUtils.clamp(gr.axis.z, -0.7, 0.7), k = Math.sqrt(1 - az * az) / L;
    STICK.dir.set(dx * k, dy * k, az);
    STICK.ax.copy(gr.axis).lerp(STICK.dir, STICK.w).normalize();
    STICK.q.setFromUnitVectors(gr.axis, STICK.ax); gr.up.applyQuaternion(STICK.q); gr.axis.copy(STICK.ax);
  }
  // 第六轮(STK,HANFU_DRAGON_STICK=0 关):杆子方向限角速度 / 角加速度地转向目标。以前一阶 30 ms 平滑,目标方向(转向龙头目标)
  // 一跳角速度瞬间跳起,杆头加速度没有上限,看着一抽一抽
  const _sn = new THREE.Vector3(), _swd = new THREE.Vector3(), _sdw = new THREE.Vector3(), _sq = new THREE.Quaternion();
  function smoothGrip(g, dt) {
    if (!gripS.ok) { gripS.pos.copy(g.pos); gripS.axis.copy(g.axis); gripS.up.copy(g.up); gripS.v.set(0, 0, 0); gripS.w = new THREE.Vector3(); gripS.ok = true; return; }
    const w = 2 * Math.PI * 9, n = Math.max(1, Math.ceil(dt / (1 / 240))), h = dt / n;
    for (let i = 0; i < n; i++) { gripS.v.addScaledVector(g.pos.clone().sub(gripS.pos), w * w * h).multiplyScalar(1 - 2 * w * h); gripS.v.clampLength(0, 7); gripS.pos.addScaledVector(gripS.v, h); }
    const k = 1 - Math.exp(-dt / 0.03);
    if (STK) {
      gripS.w ??= new THREE.Vector3();
      for (let i = 0; i < n; i++) {
        const th = Math.acos(THREE.MathUtils.clamp(gripS.axis.dot(g.axis), -1, 1));
        _sn.crossVectors(gripS.axis, g.axis); const sl = _sn.length();
        if (sl > 1e-6) _sn.multiplyScalar(1 / sl); else if (th > 1) _sn.crossVectors(gripS.axis, gripS.up).normalize(); else _sn.set(0, 0, 0);
        _swd.copy(_sn).multiplyScalar(Math.min(STK.maxVel, STK.kp * th, Math.sqrt(2 * STK.maxAcc * th)));
        _sdw.subVectors(_swd, gripS.w); const L = _sdw.length(), lim = STK.maxAcc * h; if (L > lim) _sdw.multiplyScalar(lim / L);
        gripS.w.add(_sdw);
        const ang = gripS.w.length() * h;
        if (ang > 1e-9) { _sq.setFromAxisAngle(_sdw.copy(gripS.w).normalize(), ang); gripS.axis.applyQuaternion(_sq).normalize(); }
      }
    } else gripS.axis.lerp(g.axis, k).normalize();
    gripS.up.lerp(g.up, k); gripS.up.addScaledVector(gripS.axis, -gripS.up.dot(gripS.axis)).normalize();
  }
  function armsFromImage(lm, asp, m) {
    if (!ARM2D.k) return;
    const li = (i) => (m ? SWAP[i] : i);
    const iv = (a, b) => [(lm[li(b)][0] - lm[li(a)][0]) * asp * (m ? -1 : 1), -(lm[li(b)][1] - lm[li(a)][1])];
    let sw = 0, si = 0;
    for (const [a, b] of [[11, 12], [11, 23], [12, 24], [23, 24]]) {
      if (lm[li(a)][3] < 0.5 || lm[li(b)][3] < 0.5) continue;
      const v = iv(a, b); si += Math.hypot(v[0], v[1]); sw += Math.hypot(Pbuf[b * 3] - Pbuf[a * 3], Pbuf[b * 3 + 1] - Pbuf[a * 3 + 1]);
    }
    if (si < 0.05 || sw < 0.1) return;
    const sc = sw / si;
    const move = (a, b, rest) => {
      if (lm[li(a)][3] < 0.5 || lm[li(b)][3] < 0.5) return;
      const wx = Pbuf[b * 3] - Pbuf[a * 3], wy = Pbuf[b * 3 + 1] - Pbuf[a * 3 + 1], wz = Pbuf[b * 3 + 2] - Pbuf[a * 3 + 2], L = Math.hypot(wx, wy, wz);
      if (L < 0.05) return;
      const v = iv(a, b), nx = wx + (v[0] * sc - wx) * ARM2D.k, ny = wy + (v[1] * sc - wy) * ARM2D.k, n = Math.hypot(nx, ny, wz);
      if (n < 1e-4) return;
      const dx = nx * L / n - wx, dy = ny * L / n - wy, dz = wz * L / n - wz;
      for (const i of [b, ...rest]) { Pbuf[i * 3] += dx; Pbuf[i * 3 + 1] += dy; Pbuf[i * 3 + 2] += dz; }
    };
    move(11, 13, [15, 17, 19, 21]); move(13, 15, [17, 19, 21]);
    move(12, 14, [16, 18, 20, 22]); move(14, 16, [18, 20, 22]);
  }
  // 转身时(人侧身超过 75° 或背对镜头)身体姿势这一帧不采用(poseFlipped),但胯 / 肩 / 膝 / 脚踝在画面里的高低照样准,
  // 起跳判断还要用:样本视频里那次真跳是边转身边跳,以前整段被挡掉。只送起跳判断,姿势、位置都不动。HANFU_JUMP_TURN=0 关。
  const JUMP_TURN = process.env.HANFU_JUMP_TURN !== "0";
  function noteJumpOnly(lm, wl, w, h, now) {
    if (lm[23][3] < 0.5 || lm[24][3] < 0.5 || lm[11][3] < 0.5 || lm[12][3] < 0.5) return;
    const hx = (lm[23][0] + lm[24][0]) / 2, hy = (lm[23][1] + lm[24][1]) / 2;
    const sx = (lm[11][0] + lm[12][0]) / 2, sy = (lm[11][1] + lm[12][1]) / 2;
    const Limg = Math.hypot((sx - hx) * w / h, sy - hy);
    const Lw = Math.hypot(wl[11][0] + wl[12][0] - wl[23][0] - wl[24][0], wl[11][1] + wl[12][1] - wl[23][1] - wl[24][1], wl[11][2] + wl[12][2] - wl[23][2] - wl[24][2]) / 2;
    if (Limg < 0.04 || Lw < 0.2) return;
    noteJump(lm, hy, Limg, Lw / Limg, now);
  }
  function noteRoot(lm, wl, w, h, now) {
    if (lm[23][3] < 0.5 || lm[24][3] < 0.5 || lm[11][3] < 0.5 || lm[12][3] < 0.5) return;
    const hx = (lm[23][0] + lm[24][0]) / 2, hy = (lm[23][1] + lm[24][1]) / 2;
    const sx = (lm[11][0] + lm[12][0]) / 2, sy = (lm[11][1] + lm[12][1]) / 2;
    const Limg = Math.hypot((sx - hx) * w / h, sy - hy);
    const Lw = Math.hypot(wl[11][0] + wl[12][0] - wl[23][0] - wl[24][0], wl[11][1] + wl[12][1] - wl[23][1] - wl[24][1], wl[11][2] + wl[12][2] - wl[23][2] - wl[24][2]) / 2;
    if (Limg < 0.04 || Lw < 0.2) return;
    const mPerH = Lw / Limg;
    let X = (hx - 0.5) * (w / h) * mPerH;
    if (opt.mirror) X = -X;
    const D = mPerH / (2 * Math.tan(VFOV / 2));
    if (ROOT.d0 == null) ROOT.d0 = D;
    ROOT.d0 += (D - ROOT.d0) * 0.002;
    ROOT.tx = THREE.MathUtils.clamp(X, -1.8, 1.8);
    ROOT.tz = THREE.MathUtils.clamp(ROOT.d0 - D, -1.2, 1.2);
    noteJump(lm, hy, Limg, mPerH, now);
  }
  // 起跳(opt.jump,false = 关,和以前一样始终脚踩地):贴地那一步把最低的鞋底放回地面,双脚离地时人也被按在地上。
  // 只认真正的起跳:画面里“较低那只脚”和胯同时快速往上(各超过 0.9 躯干长/秒)、人在画面里大小没变(不是走远)才开始算。
  // 离地高度 = 起跳前 0.2 秒内脚 / 胯的最低位置往上升了多少,两者取小:只有脚往上(龙挡住脚、关键点往上漂)
  // 或只有胯往上(蹲下再站起)都抬不起来;最多算 0.8 秒,往下落再停住、或回到起跳前高度就算落地
  const jumpTrace = process.env.HANFU_JUMP_TRACE === "1";
  // 起跳第二版(默认;HANFU_JUMP_V2=0 回到上面的旧规则)。旧规则按脚 / 胯的速度判断:lite 的脚踝每帧上下跳约 3% 画面,
  // 站着甩龙时也会误触发,真跳(0.3 秒)反而因平滑后速度不够认不出。
  // 样本视频里唯一一次双脚离地是 11.57–11.73 秒的转身小跳(ViTPose:起跳前 / 落地后脚位取较高者当地面,两脚都高于地面才算;
  // 12.9 秒那下是跑跳步,脚没离地)。lite 对各关节的反应有先后(脚先抬、胯晚约 0.1 秒到顶),所以不要求同一帧里各项同时过线,
  // 而是看过去 W 秒的汇总证据。参数用 13 份录像搜出(posefix/psearch.py:app 实跑 10 份 + 合成起跳 + 33 分钟实拍):
  // 真跳 52/52、合成 20 / 30 cm 起跳 9/9、乱跳 0;每个参数往两边挪一到两档结果不变(W 在 0.16–0.22 秒都行,取中间)。
  // 每一帧(单位 = 过去 1 秒躯干长中位数 L):两脚踝、两膝都看得见且脚在画面里才算数;
  //   身体上移 = 胯比 1 秒中位数高 0.06–0.38、肩比 0.45 秒最低点高 ≥ 0.14(和胯差 ≤ 0.3)、肩比 1 秒中位数升得不比胯少 0.08 以上、
  //             躯干长变化 ≤ 15%(不是走近走远,也不是 lite 把胯认歪);
  // 起跳 = 这一帧身体上移,且过去 W 秒里:胯最高升 ≥ 0.13、较低那只脚最高抬 ≥ 0.08(两脚都离地;跑跳步总有一只踩着)、
  //        较高那只脚最高抬 ≥ 0.16、两膝平均最高升 ≥ 0.14(举龙挺身时膝不动)。10 cm 以下的小跳和龙绕腿时的噪声一样大,不认。
  // 认出以后不跟着稀疏、带噪声的识别点走,而是按抛体走:高度 = 胯比 1 秒中位数高出的量(lite 米制,5–30 cm;舞者真实身高 163 cm,
  // lite 量成 161 cm,尺寸准到 1%,不放大);时长按自由落体算,已经比起跳晚了多少就缩短多少(最短 0.22 秒),让落地和真人对齐;
  // 上升途中量到更高(大跳认出时人还在往上)就补速度,位置连续。她那一跳 ViTPose 量双脚离地 7.3–9.5 cm。HANFU_JUMP_P='{"W":0.19,...}' 可临时改参数。
  const JUMP2 = { on: process.env.HANFU_JUMP_V2 !== "0", hist: [], t0: -1e9, h: 0, T: 0, last: -1e9, ts: -1e9, y0: 0, v0: 0, g: 9.8, land: -1e9,
    P: Object.assign({ W: 0.19, h0: 0.06, s0: 0.14, rig: 0.08, lr: 0.15, bmax: 0.13, low: 0.08, fh: 0.16, k: 0.14 },
      process.env.HANFU_JUMP_P ? JSON.parse(process.env.HANFU_JUMP_P) : {}) };
  function noteJump2(lm, Limg, mPerH, now) {
    if (opt.jump === false) { JUMP2.hist.length = 0; return; }
    const P = JUMP2.P, H = JUMP2.hist, mid = (a, b) => (lm[a][1] + lm[b][1]) / 2;
    const cur = { t: now, hip: mid(23, 24), sh: mid(11, 12), fa: mid(27, 28), fh: Math.min(lm[27][1], lm[28][1]), kn: mid(25, 26), L: Limg,
      ok: false, body: false, hb: 0, low: 0, up: 0, kb: 0 };
    const hl = H.filter((q) => q.t >= now - 1000), hs = H.filter((q) => q.t >= now - 450);
    H.push(cur); while (H.length && H[0].t < now - 1000) H.shift();
    if (hl.length < 5 || hs.length < 3 || !(Limg > 0)) return;
    const med = (a) => { const b = [...a].sort((x, y) => x - y), n = b.length; return n % 2 ? b[n >> 1] : (b[n / 2 - 1] + b[n / 2]) / 2; };
    const L = med(hl.map((q) => q.L)), hb = (med(hl.map((q) => q.hip)) - cur.hip) / L;
    const hu = (Math.max(...hs.map((q) => q.hip)) - cur.hip) / L, su = (Math.max(...hs.map((q) => q.sh)) - cur.sh) / L;
    const fa = (med(hl.map((q) => q.fa)) - cur.fa) / L, fh = (med(hl.map((q) => q.fh)) - cur.fh) / L;
    const sb = (med(hl.map((q) => q.sh)) - cur.sh) / L, kb = (med(hl.map((q) => q.kn)) - cur.kn) / L, Lr = Limg / L;
    cur.ok = Math.min(lm[27][3], lm[28][3], lm[25][3], lm[26][3]) >= 0.5 && Math.max(lm[27][1], lm[28][1]) < 0.98;
    cur.body = cur.ok && Math.abs(Lr - 1) <= P.lr && hb >= P.h0 && hb <= 0.38 && su >= P.s0 && Math.abs(hu - su) <= 0.3 && sb >= hb - P.rig;
    cur.hb = hb; cur.low = 2 * fa - fh; cur.up = fh; cur.kb = kb;
    const win = H.filter((q) => q.ok && q.t >= now - P.W * 1000);
    const top = (f) => Math.max(-9, ...win.map(f));
    const bmax = Math.max(-9, ...win.filter((q) => q.body).map((q) => q.hb)), lowmax = top((q) => q.low), fhmax = top((q) => q.up), kmax = top((q) => q.kb);
    const fire = cur.body && bmax >= P.bmax && lowmax >= P.low && fhmax >= P.fh && kmax >= P.k;
    const inAir = now < JUMP2.land;
    const liftNow = THREE.MathUtils.clamp(hb * L * mPerH, 0, 0.35);   // lite 米制尺寸对真人准到 1%(163 cm 的舞者 lite 量成 161 cm),不再放大
    if (fire && !inAir && now - JUMP2.last > 300) {
      // 起跳:按量到的高度和「已经晚了多少」定抛物线 —— 高度 h、总时长 T(自由落体时长减去延迟,最短 0.22 秒,落地和真人对齐),
      // 等效重力 g = 8h/T²、初速度 v0 = 4h/T
      const lift = THREE.MathUtils.clamp(bmax * L * mPerH, 0.05, 0.3), Tfull = 2 * Math.sqrt(2 * lift / 9.8);
      const t1 = Math.min(...win.filter((q) => q.body || q.low >= P.low || q.up >= P.fh || q.kb >= P.k).map((q) => q.t));   // 估计的起跳时刻
      const T = Math.max(0.22, Tfull - (now - t1) / 1000);
      Object.assign(JUMP2, { t0: now, ts: now, y0: 0, v0: 4 * lift / T, g: 8 * lift / (T * T), h: lift, T, t1 });
      JUMP2.land = now + T * 1000; JUMP2.last = JUMP2.land;
      if (jumpTrace) console.log(`JUMP2_LAUNCH t=${now.toFixed(0)} h=${lift.toFixed(3)} T=${T.toFixed(2)}`);
    } else if (inAir && cur.ok && Math.abs(Lr - 1) <= P.lr && su >= P.s0 && sb >= hb - P.rig) {
      // 上升途中量到人比预计的最高点还高(大跳认出时人还在往上):把速度补到正好够到新高度,位置不跳,只是多往上走一段。
      // 已经确认在空中,这里只要求整个人平移往上,不设「胯最多高 0.38 躯干长」的上限(30 cm 的跳在空中会超过它),总高度仍封顶 30 cm
      const dt = (now - JUMP2.ts) / 1000, v = JUMP2.v0 - JUMP2.g * dt, y = JUMP2.y0 + JUMP2.v0 * dt - JUMP2.g * dt * dt / 2;
      const apex = y + (v > 0 ? v * v / (2 * JUMP2.g) : 0), want = Math.min(liftNow, 0.3);
      if (v > 0 && want > apex + 0.01) {
        const v2 = Math.sqrt(Math.max(0, 2 * JUMP2.g * (want - y)));
        Object.assign(JUMP2, { ts: now, y0: y, v0: v2, h: want });
        JUMP2.land = now + (v2 + Math.sqrt(v2 * v2 + 2 * JUMP2.g * y)) / JUMP2.g * 1000; JUMP2.last = JUMP2.land;
        if (jumpTrace) console.log(`JUMP2_BOOST t=${now.toFixed(0)} h=${want.toFixed(3)} y=${y.toFixed(3)}`);
      }
    }
    if (jumpTrace) console.log(`JUMP2_TRACE t=${now.toFixed(0)} hb=${hb.toFixed(2)} hu=${hu.toFixed(2)} su=${su.toFixed(2)} sb=${sb.toFixed(2)} fa=${fa.toFixed(2)} fh=${fh.toFixed(2)} kb=${kb.toFixed(2)} Lr=${Lr.toFixed(2)} ok=${cur.ok} body=${cur.body} bmax=${bmax.toFixed(2)} low=${lowmax.toFixed(2)} up=${fhmax.toFixed(2)} k=${kmax.toFixed(2)} fire=${fire} h=${JUMP2.h.toFixed(3)} T=${JUMP2.T.toFixed(2)}`);
  }
  function jumpHeight(now) {             // 抛体:从 (ts, y0, v0) 起按等效重力 g 走,落地(y ≤ 0)后为 0
    if (!JUMP2.on) return JUMP.ty;
    if (now < JUMP2.ts || now >= JUMP2.land) return 0;
    const dt = (now - JUMP2.ts) / 1000;
    return Math.max(0, JUMP2.y0 + JUMP2.v0 * dt - JUMP2.g * dt * dt / 2);
  }
  const JUMP = { hist: [], L: null, t: null, pf: 0, ph: 0, vf: 0, vh: 0, air: 0, down: false, foot0: 0, hip0: 0, ty: 0, y: 0, rh: [], holdY: null };
  const JUMP_HOLD = process.env.HANFU_JUMP_HOLD !== "0";
  function noteJump(lm, hy, Limg, mPerH, now) {
    if (JUMP2.on) return noteJump2(lm, Limg, mPerH, now);
    const dt = JUMP.t == null ? 0 : Math.min(0.2, Math.max(0, (now - JUMP.t) / 1000)); JUMP.t = now;
    const footY = (a) => Math.max(lm[a][1], lm[a + 2][1], lm[a + 4][1]);
    if (opt.jump === false || Math.min(lm[27][3], lm[28][3]) < 0.5) { JUMP.ty = 0; JUMP.air = 0; JUMP.L = null; JUMP.hist.length = 0; return; }
    const foot = Math.max(footY(27), footY(28));
    const H = JUMP.hist; H.push([now, foot, hy]); while (H.length && now - H[0][0] > 200) H.shift();
    if (JUMP.L == null || dt <= 0) { JUMP.L ??= Limg; JUMP.pf = foot; JUMP.ph = hy; JUMP.ty = 0; return; }
    const k = (tau) => 1 - Math.exp(-dt / tau);
    JUMP.vf += ((JUMP.pf - foot) / dt / Limg - JUMP.vf) * k(0.05); JUMP.pf = foot;
    JUMP.vh += ((JUMP.ph - hy) / dt / Limg - JUMP.vh) * k(0.05); JUMP.ph = hy;
    const steady = Math.abs(Limg / JUMP.L - 1) < 0.08;
    if (!JUMP.air) {
      JUMP.L += (Limg - JUMP.L) * k(0.5);
      if (steady && JUMP.vf > 0.9 && JUMP.vh > 0.9) {
        JUMP.air = 1e-3; JUMP.down = false;
        JUMP.foot0 = Math.max(...H.map((x) => x[1])); JUMP.hip0 = Math.max(...H.map((x) => x[2]));
      }
    }
    if (JUMP.air) {
      JUMP.air += dt;
      const lift = Math.min(JUMP.foot0 - foot, JUMP.hip0 - hy);
      JUMP.ty = THREE.MathUtils.clamp(lift * mPerH - 0.01, 0, 0.7);   // 腾空时不再看大小:跳舞时躯干前后倾,画面里的躯干长本来就会变
      if (JUMP.vf < -0.8) JUMP.down = true;
      if (JUMP.air > 0.8 || (JUMP.air > 0.1 && lift < 0.005) || (JUMP.down && JUMP.vf > -0.3)) { JUMP.air = 0; JUMP.ty = 0; }
    } else JUMP.ty = 0;
    if (jumpTrace) console.log(`JUMP_TRACE t=${now.toFixed(0)} foot=${foot.toFixed(3)} hip=${hy.toFixed(3)} vf=${JUMP.vf.toFixed(2)} vh=${JUMP.vh.toFixed(2)} air=${JUMP.air.toFixed(2)} ty=${JUMP.ty.toFixed(3)} mPerH=${mPerH.toFixed(2)} steady=${steady}`);
  }

  // ---- 识别结果
  // 识别模型偶尔会把人前后认反一帧(胯的朝向突然跳 100° 以上,下一帧又回来),人物会被带着猛转一下、龙也跟着穿过身体。
  // 朝向比上一次跳了 60° 以上的结果先不用;连续 3 次都是这样才认为人真的转身了
  const FLIP = { yaw: null, n: 0, faceCamera: true };
  // 转身跟踪(mocap/turn-track.mjs,默认开):不再丢掉侧身 / 背身的帧,而是按连续性判断这一帧 lite 有没有把人前后 / 左右认反,认反了就改回来,
  // 人物跟着整圈转;胯的 ±40° 上限改成「相对跟踪到的身体朝向」。HANFU_TURN=0 → 原来的 poseFlipped,逐字节不变。
  // HANFU_TURN_P='{"kfront":0.02,...}' 临时改参数;HANFU_TURN_TRACE=1 每帧打印 TURN_TRACE
  // 第八轮:躯干不合理的识别帧不用(HANFU_TORSO_GATE=0 关)。客户视频转身时 lite 有的帧整个骨架上下颠倒(肩在胯下面)、
  // 脊柱忽长忽短;以前照样送进人物,胸 / 头一帧转 100° 以上又转回来 —— 看着就是抽搐。和转身跟踪的 skip 一样处理:这一帧不用,保持上一帧。
  const TGATE = process.env.HANFU_TORSO_GATE !== "0" ? Object.assign({ maxTilt: 60, lenLo: 0.6, lenHi: 1.5, maxHold: 0.3, len: null, badSince: null, n: 0,
    check(wl, tt) {
      const s = [0, 1, 2].map((k) => (wl[11][k] + wl[12][k] - wl[23][k] - wl[24][k]) / 2), L = Math.hypot(s[0], s[1], s[2]);
      const up = -s[1] / Math.max(L, 1e-6);   // lite 世界坐标 y 朝下:站着 up ≈ 1
      let bad = up < Math.cos(this.maxTilt * Math.PI / 180) || (this.len != null && (L < this.len * this.lenLo || L > this.len * this.lenHi));
      if (bad && this.badSince != null && tt - this.badSince > this.maxHold) bad = false;   // 连着不合理超过 maxHold 秒:当真
      if (!bad) { this.len = this.len == null ? L : this.len + (L - this.len) * 0.05; this.badSince = null; } else { if (this.badSince == null) this.badSince = tt; this.n++; }
      return bad;
    } }, (() => { try { return JSON.parse(process.env.HANFU_TORSO_GATE_JSON || "{}"); } catch { return {}; } })()) : null;
  const TURN = { on: process.env.HANFU_TURN !== "0", tr: null, r: null, trace: process.env.HANFU_TURN_TRACE === "1", target: null, disp: 0, u: 0, ut: null, rate: 720 };
  // 转身时手臂稳定(HANFU_TURN_ARMS=0 关):lite 侧身、背身时手臂点误差大、来回跳(离线对 Multi-HMR 2:被改写的帧手臂误差约是正面的 3 倍,
  // 手腕一帧能跳半个躯干长;真人转身时手臂相对身体基本不动)。在「随躯干转的身体坐标」里给手臂点(肘、腕、手)加低通 ——
  // 身体转动本身不受影响,只压手臂相对身体的抖动。按不可靠程度加重:转身(TURN.u)、这只手臂被挡住(可见度低,lite 在猜,
  // 一帧能从朝下变成朝上);正面、原样、看得清时直通,和以前一样
  const SPINARM = { on: process.env.HANFU_TURN !== "0" && process.env.HANFU_TURN_ARMS !== "0", u: [0, 0], t: null, loc: null, tau: 0.08 };
  const ARMPTS = [[13, 15, 17, 19, 21], [14, 16, 18, 20, 22]];      // 左臂、右臂(人物坐标的左右)
  function spinArms(t) {
    const S2 = SPINARM;
    const dt = S2.t == null ? 0.033 : Math.min(Math.max(t - S2.t, 0), 0.2); S2.t = t;
    // 身体坐标:原点肩中点,上 = 胯中点 → 肩中点,右 = 两肩 + 两胯连线(去掉竖直分量),前 = 上 × 右
    const g = (i, k) => Pbuf[i * 3 + k];
    const sc = [0, 1, 2].map((k) => (g(11, k) + g(12, k)) / 2), hc = [0, 1, 2].map((k) => (g(23, k) + g(24, k)) / 2);
    let up = sc.map((v, k) => v - hc[k]); const ul = Math.hypot(up[0], up[1], up[2]) || 1; up = up.map((v) => v / ul);
    let rt = [0, 1, 2].map((k) => g(11, k) - g(12, k) + g(23, k) - g(24, k)); const dd = rt[0] * up[0] + rt[1] * up[1] + rt[2] * up[2];
    rt = rt.map((v, k) => v - dd * up[k]); const rl = Math.hypot(rt[0], rt[1], rt[2]); if (rl < 1e-6) { S2.loc = null; return; } rt = rt.map((v) => v / rl);
    const fw = [up[1] * rt[2] - up[2] * rt[1], up[2] * rt[0] - up[0] * rt[2], up[0] * rt[1] - up[1] * rt[0]], A = [rt, up, fw];
    if (!S2.loc) S2.loc = [null, null];
    for (let s = 0; s < 2; s++) {
      const pts = ARMPTS[s];
      // 这只手臂的不可靠程度:转身(TURN.u)和被挡住(肘、腕可见度 0.55 → 0.25)取大
      const vis = Math.min(T.vis[pts[0]] ?? 1, T.vis[pts[1]] ?? 1), uNow = Math.max(TURN.u, 1 - THREE.MathUtils.smoothstep(vis, 0.25, 0.55));
      S2.u[s] = uNow >= S2.u[s] ? uNow : S2.u[s] + (uNow - S2.u[s]) * (1 - Math.exp(-dt / 0.3));
      const loc = pts.map((i) => { const v = [g(i, 0) - sc[0], g(i, 1) - sc[1], g(i, 2) - sc[2]]; return A.map((a) => a[0] * v[0] + a[1] * v[1] + a[2] * v[2]); });
      if (!S2.loc[s] || S2.u[s] < 1e-3) { S2.loc[s] = loc; continue; }       // 直通(状态跟着走,之后进入不跳)
      const tau = S2.tau * S2.u[s], al = tau > 1e-4 ? 1 - Math.exp(-dt / tau) : 1;
      for (let n = 0; n < pts.length; n++) {
        const L = S2.loc[s][n], i = pts[n];
        for (let k = 0; k < 3; k++) L[k] += (loc[n][k] - L[k]) * al;
        for (let k = 0; k < 3; k++) Pbuf[i * 3 + k] = sc[k] + rt[k] * L[0] + up[k] * L[1] + fw[k] * L[2];
      }
    }
  }
  if (TURN.on) TURN.tr = new TurnTracker(Object.assign(process.env.HANFU_TURN_HYST !== "0" ? { hyst: +(process.env.HANFU_TURN_HYST_DEG || 25) } : {}, (() => { try { return JSON.parse(process.env.HANFU_TURN_P || "{}"); } catch (e) { console.error("HANFU_TURN_P: " + e.message); return {}; } })()));
  function poseFlipped(wl) {
    const y = Math.atan2(-(wl[23][2] - wl[24][2]), wl[23][0] - wl[24][0]);
    // 舞龙时人是面向镜头的:识别结果显示人侧身超过 75° 或背对镜头时,基本都是被龙挡住后认反了,而且会连着好几帧 —— 不采用,保持上一个正常姿势
    if (FLIP.faceCamera && Math.abs(y) > 1.3) return true;
    if (FLIP.yaw == null) { FLIP.yaw = y; return false; }
    let d = Math.abs(y - FLIP.yaw); if (d > Math.PI) d = 2 * Math.PI - d;
    if (d > 1.05 && ++FLIP.n < 3) return true;
    FLIP.n = 0; FLIP.yaw = y; return false;
  }
  // ---- 双机位:有标定(选项 calib)时,主机位的人体结果要等副机位同一时刻的结果(onPose2)到了一起三角测量,
  // 换掉 MediaPipe 单目估的世界坐标(深度方向误差大)。副机位 120 毫秒内没到就按单目处理这一帧
  const MV = { rig: null, pend: null, v2: null, fused: 0, mono: 0, n: 0, err: 0, root: null, reason: "等待配对", lastT: -Infinity, blend: 0, lastStereo: null, stereoT: -Infinity };
  function onPose2({ t, now, w, h, lm, captured = t }) {
    if (!Number.isFinite(t) || t <= MV.lastT) return;
    MV.v2 = { t, now, w, h, lm, captured };
    if (MV.pend && MV.pend.t === t) { const a = MV.pend; MV.pend = null; poseIn(a); }
  }
  function onPose(a) {
    if (!Number.isFinite(a.t) || a.t <= MV.lastT) return;
    if (!MV.rig) return poseIn(a);
    if (MV.pend) { const p = MV.pend; MV.pend = null; poseIn(p); }       // 上一帧还在等:不等了
    if (MV.v2 && MV.v2.t === a.t) return poseIn(a);
    MV.pend = a;
  }
  function poseIn(a) {
    if (a.t <= MV.lastT) return;
    MV.lastT = a.t;
    if (MV.rig && a.lm && a.wl) {
      const b = MV.v2, paired = b && b.t === a.t;
      const aspectOK = (v,c) => v && v.w>0 && v.h>0 && Math.abs(v.w/v.h-c.w/c.h)<.01;
      const timely = paired && Math.abs(b.captured-a.t)<=40 && Math.abs(b.now-a.now)<=120;
      const valid = timely && b.lm && aspectOK(a,MV.rig.cams[0]) && aspectOK(b,MV.rig.cams[1]);
      const r = valid ? fusePose(MV.rig,[a.lm,b.lm],a.wl) : null;
      if (r && r.wl && r.n>=8) {
        MV.fused++; MV.n=r.n; MV.err=r.err; MV.root=r.root;
        MV.lastStereo=r.wl; MV.stereoT=a.t; MV.blend=Math.min(1,MV.blend+.25); MV.reason="双机位融合";
      } else {
        MV.mono++; MV.blend=Math.max(0,MV.blend-.25);
        MV.reason=!paired?"副机位超时":!timely?"时间差过大":!valid?"副机位缺失/尺寸不符":"观测质量不足";
      }
      if (MV.lastStereo && a.t-MV.stereoT<200 && MV.blend>0) {
        const k=MV.blend;
        a={...a, stereo:k, wl:a.wl.map((p,j)=>p.map((v,i)=>i<3?v*(1-k)+MV.lastStereo[j][i]*k:v))};
      }
    }
    poseCore(a);
  }
  function poseCore({ t: tCap, now, w, h, lm, wl, stereo = 0 }) {
    const dt = S.lastDet ? now - S.lastDet : 33; S.lastDet = now; S.fps += (1000 / Math.max(dt, 1) - S.fps) * 0.1;
    const t = tCap / 1000, m = opt.mirror;
    const torsoBad = !!(TGATE && lm && wl && TGATE.check(wl, Number.isFinite(tCap) ? tCap / 1000 : now / 1000));
    if (TURN.on && lm && wl && !torsoBad) {
      const tt = Number.isFinite(tCap) ? tCap / 1000 : now / 1000;
      TURN.r = TURN.tr.step(tt, lm, wl, w / Math.max(h, 1)) || TURN.tr.carry(tt, wl);
      if (TURN.r && TURN.r.hyp !== "I") [lm, wl] = applyHyp(lm, wl, TURN.r.hyp);
      TURN.target = TURN.r ? (m ? -1 : 1) * TURN.r.yaw : null;   // 人物坐标里胯线的角度和 lite 朝向差一个镜像符号(度);每帧限速后给人物(见 frame)
      // 不可靠程度 u:这一帧被改写 = 1,否则按朝向 45°→110° 从 0 升到 1;升得快、0.3 秒降回。手臂低通、躯干 / 头的限幅都按它收紧
      const uNow = !TURN.r ? 0 : TURN.r.hyp !== "I" ? 1 : THREE.MathUtils.smoothstep(Math.abs(TURN.r.yaw), 45, 110), du = TURN.ut == null ? 0.033 : Math.min(Math.max(tt - TURN.ut, 0), 0.2);
      TURN.u = uNow >= TURN.u ? uNow : TURN.u + (uNow - TURN.u) * (1 - Math.exp(-du / 0.3)); TURN.ut = tt;
      if (TURN.trace) console.log(`TURN_TRACE t=${tt.toFixed(3)} yaw=${TURN.r ? TURN.r.yaw.toFixed(1) : "-"} om=${TURN.r ? TURN.r.om.toFixed(0) : "-"} hyp=${TURN.r ? TURN.r.hyp : "-"} skip=${TURN.r ? TURN.r.skip : "-"} r=${TURN.r && TURN.r.r != null ? TURN.r.r.toFixed(2) : "-"} yI=${TURN.r && TURN.r.yI != null ? TURN.r.yI.toFixed(1) : "-"}${TURN.r && TURN.r.carry ? " carry" : ""}`);
    }
    if (lm) { S.lastLm = lm; S.lastLmAt = Number.isFinite(tCap) ? Math.min(now, tCap) : now; noteHoldMotion(lm, w, h, now); }
    S.posePacketAt = Number.isFinite(tCap) ? Math.min(now, tCap) : null;
    const turnSkip = (TURN.on && !!(TURN.r && TURN.r.skip)) || torsoBad;   // 四种解释都和跟踪到的朝向对不上:这一帧不用,保持上一帧(单帧,不算「不稳定」)
    const bodyAccepted = (TURN.on ? !!(lm && wl && !turnSkip) : !!(lm && wl && !poseFlipped(wl))) && !torsoBad;
    if(lm&&wl&&!bodyAccepted){
      const stamp=S.posePacketAt,prev=S.rejectAt;
      const continuous=prev!=null&&stamp>prev&&stamp-prev<=96;
      S.rejectCount=continuous?(S.rejectCount||1)+1:1;
      S.rejectAt=stamp;
    }else{S.rejectCount=0;S.rejectAt=null;}
    S.bodyGate=bodyAccepted?"accepted":(lm&&wl?(turnSkip?"turn-hold":"orientation-rejected"):"no-person");
    if (!bodyAccepted && lm && wl && JUMP_TURN && JUMP2.on) noteJumpOnly(lm, wl, w, h, now);
    if (bodyAccepted) {
      S.bodySampleAt=S.posePacketAt;
      propFilterSync();
      if (PROP.on()) {                                    // 输入防跳:复制一份再改,识别结果本身不动
        lm = lm.map((p) => p.slice()); wl = wl.map((p) => p.slice());
        // 跳点剔除只管不握龙那只手(镜像时左右对调):握龙手的真实快甩一帧能动几十厘米,会被当成跳点丢掉,手肘先卡住再一下弹过去
        const held = side(), freeP = held === "R" ? [13, 15, 17, 19, 21] : held === "L" ? [14, 16, 18, 20, 22] : null;
        PROP.guard.c.guardJoints = freeP ? freeP.map((i) => (m ? SWAP[i] : i)) : [13, 14, 15, 16, 17, 18, 19, 20, 21, 22];
        PROP.guard.apply(lm, wl, w, h, Number.isFinite(tCap) ? tCap : now);
      }
      for (let i = 0; i < 33; i++) {
        const j = m ? SWAP[i] : i, p = wl[j];
        Pbuf[i * 3] = m ? -p[0] : p[0]; Pbuf[i * 3 + 1] = -p[1]; Pbuf[i * 3 + 2] = -p[2]; T.vis[i] = lm[j][3];
      }
      if (stereo < 0.5) armsFromImage(lm, w / h, m); // 已有几何深度时不要再用二维假设覆盖手臂
      if (SPINARM.on) spinArms(t);
      jf.update(Pbuf, T.vis, t); jf.arrive = now / 1000 + LEAD.extra;   // 到达时刻(和 jf.predict 的时间轴一致),识别慢时插值用
      armDirection.update(Pbuf, T.vis, t);
      fitCamera(lm, w, h, wl);
      T.ok = true; T.t = now;
      noteRoot(lm, wl, w, h, now);
      if (CAL.C.state === "measure") CAL.observe(wl, lm.map((p) => p[3]), now);   // 量长度用模型原始的世界坐标(不用按画面修正过的手臂)
      // 换人 / 识别跳到另一个人:胯中心在画面里 0.3 秒内跳了 15% 画面宽以上 → 从刚才画着的样子过渡过去
      const hx = (lm[23][0] + lm[24][0]) / 2, hy = (lm[23][1] + lm[24][1]) / 2;
      if (IDL.hip && now - IDL.hipAt < 300 && Math.hypot((hx - IDL.hip[0]) * w / h, hy - IDL.hip[1]) > 0.15 && opt.idle !== false) { PRES.jump(IDL.shown); IDL.jumps++; }
      IDL.hip = [hx, hy]; IDL.hipAt = now;
    }
    if(poseAid())poseHistory.push(S.posePacketAt,w,h,lm,CAM);
    S.lastWH = [w, h];
    for (const s of ["L", "R"]) if (now - lastSeen[s] > opt.handKeep) { T.hands[s] = null; fHand[s].forEach((f) => (f.x = null)); }
    S.handsSeen = ["L", "R"].filter((s) => now - lastSeen[s] < opt.handKeep).length;
  }
  // 双手:按画面位置分给姿态里离得最近的手腕(不靠左右手标签)
  function onHands({ t: tCap, now, hands }) {
    const lm = S.lastLm; if (!lm || !S.lastWH) return;
    const [w, h] = S.lastWH, t = tCap / 1000, m = opt.mirror;
    const got = { L: false, R: false };
    if (hands && hands.length) {
      const cand = hands.map((H) => ({ L: H.lm, W: H.wl }));
      const wrists = [{ side: "left", p: lm[15] }, { side: "right", p: lm[16] }];
      const pairs = [], asp = h / Math.max(w, 1);
      for (const c of cand) for (const wr of wrists) pairs.push({ c, w: wr, d: Math.hypot(c.L[0][0] - wr.p[0], (c.L[0][1] - wr.p[1]) * asp) });
      pairs.sort((a, b) => a.d - b.d);
      const used = new Set(), sides = new Set();
      for (const q of pairs) {
        if (used.has(q.c) || sides.has(q.w.side) || q.d > 0.18) continue;
        used.add(q.c); sides.add(q.w.side);
        const s = (q.w.side === "left") !== m ? "L" : "R";
        const W = q.c.W, F = fHand[s];
        for (let i = 0; i < 21; i++) { const p = W[i]; HP[s][i].set(F[i * 3].f(m ? -p[0] : p[0], t), F[i * 3 + 1].f(-p[1], t), F[i * 3 + 2].f(-p[2], t)); }
        got[s] = true; lastSeen[s] = now;
      }
    }
    for (const s of ["L", "R"]) if (got[s]) T.hands[s] = HP[s];
  }

  // ---- 输出缓冲(和 unity-stream.js 同一格式,坐标已换到 Unity:X 取反,四元数 y、z 取反)
  const list = [];
  avatar.root.traverse((b) => { if (b.isBone) list.push(["A", b]); });
  dragon.group.traverse((b) => { if (b.isBone) list.push(["D", b]); });
  const names = ["A:__root", ...list.map(([k, b]) => k + ":" + ((b.userData && b.userData.name) || b.name))];
  const NR = dragon.state.R.length + 1;
  const out = new Float32Array(names.length * 10 + NR * 3);
  const P = new THREE.Vector3(), Q = new THREE.Quaternion(), Sc = new THREE.Vector3();
  function pack() {
    const r = avatar.root; out.set([-r.position.x, r.position.y, r.position.z, r.quaternion.x, -r.quaternion.y, -r.quaternion.z, r.quaternion.w, 1, 1, 1], 0);
    let k = 10;
    for (const [, b] of list) { b.matrix.decompose(P, Q, Sc); out[k] = -P.x; out[k + 1] = P.y; out[k + 2] = P.z; out[k + 3] = Q.x; out[k + 4] = -Q.y; out[k + 5] = -Q.z; out[k + 6] = Q.w; out[k + 7] = Sc.x; out[k + 8] = Sc.y; out[k + 9] = Sc.z; k += 10; }
    const DS = dragon.state;
    // The displayed rope and head use the same anchor. DS.A is the
    // current solver position, not the render-time interpolated attachment.
    const end=opt.syncVisibleTether&&DS.inited?(DS.displayAnchor||DS.A):DS.A;
    for (const v of [...(DS.Rv || DS.R), end]) { out[k] = -v.x; out[k + 1] = v.y; out[k + 2] = v.z; k += 3; }
    return out;
  }

  // ---- 主循环(一帧)
  let last = null, live = false;
  const opticalDisplay = new OpticalDisplayReady();
  const VFALL = { on: process.env.HANFU_VIRTUAL_DRAGON_FALLBACK !== "0", since: null };
  const waitForPoseOnStart = process.env.HANFU_READY_PACKET === "1";
  function frame(now, dtGiven) {                   // dtGiven:对照测试时用网页版录下的步长(第一帧的步长网页那边不固定)
    if (last == null) last = now - 16;
    avatar.stableJoints = PROP.on();   // 关节防翻每帧跟滤波开关同步(待机、没人时也一样)
    const dt = dtGiven != null ? dtGiven : Math.min(Math.max((now - last) / 1000, 0), 0.05); last = now;
    if (MV.pend && now - MV.pend.now > 120) { const p = MV.pend; MV.pend = null; poseIn(p); }   // 时钟往回跳(换了时钟零点)时步长按 0 算,不能给物理一个负的步长
    live = T.ok && (now - T.t < 800 || opt.paused);
    S.armOnly=false;
    if (live) {
      const at = opt.paused ? jf.t : now / 1000 + LEAD.extra;
      jf.predict(at, Ppred);
      // Torso/leg prediction is unchanged. Arms rotate measured bone directions;
      // separately extrapolated endpoints must not collapse and reverse a limb.
      // Compensate 20ms arm response, not a second full 40ms.
      if (opt.natural) armDirection.apply(jf.y, Ppred, at - 0.02, at - LEAD.extra, opt.stableHoldingArm?side():null);
      const s=side(),age=now-S.lastLmAt;
      if(opt.armOnly&&opt.wristGuard&&s&&!opt.paused&&!MV.rig&&CAM.ok&&
         S.bodyGate==="orientation-rejected"&&S.rejectCount>=2&&age>=0&&age<=96&&
         S.bodySampleAt!=null&&now-S.bodySampleAt<218){
        const fade=Math.max(0,Math.min(1,(218-(now-S.bodySampleAt))/48));
        S.armOnly=refineObservedArm(Ppred,S.lastLm,CAM.a,CAM.c,s==="R",opt.mirror,opt.armOnly*fade);
      }
      if (FREE_EASE) {                                  // 第十轮:新识别到时从上一帧的原始目标往新目标先走一半、下一帧走完(握龙那只手臂不动,保持低延迟)
        const E = FREE_EASE, nowS = now / 1000, hsE = side();
        if (E.jt !== jf.t) {
          const fresh = !E.ok || E.jt == null || jf.t - E.jt > 0.25;
          for (let i = 11; i <= 22; i++) for (let k = 0; k < 3; k++) E.O[i * 3 + k] = fresh ? 0 : E.raw[i * 3 + k] - Ppred[i * 3 + k];
          E.T = Math.min(Math.max(jf.gap || 0.033, 0.02), 0.08); E.at = nowS; E.jt = jf.t; E.ok = true;
        }
        const w = 1 - Math.min(Math.max(0.5 + (nowS - E.at) / E.T, 0), 1);
        for (let i = 11; i <= 22; i++) {
          for (let k = 0; k < 3; k++) E.raw[i * 3 + k] = Ppred[i * 3 + k];
          if (hsE && (i % 2 === 1 ? "L" : "R") === hsE) continue;        // 握龙那只手臂(人物坐标的左右,和 Pbuf 下标的奇偶对应)
          for (let k = 0; k < 3; k++) Ppred[i * 3 + k] += E.O[i * 3 + k] * w;
        }
      }
      if (ARM_LEAD) {                                   // 第十一轮 HANFU_ARM_LEAD:手臂目标按平滑速度往前推 40 ms(抵掉骨骼缓冲的延迟),慢动作不推(静止不抖)
        const Lc = ARM_LEAD, dtl = Math.max(dt, 1e-3), av = 1 - Math.exp(-dtl / 0.15);
        for (let i = 13; i <= 22; i++) {
          for (let k = 0; k < 3; k++) { const j = i * 3 + k, raw = Ppred[j]; if (Lc.ok) Lc.v[j] += ((raw - Lc.prev[j]) / dtl - Lc.v[j]) * av; Lc.prev[j] = raw; }
          if (!Lc.ok) continue;
          const j = i * 3, wv = THREE.MathUtils.smoothstep(Math.hypot(Lc.v[j], Lc.v[j + 1], Lc.v[j + 2]), 0.3, 0.8);
          for (let k = 0; k < 3; k++) Ppred[j + k] += Lc.v[j + k] * 0.04 * wv;
        }
        Lc.ok = true;
      }
      for (let i = 0; i < 33; i++) T.P[i].set(Ppred[i * 3], Ppred[i * 3 + 1], Ppred[i * 3 + 2]);
    }
    let hs = side();
    const idleOn = opt.idle !== false && IDLE != null;
    const liveIn = live ? enhanceLive(now, dt, hs) : T;
    if (!live) { STY?.reset(); MOVE.reset(); }
    let presence = 1, bodyIn = live ? liveIn : null;
    if (IDL.calibStart) { IDL.calibStart = false; CAL.start(now); }
    if (CAL.tick(now) === "done") applyCalibration(CAL.C.result);
    if (idleOn) {
      const lostMs = Math.min(450, Math.max(100, 3500 / Math.max(S.fps, 1)));   // 机器很忙、识别掉到 8 帧时结果间隔能到 300 ms 以上
      PRES.P.outS = Math.min(0.35, Math.max(0.2, 0.45 - lostMs / 1000));
      PRES.P.graceS = Math.min(0.2, Math.max(0.05, 1.5 / Math.max(S.fps, 1)));   // 识别慢时单次结果来晚一点不算离开          // 判定变慢时淡出相应加快,总时长仍约 0.5 秒
      const q = poseQuality(T.vis, live ? now - T.t : Infinity, S.bodyGate, lostMs);
      presence = opt.paused ? IDL.w : PRES.step(dt, live && q.good, q.reason);
      if (live && q.good) { for (let i = 0; i < 33; i++) liveIn.P[i].toArray(IDL.live[i]); IDL.hasLive = true; }
      if (hs) IDL.side = hs;
      if (presence < 0.5) hs = IDL.side;                   // 待机时龙留在原来那只手里
      if (!IDL.hasLive) presence = 0;
      if (presence < 0.999 || PRES.S.bridgeW > 0) {
        if (!opt.paused) IDL.t += dt;
        idleToBody(IDLE.sample(IDL.t, wristOf(IDL.side), IDL.mp), IDL.idle);
        for (let i = 0; i < 33; i++) for (let k = 0; k < 3; k++) IDL.out[i][k] = IDL.idle[i][k] + (IDL.live[i][k] - IDL.idle[i][k]) * presence;
        PRES.blendBridge(IDL.out);
        for (let i = 0; i < 33; i++) TB.P[i].fromArray(IDL.out[i]);
        TB.hands = presence > 0.6 ? T.hands : NOHANDS; TB.t = now;
        bodyIn = TB;
      } else IDL.t = 0;                                    // 下次待机从“轻舞龙”开头接
      IDL.w = presence;
      IDL.shown = (bodyIn || liveIn).P.map((p) => p.toArray());
    }
    avatar.hold.L = hs === "L"; avatar.hold.R = hs === "R";
    if (SZC.on && opt.autoSize && SZ.bk != null) {
      const P = dragon.params, k = 1 - Math.exp(-dt / (SZ.set < 2 ? 0.7 : SZC.tau)); SZ.set = Math.min(2, SZ.set + dt);
      P.bodyK += (SZ.bk - P.bodyK) * k; if (SZ.rk != null) P.ropeK += (SZ.rk - P.ropeK) * k;
    }
    if (TURN.on) {                       // 跟踪到的朝向限速(每秒最多 rate 度,真人转身最快约 470°/s)后给人物:胯、胸、头都以它为准
      if (TURN.target == null) { TURN.disp = 0; TURN.u = 0; }
      else { let d = (TURN.target - TURN.disp) % 360; if (d > 180) d -= 360; if (d < -180) d += 360; const st = TURN.rate * dt; TURN.disp += Math.max(-st, Math.min(st, d)); }
      avatar.yawRef = TURN.disp * Math.PI / 180; avatar.turnU = TURN.u;
    }
    avatar.update(bodyIn, dt);
    const walk = opt.walk && live && presence > 0.5;
    const kxz = 1 - Math.exp(-dt * 2.5);
    if (ROOT9) {                                         // 第九轮 HANFU_ROOT_SPRING:临界阻尼二阶(ω = 5),目标跳一下时速度从 0 慢慢起,不再一帧就冲出去
      for (const [p, v, tg] of [["x", "vx", walk ? ROOT.tx : 0], ["z", "vz", walk ? ROOT.tz : 0]]) {
        const w = ROOT11 && p === "x" ? 15 : 5, e = Math.exp(-w * dt);   // 第十一轮 HANFU_ROOT_FAST:左右跟得紧(ω 15),前后(深度估计噪声大)仍 5
        const x0 = ROOT[p] - tg, v0 = ROOT[v] || 0;
        ROOT[p] = tg + (x0 + (v0 + w * x0) * dt) * e; ROOT[v] = (v0 - (v0 + w * x0) * w * dt) * e;
      }
    } else { ROOT.x += ((walk ? ROOT.tx : 0) - ROOT.x) * kxz; ROOT.z += ((walk ? ROOT.tz : 0) - ROOT.z) * kxz; }
    const low = avatar.groundOffset();
    const ty = (live || idleOn) && avatar.legsOn > 0.3 ? -low : 0;
    // 起跳到落地之间不贴地(HANFU_JUMP_HOLD=0 关):人在空中收腿,脚离身体近了,贴地会把整个人往下拉、抵消起跳;
    // 这段时间保持起跳蹬地时(腿伸直)的高度 —— 起跳前后 0.4 秒里贴地高度的最大值,脚离地 = 抛体高度 + 收腿
    const air = JUMP_HOLD && JUMP2.on && now >= JUMP2.ts && now < JUMP2.land;
    if (JUMP_HOLD) { JUMP.rh.push([now, ROOT.y]); while (JUMP.rh.length && JUMP.rh[0][0] < now - 600) JUMP.rh.shift(); }
    if (air) {
      if (JUMP.holdY == null) JUMP.holdY = Math.max(ROOT.y, ...JUMP.rh.filter((q) => q[0] >= Math.min(JUMP2.t1 ?? now, now) - 200).map((q) => q[1]));
      ROOT.y = JUMP.holdY;
    } else { JUMP.holdY = null; ROOT.y += (ty - ROOT.y) * (1 - Math.exp(-dt * GROUND_RATE)); }
    JUMP.y += ((walk && avatar.legsOn > 0.3 ? jumpHeight(now) : 0) - JUMP.y) * (1 - Math.exp(-dt * 30));   // 一次跳只有零点几秒,不能用上面贴地那么慢的平滑
    avatar.root.position.set(ROOT.x, ROOT.y + JUMP.y, ROOT.z);
    avatar.root.updateMatrixWorld(true);
    // 待机为主时(没人)龙照常显示;有人以后仍按“等真实龙出现再显示”的原规则
    // 没拿真龙道具:有人、有握龙手、2 秒内还没认到真龙 → 先显示虚拟龙(以前一直等真龙,实拍不拿道具时龙永远不出现)
    if (live && hs) VFALL.since ??= now; else VFALL.since = null;
    const virtualFallback = VFALL.on && opt.waitRealDragon === true && !opticalDisplay.bound && VFALL.since != null && now - VFALL.since > 2000;
    dragon.group.visible = (idleOn && presence < 0.5) || virtualFallback || opticalDisplay.visible({enabled:opt.waitRealDragon===true,capture:opt.dragonCap,
       hold:hs,live:live&&!opt.paused,stamp:now,lastFull:DT.fullHead,guide:DT.guide,edge:DT.inputT});
    if (hs && (!waitForPoseOnStart || live || dragon.state.inited || (idleOn && presence < 0.5))) {   // 待机时也把龙挂上(开场没人时也有龙)
      avatar.colliders(dragon.colliders);
      propPhysSync();
      avatar.gripOf(hs, grip);
      if (STICK.on) aimStick(grip, now);
      const target=opt.wristGuard&&!opt.paused&&presence>=0.999
        ? wristDrive.choose(hs,live&&observedGrip(S.lastLm,wristOf(hs),S.lastLmAt,now),S.lastLmAt,dt,grip)
        : grip;
      if(target){
        PROP.rawOk = true; PROP.raw.copy(target.pos);
        // 握把不再单独平滑(以前 PROP.grip.filter 的 One Euro + 死区让龙杆落后手最多 25 cm,快动作时手里是空的);手臂本身已经稳了
        const tg = target;
        PROP.smooth.copy(tg.pos);
        smoothGrip(tg,dt);gripS.raw=opt.wristGuard&&!opt.paused?wristDrive.raw:grip;
      }
      else gripS.raw=null;
      const markedHead=opt.dragonCap&&presence>0.5?currentMarkerHead(now):null;
      const g = opt.dragonCap && presence > 0.5 && DT.curve && now - DT.t < guideFresh() && CAM.ok ? DT.guide : null;
      // Fade an aging measurement before releasing it. Never label prediction as
      // detection and never keep pulling toward a stale line at full strength.
      if(g) {
        const age=Math.max(0,now-DT.t),expiry=guideFresh();
        const start=Math.min(100,expiry*.4);
        const u=Math.min(1,Math.max(0,(age-start)/(expiry-start)));
        let recover=1;
        if(opt.resumeMs&&(!opt.resumeHeld||wristDrive.mode==="held"||wristDrive.mode==="rejoining")&&Number.isFinite(g.resume)&&now>=g.resume&&now-g.resume<opt.resumeMs){
          const t=(now-g.resume)/opt.resumeMs;
          recover=opt.resumeFloor+(1-opt.resumeFloor)*t*t*(3-2*t);
        }
        g.k=GUIDE.k*(1-u*u*(3-2*u))*recover;
        if(g.causalResume){
          const rejoin=g.causalResume;
          rejoin.began??=now;
          const ramp=Math.max(0,Math.min(1,(now-rejoin.began)/128));
          g.k*=.44+.56*ramp*ramp*(3-2*ramp);
        }
        // Already delayed images can keep optical identity without
        // yanking the model back toward old bend geometry at full gain.
        if(g.pairedPose){
          const q=Math.max(0,Math.min(1,(age-47)/65));
          g.k*=1-.67*q*q*(3-2*q);
        }
        const m=DT.partial;
        g.partialHead=m&&now>=m.t&&now-m.t<=52?m.p:null;
        if(g.partialHead&&m.source==="red-fragment-head"){
          const k=Number.isFinite(opt.fragmentDrive)?Math.min(1,Math.max(0,opt.fragmentDrive)):.35;
          const from=g.curve[0];
          g.partialHead=[from[0]+k*(m.p[0]-from[0]),from[1]+k*(m.p[1]-from[1])];
        }
        g.suppressHead=(!!m&&!g.partialHead)||!!(DT.markerHead&&DT.markerHead.t>DT.t);
        g.demoResponse=demoHeadResponse(opt.demoHeadTuning,opt.videoDemo,age);
        g.fastHead=opt.demoFastArcHead&&DT.inputT===DT.t&&!g.partialHead&&!g.suppressHead
          ? recentArcHead(g.fastArcHead,g.curve[0],now-DT.t):null;
        if(g.fastHead){
          g.demoResponse=ARC_HEAD_RESPONSE;
          if(opt.fastHeadDiagnostic)DT.fastHeadFrames=(DT.fastHeadFrames||0)+1;
        }
        g.heldPivot=wristDrive.mode==="held"||wristDrive.mode==="rejoining";

      }
      if(markedHead)markedHead.g.heldPivot=wristDrive.mode==="held"||wristDrive.mode==="rejoining";
      // Display-only orientation for video and native camera; physics retains the observed targets.
      dragon.params.viewHeadRate=opt.videoDemo===true?opt.demoViewHeadRate:
        opt.wristGuard===true?opt.cameraViewHeadRate:0;
      dragon.params.viewContactProbe=opt.headContactProbe||0;
      dragon.params.viewSweepLimit=opt.headSweepLimit||0;
      const edgeHead=currentClippedHead(now);
      if(edgeHead)edgeHead.g.heldPivot=wristDrive.mode==="held"||wristDrive.mode==="rejoining";
      const tip=DT.partial?.source==='red-diameter-ends'&&now>=DT.partial.t&&now-DT.partial.t<=47?DT.partial.g:null;
      if(tip)tip.heldPivot=wristDrive.mode==="held"||wristDrive.mode==="rejoining";
      const ownsFragment=DT.partial?.source==="red-fragment-head"&&now>=DT.partial.t&&now-DT.partial.t<=52;
      const alt=!ownsFragment&&opt.offlineAppearance&&DT.opticHead!=null&&DT.opticHead.key===opticalKey()&&now>=DT.opticHead.t&&now-DT.opticHead.t<=88?DT.opticHead:null;
      let steer=null;
      if(alt){
        if(g&&DT.fullHead?.camera&&opt.appearanceScheme!=='only'){
          const o=DT.fullHead.camera,[x,y]=alt.p;
          const target=[(x-alt.b)/alt.a*o.a+o.b,(y-alt.d)/alt.c*o.c+o.d];
          const cap=opt.appearCap;
          if(cap>0&&dragon.state.inited){
            const base=g.project(dragon.state.A), dx=target[0]-base[0],dy=target[1]-base[1],len=Math.hypot(dx,dy/g.aspect);
            const m=Math.min(1,cap/Math.max(1e-8,len));
            g.partialHead=[base[0]+dx*m,base[1]+dy*m];
          }else g.partialHead=target;
          g.demoResponse={gain:opt.appearGain||1,smooth:.025};
          DT.opticApplied=(DT.opticApplied||0)+1;DT.opticAppliedT=alt.t;
        }else if(g){
          const z=alt;
          steer={time:z.t/1000,headOnly:z.p,aspect:g.aspect,project:q=>[z.a*q.x+z.b,z.c*q.y+z.d],
               scale:[z.a,z.c],k:.032*(opt.appearGain||1),smooth:.024,heldPivot:g.heldPivot};
        }
      }
      const expiry=opt.appearRelease||0,last=DT.opticHead;
      const opticalAge=last&&now>=last.t&&last.key===opticalKey()?now-last.t:Infinity;
      // After identity disagreement, don't snap back to the old tail.
      // Re-enable a compatible current optical guide immediately; otherwise
      // ramp the COM correction from zero. Do not present old pixels as new.
      if(!alt&&g&&expiry>0&&opticalAge>88&&opticalAge<88+expiry&&!g.partialHead&&!g.suppressHead&&!g.fastHead&&DT.fullHead?.camera){
        const o=DT.fullHead.camera,[x,y]=last.p;
        const from=[(x-last.b)/last.a*o.a+o.b,(y-last.d)/last.c*o.c+o.d];
        const to=g.curve[0],different=Math.hypot(from[0]-to[0],(from[1]-to[1])/g.aspect)>.095;
        if(different&&dragon.state.inited){
          const m=(opticalAge-88)/expiry,k=m*m*(3-2*m);
          const p=g.project(dragon.state.A);
          g.partialHead=[p[0]+(to[0]-p[0])*k,p[1]+(to[1]-p[1])*k];
        }
      }
      // A live foreground fallback may reduce the rendered projection error.
      // Keep it out of setGuide, trend/velocity, sizing and all physical buffers.
      const recovered=DT.foregroundProof;
      const cue=opt.foregroundView&&recovered&&recovered.t===DT.inputT&&
        now>=recovered.t&&now-recovered.t<=52&&(wristDrive.mode==="live"||
          (recovered.cord?.weak&&wristDrive.mode==="held"))&&
        !opt.paused&&!opt.blueMarker&&!alt&&!markedHead&&!edgeHead&&!tip?recovered:null;
      const turn=DT.turnVisual?.cue;
      const turnCue=opt.confirmedTurnView&&turn&&DT.turnVisual.key===opticalKey()&&turn.t===DT.inputT&&
        now>=turn.t&&now-turn.t<=49&&(!turn.pairedTrail||(now-turn.turnAt<=118&&turn.proofAt===turn.t))&&wristDrive.mode==="live"&&!opt.paused&&!opt.blueMarker&&
        !opt.videoDemo&&!alt&&!markedHead&&!edgeHead&&!tip&&!g?.partialHead?turn:null;
      const swing=DT.swingHead;
      const swingCue=g&&swing&&opt.fastHeadResponse&&
        swing.t===DT.t&&swing.t===DT.inputT&&swing.key===opticalKey()&&
        now>=swing.t&&now-swing.t<=46&&!g.partialHead&&!g.suppressHead&&!g.fastHead&&!g.heldPivot&&
        !alt&&!markedHead&&!edgeHead&&!tip&&target
        ?{t:swing.t,camera:swing.cam,image:swing.raw,dir:swing.direction,ratio:swing.ratio,kind:'proved-swing'}:null;
      if(target){
        const extension=DT.interiorDisplay;
        const tipCue=opt.interiorView!==false&&extension&&extension.t===DT.t&&extension.t===DT.inputT&&
          now>=extension.t&&now-extension.t<=46&&extension.key===opticalKey()&&
          !opt.blueMarker&&!alt&&!markedHead&&!edgeHead&&!tip&&!steer&&g&&!g.partialHead&&!g.suppressHead&&!g.heldPivot
          ?{t:extension.t,image:extension.p,camera:extension.camera,kind:'extended-tip'}:null;
        gripS.side=hs;
        dragon.update(dt,gripS,markedHead?.g||edgeHead?.g||tip||steer||g,cue||turnCue||tipCue||swingCue);
        if(tipCue&&dragon.state.foregroundView?.kind==='extended-tip'&&dragon.state.foregroundView.t===tipCue.t&&dragon.group.visible)DT.interiorShownAt=now;
        if(swingCue&&dragon.state.foregroundView?.kind==='proved-swing'&&dragon.group.visible)DT.swingAppliedAt=now;
      }
    }
    scene.updateMatrixWorld();                       // 网页版里这一步由渲染器做:把骨骼的位置、旋转写进矩阵
    return pack();
  }
  function opticalKey(){return `${side()}/${HOLD.switches}/${opt.mirror}`;}
  function opticContext(t){
    if(t===delayedFrame&&t===DT.inputT){
      if(!DT.curve)return null;
      const q=poseHistory.find(t,delayedW,delayedH);
      return q?withCapturePose(q,()=>opticContextInner(t)):null;
    }
    return opticContextInner(t);
  }
  function opticContextInner(t){
    if(opt.paused||!opt.dragonCap||opt.blueMarker||!CAM.ok||t!==DT.inputT)return null;
    const hand=dragonWrist(t,side(),.5);
    if(!hand||t-S.lastLmAt>100)return null;
    const size=dragon.sizes(), camera={a:CAM.a,b:CAM.b,c:CAM.c,d:CAM.d};
    if(Math.min(Math.abs(camera.a),Math.abs(camera.c))<.05)return null;
    const original=DT.clippedHead?.t===t?DT.clippedHead.image:DT.partial?.t===t?DT.partial.image:DT.fullHead?.t===t?DT.fullHead.raw:null;
    return {t,key:opticalKey(),grip:[hand.x,hand.y],scale:Math.abs(camera.a),rope:size.rope*(dragon.params.ropeK||1),camera,
            reason:DT.trackReason,original};
  }
  function noteOpticalHead(q,p,now){
    if(!opt.offlineAppearance||opt.paused||opt.blueMarker||!opt.dragonCap||!q||q.key!==opticalKey()||
       !Number.isFinite(q.t)||!Number.isFinite(now)||now-q.t< -12||now-q.t>78||
       !Array.isArray(p)||p.length!==2||!p.every(x=>Number.isFinite(x)&&x>=0&&x<=1)||
       DT.opticHead?.t>=q.t||!q.camera)return false;
    DT.opticHead={t:q.t,p,...q.camera,hand:side(),key:q.key};
    return true;
  }
  function reset() {
    DT.swingHead=DT.swingTrail=DT.interiorLast=DT.interiorAudit=DT.interiorDisplay=null;
    opticalDisplay.reset();
    poseHistory.clear();startupPair.reset();delayedFrame=null;DT.startupPairedAt=null;DT.resumePairedAt=null;
    DT.expiredPairAt=DT.expiredReboundAt=null;DT.expiredRebindPending=false;
    DT.opticHead=null;DT.foregroundProof=null;DT.turnVisual=null;lastLoopRGB=null;DT.loopRibbon=null; // 换输入、换镜像、换拿龙的手之后:和网页版 setSource 一样清状态
    wristDrive.reset();headPatch.reset();blueMarker.reset();DT.diameterTip=DT.previousDiameterTip=null;DT.diameterArmed=false;DT.diameterGapAt=null;DT.diameterGapArcAt=null;DT.earlyTipAt=null;DT.marker=null;HOLD.visual=null;
    S.posePacketAt=S.bodySampleAt=S.rejectAt=null;S.bodyGate="no-packet";S.rejectCount=0;
    DT.clippedHead=DT.clippedProof=null;DT.wrongGripAt=null;DT.fullHead=DT.prevFullHead=DT.partial=DT.markerTrack=DT.markerHead=null;
    MV.pend=null; MV.v2=null; MV.lastT=-Infinity; MV.root=null; MV.blend=0; MV.lastStereo=null; MV.stereoT=-Infinity;
    fHand.L.forEach((f) => (f.x = null)); fHand.R.forEach((f) => (f.x = null)); jf.reset(); armDirection.reset(); gripS.ok = false; FLIP.yaw = null; FLIP.n = 0; if (TURN.on) { TURN.tr.reset(); TURN.r = null; TURN.target = null; TURN.disp = 0; TURN.u = 0; TURN.ut = null; avatar.yawRef = 0; avatar.turnU = 0; }
    SPINARM.loc = null; SPINARM.u = [0, 0]; SPINARM.t = null; SZ.body.length=0; SZ.gap.length=0; SZ.t=0; SZ.bk=null; SZ.rk=null; SZ.set=0; DT.size="";
    dragon.reset(); avatar.hair.ok = false; ROOT.d0 = null; ROOT.tx = ROOT.tz = 0; JUMP.L = null; JUMP.hist.length = 0; JUMP.ty = 0; JUMP.air = 0; JUMP2.hist.length = 0; JUMP2.t0 = -1e9; JUMP2.ts = -1e9; JUMP2.land = -1e9; PROP.guard.reset(); PROP.grip.reset(); T.ok = false; S.lastLm = null; S.lastLmAt = -Infinity; DT.inputT = null; DT.ribbonPreview=null; DT.recover = null; DT.curve = null; DT.tr.reset(); curveGuide.reset(); DT.since = null; DT.okT = 0; DT.t = 0; DT.guide = null;
  }
  function setOptions(n) {
    const visualBefore=visualHoldOnly();
    const before = { mirror: opt.mirror, holdHand: opt.holdHand, bodyLen: opt.bodyLen, blueMarker: opt.blueMarker };
    if (n.mirror != null && n.mirror !== opt.mirror) { HOLD.prev = null; HOLD.spd.L = HOLD.spd.R = HOLD.near.L = HOLD.near.R = 0; }
    if ("calib" in n) {
      try { MV.rig=n.calib?makeRig(n.calib):null; MV.reason=MV.rig?"等待配对":"单机位"; }
      catch(e) { MV.rig=null; MV.reason=e.message; }
      reset(); MV.fused=MV.mono=MV.n=MV.err=0; n={...n}; delete n.calib;
    }
    if(['mirror','holdHand','blueMarker','dragonCap','paused','videoDemo','wristGuard','capturePosePair','captureExpiredPair'].some(k=>k in n&&opt[k]!==n[k])){
      poseHistory.clear();startupPair.reset();delayedFrame=null;DT.expiredRebindPending=false;
    }
    const changedMode=['videoDemo','wristGuard','blueMarker','holdHand','dragonCap','waitRealDragon'].some(k=>k in n&&n[k]!==opt[k]);
    if(changedMode){DT.swingHead=DT.swingTrail=DT.interiorLast=DT.interiorAudit=DT.interiorDisplay=null;opticalDisplay.reset(DT.inputT);}
    Object.assign(opt, n);
    // When leaving manual mode, start automatic scoring on the same wrist.
    // It can still transfer normally after fresh visual confirmation.
    if(opt.holdHand==="auto"&&(before.holdHand==="R"||before.holdHand==="L"))
      HOLD.side=before.holdHand;
    if (visualBefore!==visualHoldOnly()) {
      HOLD.visual=null; HOLD.since=null; HOLD.prev=null;
      HOLD.spd.L=HOLD.spd.R=HOLD.near.L=HOLD.near.R=0;
    }
    if(opt.holdHand!==before.holdHand||opt.blueMarker!==before.blueMarker){lastLoopRGB=null;DT.loopRibbon=null;}
    if(opt.blueMarker!==before.blueMarker){DT.foregroundProof=null;DT.turnVisual=null;DT.diameterTip=DT.previousDiameterTip=null;DT.diameterArmed=false;DT.diameterGapAt=null;DT.diameterGapArcAt=null;DT.earlyTipAt=null;headPatch.reset();DT.clippedHead=DT.clippedProof=null;DT.wrongGripAt=null;DT.fullHead=DT.prevFullHead=DT.partial=DT.markerTrack=DT.markerHead=null;HOLD.visual=null;blueMarker.reset();DT.marker=null;DT.tr.reset();curveGuide.reset();DT.curve=null;DT.guide=null;DT.since=null;DT.recover=null;}
    if (n.silk) {
      // 界面“红绸物理”:只改参数、不重置模拟(拖滑块时不会整条龙跳一下)。length = 0 表示按画面自动估计龙身长度
      Object.assign(SILK, n.silk); applySilk(dragon.params, SILK);
      if (n.silk.length != null) { opt.autoSize = !(+n.silk.length > 0); if (+n.silk.length > 0) dragon.params.bodyK = +n.silk.length; }
    }
    if (n.contact) {
      if (n.contact.handle != null) dragon.params.handleClear = !!n.contact.handle;
      if (n.contact.edges != null) dragon.params.edgeContact = !!n.contact.edges;
      if (n.contact.arms != null) avatar.armClear = !!n.contact.arms;
    }
    if (n.style) { Object.assign(STO, n.style); const s = stylizer(); if (s) Object.assign(s.O, { amp: +STO.amp, follow: +STO.follow, sway: +STO.sway }); }
    if (n.moves) Object.assign(MOVE.O, n.moves);
    if (n.dragonFx) { if (n.dragonFx.twist != null) dragon.params.flutter = +n.dragonFx.twist; if (n.dragonFx.whip != null) dragon.params.tailWhip = +n.dragonFx.whip; }
    if (n.tcalib === "start") IDL.calibStart = true;
    else if (n.tcalib === "cancel") CAL.cancel();
    else if (n.tcalib === "reset") { CAL.cancel(); avatar.setProportions(1, 1); IDL.proportions = null; CAL.C.result = null; console.log("TCALIB reset"); }
    if (n.bodyLen != null && n.bodyLen !== before.bodyLen) { dragon.params.bodyK = +n.bodyLen; opt.autoSize = false; dragon.reset(); }
    if (opt.mirror !== before.mirror) reset(); else if (opt.holdHand !== before.holdHand) {
      dragon.reset(); curveGuide.reset(); DT.diameterTip=DT.previousDiameterTip=null;DT.diameterArmed=false;DT.diameterGapAt=null;DT.diameterGapArcAt=null;DT.earlyTipAt=null; gripS.ok=false; wristDrive.reset();headPatch.reset();HOLD.visual=null;
      DT.curve=null; DT.guide=null; DT.since=null; DT.recover=null; DT.lastRes=null;
      DT.clippedHead=DT.clippedProof=null;DT.wrongGripAt=null;DT.fullHead=DT.prevFullHead=DT.partial=DT.markerTrack=DT.markerHead=null;
    }
  }
  const status = (now) => {
    const hasGuide=!!(DT.curve && now>=DT.t && now-DT.t<guideFresh());
    // A retained guide may still drive fading inertia. Only the last RGB
    // observation being admitted counts as fresh, never the hold timer itself.
    const partial=DT.partial;
    const headOnly=hasGuide&&partial&&now>=partial.t&&now-partial.t<=52;
    const clipped=currentClippedHead(now),marked=currentMarkerHead(now);
    const dragonObservation=(marked||clipped)?'partial':!hasGuide?'none':headOnly?'partial':DT.inputT===DT.t&&now-DT.t<=100?'measured':'held';
    const patch=marked||clipped||(headOnly&&["red-patch","red-fragment-head","red-folded-tether","red-diameter-ends"].includes(partial.source)?partial:null);
    return { opticalWait:opt.waitRealDragon===true&&opt.dragonCap&&!!side()&&!opticalDisplay.bound, curveCapture:hasGuide?DT.t:null, holdArmFromImage:S.armOnly===true, markerHeadOnly:!!marked, ...(patch?{headPatchT:patch.t,headPatchX:patch.image[0],headPatchY:patch.image[1]}:{}), live, fps: +S.fps.toFixed(1), hands: S.handsSeen, dragonSeen:!!(hasGuide||clipped), dragonObservation, markerColorBridge:!!(hasGuide&&DT.markerTrack?.fallback&&now-DT.markerTrack.t<=100&&now-DT.markerTrack.blue<=340), dragonFar: DT.far, size: DT.size, blueMarker:!!opt.blueMarker, markerSeen:!!(opt.blueMarker&&DT.marker&&now>=DT.marker.now&&now-DT.marker.now<100),
                             curve: !clipped && DT.curve && now - DT.t < guideFresh() ? DT.curve : null, bodyK: dragon.params.bodyK, ropeK: dragon.params.ropeK || 1,
                             hold: side(), holdAuto: opt.holdHand === "auto", holdSw: HOLD.switches, wristDrive:opt.wristGuard?wristDrive.mode:null,
                             presence: opt.idle !== false && IDLE != null ? { w: +IDL.w.toFixed(2), reason: PRES.S.target ? "tracking" : PRES.S.reason, idle: IDL.w < 0.999 ? IDLE.segment(IDL.t) : null, jumps: IDL.jumps } : null,
                             calib: { state: CAL.C.state, samples: CAL.C.samples.length, countdown: +CAL.countdown(now).toFixed(1), message: CAL.C.message, result: CAL.C.result ? Object.fromEntries(Object.entries(CAL.C.result).map(([k, v]) => [k, +(+v).toFixed(3)])) : null, applied: IDL.proportions },
                             // 给 Unity 面板读的扁平字段(键名唯一,Director.Field 直接按名字取)
                             presState: opt.idle !== false && IDLE != null ? (PRES.S.target ? "tracking" : PRES.S.reason) : null, idleSeg: opt.idle !== false && IDLE != null && IDL.w < 0.999 ? IDLE.segment(IDL.t) : null,
                             moveKey: MOVE.S.label, moveName: MOVE.S.label ? MOVES[MOVE.S.label] : null, moveConf: +MOVE.S.conf.toFixed(2), moveMix: +MOVE.S.applied.toFixed(2), moveFit: MOVE.S.label && MOVE.S.fit != null ? +MOVE.S.fit.toFixed(2) : null,
                             dragonSpeed: +dragon.state.speed.toFixed(2),
                             calState: CAL.C.state, calCount: +CAL.countdown(now).toFixed(1), calMsg: CAL.C.message, calN: CAL.C.samples.length,
                             ...(CAL.C.result ? { calHeight: +CAL.C.result.height.toFixed(2), calSpan: +CAL.C.result.span.toFixed(2), calLeg: +CAL.C.result.leg.toFixed(2) } : {}),
                             ...(IDL.proportions ? { calArmK: +IDL.proportions.arm.toFixed(2), calLegK: +IDL.proportions.leg.toFixed(2) } : {}),
                             poseAge: Number.isFinite(S.posePacketAt) ? +(now - S.posePacketAt).toFixed(1) : null,
                             multi: MV.rig ? { fused: MV.fused, mono: MV.mono, n: +MV.n.toFixed(1), err: +MV.err.toFixed(1), reason: MV.reason } : null };
  };
  // This diagnostic surface contains categories and times only, not landmarks.
  const motionEvidence=(now)=> {
    const hs=side(),age=(stamp)=>Number.isFinite(stamp)?Math.round(now-stamp):null;
    const wrist=hs?gripEvidence(S.lastLm,wristOf(hs),S.lastLmAt,now):"disabled";
    const partial=DT.partial;
    const redFrame=DT.inputT===DT.t&&!!DT.curve;
    const red=DT.markerHead?.t===DT.inputT?"marker-head-only":DT.clippedHead?.t===DT.inputT?"clipped-head-only":partial&&partial.t===DT.inputT?"head-only":redFrame?"measured":String(DT.trackReason||"no-rgb");
    return {wrist,wristMode:opt.wristGuard?wristDrive.mode:"unguarded",bodyGate:S.bodyGate,
      opticalPosePaired:DT.inputT!=null&&DT.inputT===delayedFrame,
      packetMs:age(S.posePacketAt),wristMs:age(S.lastLmAt),bodyMs:age(S.bodySampleAt),redFrameMs:age(DT.inputT),
      fullGuideMs:DT.curve?age(DT.t):null,red,side:hs||null};
  };
  function previewDragon(capture) {
    if(!opt.dragonCap||capture!==DT.inputT)return null;
    const fixed=DT.partial;
    if(fixed?.source==='red-diameter-ends'&&fixed.t===capture)return {kind:2,points:[fixed.image]};
    if(DT.curve&&DT.t===capture&&curveGuide.observedCurve?.length>1){
      const e=DT.interiorDisplay;
      if(opt.interiorOverlay!==false&&e?.t===capture&&e.key===opticalKey()&&DT.partial?.t!==capture&&!opt.blueMarker)
        return {kind:1,points:e.curve};
      return {kind:1,points:curveGuide.observedCurve};
    }
    // Keep stronger marker/clipped evidence. A color patch is still useful
    // as a head-only physical target but this frame also has a real curve.
    if(DT.foregroundProof?.t===capture&&!DT.markerHead&&!DT.clippedHead)
      return {kind:3,points:DT.foregroundProof.raw};
    for(const p of [DT.markerHead,DT.clippedHead,DT.partial]){
      if(p?.t===capture&&p.image?.length===2)return {kind:2,points:[p.image]};
    }
    if(DT.loopRibbon?.t===capture)return {kind:3,points:DT.loopRibbon.points};
    if(DT.ribbonPreview?.t===capture)return {kind:3,points:DT.ribbonPreview.points};
    return {kind:0,points:[]};
  }
  const previewHoldingArm=()=>side()==='L'||side()==='R'?(wristOf(side())===15?1:2):0;
  return { moves: MOVE, PROP, liveDebug: { T, TS }, noteOpticalHead, opticContext, previewDragon, previewHoldingArm, noteRepeatedDragonInput, GUIDE, HOLD, MV, motionEvidence, onPose2, names, ropePoints: NR, frame, onPose, onHands, onDragonImage, onDragonTrack, setOptions, reset, status, opt, avatar, dragon, jf, T, S, CAM, DT, gripS, projectToImage };
}
