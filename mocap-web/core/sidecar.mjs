import {createReversalAudit} from "./reversal-audit.mjs";
// Unity 程序在后台带起来的小进程:连到 Unity(本机 TCP),收识别结果,用无界面核心(core.mjs)算人物骨骼和龙,按约 60 帧/秒发回去。
// 用法:node sidecar.mjs <端口>     Unity 退出(连接断开或标准输入关闭)时自己结束。
//
// 消息格式:[uint32 长度(不含这 4 字节)][uint8 类型][内容],小端。
//   Unity → 这里   1 人体  f64 t, f64 now, f32 w, f32 h, u8 有没有人, [33×4 f32 画面点 x y z 可见度][33×4 f32 世界点]
//                  2 手    f64 t, f64 now, u8 手数, 每只手 [21×3 f32 画面点][21×3 f32 世界点]
//                  3 龙图  f64 now, f32 w, f32 h, u16 W, u16 H, [W×H×4 RGBA]     (缩到 192 宽的画面)；若启用标记，可选附带 u16 标记宽高 + 每像素 u8 蓝白分类
//                  4 选项  JSON(mirror、holdHand、natural、walk、dragonCap、autoSize、handKeep、paused、bodyLen;base = 时钟零点)
//                  5 重置
//                  7 时钟    f64 主进程发送时刻（不是视频采集时间）
//                  6 副机位人体  和 1 一样(t 和主机位同一帧相同,用来配对)
//   这里 → Unity   10 一帧  f64 发出时刻, f32[] 每个节点 10 个数 + 绳子点
//                  11 名字  文本:第一行 "names",后面每行一个节点名
//                  13 对时叠线 f64 capture, u8 kind, u8 count, XY f32[count]
//                  14 龙图确认  f64 capture（独立于识别成功/失败，仅在启用有界发送时）
//                  12 状态  JSON(识别帧率、认到几只手、龙有没有认到、龙身曲线、这边每帧耗时……)
// 时间:两边都用“Unix 毫秒 − base”,base 由 Unity 在选项里给。
import net from "node:net";
import fs from "node:fs";
import { createCore } from "./core.mjs";
import { BridgeClock } from "./bridge-clock.mjs";
import { fileURLToPath } from "node:url";
import { LatestHeadWorker } from "./async-head.mjs";
import { createHash } from "node:crypto";
import { decodeDragonImage, dragonCaptureExpired } from "./dragon-image-packet.mjs";
import { RepeatedRGB } from "./repeated-rgb.mjs";
const repeatRGB=process.env.HANFU_REPEAT_RGB==='1'?new RepeatedRGB():null;

const port = +process.argv[2] || 8766;
// 排查用:存在 /tmp/hanfu_u/dump.on 这个文件时,把收到的每条消息和每次算帧的时刻原样记到 /tmp/hanfu_u/dump-<时间>.bin,
// 之后可以离线原样重放(tools/replay-dump.mjs)。格式:[u8 类型][u32 长度][内容];类型 100 = 算一帧,内容是 f64 时刻
let dumpFd = null; try { if (fs.existsSync("/tmp/hanfu_u/dump.on")) dumpFd = fs.openSync(`/tmp/hanfu_u/dump-${Date.now()}.bin`, "w"); } catch {}
const dump = (type, body) => { if (dumpFd == null) return; const h = Buffer.allocUnsafe(5); h.writeUInt8(type, 0); h.writeUInt32LE(body.length, 1); fs.writeSync(dumpFd, h); fs.writeSync(dumpFd, body); };
const trackingTrace=process.env.HANFU_TRACK_TRACE==='1';
const rgbWindow=process.env.HANFU_CORE_CREDIT==='window';
const rgbCredit=rgbWindow||process.env.HANFU_CORE_CREDIT==='1';
const traceRgbLatency=process.env.HANFU_RGB_LATENCY==='1';
let rgbAges=[],expiredImages=0;
if(rgbWindow)console.log('MOTION_CORE windowed RGB deadline enabled');
const reversalAudit=process.env.HANFU_REVERSAL_AUDIT==='1'
  ?createReversalAudit(metric=>console.log('FAST_REVERSAL '+JSON.stringify(metric))):null;
if(reversalAudit)console.log('FAST_REVERSAL_AUDIT numeric-only active');
const headTrace=process.env.HANFU_HEAD_TRACE==='1';
let previousHead=null,steps=[],gaps=[],tracePigmentFrames=0,tracePatchFrames=0,traceOnlyMarker=0,traceMarkerSmear=0,traceDetail=0,traceFoldedHead=0;
const frameTrace=trackingTrace&&headTrace&&process.env.HANFU_FRAME_EVIDENCE==='1';
let evidenceTop=[], turnTop=[], evidenceCount=Object.create(null), imageCross=Object.create(null);
function bump(table,key) { table[key]=(table[key]||0)+1; }
const contactNames=['torso','performer-head','skirt','left-upper-arm','left-forearm','right-upper-arm','right-forearm','floor'];
function evidenceSample(now,e,step,gap,pivotSlew,physics){
  // Bounded, aggregate-only: no RGB, video, landmarks, or world positions.
  bump(evidenceCount,[e.wrist,e.wristMode,e.bodyGate].join('/'));
  if(step===null&&gap===null)return;
  const top={at:Math.round(now),...e,stepMm:step===null?null:Math.round(1000*step),
    projectionGapPermille:gap===null?null:Math.round(1000*gap),
    pivotMm:pivotSlew===null?null:Math.round(1000*pivotSlew),
    ...(physics?{initialised:physics.initialised,solverPivotMm:Math.round(physics.pivot*1000),
      teleportMm:Math.round(physics.teleport*1000),solveMm:Math.round(physics.solve*1000),
      finalContactMm:Math.round(physics.final*1000),noseDeg:Math.round(physics.noseDeg),headAxisDeg:Math.round(physics.headAxisDeg),
      integrateMm:Math.round(physics.integrate*1000),constraintsMm:Math.round(physics.constraints*1000),
      subContactMm:Math.round(physics.subContact*1000),guideMm:Math.round(physics.guide*1000),
      ...(physics.contactSourceMm?{contactSourceMm:Object.fromEntries(contactNames.flatMap((name,i)=>physics.contactSourceMm[i]>=1?[[name,Math.round(physics.contactSourceMm[i])]]:[]))}:{}),
      limitedPulls:physics.limited,coneOverDeg:Math.round((physics.coneOver||0)*180/Math.PI),coneApplied:physics.coneApplied||0}:{})};
  const angle=(sample)=>Math.max(sample.noseDeg??0,sample.headAxisDeg??0);
  if(physics&&angle(top)>=18){
    turnTop.push(top); turnTop.sort((a,b)=>angle(b)-angle(a));if(turnTop.length>2)turnTop.pop();
  }
  const i=evidenceTop.findIndex(v=>(v.stepMm??-1)<(top.stepMm??-1));
  if(i<0){if(evidenceTop.length<3)evidenceTop.push(top);}
  else {evidenceTop.splice(i,0,top);if(evidenceTop.length>3)evidenceTop.pop();}
}
function noteHead(now,physics){
  const a=core.dragon.state.A, e=frameTrace?core.motionEvidence(now):null;
  if(!core.dragon.group.visible || !core.dragon.state.inited || !core.status(now).live || !Number.isFinite(a.x+a.y+a.z)){
    previousHead=null;
    if(e)evidenceSample(now,e,null,null,null);
    return;
  }
  const old=previousHead, p=core.gripS.pos;
  let step=null, projectionGap=null, pivotSlew=null;
  if(old){
    const dt=now-old.t;
    if(dt>=12&&dt<=25&&old.hold===core.HOLD.switches){
      step=Math.hypot(a.x-old.x,a.y-old.y,a.z-old.z);
      steps.push(step);
      if(e&&core.gripS.ok&&old.px!==null)pivotSlew=Math.hypot(p.x-old.px,p.y-old.py,p.z-old.pz);
    }
  }
  previousHead={t:now,x:a.x,y:a.y,z:a.z,hold:core.HOLD.switches,
    px:e&&core.gripS.ok?p.x:null,py:e?p.y:null,pz:e?p.z:null};
  const guide=core.DT.guide, age=now-core.DT.t;
  if(guide&&core.DT.curve&&age>=0&&age<=100){
    const [x,y]=guide.project(a),[u,v]=core.DT.curve[0];
    const gap=Math.hypot(x-u,(y-v)/guide.aspect);
    if(Number.isFinite(gap)){gaps.push(gap);projectionGap=gap;}
  }
  if(e)evidenceSample(now,e,step,projectionGap,pivotSlew,physics);
}
function partition(a){
  a.sort((x,y)=>x-y);
  return {n:a.length,p95:a[Math.floor((a.length-1)*.95)]??null,max:a.at(-1)??null};
}
let traceAt=0,traceExpiredPair=0,traceExpiredRebind=0,traceResumePair=0,traceColdPair=0,tracePaired=0,tracePoseAhead=0,traceImages=0,traceAccepted=0,traceRibbonPreview=0,traceForegroundPreview=0,traceTetherPreview=0,traceArcRecovery=0,traceClipped=0,traceDiameter=0,traceAdmittedTip=0,traceGapTip=0,traceArcGapTip=0,traceEarlyTip=0,tracePartial=0,traceMarkerBridge=0,traceReasons={};
function noteTrackingImage(now) {
  if(traceRgbLatency||rgbWindow){
    const age=clock()-now;if(Number.isFinite(age))rgbAges.push(Math.max(0,age));
  }
  traceImages++;
  if(core.DT.startupPairedAt===now)traceColdPair++;
  if(core.DT.resumePairedAt===now)traceResumePair++;
  if(core.DT.expiredPairAt===now)traceExpiredPair++;
  if(core.DT.expiredReboundAt===now)traceExpiredRebind++;
  if(core.S.lastLmAt>now)tracePoseAhead++;
  if(core.opt.capturePosePair&&core.motionEvidence(now).opticalPosePaired)tracePaired++;
  const reason=core.DT.trackReason||'unreported';traceReasons[reason]=(traceReasons[reason]||0)+1;
  if(frameTrace){const e=core.motionEvidence(now);bump(imageCross,[reason,e.wrist,e.bodyGate].join('/'));}
}
function flushTrackingTrace(t0,now) {
  if(!trackingTrace||t0-traceAt<500)return;traceAt=t0;
  console.log('TRACK_TRACE '+JSON.stringify({now,...((traceRgbLatency||rgbWindow)?{detectionAge:partition(rgbAges),deadlineExpired:expiredImages}:{}),images:traceImages,delayedDepthFrames:core.dragon.state.delayedDepthFrames,poseAheadOfImage:tracePoseAhead,capturePosePaired:tracePaired,captureColdPairStarted:traceColdPair,captureResumePaired:traceResumePair,captureExpiredEpochs:traceExpiredPair,captureExpiredRebind:traceExpiredRebind,accepted:traceAccepted,ribbonPreview:traceRibbonPreview,foregroundPreview:traceForegroundPreview,foregroundTetherPreview:traceTetherPreview,arcRecovery:traceArcRecovery,clippedHead:traceClipped,diameterHead:traceDiameter,diameterAdmitted:traceAdmittedTip,diameterGap:traceGapTip,diameterGapArc:traceArcGapTip,diameterEarlyTip:traceEarlyTip,fastArcHeadFrames:core.DT.fastHeadFrames||0,partialHead:tracePartial,patchHead:tracePatchFrames,markerHead:traceOnlyMarker,markerSmear:traceMarkerSmear,markerDetailFrames:traceDetail,foldedHead:traceFoldedHead,coneRepairs:core.dragon.state.coneRepairs,demoViewLimited:core.dragon.state.displayHeadLimited,demoViewContact:core.dragon.state.displayHeadContact,headDisplayDetours:core.dragon.state.displayHeadDetours,markerBridge:traceMarkerBridge,reasons:traceReasons,
   clock:offsetDiagnostic(),seen:core.status(now).dragonSeen,guideAge:now-core.DT.t,poseAge:now-core.S.lastLmAt,
   lastReason:core.DT.trackReason||null,diagnostics:core.DT.trackDiagnostics||null,
   ...(headTrace?{pigmentFrames:tracePigmentFrames,holdSwitches:core.HOLD.switches,wristDrive:core.status(now).wristDrive,headStepMetres:partition(steps),headVsRecentGuideImageWidths:partition(gaps)}:{}),
   ...(frameTrace?{frameEvidence:{categories:evidenceCount,imageCategories:imageCross,topSteps:evidenceTop,topTurns:turnTop}}:{})}));
  traceExpiredPair=traceExpiredRebind=traceResumePair=traceColdPair=tracePoseAhead=tracePaired=traceImages=traceAccepted=traceRibbonPreview=traceForegroundPreview=traceTetherPreview=traceArcRecovery=traceClipped=traceDiameter=traceAdmittedTip=traceGapTip=traceArcGapTip=traceEarlyTip=tracePartial=traceMarkerBridge=tracePigmentFrames=tracePatchFrames=traceOnlyMarker=traceMarkerSmear=traceDetail=traceFoldedHead=0;traceReasons={};steps=[];gaps=[];
  rgbAges=[];expiredImages=0;evidenceTop=[];turnTop=[];evidenceCount=Object.create(null);imageCross=Object.create(null);
}
// Optional local numeric evidence. Deliberately excludes RGB/image packets.
let poseFd=null;
if(process.env.HANFU_POSE_DUMP){
  try{poseFd=fs.openSync(process.env.HANFU_POSE_DUMP,'wx');console.log('POSE_DUMP numeric-only active');}
  catch(e){console.error('POSE_DUMP open failed: '+e.message);}
}
const poseTypes=new Set([1,2,4,5,6,100]);
function dumpPose(type,body){
  if(poseFd===null||!poseTypes.has(type))return;
  const h=Buffer.allocUnsafe(5);h.writeUInt8(type);h.writeUInt32LE(body.length,1);
  try{fs.writeSync(poseFd,h);fs.writeSync(poseFd,body);}
  catch(e){console.error('POSE_DUMP write failed: '+e.message);try{fs.closeSync(poseFd);}catch{}poseFd=null;}
}
process.once('exit',()=>{if(poseFd!==null)try{fs.closeSync(poseFd);}catch{}});
let base = 0;
const explicitClock=process.env.HANFU_EXPLICIT_CLOCK!=="0", timeBridge=new BridgeClock();
let legacyOffset=null, previousOffsetDelta=0;
function sync(unityNow){
  if(!Number.isFinite(unityNow))return;
  const local=performance.now(),o=unityNow-local;
  if(legacyOffset==null||Math.abs(o-legacyOffset)>100)legacyOffset=o;
  else legacyOffset+=(o-legacyOffset)*.05;
  if(explicitClock)timeBridge.observeLegacy(unityNow,local);
}
function offsetDiagnostic(){
  return {pulses:timeBridge.pulses,resyncs:timeBridge.resyncs,oldVsPulseMs:Math.round(previousOffsetDelta*100)/100};
}
const clock=()=>{
  const local=performance.now(), fallback=local+performance.timeOrigin-base;
  return explicitClock?timeBridge.now(local,fallback):local+(legacyOffset??performance.timeOrigin-base);
};
const captureResume = process.env.HANFU_CAPTURE_RESUME === '1';
const demoArcReacquire=process.env.HANFU_DEMO_ARC !== '0';
const armOnly=process.env.HANFU_HOLD_ARM_2D === '0'?0:.28;
const enableOptic=process.env.HANFU_TRIAL_APPEARANCE==="1";
const syncVisibleTether=process.env.HANFU_SYNC_VISIBLE_TETHER==="1";
const unorientedLoop=process.env.HANFU_LOOP_RIBBON==="1";
const headContactTurn=process.env.HANFU_HEAD_CONTACT_TURN!=='0';
const diameterAccepted=process.env.HANFU_DIAMETER_ACCEPTED!=='0';
const earlyTipSwing=process.env.HANFU_EARLY_TIP!=='0';
const diameterGap=process.env.HANFU_DIAMETER_GAP!=='0';
const diameterGapArc=process.env.HANFU_DIAMETER_GAP_ARC!=='0';
const diameterHead=process.env.HANFU_DIAMETER_HEAD!=='0';
const ribbonRetry=process.env.HANFU_RIBBON_PREVIEW !== '0';
const clippedCord=process.env.HANFU_CLIPPED_CORD !== '0';
const demoFastArcHead=process.env.HANFU_DEMO_FAST_HEAD !== '0';
const demoHeadTuning=process.env.HANFU_DEMO_HEAD !== '0';
const demoViewHeadRate=process.env.HANFU_DEMO_VIEW_HEAD === '0'?0:1550;
const cameraViewHeadRate=process.env.HANFU_CAMERA_VIEW_HEAD === '0'?0:1750;
const gripHandoff = process.env.HANFU_GRIP_HANDOFF === '1';
const core = await createCore({options:{waitRealDragon:process.env.HANFU_WAIT_REAL_DRAGON==='1',fragmentProof:process.env.HANFU_FRAGMENT_HEAD==='1',compactLoop:process.env.HANFU_COMPACT_LOOP==='1',capturePosePair:process.env.HANFU_CAPTURE_POSE_PAIR==='1',captureColdPair:process.env.HANFU_CAPTURE_COLD_PAIR==='1',captureResumePair:process.env.HANFU_CAPTURE_RESUME_PAIR==='1',captureExpiredPair:process.env.HANFU_CAPTURE_EXPIRED_PAIR==='1',confirmedTurnPairedHistory:process.env.HANFU_TURN_PAIRED_TRAIL==='1',unorientedLoop,syncVisibleTether,offlineAppearance:enableOptic,appearCap:.13,appearRelease:145,headContactProbe:headContactTurn?4:0,headSweepLimit:headContactTurn?38:0,armOnly,clippedCord,diameterHead,diameterAccepted,diameterGap,diameterGapArc,earlyTipSwing,ribbonRetry,fastHeadDiagnostic:trackingTrace,demoArcReacquire,demoFastArcHead,demoHeadTuning,demoViewHeadRate,cameraViewHeadRate,continuousHandoff:gripHandoff,handoffFinalOnly:true,handoffRate:18,handoffSpeed:2.8,resumeMs:captureResume?85:0,resumeGap:120,resumeGapMax:400,resumeFloor:.55}});
globalThis.__HANFU_CORE__ = core;   // 网页版:把核心交给页面渲染(其余逻辑和 Mac 版逐字相同)
let appearance=null, opticStats=[];
const nativeProof=process.env.HANFU_NATIVE_PROOF==='1';
// 诊断(默认关):HANFU_FRAME_DUMP=<文件> → 每帧一行 JSON(世界坐标,米):人物关键骨骼、握龙手、龙头 / 龙身节点,离线和参考视频比形态
const frameDump=process.env.HANFU_FRAME_DUMP?(()=>{
  const fd=fs.openSync(process.env.HANFU_FRAME_DUMP,'w'),names=['head','neck','upper_arm_L','forearm_L','hand_L','upper_arm_R','forearm_R','hand_R','hips','thigh_L','shin_L','foot_L','thigh_R','shin_R','foot_R'];
  const r=(v)=>[+v.x.toFixed(3),+v.y.toFixed(3),+v.z.toFixed(3)];
  return (now)=>{try{const a=core.avatar,S=core.dragon.state,pos=(n)=>a.bones[n]?r(a.bones[n].getWorldPosition(a.bones[n].position.clone())):null;
    const C=core.CAM,D=core.DT;
    fs.writeSync(fd,JSON.stringify({now:Math.round(now),hold:a.hold.L?'L':'R',vis:core.dragon.group.visible,pose:names.map(pos),head:r(S.A),body:S.B.map(r),rope:S.R.map(r),root:r(a.root.position),
      cam:[+C.a.toFixed(4),+C.b.toFixed(4),+C.c.toFixed(4),+C.d.toFixed(4),C.ok?1:0],curve:D.curve?D.curve.map(q=>[+q[0].toFixed(4),+q[1].toFixed(4)]):null,curveT:D.t||null,guide:!!D.guide,
      gp:r(core.gripS.pos),ga:r(core.gripS.axis),sw:r(S.sw),bodyV:S.Bv?S.Bv.map(r):null,gg:S.guideGeo?{cut:+S.guideGeo.cut.toFixed(3),W:S.guideGeo.W.map(q=>[+q[0].toFixed(3),+q[1].toFixed(3)]),arc:S.guideGeo.arc.map(a=>+a.toFixed(3))}:null,gt:S.guideT?S.guideT.map(t=>t?[+t.x.toFixed(3),+t.y.toFixed(3)]:null):null,dmap:D.dmap?D.dmap.map(x=>+x.toFixed(4)):null,
      raw:D.rawDiag||null,hc:(()=>{const c=core.dragon.colliders?.find(c=>c.part==='head');return c?[+((c.a.x+c.b.x)/2).toFixed(3),+((c.a.y+c.b.y)/2).toFixed(3),+((c.a.z+c.b.z)/2).toFixed(3),+(c.r+c.a.distanceTo(c.b)/2).toFixed(3)]:null;})(),
      bodyK:+core.dragon.params.bodyK.toFixed(3),ropeK:+(core.dragon.params.ropeK||0).toFixed(3)})+'\n');}catch(e){}};
})():null;
let proofOrigins=[], proofRender=[];
const numericVideoAudit=process.env.HANFU_READY_AUDIT==='1';
let lastOpticalWait=null;
function traceOpticalReady(now){
  const waiting=core.status(now).opticalWait;
  if(waiting===lastOpticalWait)return;
  lastOpticalWait=waiting;
  console.log('OPTICAL_DISPLAY_READY '+JSON.stringify({now,waiting,firstGuideAge:core.DT.fullHead?.t==null?null:now-core.DT.fullHead.t}));
}
let liveRenderAudit={pairedTurnTicks:0,count:0,badSeams:0,peakSeamMm:0,steps:[],turns:[],contactEased:0,cueTicks:0,cueFresh:0,cueMaxMm:0,confirmedTurnTicks:0};
let renderAuditT=0,priorVisual=null;
function noteVisiblePayload(now,f,state){
 const has=state.inited&&core.dragon.group.visible&&core.status(now).live;
 if(!has){priorVisual=null;return;}
 const h=state.displayAnchor??state.A,M=state.displayHeadM.elements,i=f.length-3;
 const seam=Math.hypot(f[i]+h.x,f[i+1]-h.y,f[i+2]-h.z);
 const z=liveRenderAudit,prev=priorVisual;
 z.count++;if(state.contactEaseActive)z.contactEased++;
 if(state.foregroundView){
   z.cueTicks++;z.cueFresh+=+!state.foregroundView.carried;
   if(state.foregroundView.kind==='confirmed-turn'&&!state.foregroundView.carried){z.confirmedTurnTicks++;
     if(core.DT.turnVisual?.cue?.pairedTrail&&core.DT.turnVisual.cue.t===state.foregroundView.t)z.pairedTurnTicks++;}
   z.cueMaxMm=Math.max(z.cueMaxMm,Math.round(state.foregroundView.m*1000));
 }

 z.peakSeamMm=Math.max(z.peakSeamMm,seam*1000);
 if(seam>1e-5)z.badSeams++;
 if(prev&&now-prev.t>=10&&now-prev.t<=26&&prev.side===core.HOLD.switches) {
    z.steps.push(Math.hypot(h.x-prev.x,h.y-prev.y,h.z-prev.z)*1000);
    z.turns.push(Math.acos(Math.min(1,Math.max(-1,M[4]*prev.a+M[5]*prev.b+M[6]*prev.c)))*180/Math.PI);
 }
 priorVisual={t:now,x:h.x,y:h.y,z:h.z,a:M[4],b:M[5],c:M[6],side:core.HOLD.switches};
}
function flushVisiblePayload(t0,now) {
 if(t0-renderAuditT<500)return;
 renderAuditT=t0;
 const z=liveRenderAudit;
 if(z.count)console.log('VISIBLE_OUTPUT '+JSON.stringify({now,frames:z.count,contactEased:z.contactEased,visualGuideTicks:z.cueTicks,confirmedTurnTicks:z.confirmedTurnTicks,pairedTurnTicks:z.pairedTurnTicks,visualGuideFresh:z.cueFresh,visualGuideMaxMm:z.cueMaxMm,badSeams:z.badSeams,maxSeamMm:z.peakSeamMm,
    steps:partition(z.steps),maxAxisStepDeg:Math.max(0,...z.turns),over45:z.turns.filter(v=>v>45).length}));
 liveRenderAudit={pairedTurnTicks:0,count:0,badSeams:0,peakSeamMm:0,steps:[],turns:[],contactEased:0,cueTicks:0,cueFresh:0,cueMaxMm:0,confirmedTurnTicks:0};
}
if(enableOptic){
 appearance=new LatestHeadWorker(fileURLToPath(new URL("./head-worker",import.meta.url)),{
  clock, ropeSecond:process.env.HANFU_TETHER_HEAD==="1",identityGuard:process.env.HANFU_IDENTITY_STREAK==="1", error:e=>console.error("APPEARANCE_WORKER_DISABLE "+e.message),
  deliver:(out,p)=>{
   const now=clock(),accept=p&&core.noteOpticalHead(out.meta,p,now);
   const admitted=!!accept;
   opticStats.push([out.meta.t,out.computeMs,out.age,out.turnMs,admitted]);
   if(admitted)console.log("APPEARANCE_HEAD_ACCEPT "+JSON.stringify({
    t:out.meta.t,queueAge:out.age,calcMs:out.computeMs,kind:out.kind||"appearance",
    ...(nativeProof?{p,rgbId:out.meta.rgbId}:{})
   }));
  }
 });
 process.on('exit',()=>appearance.close());
 console.log("APPEARANCE_WORKER native, one-flight/latest pending");
}
if(syncVisibleTether)console.log("VISIBLE_TETHER aligned head attachment");
if(unorientedLoop)console.log("CURRENT_LOOP_RIBBON exact-frame unoriented preview");
if(headContactTurn)console.log('HEAD_CONTACT_TURN clearance-safe display heading enabled');
if(demoHeadTuning)console.log('DEMO_TURN_HEAD video-only enabled');
if(demoArcReacquire)console.log('DEMO_ARC_RECOVERY video-only enabled');
if(demoFastArcHead)console.log('DEMO_ARC_FAST_HEAD fresh arc samples only');
if(armOnly)console.log('HOLD_ARM_2D accepted image arm through repeated body rejection');
if(diameterHead)console.log('DIAMETER_HEAD current-measurement bounded recovery enabled');
if(diameterHead&&diameterAccepted)console.log('DIAMETER_ADMITTED_TARGET correction enabled');
if(diameterHead&&diameterAccepted&&diameterGap)console.log('DIAMETER_ONE_GAP confirmed current tip only');
if(diameterHead&&diameterAccepted&&diameterGapArc)console.log('DIAMETER_GAP_ARC wrist-relative confirmed tips only');
if(diameterHead&&diameterAccepted&&earlyTipSwing)console.log('DIAMETER_EARLY_TIP real optical correction, video only');
if(clippedCord)console.log('CLIPPED_HEAD red-cord continuation enabled');
if(demoViewHeadRate)console.log('DEMO_VIEW_HEAD video-only enabled');
if(cameraViewHeadRate)console.log('CAMERA_VIEW_HEAD collision-aware rendering enabled for camera mode');
if(captureResume)console.log('CAPTURE_RESUME short-gap active');
if(gripHandoff)console.log('GRIP_HANDOFF final-approach active');
if(frameTrace)core.dragon.params.evidence=true;
if(frameTrace&&process.env.HANFU_CONTACT_SOURCE==='1'){
  core.dragon.params.contactSource=true;
  console.log('CONTACT_SOURCE on · numeric body part and correction only');
}
core.dragon.params.interpolateDisplayStep=process.env.HANFU_DISPLAY_STEP==="1";
// 龙的物理参数覆盖(对比用):HANFU_DRAGON_P='{"ribbonG":0.5,...}'
if(process.env.HANFU_DRAGON_P){try{Object.assign(core.dragon.params,JSON.parse(process.env.HANFU_DRAGON_P));console.log('DRAGON_P '+process.env.HANFU_DRAGON_P);}catch(e){console.error('HANFU_DRAGON_P: '+e.message);}}
if(core.dragon.params.interpolateDisplayStep)console.log('DRAGON_DISPLAY_STEP constrained interpolation active');
if(process.env.HANFU_CONTACT_EASE==='1'){
 core.dragon.params.contactEase=.145;
 console.log('CONTACT_EASE avoiding render-only impact snaps');
}
core.dragon.params.fastContact=process.env.HANFU_FAST_CONTACT!=='0';
if(trackingTrace)console.log('CONTACT_FAST enabled='+core.dragon.params.fastContact);

if(process.env.HANFU_MARKER_SMEAR==='1'){
 core.setOptions({markerSmear:true}); console.log("MARKER_SMEAR verified-label short continuation enabled");
}
if(process.env.HANFU_FOREGROUND_RESCUE==='1'){
 core.setOptions({foregroundRescue:true});
 console.log('FOREGROUND_RESCUE armed for unmarked short gaps');
}
if(process.env.HANFU_FOREGROUND_RESCUE==='1'&&process.env.HANFU_FOREGROUND_VIEW==='1'){
 core.setOptions({foregroundView:true});
 console.log('FOREGROUND_VIEW opt-in, render-only follow');
}
if(process.env.HANFU_FOREGROUND_RESCUE==='1'&&process.env.HANFU_FOREGROUND_CORD==='1'){
 core.setOptions({foregroundCord:true});
 console.log('FOREGROUND_CORD live tether continuity only; held elbow is not rebound');
}
if(process.env.HANFU_CONFIRMED_TURN_VIEW==='1'){
 core.setOptions({confirmedTurnView:true});
 console.log('CONFIRMED_TURN_VIEW bounded current-frame follow after a coherent reversal');
}
const interiorTip=process.env.HANFU_INTERIOR_TIP==='1';
let interiorLoggedAt=-Infinity;
if(interiorTip){
 core.setOptions({interiorCurve:true,interiorApply:true,interiorView:true,interiorCfg:{risingOnly:true}});
 console.log('INTERIOR_TIP_DISPLAY same-component rising tip, observed pixels only');
 if(process.env.HANFU_HEAD_FACE_FOLLOW==='1'){
   Object.assign(core.dragon.params,{extensionAnchorCenter:true,extensionMaxCap:.085,extensionMaxError:.74});
   console.log('HEAD_FACE_FOLLOW current face projection, unchanged collision and rope limits');
   if(process.env.HANFU_VIEW_TETHER_FIT==='1'){
     Object.assign(core.dragon.params,{viewRopeFit:.105,viewRopeSpeed:1.13,viewResidualStep:.012,viewResidualDelta:.014,viewResidualDecay:.75,viewResidualDepth:.025});
     console.log('VIEW_TETHER_FIT_ENABLED continuity-v2, anchored tether, bounded residual, unchanged physical state');
   }
 }
}
const previewVisibleArc=process.env.HANFU_VISIBLE_ARC==='1';
if(previewVisibleArc){
 core.setOptions({visibleSpan:true});
 console.log('VISIBLE_ARC_ENABLED only live picture-backed, unoriented segments');
}
const provedSwing=process.env.HANFU_PROVED_SWING==='1';
let swingLoggedAt=-Infinity;
if(provedSwing){
 core.setOptions({fastHeadResponse:true});
 console.log('PROVED_SWING_DISPLAY current observed direction only');
}
if(process.env.HANFU_RED_HEAD_PATCH==='1')core.setOptions({redHeadPatch:true});
if(process.env.HANFU_FOLDED_TETHER==='1')core.setOptions({foldedRope:true});
if(process.env.HANFU_CONE_KICK==='1')core.dragon.params.stabilizeHeadCone=true;
if(/^([12])$/.test(process.env.HANFU_GUIDE_ACTUATOR||""))
  core.dragon.params.guideActuator={speed:12,pad:.18,bodySpeed:14,heldOnly:true,liveCeiling:process.env.HANFU_GUIDE_ACTUATOR==='2'};

const sock = net.connect({ host: "127.0.0.1", port, noDelay: true });
const send = (type, body) => {
  const head = Buffer.allocUnsafe(5); head.writeUInt32LE(body.length + 1, 0); head.writeUInt8(type, 4);
  if (type!==14&&sock.writableLength > 262144) return false;     // Unity 来不及收就丢这一帧,不排队
  sock.write(head); sock.write(body); return true;
};
sock.on("connect", () => { send(11, Buffer.from("names\n" + core.names.join("\n"), "utf8")); });   // 主循环等收到第一条选项(里面有时钟零点)再开始
sock.on("error", (e) => { console.error("sidecar socket:", e.message); process.exit(1); });
sock.on("close", () => process.exit(0));
process.stdin.on("end", () => process.exit(0)); process.stdin.resume();

const pts = (buf, off, n, c) => { const a = new Array(n); for (let i = 0; i < n; i++) { const p = new Array(4); for (let k = 0; k < c; k++) p[k] = buf.readFloatLE(off + (i * c + k) * 4); if (c < 4) p[3] = 1; a[i] = p; } return a; };
const readyPackets = process.env.HANFU_READY_PACKET === "1";
let sourceEpoch = 0;
const traceCaptureEpoch=process.env.HANFU_TRACE_CAPTURE_EPOCH==='1';
function handle(type, b) {
  dump(type, b);dumpPose(type,b);
  if (type === 1) {
    const t = b.readDoubleLE(0), now = b.readDoubleLE(8), w = b.readFloatLE(16), h = b.readFloatLE(20), has = b.readUInt8(24); sync(now);
    if(traceCaptureEpoch)console.log("CAPTURE_EPOCH_POSE "+JSON.stringify({epoch:sourceEpoch,t,has:!!has}));
    core.onPose({ t, now, w, h, lm: has ? pts(b, 25, 33, 4) : null, wl: has ? pts(b, 25 + 528, 33, 4) : null });
  } else if (type === 2) {
    const t = b.readDoubleLE(0), now = b.readDoubleLE(8), n = b.readUInt8(16), hands = []; sync(now);
    for (let i = 0; i < n; i++) { const o = 17 + i * 504; hands.push({ lm: pts(b, o, 21, 3), wl: pts(b, o + 252, 21, 3) }); }
    if(traceCaptureEpoch)console.log("CAPTURE_EPOCH_HAND "+JSON.stringify({epoch:sourceEpoch,t,n}));
    core.onHands({ t, now, hands });
  } else if (type === 3) {
    const sample=decodeDragonImage(b);
    if(!sample)return;
    const now=sample.now;
    if(traceCaptureEpoch)console.log("CAPTURE_EPOCH_RGB "+JSON.stringify({epoch:sourceEpoch,t:now}));

    // Legacy shadow only (for a numeric A/B); capture never drives the new clock.
    if(!explicitClock)sync(now);
    else if(trackingTrace){
      const o=now-performance.now();
      if(legacyOffset==null||Math.abs(o-legacyOffset)>100)legacyOffset=o;
      else legacyOffset+=(o-legacyOffset)*.05;
    }
    const tracePrevious=trackingTrace?core.DT.t:0;
    const priorCapture=core.DT.inputT;
    // Video playback remains bit-for-bit unchanged. A live-camera-style
    // source can report distinct timestamps for the same USB frame.
    const guarded=repeatRGB&&core.opt.wristGuard&&!core.opt.videoDemo&&!core.opt.paused;
    const frozen=guarded?repeatRGB.check(sample):null;
    if(frozen?.outOfOrder)return;
    if(frozen?.repeated)core.noteRepeatedDragonInput(now);
    else core.onDragonImage({...sample,receivedAt:clock()});
    if((appearance||nativeProof)&&!frozen?.repeated&&priorCapture!==now){
      const meta=core.opticContext(now);
      if(meta){
       if(nativeProof||process.env.HANFU_OPTICAL_HASH==='1')meta.rgbId=createHash('sha256').update(sample.img.data).digest('hex').slice(0,24);
       if(nativeProof)proofOrigins.push([meta.rgbId,meta.t,meta.camera.a,meta.camera.b,meta.camera.c,meta.camera.d]);
       appearance?.accept(sample.img,meta);
      }
    }
    if(core.opt.previewSync&&priorCapture!==now){
      const overlay=core.previewDragon(now);
      const extension=core.DT.interiorDisplay;
      if(interiorTip&&trackingTrace&&extension?.t===now&&overlay?.kind===1&&overlay.points===extension.curve)
        console.log('INTERIOR_TIP_CONFIRMED '+JSON.stringify({ageMs:clock()-now,shiftInFrame:extension.grow,points:overlay.points.length}));
      if(trackingTrace&&core.DT.loopRibbon?.t===now&&core.DT.loopRibbon.compact)
        console.log('COMPACT_RIBBON '+JSON.stringify({age:clock()-now,kind:overlay?.kind||0,points:overlay?.points.length||0}));

      if(trackingTrace&&overlay?.points===core.DT.ribbonPreview?.points&&overlay?.kind===3)traceRibbonPreview++;
      if(trackingTrace&&overlay?.kind===3&&overlay.points===core.DT.foregroundProof?.raw){
        traceForegroundPreview++;
        if(core.DT.foregroundProof.cord)traceTetherPreview++;
      }
      if(overlay){
        const {kind,points}=overlay,n=points.length;
        const end=10+n*8, arm=core.opt.previewArm&&(kind===1||kind===2)?core.previewHoldingArm():0;
        const packet=Buffer.allocUnsafe(end+(arm?1:0));
        packet.writeDoubleLE(now,0);packet[8]=kind;packet[9]=n;
        for(let i=0;i<n;i++){packet.writeFloatLE(points[i][0],10+i*8);packet.writeFloatLE(points[i][1],14+i*8);}
        if(arm)packet[end]=arm;
        const sent=send(13,packet);
        if(sent&&trackingTrace&&previewVisibleArc&&kind===3&&core.DT.loopRibbon?.t===now&&core.DT.loopRibbon.open&&points===core.DT.loopRibbon.points)
          console.log('VISIBLE_ARC_SENT '+JSON.stringify({ageMs:clock()-now,points:n,reason:core.DT.trackReason}));
      }
    }
    if(reversalAudit&&!core.opt.paused){
      const hd=core.DT.fullHead,good=hd?.t===now,mh=core.DT.markerHead,tag=core.DT.marker;
      let raw=good?hd.raw:null,cam=good?hd.camera:null;
      if(core.opt.blueMarker){
        // Audit holds vs current PHOTO evidence. Do not mix a red contour
        // endpoint with the center of the physical tag in a reversal track.
        raw=tag?.now===now&&tag.point?[tag.point.x,tag.point.y]:null;
        cam=mh?.t===now?mh.camera:good?hd.camera:null;
      }
      reversalAudit.image({t:now,raw,cam,w:sample.w,h:sample.h,
         context:`${core.HOLD.switches}/${core.opt.holdHand}/${core.opt.mirror}/${core.opt.blueMarker}`,
         wrist:core.motionEvidence(now).wristMode});
    }
    if(trackingTrace&&core.DT.fragmentGate?.t===now)
      console.log('FRAGMENT_HEAD_PROOF '+JSON.stringify({captureAge:clock()-now,patchedHead:core.DT.partial?.t===now}));
    if(trackingTrace){if(sample.markerImg)traceDetail++;noteTrackingImage(now);if(core.DT.t!==tracePrevious){traceAccepted++;if(core.DT.trackDiagnostics?.arcRescue)traceArcRecovery++;if(core.DT.markerTrack?.fallback&&core.DT.markerTrack.t===now)traceMarkerBridge++;}if(core.DT.markerHead?.t===now){traceOnlyMarker++;if(core.DT.marker?.smear)traceMarkerSmear++;}if(core.DT.clippedHead?.t===now)traceClipped++;if(core.DT.partial?.t===now){tracePartial++;if(core.DT.partial.source==="red-patch")tracePatchFrames++;if(core.DT.partial.source==="red-folded-tether")traceFoldedHead++;
    if(core.DT.partial.source==="red-diameter-ends"){traceDiameter++;if(core.DT.t===now)traceAdmittedTip++;if(core.DT.diameterGapAt===now)traceGapTip++;if(core.DT.diameterGapArcAt===now)traceArcGapTip++;if(core.DT.earlyTipAt===now)traceEarlyTip++;}
}if(headTrace&&core.DT.tr.debug.pigmentRejects>0)tracePigmentFrames++;}
  } else if (type === 4) {
    const o = JSON.parse(b.toString("utf8")); if (o.base != null) { base = o.base; delete o.base; }
    if(('calib' in o)||('poseEpoch' in o&&o.poseEpoch!==sourceEpoch)||
       ['mirror','holdHand','blueMarker','dragonCap','paused','videoDemo','wristGuard'].some(k=>k in o&&core.opt[k]!==o[k]))
      repeatRGB?.reset();
    if (readyPackets && Number.isInteger(o.poseEpoch) && o.poseEpoch >= 0 && o.poseEpoch <= 0xffffffff) sourceEpoch = o.poseEpoch;
    delete o.poseEpoch;
    const settingsChanged=['mirror','holdHand','blueMarker','dragonCap','paused','videoDemo'].some(k=>k in o&&core.opt[k]!==o[k]);
    core.setOptions(o);
    if(settingsChanged)priorVisual=null;
    if(settingsChanged&&appearance){appearance.reset();core.DT.opticHead=null;}
    if (!started) { started = true; loop(); }
  } else if (type === 6) {                            // 副机位的人体结果:和 1 一样的格式(只用画面点)
    const t = b.readDoubleLE(0), now = b.readDoubleLE(8), w = b.readFloatLE(16), h = b.readFloatLE(20), has = b.readUInt8(24); sync(now);
    core.onPose2({ t, now, w, h, lm: has ? pts(b, 25, 33, 4) : null, captured: b.length >= 1089 ? b.readDoubleLE(1081) : t });
  } else if (type === 7 && b.length===8 && explicitClock) {
    timeBridge.observePulse(b.readDoubleLE(0),performance.now());
    if(timeBridge.offset!=null&&legacyOffset!=null)previousOffsetDelta=legacyOffset-timeBridge.offset;
  } else if (type === 5) {
    if (readyPackets) {
      if (b.length !== 4) return;
      sourceEpoch = b.readUInt32LE(0);
    }
    repeatRGB?.reset();priorVisual=null;core.reset();appearance?.reset();previousHead=null;reversalAudit?.reset();
    if(traceCaptureEpoch)console.log("CAPTURE_EPOCH_RESET "+JSON.stringify({epoch:sourceEpoch,body:core.T.ok,ready:core.dragon.state.inited,guide:!!core.DT.curve}));

  }
}
let started = false;
let pend = Buffer.alloc(0);
sock.on("data", (d) => {
  pend = pend.length ? Buffer.concat([pend, d]) : d;
  while (pend.length >= 4) {
    const n = pend.readUInt32LE(0); if (pend.length < 4 + n) break;
    const kind=pend.readUInt8(4), body=pend.subarray(5,4+n);
    const expired=rgbWindow&&kind===3&&body.length>=8&&
      dragonCaptureExpired(body.readDoubleLE(0),clock(),explicitClock&&timeBridge.pulses>=2);
    try {
      if(expired)expiredImages++;
      else handle(kind,body);
    } catch (e){console.error("sidecar message:",e.stack||e);}
    finally {
      // Acknowledges consumption, not successful tracking, and only the
      // timestamp of the image actually received and processed by the core.
      if(rgbCredit&&kind===3&&body.length>=8){
        if(rgbWindow){const ack=Buffer.allocUnsafe(9);body.copy(ack,0,0,8);ack[8]=expired?1:0;send(14,ack);}
        else send(14,body.subarray(0,8));
      }
    }
    pend = pend.subarray(4 + n);
  }
});

// 主循环:自己按约 60 帧/秒跑(龙的物理不依赖 Unity 的画面帧率)
let frames = 0, cost = 0, statT = 0, fps = 0, fpsT = 0, fpsN = 0;
// 握把避让诊断:HANFU_CONTACT_TRACE=1 时每 2 秒一行
const contactTrace=process.env.HANFU_CONTACT_TRACE==='1';let contactTraceAt=0;
if(contactTrace)core.dragon.params.handleTrace=true;
function loop() {
  const t0 = performance.now(), now = clock();
  if(appearance&&opticStats.length>=45){
   const out=opticStats;opticStats=[];
   console.log("APPEARANCE_PIPE "+JSON.stringify({stats:appearance.stats,applied:core.DT.opticApplied||0,appliedT:core.DT.opticAppliedT||null,samples:out}));
  }
  if (dumpFd != null || poseFd!==null) { const b = Buffer.allocUnsafe(8); b.writeDoubleLE(now, 0); dump(100, b);dumpPose(100,b); }
  if(frameTrace)core.dragon.state.physicsEvidence=null;
  let f; try { f = core.frame(now); } catch (e) { console.error("sidecar frame:", e.stack || e); }
  if (frameDump) frameDump(now);
  if(provedSwing&&trackingTrace&&f&&core.DT.swingAppliedAt===now){
    const v=core.dragon.state.foregroundView;
    if(v.t!==swingLoggedAt){
      swingLoggedAt=v.t;
      console.log('PROVED_SWING_APPLIED '+JSON.stringify({ageMs:now-v.t,offsetMm:v.m*1000,beforeMm:v.before*1000,afterMm:v.after*1000}));
    }
  }
  if(interiorTip&&trackingTrace&&f&&core.DT.interiorShownAt===now){
    const v=core.dragon.state.foregroundView;
    if(v?.kind==='extended-tip'&&v.t!==interiorLoggedAt){
      interiorLoggedAt=v.t;
      console.log('INTERIOR_TIP_APPLIED '+JSON.stringify({ageMs:now-v.t,offsetMm:v.m*1000,beforeMm:v.before*1000,afterMm:v.after*1000}));
      if(core.dragon.state.viewRopeFitAtTick===true)
        console.log('VIEW_TETHER_FIT_APPLIED '+JSON.stringify({ageMs:now-v.t,offsetMm:v.m*1000,beforeMm:v.before*1000,afterMm:v.after*1000}));
    }
  }
  if(nativeProof&&f){
    const s=core.dragon.state, m=s.displayHeadM.elements;
    if(s.inited)proofRender.push([now,s.A.x,s.A.y,s.A.z,m[4],m[5],m[6],core.DT.opticApplied||0,...s.displayAnchor.toArray()]);
    if(proofRender.length>=20){
      console.log("NATIVE_PROOF "+JSON.stringify({images:proofOrigins,render:proofRender}));
      proofOrigins=[];proofRender=[];
    }
  }
  if(numericVideoAudit&&f)noteVisiblePayload(now,f,core.dragon.state);
  if(numericVideoAudit&&f&&core.opt.waitRealDragon===true)traceOpticalReady(now);
  if (f) {
    // Readiness and transform payload refer to the same completed simulation tick.
    // No independent status message can race the mailbox's newest transform.
    const offset = readyPackets ? 13 : 8, body = Buffer.allocUnsafe(offset + f.byteLength);
    body.writeDoubleLE(performance.timeOrigin + performance.now(), 0);
    if (readyPackets) { body.writeUInt32LE(sourceEpoch, 8); body[12] = core.dragon.state.inited && core.dragon.group.visible ? 1 : 0; }
    Buffer.from(f.buffer, f.byteOffset, f.byteLength).copy(body, offset);
    send(readyPackets ? 15 : 10, body);
  }
  const ms = performance.now() - t0; cost += (ms - cost) * 0.05; frames++; fpsN++;
  if (t0 - fpsT > 1000) { fps = fpsN * 1000 / (t0 - fpsT); fpsN = 0; fpsT = t0; }
  if (t0 - statT > 66) { statT = t0; send(12, Buffer.from(JSON.stringify(Object.assign(core.status(now), { coreMs: +cost.toFixed(2), coreFps: +fps.toFixed(0) })), "utf8")); }
  if(trackingTrace&&headTrace&&f)noteHead(now,core.dragon.state.physicsEvidence);
  if(reversalAudit&&!core.opt.paused){
    const st=core.dragon.state,a=st.displayAnchor??st.A;
    const present=f&&st.inited&&core.dragon.group.visible&&core.T.ok&&now-core.T.t<800;
    reversalAudit.applied({t:now,p:present?[a.x,a.y]:null,headAxisDeg:st.physicsEvidence?.headAxisDeg});
  }
  if(contactTrace&&t0-contactTraceAt>2000){
    contactTraceAt=t0;const h=core.dragon.state.handleClear,deg=x=>(x*180/Math.PI).toFixed(1);
    console.log(`HANDLE_CLEAR frames=${h.frames} hits=${h.hits} maxDeg=${deg(h.maxAngle)} gripInsideMm=${(h.gripInside*1000).toFixed(0)} residualMm=${(h.residual*1000).toFixed(0)} colliders=${core.dragon.colliders.length} enabled=${core.dragon.params.handleClear!==false} armDeg=L${(core.avatar.armClearDeg?.L||0).toFixed(0)}/R${(core.avatar.armClearDeg?.R||0).toFixed(0)} holdDeg=L${(core.avatar.armHoldDeg?.L||0).toFixed(0)}/R${(core.avatar.armHoldDeg?.R||0).toFixed(0)}`);
    h.frames=h.hits=0;h.maxAngle=h.gripInside=h.residual=0;
  }
  flushTrackingTrace(t0,now);
  if(numericVideoAudit)flushVisiblePayload(t0,now);
  if (!globalThis.__HANFU_EXTERNAL_TICK__) setTimeout(loop, Math.max(0, 1000 / 60 - (performance.now() - t0)));   // 网页版:由页面每帧调用 __HANFU_LOOP__
}
globalThis.__HANFU_LOOP__ = loop;
