import {noseHeadingStep} from './nose-heading.mjs';
import {ViewRopeFit} from './view-rope-fit.mjs';
// 甩龙(火焰边新龙)拿在 3D 人物手里:握把跟着手,绳子 + 龙头 + 绸带龙身用物理模拟(位置约束 PBD,子步积分)。
// 模型和骨架静止数据复用 ar-demo 的 shuailong_flame.glb / rig_flame.json,骨骼摆法与 ar.js 一致:
// 每根骨骼给一个“模型空间里从静止到当前”的刚体变换 G(Y = 骨骼方向,Z = 朝向)。
// 物理在世界坐标(米)里算;龙整体按 U 米 / 模型单位缩放,放在世界原点(人物也在原点)。
import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { createSegmentSeparator } from "./segment-contact.mjs";
import { createRapierDragon } from "./rapier-dragon.mjs";
import { matchCurve } from "./dragon-track.js?v=4";

const V3 = THREE.Vector3, M4 = THREE.Matrix4;
const deg = THREE.MathUtils.degToRad;
const sst = (a, b, x) => { const t = Math.min(Math.max((x - a) / (b - a), 0), 1); return t * t * (3 - 2 * t); };

// Y = 骨骼方向,Z = 朝向,X = Y × Z(与 Blender / ar.js 一致)
const _fy = new V3(), _fz = new V3(), _fx = new V3();
function frameInto(M, o, y, zHint) {
  _fy.copy(y).normalize();
  _fz.copy(zHint).addScaledVector(_fy, -zHint.dot(_fy));
  if (_fz.lengthSq() < 1e-10) { _fz.set(Math.abs(_fy.x) < 0.9 ? 1 : 0, Math.abs(_fy.x) < 0.9 ? 0 : 1, 0); _fz.addScaledVector(_fy, -_fz.dot(_fy)); }
  _fz.normalize(); _fx.crossVectors(_fy, _fz).normalize(); _fz.crossVectors(_fx, _fy).normalize();
  return M.makeBasis(_fx, _fy, _fz).setPosition(o);
}
const frame = (o, y, z) => frameInto(new M4(), o, y, z);
const v3 = (a) => new V3(a[0], a[1], a[2]);
const perp = (w, t) => w.addScaledVector(t, -w.dot(t)).normalize();
const _ta = new V3(), _tq = new THREE.Quaternion();
function transport(out, w, t0, t1) {           // 把 w 从切向 t0 平行搬到 t1
  _tq.setFromUnitVectors(t0, t1);
  return out.copy(w).applyQuaternion(_tq);
}

// Clamp only the visual correction, not the measured curve, inertial swing,
// hand pose or contact solve. Two pulls share the fixed-step actuator budget.
export function boundedVisualPull(p,target,pivot,reach,k,budget,extra,out={}) {
  let tx=target.x,ty=target.y,excess=0;
  if (extra!=null) {
    const x=tx-pivot.x,y=ty-pivot.y,r=Math.hypot(x,y),envelope=reach+extra;
    if(r>envelope&&envelope>0){const w=envelope/r;tx=pivot.x+x*w;ty=pivot.y+y*w;excess=r-envelope;}
  }
  let dx=(tx-p.x)*k,dy=(ty-p.y)*k,clamped=0;
  if(budget>0){
    const r=Math.hypot(dx,dy);
    if(r>budget){const w=budget/r;dx*=w;dy*=w;clamped=r-budget;}
  }
  out.dx=dx;out.dy=dy;out.excess=excess;out.clamped=clamped;return out;
}
// Among the old collision-checked headings choose the earliest safe
// rotation, then refine its boundary with actual clearance tests.
export function firstClearHeading(k,passes,clear,startIsClear=clear(k)){
  if(startIsClear)return k;
  let lo=k;
  for(let i=1;i<=4;i++){
    let hi=k+(1-k)*i/4;
    if(i===4||clear(hi)){
      for(let j=0;j<passes;j++){
        const mid=(lo+hi)*.5;
        if(clear(mid))hi=mid;else lo=mid;
      }
      return hi;
    }
    lo=hi;
  }
  return 1;
}
export async function createDragon(base, opt = {}) {
  const [gltf, rig] = await Promise.all([
    new GLTFLoader().loadAsync(base + "shuailong_flame.glb"),
    fetch(base + "rig_flame.json").then((r) => r.json()),
  ]);
  return buildDragon(gltf, rig, opt);
}

// A taut tether cannot build outward relative speed indefinitely. Dampen only
// that component near material length; inward and tangential speed are free.
// The current head pose, tether geometry, and relative angular speed stay intact.
export function dampTautHeadVelocity(pivot, pivotPrev, head, headPrev, crownPrev, reach, settings, axis) {
  const D = axis.subVectors(head, pivot);
  const distance = D.length(), start = settings.onset * reach, end = settings.end * reach;
  if (!(distance > start) || !(end > start) || !(distance > 1e-8)) return 0;
  D.multiplyScalar(1 / distance);
  const outward = (head.x - headPrev.x) * D.x + (head.y - headPrev.y) * D.y + (head.z - headPrev.z) * D.z
    - ((pivot.x - pivotPrev.x) * D.x + (pivot.y - pivotPrev.y) * D.y + (pivot.z - pivotPrev.z) * D.z);
  if (!(outward > 0)) return 0;
  const f = Math.min(1, (distance - start) / (end - start));
  const delta = outward * f * f * settings.gain;
  headPrev.addScaledVector(D, delta);
  crownPrev.addScaledVector(D, delta);
  return delta;
}

export function buildDragon(gltf, rig, opt = {}) {
  const group = new THREE.Group();
  group.add(gltf.scene);
  const bones = {};
  gltf.scene.traverse((o) => {
    if (o.isMesh) { o.frustumCulled = false; o.castShadow = true; }
    if (o.isBone) bones[o.name] = o;
  });
  // 普通 PBR 材质(去掉丝光 / 清漆这些很费显卡的特性;人物已经很重了)
  const conv = new Map();
  gltf.scene.traverse((o) => {
    if (!o.isMesh) return;
    o.material = [].concat(o.material).map((m) => {
      if (!m.isMeshPhysicalMaterial) return m;
      if (conv.has(m)) return conv.get(m);
      const s = new THREE.MeshStandardMaterial();
      for (const k of ["name", "color", "map", "normalMap", "normalScale", "roughness", "metalness", "roughnessMap", "metalnessMap",
                       "emissive", "emissiveMap", "emissiveIntensity", "aoMap", "alphaMap", "vertexColors", "side", "transparent", "opacity", "alphaTest"]) {
        const v = m[k]; if (v !== undefined) s[k] = v && (v.isColor || v.isVector2) ? v.clone() : v;
      }
      conv.set(m, s); return s;
    });
    if (o.material.length === 1) o.material = o.material[0];
  });
  group.updateMatrixWorld(true);
  const invG = group.matrixWorld.clone().invert();
  const restModel = {};
  for (const [n, b] of Object.entries(bones)) restModel[n] = invG.clone().multiply(b.matrixWorld);

  // ---------------- 静止数据(模型单位)
  const HEAD_REST_INV = frame(new V3(), new V3(0, 1, 0), new V3(-1, 0, 0)).invert();   // 龙头:Y 朝上,Z 朝鼻子
  const A_REST = v3(rig.rope.A), E_REST = v3(rig.rope.E), RLEN = rig.rope.R;
  const HANDLE_REST_INV = frame(v3(rig.handle.E), v3(rig.handle.Y), v3(rig.handle.Z)).invert();
  const NB = rig.body.joints.length, SEG = rig.body.seg;
  const BODY_REST_INV = rig.body.joints.map((p, j) => frame(v3(p), v3(rig.body.Y[j]), v3(rig.body.Z[j])).invert());
  const TROOT = v3(rig.tassel.root), TSEG = rig.tassel.seg, NT = rig.tassel.names.length + 1;
  // The last skinned tail decoration extends well past the final centreline
  // link. Measure its rest-space envelope once; a point-only tail collision
  // misses this visible geometry even when every simulated node is outside.
  const tailIndex=rig.body.names.length-1, tailBound={lo:0,hi:SEG,x:0,z:0};
  const tailPoint=new V3(), tailMeshM=new M4();
  gltf.scene.traverse(mesh=>{
    if(!mesh.isSkinnedMesh||!mesh.name.startsWith("Open_rectangular_ribbon_surface"))return;
    const pos=mesh.geometry.attributes.position,si=mesh.geometry.attributes.skinIndex,sw=mesh.geometry.attributes.skinWeight;
    if(!si||!sw)return;
    tailMeshM.copy(invG).multiply(mesh.matrixWorld);
    for(let v=0;v<pos.count;v++){
      let usesTail=false;
      for(let k=0;k<4;k++)if(sw.getComponent(v,k)>1e-6&&mesh.skeleton.bones[si.getComponent(v,k)]?.name===rig.body.names[tailIndex])usesTail=true;
      if(!usesTail)continue;
      tailPoint.fromBufferAttribute(pos,v).applyMatrix4(tailMeshM).applyMatrix4(BODY_REST_INV[tailIndex]);
      tailBound.lo=Math.min(tailBound.lo,tailPoint.y);tailBound.hi=Math.max(tailBound.hi,tailPoint.y);
      tailBound.x=Math.max(tailBound.x,Math.abs(tailPoint.x));tailBound.z=Math.max(tailBound.z,Math.abs(tailPoint.z));
    }
  });
  // 绸面每节的半宽(骨骼 Z 方向,模型单位)和握把木柄的长度 / 半径:边缘碰撞、握把避让都按真实网格尺寸算
  const ribbonHalf=new Float32Array(NB);
  const handleSpan={lo:Infinity,hi:-Infinity,r:0};
  { const boneIndex=new Map(rig.body.names.map((n,j)=>[n,j])), mm=new M4(), q=new V3(), handleInv=frame(v3(rig.handle.E), v3(rig.handle.Y), v3(rig.handle.Z)).invert();
    gltf.scene.traverse(mesh=>{
      if(!mesh.isMesh)return;
      const pos=mesh.geometry.attributes.position;mm.copy(invG).multiply(mesh.matrixWorld);
      if(mesh.isSkinnedMesh&&mesh.name.startsWith("Open_rectangular_ribbon_surface")){
        const si=mesh.geometry.attributes.skinIndex,sw=mesh.geometry.attributes.skinWeight;if(!si||!sw)return;
        for(let v=0;v<pos.count;v++){
          let best=-1,bw=0;
          for(let k=0;k<4;k++){const wv=sw.getComponent(v,k);if(wv>bw){bw=wv;best=si.getComponent(v,k);}}
          const j=boneIndex.get(mesh.skeleton.bones[best]?.name);if(j==null)continue;
          q.fromBufferAttribute(pos,v).applyMatrix4(mm).applyMatrix4(BODY_REST_INV[j]);
          ribbonHalf[j]=Math.max(ribbonHalf[j],Math.abs(q.z));
        }
      } else if(mesh.name.startsWith("握把_木柄")){
        for(let v=0;v<pos.count;v++){
          q.fromBufferAttribute(pos,v).applyMatrix4(mm).applyMatrix4(handleInv);
          handleSpan.lo=Math.min(handleSpan.lo,q.y);handleSpan.hi=Math.max(handleSpan.hi,q.y);handleSpan.r=Math.max(handleSpan.r,Math.hypot(q.x,q.z));
        }
      }
    });
    if(!(handleSpan.hi>handleSpan.lo)){handleSpan.lo=0;handleSpan.hi=1.6;handleSpan.r=.12;}
  }
  const TAS_REST_INV = rig.tassel.names.map((_, i) => frame(TROOT.clone().add(new V3(0, -i * TSEG, 0)), new V3(0, -1, 0), new V3(1, 0, 0)).invert());
  const toHead = (p) => p.clone().applyMatrix4(HEAD_REST_INV);
  const aLocal = toHead(A_REST);
  const bodyPins = [toHead(v3(rig.body.joints[0])), toHead(v3(rig.body.joints[1]))];
  const tasPins = [toHead(TROOT), toHead(TROOT.clone().add(new V3(0, -TSEG, 0)))];
  const w0Local = v3(rig.body.Z[0]).applyMatrix3(new THREE.Matrix3().setFromMatrix4(HEAD_REST_INV));
  // 绳子:原来的编织绳网格是直的、刚性的 —— 藏起来,改画一根沿模拟节点弯曲的管子(用原来的绳子材质)
  const dirR = A_REST.clone().sub(E_REST).normalize(), latR = v3(rig.rope.Z);
  let Lrope = 0, ropeMat = null;
  const ropeObj = gltf.scene.getObjectByName("甩绳_编织绳");
  if (ropeObj) ropeObj.traverse((o) => {
    if (!o.isMesh) return;
    ropeMat ||= o.material;
    const pos = o.geometry.attributes.position, M = invG.clone().multiply(o.matrixWorld), p = new V3();
    for (let i = 0; i < pos.count; i++) Lrope = Math.max(Lrope, p.fromBufferAttribute(pos, i).applyMatrix4(M).sub(E_REST).dot(dirR));
    o.visible = false;
  });
  Lrope = Math.max(Lrope - 0.05, RLEN * 0.6);
  const LHW = RLEN - Lrope;                                   // 下巴端五金件(安全扣 + 转环)长度
  const HW_REST_INV = frame(E_REST.clone().addScaledVector(dirR, Lrope), dirR, latR).invert();
  for (const name of ["甩绳_尾端绳套", "甩绳_尾端环"]) {     // 握把端的绳尾套改挂到握把上
    const o = gltf.scene.getObjectByName(name);
    if (o && bones.handle) bones.handle.attach(o);
  }
  const ropeTube = new THREE.Mesh(new THREE.BufferGeometry(), ropeMat || new THREE.MeshStandardMaterial({ color: 0xc8a050, roughness: 0.6 }));
  ropeTube.frustumCulled = false; ropeTube.castShadow = true;

  // ---------------- 参数
  const P = Object.assign({ U: 0.1, bodyK: 2.2, widthK: 1.8, handleK: 1.5, gripS: 0.8, g: 9.8, NR: 16, sub: 4, iters: 12,
                            dragRope: 1.5, dragHead: 0.35, dragHeadQ: 0.3, dragN: 1.3, dragT: 0.45, dragQ: 1.8,
                            bodyBend: deg(32), ropeBend: deg(45), ropeK: 1, headMax: deg(80), headTurn: 7, flutter: .9, tailWhip: .6, floor: .018, bodyRadius: .11, headRadius: .105, fixedStep: 1 / 180,
                            ribbonG: 1, ribbonInternalDamping: 70, coherentMaterial: true, materialCoupling: 48, materialPasses: 48, geodesicNose: true, noseTurnRate: 4*Math.PI, materialTwistRate: 1080, materialTwistLimit: 25, observedHeadVelocity: 12, observedHeadAccel: 120, headConeInelastic: true, headAngularDamping: 30, headG: 1, guideLift: 0, bodyStiff: 0, friction: 0.3, guideFront: 0, renderSmooth: 0, rollAlign: 0,
                            restSleep: 0, restSpeed: 0.06, maxSpeed: 0, ignoreHoldArm: 0 }, opt);
  group.scale.setScalar(P.U);

  // ---------------- 状态(世界坐标,米)
  const NR = P.NR;
  const mk = (n) => Array.from({ length: n }, () => new V3());
  const S = { inited: false, R: mk(NR + 1), Rp: mk(NR + 1), A: new V3(), Ap: new V3(), C: new V3(), Cp: new V3(),
              B: mk(NB), Bp: mk(NB), T: mk(NT), Tp: mk(NT), nose: new V3(-1, 0, 0), noseY: new V3(0,-1,0), sw: new V3(), swPrev: new V3(),
              hv: new V3(0, 1, 0), up: new V3(0, 0, 1), headM: new M4(), W: mk(NB), Wl: mk(NB), Tl: mk(NB), tans: mk(NB), rollOk: false, phase: 0, speed: 0 };
  const segR = () => (Lrope * P.U * P.ropeK) / NR, segHW = () => LHW * P.U, HC = () => 1.5 * P.U;
  const segB = (j) => SEG * P.U * (j === 0 ? 1 : P.bodyK);
  const segT = () => TSEG * P.U;
  const colliders = [];                                        // 人物身体:{a, b, r} 胶囊(世界坐标),每帧由外面更新
  // Rapier 物理(P.rapier = 已初始化的 RAPIER 模块;没有就用下面原来的 Verlet):绳子 / 龙头 / 龙身用刚体 + 关节,跟真龙牵引时仍走 Verlet
  // 物理规则和 Verlet 一样(阻力、折角上限、龙身内部阻尼、鼻子转向都取上面同名参数),换成刚体求解;HANFU_RAPIER_CFG 覆盖,调参对比用
  const RD = P.rapier ? createRapierDragon(P.rapier, { NR, NB, g: P.g, dt: P.fixedStep, floor: P.floor, ropeRadius: 0.012, friction: P.friction, segHW,
      headLocal: () => ({ A: aLocal.clone().multiplyScalar(P.U), C: aLocal.clone().add(new V3(0, 1.5, 0)).multiplyScalar(P.U),
                          B0: bodyPins[0].clone().multiplyScalar(P.U), B1: bodyPins[1].clone().multiplyScalar(P.U) }),
      // 2026-11-19 用舞龙样本视频训练(拟合)出来的:目标是同一时刻 3D 龙和视频里真龙的形状差(逐帧误差)。第二轮以「女生独舞裁剪版」全段为主、
      // 原三段一起,龙头不低于 0.05 kg(实拍防抖)。三种预热平均:独舞 3.70 → 3.32、三段 3.49 → 3.28(Verlet 4.43、4.28)。
      // 实拍 34 分钟重放:手不动时显示龙头抖动 1.23 → 1.21 mm(不变),手在动时龙身中段 12.4 → 7.5 mm。
      // 龙身单向挂在龙头上(oneWay)、握把端 6 Hz 跟随(滤掉握把方向识别的跳变)、龙身 / 绳子马达抗弯
      mass: { rope: 0.3, head: 0.05, neck: 0.002, body: 0.041 }, oneWay: true, headColRadius: 0.05, bodyColRadius: P.bodyRadius * 0.6, contactHz: 8, iters: 16,
      swivelHz: 6.3, swivelVmax: 8, bodyStiff: 16, ropeStiff: 21, ribbonDamp: 11,
      aero: { rope: [P.dragRope, 0.2], head: [P.dragHead, P.dragHeadQ], headAng: P.headAngularDamping, bodyN: [P.dragN * 2.68, P.dragQ * 2.68], bodyT: [P.dragT * 0.41, 0.3 * 0.41] },
      limit: { rope: P.ropeBend, neck: P.headMax, body: deg(29) }, headTurn: 2, noseTurnRate: P.noseTurnRate || 4 * Math.PI,
      // 实拍模式(propStable)运行中才打开 Verlet 的抗弯 / 静止入睡;Rapier 跟着同一个开关走,刚度用自己的单位(bodyStiff)
      live: () => ({ stiff: P.bodyStiff > 0, restSleep: P.restSleep, restSpeed: P.restSpeed }),
      ...(P.rapierCfg || {}), ...(globalThis.process?.env?.HANFU_RAPIER_CFG ? JSON.parse(process.env.HANFU_RAPIER_CFG) : {}) }) : null;
  const rapierHeadQ = new THREE.Quaternion();
  let rapierUsed = false;

  function headFrame(out) {                                    // 当前龙头矩阵(模型单位):原点 = 龙头原点,Y = A→C,Z = 鼻子
    const y = _ta.subVectors(S.C, S.A).normalize();
    // Transport the material normal with the head axis. Orthogonal projection
    // loses the nose direction when a fast swing turns the new axis through it.
    // Frame construction is read-only; every solver iteration uses the same
    // last committed orientation, rather than accumulating artificial twist.
    const z = perp(P.transportNose===false ? _hz.copy(S.nose) : transport(_hz,S.nose,S.noseY,y), y);
    frameInto(out, _ho.set(0, 0, 0), y, z);                   // 先只要朝向
    const o = _ho.copy(aLocal).applyMatrix4(out).multiplyScalar(P.U);   // 下巴挂点在龙头里的偏移(米)
    out.setPosition(_hp.copy(S.A).sub(o).divideScalar(P.U));
    return out;
  }
  const _hz = new V3(), _ho = new V3(), _hp = new V3(), _pin = new V3();
  function pinPoint(out, local, M) { return out.copy(local).applyMatrix4(M).multiplyScalar(P.U); }   // 龙头局部点 → 世界(米)

  function reset(sw, hv) {
    // Reattachment/source changes start a new physical coordinate history.
    setGuide(null);
    noseTurn.sign=0;
    S.sw.copy(sw); S.swPrev.copy(sw); S.hv.copy(hv);
    const down = new V3(0, -1, 0);
    for (let i = 0; i <= NR; i++) { S.R[i].copy(sw).addScaledVector(down, i * segR()); S.Rp[i].copy(S.R[i]); }
    S.A.copy(S.R[NR]).addScaledVector(down, segHW()); S.Ap.copy(S.A);
    S.C.copy(S.A).addScaledVector(down, HC()); S.Cp.copy(S.C);
    S.nose.set(0, 0, 1); S.noseY.subVectors(S.C,S.A).normalize();
    const M = headFrame(new M4());
    pinPoint(S.B[0], bodyPins[0], M); pinPoint(S.B[1], bodyPins[1], M);
    for (let j = 0; j < NB; j++) {
      if (j > 1) S.B[j].copy(S.B[j - 1]).addScaledVector(down, segB(j - 1));
      if (j > 1 && S.B[j].y < P.floor + P.bodyRadius) {
        const dy = Math.max(0, S.B[j - 1].y - P.floor - P.bodyRadius);
        S.B[j].y = P.floor + P.bodyRadius;
        S.B[j].z = S.B[j - 1].z - Math.sqrt(Math.max(0, segB(j-1) ** 2 - dy ** 2));
      }
      S.Bp[j].copy(S.B[j]);
    }
    pinPoint(S.T[0], tasPins[0], M); pinPoint(S.T[1], tasPins[1], M);
    for (let i = 2; i < NT; i++) S.T[i].copy(S.T[i - 1]).addScaledVector(down, segT());
    for (let i = 0; i < NT; i++) S.Tp[i].copy(S.T[i]);
    S.rollOk = false; viewOriented=false; S.speed = 0; _prevA.copy(S.A); S.inited = true;
  }

  // ---------------- 约束工具
  function dist(a, b, L, wa, wb, stretch = 0) {                // 两点距离约束;wa / wb 逆质量
    const d = _d.subVectors(b, a), l = d.length();
    if (l < 1e-9) return;
    let target = L;
    if (stretch > 0 && l > L) target = Math.min(l, L * (1 + stretch));
    const k = (l - target) / (l * (wa + wb));
    a.addScaledVector(d, wa * k); b.addScaledVector(d, -wb * k);
  }
  const _d = new V3(), _v = new V3(), _t = new V3(), _n = new V3(), _c = new V3(), _e = new V3();
  function bendLimit(p0, p1, p2, l0, l1, maxBend, w0, w2) {   // p1 处折角不超过 maxBend:p0 与 p2 的距离不小于对应长度
    const min = Math.sqrt(l0 * l0 + l1 * l1 + 2 * l0 * l1 * Math.cos(maxBend));
    const d = _d.subVectors(p2, p0), l = d.length();
    if (l >= min || l < 1e-9) return;
    const k = (l - min) / (l * (w0 + w2));
    p0.addScaledVector(d, w0 * k); p2.addScaledVector(d, -w2 * k);
  }
  const contact = new V3(), contactOriginal = new V3(), contactAB = new V3(), contactD = new V3(), contactCenter = new V3();
  const capsuleCache=[];
  let fastContact=false;
  function prepareCapsules(){
    for(let i=0;i<colliders.length;i++){
      const c=colliders[i],q=capsuleCache[i]||(capsuleCache[i]={ab:new V3()});
      const a=c.a,b=c.b;
      q.ab.subVectors(b,a);q.den=Math.max(q.ab.lengthSq(),1e-9);
      q.r=Math.max(c.r,c.r2??c.r,0);
      q.loX=Math.min(a.x,b.x);q.hiX=Math.max(a.x,b.x);
      q.loY=Math.min(a.y,b.y);q.hiY=Math.max(a.y,b.y);
      q.loZ=Math.min(a.z,b.z);q.hiZ=Math.max(a.z,b.z);
    }
    // 分组粗筛:相邻的同部位胶囊(裙子 17 段、每条手臂 4 段……)合成一个包围盒,点在组盒外就整组跳过
    capsuleGroups.length=0;
    for(let i=0;i<colliders.length;i++){
      const c=colliders[i],q=capsuleCache[i],key=c.arm?"arm"+c.side:c.part||i;
      let g=capsuleGroups[capsuleGroups.length-1];
      if(!g||g.key!==key){g={key,start:i,end:i,r:0,loX:Infinity,loY:Infinity,loZ:Infinity,hiX:-Infinity,hiY:-Infinity,hiZ:-Infinity,arm:!!c.arm,side:c.side};capsuleGroups.push(g);}
      g.end=i+1;g.r=Math.max(g.r,q.r);
      g.loX=Math.min(g.loX,q.loX);g.loY=Math.min(g.loY,q.loY);g.loZ=Math.min(g.loZ,q.loZ);
      g.hiX=Math.max(g.hiX,q.hiX);g.hiY=Math.max(g.hiY,q.hiY);g.hiZ=Math.max(g.hiZ,q.hiZ);
    }
  }
  const capsuleGroups=[];
  const contactWork={rejected:0,precise:0,headFramesSaved:0};
  let countWork=false;
  // Live diagnostic switch only; do not move or tune any model here.
  const sourceMm=new Float64Array(8);
  let traceRigidProbe=false;
  S.contactWork=contactWork;
  let collideK = 1;                                           // 推出去的比例:迭代中途只推一部分(软),最后一遍推到位
  let skipArm = null;                                         // "L" / "R":这一侧手臂的胶囊不挡(握把在手心里、绳子起点紧贴着拳头)
  function collide(p, pad = .01, previous = null) {
    const original = contactOriginal.copy(p);
    const reportSource=P.contactSource&&(traceRigidProbe||p===S.A);
    if(fastContact&&capsuleGroups.length){
      for(const g of capsuleGroups){
        if(skipArm&&g.arm&&g.side===skipArm)continue;
        const rr=g.r+pad+1e-12;
        if(p.x<g.loX-rr||p.x>g.hiX+rr||p.y<g.loY-rr||p.y>g.hiY+rr||p.z<g.loZ-rr||p.z>g.hiZ+rr){if(countWork)contactWork.rejected+=g.end-g.start;continue;}
        for(let i=g.start;i<g.end;i++)collideCapsule(p,pad,i,reportSource);
      }
    } else for (let i=0;i<colliders.length;i++) {
      const c=colliders[i];
      if(skipArm&&c.arm&&c.side===skipArm)continue;
      collideCapsule(p,pad,i,reportSource);
    }
    finishContact(p,pad,previous,original,reportSource);
  }
  function collideCapsule(p,pad,i,reportSource){
    {
      const c=colliders[i],q=fastContact?capsuleCache[i]:null;
      if(q){
        // Conservative component bounds expanded by the largest tapered radius.
        // Recheck against the *current* node after each earlier collision moved it.
        const rr=q.r+pad+1e-12;
        if(p.x<q.loX-rr||p.x>q.hiX+rr||p.y<q.loY-rr||p.y>q.hiY+rr||p.z<q.loZ-rr||p.z>q.hiZ+rr){
          if(countWork)contactWork.rejected++;
          return;
        }
      }
      if(countWork)contactWork.precise++;
      const ab=q?q.ab:contactAB.subVectors(c.b,c.a);
      const den=q?q.den:Math.max(ab.lengthSq(),1e-9);
      const t = THREE.MathUtils.clamp(contactD.subVectors(p,c.a).dot(ab) / den,0,1);
      const r = c.r + (c.r2 != null ? (c.r2-c.r)*t : 0) + pad;
      const center = contactCenter.copy(c.a).addScaledVector(ab,t), d = contactD.subVectors(p,center), l=d.length();
      if(l < r) {
        if(l < 1e-7) d.set(0,0,1); else d.divideScalar(l);
        const correction=(r-l)*collideK;
        if(reportSource&&i<7)sourceMm[i]+=correction*1000;
        p.addScaledVector(d,correction);
      }
    }
  }
  function finishContact(p,pad,previous,original,reportSource){
    const floorY=P.floor+pad;
    if(reportSource&&p.y<floorY)sourceMm[7]+=(floorY-p.y)*1000;
    p.y = Math.max(p.y, floorY);
    // Projection must not add an artificial launch velocity to the Verlet state.
    // 贴着身体滑时带一点摩擦(沿表面的速度减掉 30%),不会贴着身体抖着弹开
    if(previous) { previous.add(contact.subVectors(p,original)); if (contact.lengthSq() > 1e-12) previous.lerp(p, P.friction * collideK); }
  }

  const separateSegments=createSegmentSeparator(V3, THREE.MathUtils.clamp);

  // Per-instance scratch storage: no per-contact garbage in the 180 Hz solver.
  const headLocals=[new V3(),bodyPins[0],bodyPins[1]], headPoint=new V3(), headBefore=new V3(), headNormal=new V3(), headVelocity=new V3();
  const headMarkers=[S.A,S.C,S.Ap,S.Cp], headPairs=[[S.A,S.Ap],[S.C,S.Cp]];
  function collideHead() {
    const traceA=P.trace?S.A.clone():null;
    // A/C are attachment markers, not the visible head centre. Protect the head origin
    // and the two pinned neck sections as one rigid body, then re-pin the ribbon.
    let poseCurrent=false;
    for(let pass=0;pass<3;pass++) {
      for(const local of headLocals) {
        if(!fastContact||!poseCurrent){headFrame(S.headM);poseCurrent=true;}
        else if(countWork)contactWork.headFramesSaved++;
        const p=pinPoint(headPoint,local,S.headM), before=headBefore.copy(p);
        traceRigidProbe=!!P.contactSource;
        collide(p,local===bodyPins[0]||local===bodyPins[1]?P.bodyRadius:P.headRadius);
        traceRigidProbe=false;
        const correction=p.sub(before);
        if(correction.x!==0||correction.y!==0||correction.z!==0)poseCurrent=false;
        for(const x of headMarkers)x.add(correction);
        // A contact projection alone preserves inward Verlet velocity. Once the
        // head clears the collider, that stored velocity launches it through the
        // scene. Resolve the normal impulse as well (inelastic contact), while
        // retaining tangential motion and velocity already leaving the surface.
        if(correction.lengthSq()>1e-12) {
          const normal=headNormal.copy(correction).normalize();
          for(const [p,previous] of headPairs) {
            const inward=headVelocity.copy(p).sub(previous).dot(normal);
            if(inward<0) previous.addScaledVector(normal,inward);
          }
        }
      }
    }
    if(!fastContact||!poseCurrent)headFrame(S.headM);
    else if(countWork)contactWork.headFramesSaved++;
    pinPoint(S.B[0],bodyPins[0],S.headM);pinPoint(S.B[1],bodyPins[1],S.headM);
    if(traceA) S.trace.push(["collision",...S.A.clone().sub(traceA).toArray()]);
  }
  const selfBefore = mk(NB), selfDelta = new V3(), segmentMidpoint = new V3(), segmentBefore = new V3();
  function collisionPass() {
    // ignoreHoldArm = n:龙头 + 靠近龙头的 n 节龙身不和握龙那只手 / 前臂 / 上臂碰撞(握着的道具和手互相挤会来回顶、抖)
    const holdSkip=P.ignoreHoldArm>0?S.holdSide:null;
    skipArm=holdSkip;collideHead();skipArm=null;
    // Conservative ribbon envelope: its surface, not just its zero-width centreline.
    for(let j=2;j<NB;j++){skipArm=j<2+P.ignoreHoldArm?holdSkip:null;collide(S.B[j],P.bodyRadius,S.Bp[j]);}
    skipArm=null;
    for(let i=2;i<=NR;i++){skipArm=i<4?S.holdSide:null;collide(S.R[i],.009,S.Rp[i]);}
    skipArm=holdSkip;
    collide(S.A,P.headRadius,S.Ap);collide(S.C,P.headRadius,S.Cp);skipArm=null;
    // facePhys(第六轮):脸前障碍 —— 从镜头看落在福珑儿头部圆(+ 龙头半径 × hk + pad)里、又在头部中心平面前面的龙头点,
    // 沿画面平面推到圆边(上一位置同步平移,不产生弹射速度):龙头碰到就沿边滑开、绕过脸,不会从脸前直接穿过去。
    // 圆的半径从头后(z < 中心 - r)的 0 平滑长到头部中心平面的全尺寸:龙从头后面经过时不推(被头挡住,看不到)
    if (P.facePhys) {
      const hc = colliders.find((c) => c.part === "head");
      if (hc) {
        const cx = (hc.a.x + hc.b.x) / 2, cy = (hc.a.y + hc.b.y) / 2, cz = (hc.a.z + hc.b.z) / 2, r = hc.r + hc.a.distanceTo(hc.b) / 2;
        const R = r + P.headRadius * P.facePhys.hk + P.facePhys.pad;
        for (const [p, prev] of headPairs) {
          const Rz = R * sst(cz - r, cz, p.z); if (Rz <= 0) continue;
          const dx = p.x - cx, dy = p.y - cy, d = Math.hypot(dx, dy); if (d >= Rz) continue;
          let ux, uy;
          if (d > 1e-6) { ux = dx / d; uy = dy / d; } else { const qx = prev.x - cx, qy = prev.y - cy, q = Math.hypot(qx, qy) || 1; ux = qx / q; uy = qy / q; }
          const k = Rz - d; p.x += ux * k; p.y += uy * k; prev.x += ux * k; prev.y += uy * k;
        }
      }
    }
    // Segment sampling prevents a link cutting through a narrow arm between nodes.
    for(let j=2;j<NB-1;j++) {
      const midpoint=segmentMidpoint.copy(S.B[j]).lerp(S.B[j+1],.5), before=segmentBefore.copy(midpoint);collide(midpoint,P.bodyRadius);
      const correction=midpoint.sub(before);
      S.B[j].add(correction);S.B[j+1].add(correction);S.Bp[j].add(correction);S.Bp[j+1].add(correction);
    }
    // Self-contact is a position repair, not an extra impulse.
    for(let j=2;j<NB;j++)selfBefore[j].copy(S.B[j]);
    // Continuous centreline separation (skip neighbouring links of the same strip).
    for(let j=1;j<NB-1;j++) for(let k=j+4;k<NB-1;k++)
      separateSegments(S.B[j],S.B[j+1],S.B[k],S.B[k+1],.045,j===1?0:1,1,1,1);
    for(let j=3;j<NB-1;j++) {
      // Keep the tail outside the physical head volume and outside the rope.
      separateSegments(S.B[j],S.B[j+1],S.A,S.C,P.headRadius+.025,1,1,0,0);
      for(let i=1;i<NR;i++)separateSegments(S.B[j],S.B[j+1],S.R[i],S.R[i+1],.028,1,1,0,0);
    }
    for(let j=2;j<NB;j++)S.Bp[j].add(selfDelta.subVectors(S.B[j],selfBefore[j]));
    // Self-contact projections can shift points back toward a surface: finish with the avatar/floor barrier.
    for(let j=2;j<NB;j++){skipArm=j<2+P.ignoreHoldArm?holdSkip:null;collide(S.B[j],P.bodyRadius,S.Bp[j]);}
    skipArm=null;
  }
  function integrate(x, xp, h, g, lin, quad, dir = null, lin2 = null, quad2 = null) {
    _v.subVectors(x, xp);                                    // 这一步的位移(= 速度 × h)
    if (dir) {                                               // 绸带:顺着身体方向阻力小,横向阻力大(平方阻力:慢时垂下,快时飘出去)
      const vt = _v.dot(dir);
      _t.copy(dir).multiplyScalar(vt); _n.subVectors(_v, _t);
      const vn = _n.length() / h;
      _n.multiplyScalar(Math.exp(-lin * h) / (1 + quad * vn * h));
      _t.multiplyScalar(Math.exp(-lin2 * h) / (1 + quad2 * Math.abs(vt) / h * h));
      _v.addVectors(_n, _t);
    } else {
      const sp = _v.length() / h;
      _v.multiplyScalar(Math.exp(-lin * h) / (1 + quad * sp * h));
    }
    if (P.maxSpeed > 0) _v.clampLength(0, P.maxSpeed * h);         // 最大速度:突然的大冲量不会把节点甩飞
    xp.copy(x);
    x.add(_v); x.y -= g * h * h;
  }

  const phaseA=new V3(),phaseSum=new Float64Array(12);
  function noteStage(i) {
    phaseSum[i]+=S.A.x-phaseA.x;
    phaseSum[i+1]+=S.A.y-phaseA.y;
    phaseSum[i+2]+=S.A.z-phaseA.z;
    phaseA.copy(S.A);
  }
  let coneOnWeak=false;
  const coneOld=new V3();
  function step(h, swFrom, swTo, k0, k1) {
    const evidence=S.physicsEvidence;
    if(evidence)phaseA.copy(S.A);
    let traceA=P.trace?S.A.clone():null;
    // 握把端:转环在子步里从上一帧插值到这一帧
    const g = P.g;
    followObservedVelocity(h);
    for (let i = 1; i <= NR; i++) integrate(S.R[i], S.Rp[i], h, g, P.dragRope, 0.2);
    // 跟着画面里真龙走的节点:真龙是被棍子甩起来、被空气托着的,这里没有那根棍子,就把它的重力抵掉一部分,不然一直往地上坠
    const lift = (i) => (guideK && guideT[i] ? 1 - P.guideLift : 1);
    const gh = g * P.headG * lift(0);
    integrate(S.A, S.Ap, h, gh, P.dragHead, P.dragHeadQ);
    integrate(S.C, S.Cp, h, gh * 0.6, P.dragHead, P.dragHeadQ);
    for (let j = 2; j < NB; j++) {
      _t.subVectors(S.B[Math.min(j + 1, NB - 1)], S.B[j - 1]).normalize();
      integrate(S.B[j], S.Bp[j], h, g * P.ribbonG * lift(j - 1), P.dragN, P.dragQ, _t, P.dragT, 0.3);
    }
    for (let i = 2; i < NT; i++) integrate(S.T[i], S.Tp[i], h, g, 6, 1);
    S.R[0].lerpVectors(swFrom, swTo, k1); S.Rp[0].lerpVectors(swFrom, swTo, k0);
    if(traceA) S.trace.push(["integrate",...S.A.clone().sub(traceA).toArray()]);
    if(evidence)noteStage(0);
    const sr = segR(), shw = segHW(), hc = HC();
    for (let it = 0; it < P.iters; it++) {
      if(traceA) traceA.copy(S.A);
      // 绳子:转环固定;龙头比绳子重得多
      for (let i = 0; i < NR; i++) dist(S.R[i], S.R[i + 1], sr, i === 0 ? 0 : 1, 1, 0.03);
      dist(S.R[NR], S.A, shw, 1, 0.25);
      for (let i = 1; i < NR; i++) bendLimit(S.R[i - 1], S.R[i], S.R[i + 1], sr, sr, P.ropeBend, i === 1 ? 0 : 1, 1);
      dist(S.A, S.C, hc, 0.5, 1);
      // 龙头翻不过绳子:头顶方向与绳子方向夹角不超过 headMax
      _d.subVectors(S.A, S.R[NR]).normalize(); _v.subVectors(S.C, S.A).normalize();
      const ang = _d.angleTo(_v);
      if (ang > P.headMax) {
        if(evidence)S.physicsEvidence.coneOver=Math.max(S.physicsEvidence.coneOver,ang-P.headMax);
        _n.crossVectors(_d, _v); if (_n.lengthSq() < 1e-10) _n.set(1, 0, 0); _n.normalize();
        _v.copy(_d).applyAxisAngle(_n, P.headMax);
        // A hinge limit is inelastic: its position correction is not a new
        // angular impulse. Preserve the legacy weak-guide repair when the
        // inelastic mode is explicitly disabled for A/B replay.
        const preserve=P.headConeInelastic?1:P.stabilizeHeadCone&&(!guideK||coneOnWeak)
          ? sst(deg(12),deg(39),ang-P.headMax) : 0;
        if(preserve)coneOld.copy(S.C);
        S.C.copy(S.A).addScaledVector(_v, hc);
        if(preserve) {
          const correction=_v.subVectors(S.C,coneOld);
          S.Cp.addScaledVector(correction,preserve);
          if(P.headConeInelastic&&correction.lengthSq()>1e-16){
            correction.normalize();
            const outward=_n.subVectors(S.C,S.Cp).sub(_d.subVectors(S.A,S.Ap)).dot(correction);
            if(outward<0)S.Cp.addScaledVector(correction,outward);
          }
          if(evidence){S.coneRepairs++;S.physicsEvidence.coneApplied++;}
        }
      }
      if(traceA) S.trace.push(["constraints",...S.A.clone().sub(traceA).toArray()]);
      // 龙身:前两节钉在龙头上,其余逐节约束
      const M = headFrame(S.headM);
      pinPoint(S.B[0], bodyPins[0], M); pinPoint(S.B[1], bodyPins[1], M);
      for (let j = 1; j < NB - 1; j++) dist(S.B[j], S.B[j + 1], segB(j), j === 1 ? 0 : 1, 1, 0.02);
      for (let j = 1; j < NB - 1; j++) bendLimit(S.B[j - 1], S.B[j], S.B[j + 1], segB(j - 1), segB(j), P.bodyBend, j === 1 ? 0 : 1, 1);
      // 抗弯(bodyStiff,0 = 关):每一节往前后两节的中点靠一点 —— 相邻几节一正一反的急折(手风琴)被抹平,大的弧线不受影响。
      // 真绸带也是这样:可以绕大圈,不会自己折成锯齿。上面的 bendLimit 只限制单个折角(32°),一正一反连着折它管不了
      if (P.bodyStiff > 0) for (let j = 2; j < NB - 1; j++) S.B[j].addScaledVector(_c.addVectors(S.B[j - 1], S.B[j + 1]).multiplyScalar(0.5).sub(S.B[j]), P.bodyStiff);
      pinPoint(S.T[0], tasPins[0], M); pinPoint(S.T[1], tasPins[1], M);
      for (let i = 1; i < NT - 1; i++) dist(S.T[i], S.T[i + 1], segT(), i === 1 ? 0 : 1, 1);
      if(evidence)noteStage(3);
      if (it % 2 === 1 || it === P.iters-1) {
        collideK = it === P.iters - 1 ? 1 : 0.5; collisionPass(); collideK = 1;
        if(evidence)noteStage(6);
      }
      if (it === 2 || it === P.iters - 4) {
        pullToGuide();  // 在下一轮约束、碰撞前仅修正检测要求的位置
        if(evidence)noteStage(9);
      }
    }
    dampHeadRelativeVelocity(h);
    dampRibbonVelocity(h);
    if (P.radialTension) settleRopeVelocity(sr * NR + shw);
  }

  // Rapier 走完以后:龙身前两节钉回龙头、流苏照原来的 Verlet(很轻,不值得进刚体世界)
  function rapierTail(h, n) {
    const M = headFrame(S.headM);
    pinPoint(S.B[0], bodyPins[0], M); pinPoint(S.B[1], bodyPins[1], M);
    for (let s = 0; s < n; s++) {
      for (let i = 2; i < NT; i++) integrate(S.T[i], S.Tp[i], h, P.g, 6, 1);
      pinPoint(S.T[0], tasPins[0], M); pinPoint(S.T[1], tasPins[1], M);
      for (let it = 0; it < 4; it++) for (let i = 1; i < NT - 1; i++) dist(S.T[i], S.T[i + 1], segT(), i === 1 ? 0 : 1, 1);
    }
  }
  const headRelativeVelocity=new V3(),headAxis=new V3(),headTranslation=new V3();
  function dampHeadRelativeVelocity(h){
    const rate=P.headAngularDamping||0;if(rate<=0)return;
    headTranslation.subVectors(S.A,S.Ap);
    headRelativeVelocity.subVectors(S.C,S.Cp).sub(headTranslation);
    headAxis.subVectors(S.C,S.A).normalize();
    // Dissipate only transverse relative velocity. Translation and observed
    // head position remain untouched; no cap on whole-prop swing speed.
    headRelativeVelocity.addScaledVector(headAxis,-headRelativeVelocity.dot(headAxis));
    S.Cp.addScaledVector(headRelativeVelocity,1-Math.exp(-rate*h));
  }

  const ribbonVelocity = mk(NB), ribbonMean = new V3();
  // Local viscous damping removes alternating link velocity, while preserving
  // uniform translation and the linear velocity field of a broad turning arc.
  // Position observations and the head/tether solver are not altered.
  function dampRibbonVelocity(h){
    const rate=P.ribbonInternalDamping||0;if(rate<=0)return;
    const k=1-Math.exp(-rate*h);
    for(let j=0;j<NB;j++)ribbonVelocity[j].subVectors(S.B[j],S.Bp[j]);
    // Pinned neck histories are not integrated; use the first free velocity as
    // a boundary, not an uninitialised/artificial neck velocity.
    ribbonVelocity[1].copy(ribbonVelocity[2]);
    for(let j=2;j<NB-1;j++){
      ribbonMean.addVectors(ribbonVelocity[j-1],ribbonVelocity[j+1]).multiplyScalar(.5).sub(ribbonVelocity[j]);
      S.Bp[j].addScaledVector(ribbonMean,-k);
    }
    // Free end: one-sided continuation, not a fixed/zero-velocity tail.
    ribbonMean.copy(ribbonVelocity[NB-2]).sub(ribbonVelocity[NB-1]);
    S.Bp[NB-1].addScaledVector(ribbonMean,-k*.5);
  }
  // 静止入睡(restSleep = 每秒额外阻尼,0 = 关):握把几乎不动时(移动速度低于 restSpeed 米/秒),
  // 逐渐把所有节点的速度吃掉 —— 人站着不动时龙会在一两秒内完全停下,不会一直轻轻晃;握把一动立刻恢复正常物理
  const restPrev = new V3(); let restOk = false, restStill = 0;
  function restDamp(dt) {
    if (!(P.restSleep > 0)) { restOk = false; return; }
    const sp = restOk ? _swTo.distanceTo(restPrev) / Math.max(dt, 1e-3) : 1e9; restPrev.copy(_swTo); restOk = true;
    const target = sp < P.restSpeed ? 1 : sp < 2 * P.restSpeed ? (2 * P.restSpeed - sp) / P.restSpeed : 0;
    restStill += (target - restStill) * (1 - Math.exp(-dt / (target > restStill ? 0.35 : 0.05)));   // 慢慢入睡,一动马上醒
    if (restStill < 1e-3) return;
    const k = 1 - Math.exp(-P.restSleep * restStill * dt);
    const kill = (x, xp) => xp.lerp(x, k);
    for (let i = 1; i <= NR; i++) kill(S.R[i], S.Rp[i]);
    kill(S.A, S.Ap); kill(S.C, S.Cp);
    for (let j = 2; j < NB; j++) kill(S.B[j], S.Bp[j]);
    for (let i = 2; i < NT; i++) kill(S.T[i], S.Tp[i]);
  }
  const tensionAxis = new V3();
  function settleRopeVelocity(reach) {
    dampTautHeadVelocity(S.R[0], S.Rp[0], S.A, S.Ap, S.Cp, reach, P.radialTension, tensionAxis);
  }

  // ---------------- 龙的动作捕捉(画面里识别到的真实龙身曲线)
  // guide = { project(p) → [u, v](世界米 → 画面 0–1),scale: [du/dX, dv/dY](画面每米),curve, aspect, k(每子步拉多少)}
  // 每帧算一次:龙头挂点 A + 龙身各节投影到画面,按顺序对到曲线上最近的点,得到每个节点在世界里的目标(只改左右、上下,前后深度交给物理)
  const guideT = [], guideNodes = [], guidePreviousNodes = [], guidePrev = [], guideW = [];
  const tailMark = [];                                       // 这一帧哪些节的目标是延伸出来的(猜的)
  const det = S.det = { src: null, time: null, age: 0, gap: 0, cur: [], vel: [], ab: [] };   // 最近一次识别:各节的目标、目标的移动速度(预判用)
  let guideK = 0, demoHeadGain=1,guideDepthTrust=1;
  let actuatorActive=false,headEnvelopePad=null,actuatorWeight=0;
  function setGuide(g) {
    guideK = 0; guideDepthTrust=g?.depthTrust??1; actuatorActive=false; guideT.length = 0; guideNodes.length = 0; guidePreviousNodes.length = 0; guideW.length = 0;
    if (!g || (!g.headOnly&&(!g.curve || g.curve.length < 3))) { guidePrev.length = 0; det.src = null; det.time = null; det.age = 0; det.gap = 0; det.cur.length = 0; det.vel.length = 0; det.ab.length = 0; S.headTarget = null; return 0; }
    const newDet = g !== det.src;                             // 同一次识别结果会连用好几帧;换了对象 = 来了新的一次
    if (newDet) {
      // Observation timestamps, not the count of repeated display frames.
      // A 30Hz source in a 60Hz renderer has one repeat, but a 33ms gap.
      const stamp = Number.isFinite(g.time) ? g.time : null;
      const gap = stamp != null && det.time != null ? stamp - det.time
        : det.src ? det.age + (S.lastDt || 1 / 60) : 0;
      det.gap = Number.isFinite(gap) && gap > 0 ? gap : 0;
      det.time = stamp; det.age = 0; det.src = g;
    } else det.age += S.lastDt || 1 / 60;
    // curveSmooth(遍数,可选):先把识别出来的龙身线抹平再用。甩起来的龙在画面里是一片很宽的模糊红色,按段取中心点会左右跳,
    // 实测 24 个点里中位数有 7 处急弯、整条线累计转 459°;3D 龙身照着它走就折出一身锯齿。两端不动,中间每个点和前后两点做 1:2:1 平均
    let curve = g.curve||[];
    for (let pass = 0; pass < (g.curveSmooth | 0); pass++) curve = curve.map((p, k) => (k === 0 || k === curve.length - 1 ? p : [(curve[k - 1][0] + 2 * p[0] + curve[k + 1][0]) / 4, (curve[k - 1][1] + 2 * p[1] + curve[k + 1][1]) / 4]));
    guideNodes.push(S.A); guidePreviousNodes.push(S.Ap); for (let j = 2; j < NB; j++) { guideNodes.push(S.B[j]); guidePreviousNodes.push(S.Bp[j]); }
    const pts = guideNodes.map((p) => g.project(p));
    let targets, worldTargets = false;
    if(g.headOnly){
      targets=new Array(guideNodes.length).fill(null);
      targets[0]=g.headOnly;
    } else if (g.arc) {
      // 沿龙身配对:龙头对曲线起点(靠手的一端),往后按长度对到曲线上。
      // arc = "metric"(现在用的):按实际长度 —— 离龙头 s 米的那一节,对到曲线上离起点 s 米的位置;曲线不够长时,超出的龙身不拉,交给物理垂着 / 拖着。
      // arc = true(以前):按比例 —— 整条龙身压到整条曲线上。认到的曲线很短(只认到一小块红色、真龙被挡住或拍糊了一截)时,
      //   两米长的龙身被硬塞进那一小段,折成手风琴、还悬在半空(实测首尾跨度只有身长的三成多)
      const m2i = Math.abs(g.scale[1]) || 1;                 // 画面高 / 米
      const cl = [0]; for (let i = 1; i < curve.length; i++) cl.push(cl[i - 1] + Math.hypot((curve[i][0] - curve[i - 1][0]) * g.aspect, curve[i][1] - curve[i - 1][1]));
      const tot = cl[cl.length - 1], arc = [0]; let acc = segB(0) * 0.5;
      for (let j = 2; j < NB; j++) { acc += segB(j - 1); arc.push(acc); }
      let ci = 1;
      if (g.unproject && g.arc === "metric") {
        // unproject(可选):画面点 → 人物世界(core 给的分段映射:手以上横竖等比、手以下压到地面)。先把整条曲线换到世界里,再按世界里的长度分给各节
        const W = curve.map((q) => g.unproject(q[0], q[1])), cw = [0];
        for (let i = 1; i < W.length; i++) cw.push(cw[i - 1] + Math.hypot(W[i][0] - W[i - 1][0], W[i][1] - W[i - 1][1]));
        const totW0 = cw[cw.length - 1]; worldTargets = true;
        // holdOut(0–1,检验用):只用曲线前面这一部分牵引,后面的留作答案(看没识别到的后半截被摆得对不对;帧日志 gg 字段)
        const totW = g.holdOut ? totW0 * (1 - g.holdOut) : totW0;
        S.guideGeo = { W, cw, cut: totW, arc };
        // fade(米,可选):识别曲线末端这一段里的节点拉得越来越轻(曲线时长时短,末端几节不会一会儿被拉、一会儿被放)
        if (g.fade) for (const a of arc) guideW.push(Math.min(1, Math.max(0, (totW - a) / g.fade)));
        const at = (a) => { let k = 1; while (k < cw.length - 1 && cw[k] < a) k++;
          const f = (a - cw[k - 1]) / Math.max(cw[k] - cw[k - 1], 1e-9), p0 = W[k - 1], p1 = W[k]; return [p0[0] + (p1[0] - p0[0]) * f, p0[1] + (p1[1] - p0[1]) * f]; };
        targets = arc.map((a) => { if (a > totW) return null; while (ci < cw.length - 1 && cw[ci] < a) ci++;
          const f = (a - cw[ci - 1]) / Math.max(cw[ci] - cw[ci - 1], 1e-9), p0 = W[ci - 1], p1 = W[ci];
          return [p0[0] + (p1[0] - p0[0]) * f, p0[1] + (p1[1] - p0[1]) * f]; });
        // tail = "line"(可选):识别曲线末端以后的节,沿末端 tailBase 米的方向直线延伸,给弱目标(拉力 × tailW);
        // 碰到地面:tailFloorMode = "clamp" 贴着地面继续铺,否则停(后面交给物理)。tailMax(米):最多延伸这么长
        tailMark.length = 0;
        if (g.tail === 'line' && totW > 0.1) {
          const E = at(totW), E0 = at(Math.max(0, totW - (g.tailBase ?? 0.12)));
          const dx = E[0] - E0[0], dy = E[1] - E0[1], dl = Math.hypot(dx, dy) || 1;
          const yMin = (P.floor ?? 0.018) + P.bodyRadius + (g.tailFloor ?? 0), eMax = g.tailMax ?? 9;
          for (let i = 0; i < arc.length; i++) {
            const a = arc[i]; if (a <= totW || targets[i]) continue;
            const e = a - totW; const q = [E[0] + dx / dl * e, E[1] + dy / dl * e];
            if (g.tailFloorMode === 'clamp' && q[1] < yMin) q[1] = yMin;
            if (q[1] < yMin || e > eMax) break;
            targets[i] = q; guideW[i] = g.tailW ?? 0.3; tailMark[i] = true;
          }
        }
        // faceClear(米,0 = 关):牵引目标不进脸 —— 从镜头看落在头部圆里的龙身目标,沿径向推到头部外缘(+ 半个龙身粗 + faceClear)。
        // 福珑儿头大,真人从身前甩过的彩绸按比例换过来,常横在她脸上;推开后龙身绕着头走
        if (P.faceClear > 0) {
          const hc = colliders.find((c) => c.part === "head");
          if (hc) {
            const cx = (hc.a.x + hc.b.x) / 2, cy = (hc.a.y + hc.b.y) / 2, R = hc.r + hc.a.distanceTo(hc.b) / 2 + P.bodyRadius * 0.5 + P.faceClear;
            for (let i = 1; i < targets.length; i++) {
              const q = targets[i]; if (!q) continue;
              const dx = q[0] - cx, dy = q[1] - cy, d = Math.hypot(dx, dy);
              if (d < R) { const ux = d > 1e-6 ? dx / d : 0, uy = d > 1e-6 ? dy / d : 1; targets[i] = [cx + ux * R, cy + uy * R]; }
            }
          }
        }
      } else
      targets = arc.map((a) => { const sv = g.arc === "metric" ? a * m2i : (a / acc) * tot; if (sv > tot) return null; while (ci < cl.length - 1 && cl[ci] < sv) ci++;
        const f = (sv - cl[ci - 1]) / Math.max(cl[ci] - cl[ci - 1], 1e-9), p0 = curve[ci - 1], p1 = curve[ci];
        return [p0[0] + (p1[0] - p0[0]) * f, p0[1] + (p1[1] - p0[1]) * f]; });
    } else ({ targets } = matchCurve(pts, curve, g.aspect, g.maxD ?? 0.2));
    if(targets.length&&(g.partialHead||g.suppressHead||g.fastHead)){const h0=g.partialHead||(g.suppressHead?null:g.fastHead);targets[0]=h0&&worldTargets?g.unproject(h0[0],h0[1]):h0;}
    // faceHead(第六轮):龙头牵引目标也不进脸 —— 从镜头看落在头部圆里,推到头外缘 + hk 倍龙头半径 + pad
    { const FH = P.faceHead, hc = FH && worldTargets && targets[0] ? colliders.find((c) => c.part === "head") : null;
      if (hc) {
        const cx = (hc.a.x + hc.b.x) / 2, cy = (hc.a.y + hc.b.y) / 2, R0 = hc.r + hc.a.distanceTo(hc.b) / 2 + P.headRadius * (FH.hk ?? 1) + (FH.pad ?? 0.02), q = targets[0];
        const dx = q[0] - cx, dy = q[1] - cy, d = Math.hypot(dx, dy);
        if (d < R0) { const ux = d > 1e-6 ? dx / d : 0, uy = d > 1e-6 ? dy / d : 1; targets[0] = [cx + ux * R0, cy + uy * R0]; }
      } }
    let n = 0;
    targets.forEach((t, i) => {
      if (!t) {
        const f = det.ab[i];
        if (g.ab && g.abHold && f) {   // abHold(秒,可选):这一节刚出了识别曲线,按滤波器的速度预测再顶一会儿,拉力随时间减到 0
          if (newDet) f.lost = (f.lost || 0) + det.gap;
          const age = det.age + (f.lost || 0);
          if (age < g.abHold) {
            const L = Math.min(age, g.abLead ?? 0.08); guideW[i] = 0.5 * (1 - age / g.abHold);
            guideT.push(new V3(f.x + f.vx * L, f.y + f.vy * L, 0)); n++; return;
          }
        }
        guideT.push(null); if (newDet) { det.cur[i] = null; det.vel[i] = null; det.ab[i] = null; } return;
      }
      const p = guideNodes[i], q = pts[i];
      const tg = worldTargets ? new V3(t[0], t[1], 0) : new V3(p.x + (t[0] - q[0]) / g.scale[0], p.y + (t[1] - q[1]) / g.scale[1], 0);
      // lead(0–1,可选):预判。识别结果总是“过去的”(两次识别之间隔几十毫秒,目标又做了平滑),真龙甩得快时 3D 龙慢半拍。
      // 用前后两次识别算出每一节目标的移动速度,按“这次识别过去了多久 + 平滑带来的滞后(lag)”往前推,最多推 maxLead 秒
      if (newDet) {
        const pv = det.cur[i]; let v = null;
        if (pv && det.gap > 1e-4 && det.gap < 0.4) { v = { x: (tg.x - pv.x) / det.gap, y: (tg.y - pv.y) / det.gap }; const sp = Math.hypot(v.x, v.y), mx = g.maxV ?? 8; if (sp > mx) { v.x *= mx / sp; v.y *= mx / sp; } }
        det.vel[i] = v; det.cur[i] = { x: tg.x, y: tg.y };
      }
      if (g.lead && det.vel[i]) { const v = det.vel[i], L = Math.min(det.age + (g.lag || 0), g.maxLead ?? 0.2) * g.lead; tg.x += v.x * L; tg.y += v.y * L; }
      // ab = [α, β](可选):每一节目标做「位置 + 速度」滤波。来一次识别:先按速度推到现在,再按测量修正(位置 α、速度 β);
      // 两次识别之间目标按滤过的速度往前走(最多 abLead 秒),不再一级一级地跳;速度是滤过的,不会像 lead 那样把识别噪声放大
      // abHeadOnly(可选):α-β 只给龙头(一个点,不存在相邻节步调不一致);龙身各节只用同样的 smooth 平滑,目标链不会打折
      if (g.ab && (!g.abHeadOnly || i === 0)) {
        let f = det.ab[i];
        if (newDet) {
          if (f) f.lost = 0;
          if (!f || !(det.gap > 1e-4 && det.gap < 0.25)) f = det.ab[i] = { x: tg.x, y: tg.y, vx: 0, vy: 0, h: null };
          else { const px = f.x + f.vx * det.gap, py = f.y + f.vy * det.gap, rx = tg.x - px, ry = tg.y - py;
            f.h = { x: f.x, y: f.y, vx: f.vx, vy: f.vy, gap: det.gap };          // 上一次的滤波状态(Hermite 起点)
            f.x = px + g.ab[0] * rx; f.y = py + g.ab[0] * ry; f.vx += g.ab[1] * rx / det.gap; f.vy += g.ab[1] * ry / det.gap;
            const sp = Math.hypot(f.vx, f.vy), mx = g.maxV ?? 8; if (sp > mx) { f.vx *= mx / sp; f.vy *= mx / sp; } }
        }
        if (f) {
          // abDelay(秒,可选):目标晚 abDelay 显示,在上一次和这一次的滤波状态之间按「位置 + 速度」三次 Hermite 插值(平滑曲线,没有折角);
          // 过了这次识别的时刻再按速度往前推(最多 abLead)。不设时按速度走直线(识别每秒 30 次,甩圈时每来一次折一下)
          const D = g.abDelay || 0, tau = det.age - D;
          if (D && f.h && tau < 0 && f.h.gap > 1e-4) {
            const T = f.h.gap, u = Math.min(1, Math.max(0, (tau + T) / T)), u2 = u * u, u3 = u2 * u;
            const h00 = 2 * u3 - 3 * u2 + 1, h10 = u3 - 2 * u2 + u, h01 = -2 * u3 + 3 * u2, h11 = u3 - u2;
            tg.x = h00 * f.h.x + h10 * T * f.h.vx + h01 * f.x + h11 * T * f.vx;
            tg.y = h00 * f.h.y + h10 * T * f.h.vy + h01 * f.y + h11 * T * f.vy;
          } else { const L = Math.max(0, Math.min(D ? tau : det.age, g.abLead ?? 0.08)); tg.x = f.x + f.vx * L; tg.y = f.y + f.vy * L; }
        }
      }
      // smooth(秒,可选):目标位置随时间平滑 —— 识别曲线每帧都在抖,直接用会把龙身拽得一跳一跳
      // A newly visible/reacquired node has no previous target. Seed from its
      // physical position instead of skipping the filter for that first frame.
      // Continuous tracking keeps the same time constant and update cadence.
      // tailSmooth(秒,可选):延伸出来的目标(猜的)平滑得更久 —— 识别长度每帧不一样,延伸起点跟着跳
      const smooth=tailMark[i]&&g.tailSmooth?g.tailSmooth:i===0&&g.demoResponse?.smooth?g.demoResponse.smooth:g.smooth;
      if (smooth) tg.lerpVectors(guidePrev[i] || p, tg, 1 - Math.exp(-(S.lastDt || 1 / 60) / smooth));
      guidePrev[i] = tg.clone();
      guideT.push(tg); n++;
    });
    for (let i = 0; i < targets.length; i++) if (!targets[i]) guidePrev[i] = null;
    // headAcc(第六轮):龙头目标再过一道「限加速度」的跟随:每次识别来时 α-β 状态会跳半个残差,目标一帧能挪十几厘米,
    // 物理龙头被一拽一拽。临界阻尼二阶跟随 + α-β 速度前馈(匀速时不落后),加速度 / 速度有上限
    const HACC = P.headAcc;
    if (HACC) {
      const t0 = guideT[0], f0 = det.ab[0];
      if (!t0) HT.ok = false;
      else {
        const vtx = f0 ? f0.vx : 0, vty = f0 ? f0.vy : 0;
        if (!HT.ok) { HT.x = t0.x; HT.y = t0.y; HT.vx = vtx; HT.vy = vty; HT.ok = true; }
        const dt = S.lastDt || 1 / 60, n = Math.max(1, Math.ceil(dt * 240)), h = dt / n, w = HACC.w;
        for (let k = 0; k < n; k++) {
          let ax = w * w * (t0.x - HT.x) + 2 * w * (vtx - HT.vx), ay = w * w * (t0.y - HT.y) + 2 * w * (vty - HT.vy);
          const a = Math.hypot(ax, ay); if (a > HACC.amax) { ax *= HACC.amax / a; ay *= HACC.amax / a; }
          HT.vx += ax * h; HT.vy += ay * h; const v = Math.hypot(HT.vx, HT.vy); if (v > HACC.vmax) { HT.vx *= HACC.vmax / v; HT.vy *= HACC.vmax / v; }
          HT.x += HT.vx * h; HT.y += HT.vy * h;
        }
        t0.x = HT.x; t0.y = HT.y;
      }
    }
    S.headTarget = guideT[0] || null;                         // 龙头目标(core 的杆子朝向用)
    S.Bv = Bv;                                                // 显示用龙身(诊断用)
    S.guideT = guideT;                                        // 每节牵引目标(诊断用)
    guideK = g.k ?? 0.12;demoHeadGain=g.demoResponse?.gain||1;
    const limit=P.guideActuator,t=guideT[0];
    if(limit) {
      const excess=t?Math.hypot(t.x-_swTo.x,t.y-_swTo.y)-segR()*NR-segHW():0;
      // Rope envelope is only for an uncertain/returning grip. In live mode,
      // preserve the desired projection and cap just the correction speed;
      // it is separate from the speed of a genuine inertial swing.
      actuatorWeight=limit.heldOnly?(g.heldPivot===true?sst(.40,.70,excess):0):1;
      actuatorActive=actuatorWeight>0||limit.liveCeiling;
      headEnvelopePad=limit.pad==null||actuatorWeight===0?null:excess+(limit.pad-excess)*actuatorWeight;
    }
    return n / guideNodes.length;
  }
  const ribbonHW = (j) => ribbonHalf[j] * P.U * (1 + (P.widthK - 1) * sst(0, 3, j)) * (P.edgeScale ?? 1);   // 第 j 节绸带半宽(米,显示)
  const fcR = new Float64Array(64), fcW = new Float64Array(64), fcIn = new Uint8Array(64), fcSide = { ok: false, x: 0, y: 1 };   // faceChain 的工作数组和上一帧选的一侧
  const HT = { ok: false, x: 0, y: 0, vx: 0, vy: 0 };   // 龙头目标限加速度跟随的状态(headAcc)
  const velocityDelta=new V3(),velocityGoal=new V3();
  function followObservedVelocity(h){
    const rate=P.observedHeadVelocity||0,v=det.vel[0],src=det.src;
    if(!rate||!guideK||!v||!src||src.heldPivot||src.suppressHead||src.partialHead||src.headOnly||det.age>.065||det.gap<.008||det.gap>.085)return;
    // Actual newly sampled image motion is a velocity observation, not a
    // position-projection impulse. Feed only XY; monocular depth stays physical.
    const k=1-Math.exp(-rate*h),vx=(S.A.x-S.Ap.x)/h,vy=(S.A.y-S.Ap.y)/h;
    velocityGoal.set(v.x,v.y,0);
    velocityDelta.set((velocityGoal.x-vx)*k,(velocityGoal.y-vy)*k,0);
    // Bound observation acceleration independently of source/render cadence.
    velocityDelta.clampLength(0,(P.observedHeadAccel||120)*h).multiplyScalar(h);
    S.Ap.sub(velocityDelta);S.Cp.sub(velocityDelta);
  }
  const guideBefore=new V3(), guideCorrection=new V3(), pullScratch={};
  S.visualClamp={n:0,unreachable:0,maxExcess:0,speed:0};
  function pullToGuide() {
    const traceA=P.trace?S.A.clone():null;
    if (!guideK) return;
    const limit=actuatorActive?P.guideActuator:null;
    const reach=limit?segR()*NR+segHW():0;
    for (let i = 0; i < guideNodes.length; i++) {
      const t = guideT[i]; if (!t) continue;
      const p = guideNodes[i], before = guideBefore.copy(p), k=(i===0?guideK*demoHeadGain:guideK)*(guideW[i] ?? 1);
      if(limit) {
        // The rope envelope applies to the attachment only. Applying it to
        // every ribbon node would erase real broad arcs beyond the hand.
        const pad=i===0?headEnvelopePad:null;
        const speed=(i===0?limit.speed:limit.bodySpeed)||0;
        const ceilingWeight=limit.liveCeiling?1:actuatorWeight;
        const v=boundedVisualPull(p,t,S.R[0],reach,k,speed*P.fixedStep/(2*ceilingWeight),pad,pullScratch);
        p.x+=v.dx;p.y+=v.dy;
        if(v.excess>0||v.clamped>0){
          S.visualClamp.n++;
          if(v.excess>0){S.visualClamp.unreachable++;S.visualClamp.maxExcess=Math.max(S.visualClamp.maxExcess,v.excess);}
          if(v.clamped>0)S.visualClamp.speed++;
        }
      } else {p.x += (t.x - p.x) * k; p.y += (t.y - p.y) * k;}
      // guideFront(米,0 = 关):目标落在人物身体范围里(从镜头看和身体重叠)时,这一节同时往镜头方向让到身体前面。
      // 依据:画面里能在人身上看到龙,说明龙在人的前面(在身后就被挡住、认不到了)。不这样做的话,牵引把龙往身体里拉、碰撞往外推,龙在腰边挤成一团
      if (P.guideFront > 0 && guideDepthTrust>0) {
        let zf = -Infinity;
        for (const c of colliders) {
          const abx = c.b.x - c.a.x, aby = c.b.y - c.a.y, l2 = abx * abx + aby * aby;
          const u = l2 > 1e-6 ? Math.min(Math.max(((p.x - c.a.x) * abx + (p.y - c.a.y) * aby) / l2, 0), 1) : 0.5;
          const cx = c.a.x + abx * u, cy = c.a.y + aby * u, rr = c.r + (c.r2 != null ? (c.r2 - c.r) * u : 0) + P.bodyRadius + P.guideFront, d2 = (p.x - cx) ** 2 + (p.y - cy) ** 2;
          if (d2 < rr * rr) zf = Math.max(zf, c.a.z + (c.b.z - c.a.z) * u + Math.sqrt(rr * rr - d2));
        }
        // Monocular depth is unobserved: do not teleport toward the camera.
        // Two guide corrections per fixed physics step share a 2.5 m/s budget.
        if (zf > p.z) {
          usedDelayDepth||=guideDepthTrust<1;
          p.z += guideDepthTrust*Math.min((zf - p.z) * Math.min(1, guideK * 4), 2.5 * P.fixedStep / 2);
        }
      }
      // Image observations are position corrections, not physical impulses.
      // Move the Verlet history by the same correction to avoid launching the ribbon.
      // guideMomentum(0–1,可选):修正的这一部分保留成速度 —— 甩龙的动量带到后半截(没识别到的那段不至于一直往下坠)
      const correction = guideCorrection.copy(p).sub(before);
      if (P.guideMomentum) guidePreviousNodes[i].addScaledVector(correction, 1 - P.guideMomentum);
      else guidePreviousNodes[i].add(correction);
      // The detected head anchor translates a rigid head, not just one end of it.
      if(i===0) { S.C.add(correction); S.Cp.add(correction); }
    }
    if(traceA) S.trace.push(["guide",...S.A.clone().sub(traceA).toArray()]);
  }

  // 龙头鼻子朝运动方向(慢慢转过去),手不动时保持
  const _vel = new V3(), _prevA = new V3(), noseCross=new V3(), noseTurn={sign:0};
  function steerNose(dt) {
    const y = _ta.subVectors(S.C, S.A).normalize();
    _vel.subVectors(S.A, _prevA).divideScalar(Math.max(dt, 1e-4)); _prevA.copy(S.A);
    _vel.addScaledVector(y, -_vel.dot(y));
    const sp = _vel.length();
    S.speed += (sp - S.speed) * Math.min(1, dt * 6);
    if (rapierUsed) return;                                   // Rapier:鼻子转向在物理里做,S.nose 已从刚体读回
    if(P.transportNose!==false) transport(S.nose,S.nose,S.noseY,y);
    perp(S.nose, y); S.noseY.copy(y);
    if (sp > 0.25) {
      _vel.normalize();
      const k = 1 - Math.exp(-dt * P.headTurn * sst(0.25, 1.5, sp));
      if(P.geodesicNose){
        const turn=noseHeadingStep(S.nose.dot(_vel),noseCross.crossVectors(S.nose,_vel).dot(y),dt,P.headTurn,sp,noseTurn,P.noseTurnRate||4*Math.PI);
        S.nose.applyAxisAngle(y,turn);
      }else S.nose.lerp(_vel, k);
      perp(S.nose, y);
    }
  }

  // ---------------- 摆骨骼
  const _G = new M4(), _pw = new M4(), _pi = new M4(), _bs = new M4(), _hs = new M4(), _m = new V3(), _y = new V3(), _z = new V3(), _w = new V3();
  function poseBone(name, G) {
    const b = bones[name]; if (!b) return;
    _pw.multiplyMatrices(group.matrixWorld, G).multiply(restModel[name]);
    _pi.copy(b.parent.matrixWorld).invert().multiply(_pw).decompose(b.position, b.quaternion, b.scale);
  }
  const toM = (out, p) => out.copy(p).divideScalar(P.U);   // 世界(米) → 模型单位(龙在原点、无旋转)
  const BF = Array.from({ length: NB }, () => new M4());
  // renderSmooth(遍数,0 = 关):只在“画”的时候把龙身节点抹平(每个点和前后两点做 1:2:1 平均,钉在龙头上的前两节和龙尾不动),物理状态不改。
  // 物理解出来的节点常带一节正一节反的小锯齿(牵引、碰撞、折角限制互相顶出来的),直接拿来摆绸面,绸带就一节一节地拧、火焰边朝四面乱戳。
  // 放在物理里抹(bodyStiff)会把龙变成一根棍,所以只抹显示用的这一份
  const Bv = mk(NB), viewSample = new V3(), viewCorrection = new V3();
  // Smoothing is display-only, but its result must obey the same surface barrier.
  function protectSurface(points, first, radius, passes=4) {
    const count=points.length;
    for(let pass=0;pass<passes;pass++) {
      let changed=false;
      for(let j=first;j<count;j++) {
        const p=points[j],x=p.x,y=p.y,z=p.z;collide(p,radius);
        if(p.x!==x||p.y!==y||p.z!==z)changed=true;
      }
      for(let j=first;j<count-1;j++) {
        // Samples also protect links whose two endpoints are outside a narrow arm.
        for(const t of [.25,.5,.75]) {
          viewSample.lerpVectors(points[j],points[j+1],t);viewCorrection.copy(viewSample);
          collide(viewSample,radius);viewCorrection.subVectors(viewSample,viewCorrection);
          if(viewCorrection.lengthSq()>1e-16) {
            changed=true;points[j].add(viewCorrection);points[j+1].add(viewCorrection);
          }
        }
      }
      if(!changed)break;
    }
    for(let j=first;j<count;j++)collide(points[j],radius);
  }
  const displayM=new M4(), displayHeadQ=new THREE.Quaternion(), rawHeadQ=new THREE.Quaternion(), viewCandidateQ=new THREE.Quaternion();
  const viewPos=new V3(), viewProbe=new V3(), viewClearAB=new V3(), viewClearP=new V3(), viewShift=new V3(), viewNeck=mk(2), viewTassel=mk(NT);
  const viewAnchor=new V3(), priorAnchor=new V3(), priorBody=mk(NB), priorRope=mk(NR+1), priorTassel=mk(NT);
  const phasePose=new M4(), phaseTravel=new V3();
  let viewOriented=false, displayBack=0, priorValid=false;
  // The beginning of the present render interval. Only used by a collision-
  // dominated presentation correction; never fed back into Verlet.
  const easeStart=()=>({a:new V3(),b:mk(NB),r:mk(NR+1),t:mk(NT)});
  let easeSnapshot=null,easeValid=false,easing=false,easeHold=0,easeGuide=null;
  const easePrev=new V3(),easeWinner=new V3(),easeTry=new V3(),easeRopeEnd=new V3();
  let easePrevOK=false;
  const easePose=new M4(),easeForecast=new V3();
  S.contactEaseFrames=0;S.contactEaseActive=false;
  function clearEase(){easeValid=false;easePrevOK=false;easeHold=0;}
  function beginEase(guide){
    easeGuide=guide;easeValid=false;
    if(!P.contactEase||!S.inited)return;
    const q=easeSnapshot||(easeSnapshot=easeStart());
    q.a.copy(S.A);
    for(let i=0;i<NB;i++)q.b[i].copy(S.B[i]);
    for(let i=0;i<=NR;i++)q.r[i].copy(S.R[i]);
    for(let i=0;i<NT;i++)q.t[i].copy(S.T[i]);
    easeValid=true;
  }
  S.displayAnchor=viewAnchor;
  function saveDisplayStep() {
    priorAnchor.copy(S.A);
    for(let i=0;i<NB;i++)priorBody[i].copy(S.B[i]);
    for(let i=0;i<=NR;i++)priorRope[i].copy(S.R[i]);
    for(let i=0;i<NT;i++)priorTassel[i].copy(S.T[i]);
    priorValid=true;
  }
  function prepareDisplayStep() {
    viewAnchor.copy(S.A);
    displayBack=0; easing=false;S.contactEaseActive=false;
    if(!P.interpolateDisplayStep||!priorValid)return;
    const back=1-THREE.MathUtils.clamp(physicsClock/P.fixedStep,0,1);
    const min=Math.min(0,viewClearance(S.headM))-.0018;
    // Present between the last two complete, constrained states. If a moving
    // collider intersects the older pose, reduce the blend toward the safe solve.
    for(const f of [back,back*.5]){
      if(f<=1e-5)break;
      phaseTravel.copy(priorAnchor).sub(S.A).multiplyScalar(f/P.U);
      phasePose.copy(S.headM);
      phasePose.elements[12]+=phaseTravel.x;phasePose.elements[13]+=phaseTravel.y;phasePose.elements[14]+=phaseTravel.z;
      if(viewClearance(phasePose)>=min){
        displayBack=f;viewAnchor.copy(S.A).lerp(priorAnchor,f);break;
      }
    }
  }
  function chooseEasedAnchor(){
    const ev=S.physicsEvidence,dt=S.lastDt,travel=easePrev.distanceTo(viewAnchor);
    const budget=P.contactEase*THREE.MathUtils.clamp(dt/(1/60),.75,1.45);
    const contact=ev?.subContact??0;
    // Ignore sustained/normal movement; the onset must be an isolated shock
    // rather than a slightly fast render interval during an ordinary orbit.
    const sharp=travel>=Math.max(.172,budget*1.14)&&contact>=.085&&contact>=travel*.46;
    if(sharp)easeHold=2;
    if(!easeValid||!easePrevOK||!ev||ev.initialised||ev.teleport>0||
       !(dt>=.010&&dt<=.027)||!(easeHold>0&&travel>budget)){
      easeHold=Math.max(0,easeHold-1);return;
    }
    easeHold=Math.max(0,easeHold-1);
    const q=easeSnapshot;
    const base=displayBack>0?phasePose:S.headM;
    easeForecast.copy(S.A).addScaledVector(easeTry.subVectors(S.A,S.Ap).clampLength(0,.065),dt/P.fixedStep);
    // Moving limbs can intersect earlier positions, so use only poses no
    // deeper than the baseline display. Head pose uses the current rotation.
    const min=Math.min(0,viewClearance(base))-(P.easeClearance??.001);
    // Preserve fast motion that was observed. If a new measurement would
    // be farther away by more than three 192px sample pixels, show the solve.
    const g=easeGuide,aim=g?.headOnly||g?.partialHead||g?.fastHead||g?.curve?.[0]||null;
    const err=p=>{const [x,y]=g.project(p);return Math.hypot(x-aim[0],(y-aim[1])/g.aspect);};
    const allowed=aim?err(viewAnchor)+(P.easeOpticalPad??.012):Infinity;
    const ropeStart=S.showOn?S.show.sw:S.sw;
    const maxReach=Math.max(ropeStart.distanceTo(viewAnchor),segR()*NR+segHW())+.004;
    let best=travel,bestFactor=0;
    for(const f of [.22,.36,.50,.68,.84,1]){
      easeTry.copy(S.A).lerp(q.a,f);
      const span=easeTry.distanceTo(easePrev);
      if(span>=best-.002||ropeStart.distanceTo(easeTry)>maxReach||(aim&&err(easeTry)>allowed))continue;
      // Do not merely postpone a snap to the next frame. Velocity already
      // stored by the solver is a causal bound, not a new vision measurement.
      if(easeForecast.distanceTo(easeTry)>Math.max(budget,travel-.015))continue;
      // The last tether link is moved from the same substep set as the head.
      easeRopeEnd.copy(S.R[NR]).lerp(q.r[NR],f);
      if(easeRopeEnd.distanceTo(easeTry)>Math.max(S.R[NR].distanceTo(S.A),segHW())+.008)continue;
      phaseTravel.copy(easeTry).sub(S.A).divideScalar(P.U);
      easePose.copy(S.headM);
      easePose.elements[12]+=phaseTravel.x;easePose.elements[13]+=phaseTravel.y;easePose.elements[14]+=phaseTravel.z;
      if(viewClearance(easePose)<min)continue;
      easeWinner.copy(easeTry);best=span;bestFactor=f;
      if(span<=budget)break;
    }
    if(!bestFactor)return;
    viewAnchor.copy(easeWinner);displayBack=bestFactor;easing=true;S.contactEaseActive=true;S.contactEaseFrames++;
    phaseTravel.copy(viewAnchor).sub(S.A).divideScalar(P.U);phasePose.copy(S.headM);
    phasePose.elements[12]+=phaseTravel.x;phasePose.elements[13]+=phaseTravel.y;phasePose.elements[14]+=phaseTravel.z;
  }
  S.displayHeadDetours=0;
  S.displayHeadDeg=0; S.displayHeadLimited=0; S.displayHeadContact=0; S.displayHeadM=S.headM;
  function buildHeadView(q) {
    displayM.makeRotationFromQuaternion(q);
    displayM.setPosition(viewPos.copy(viewAnchor).divideScalar(P.U).sub(viewProbe.copy(aLocal).applyMatrix4(displayM)));
  }
  function viewClearance(M) {
    let gap=Infinity;
    for(let j=0;j<headLocals.length;j++) {
      const p=pinPoint(viewProbe,headLocals[j],M), pad=j?P.bodyRadius:P.headRadius;
      gap=Math.min(gap,p.y-P.floor-pad);
      for(const c of colliders) {
        const ab=viewClearAB.subVectors(c.b,c.a);
        const along=THREE.MathUtils.clamp(viewClearP.subVectors(p,c.a).dot(ab)/Math.max(ab.lengthSq(),1e-9),0,1);
        const r=c.r+(c.r2!=null?(c.r2-c.r)*along:0)+pad;
        gap=Math.min(gap,p.distanceTo(viewClearP.copy(c.a).addScaledVector(ab,along))-r);
      }
    }
    return gap;
  }
  // All alternatives share the previous displayed rotation's angular
  // budget and the exact physical rope attachment. The best clearance-safe
  // direction is picked before considering a larger collision fallback.
  const viewDeltaQ=new THREE.Quaternion(),viewTrialQ=new THREE.Quaternion(),viewBestQ=new THREE.Quaternion();
  const viewAxis=new V3(),viewSide=new V3(),viewUp=new V3(),viewDirection=new V3();
  function alternateClearTurn(budget,min) {
    viewDeltaQ.copy(displayHeadQ).invert().multiply(rawHeadQ);
    if(viewDeltaQ.w<0)viewDeltaQ.set(-viewDeltaQ.x,-viewDeltaQ.y,-viewDeltaQ.z,-viewDeltaQ.w);
    viewAxis.set(viewDeltaQ.x,viewDeltaQ.y,viewDeltaQ.z).normalize();
    if(viewAxis.lengthSq()<.5)return false;
    viewSide.set(Math.abs(viewAxis.x)<.85?1:0,Math.abs(viewAxis.x)<.85?0:1,0).cross(viewAxis).normalize();
    viewUp.crossVectors(viewAxis,viewSide).normalize();
    let best=Infinity;
    for(const part of [1,.70,.43]) {
      for(const bend of [deg(18),deg(36),deg(61),deg(89)]) {
        const far=Math.sin(bend),near=Math.cos(bend);
        for(let i=0;i<8;i++){
          const a=i*Math.PI/4;
          viewDirection.copy(viewAxis).multiplyScalar(near)
            .addScaledVector(viewSide,far*Math.cos(a)).addScaledVector(viewUp,far*Math.sin(a));
          viewTrialQ.setFromAxisAngle(viewDirection,budget*part).premultiply(displayHeadQ).normalize();
          const gap=viewTrialQ.angleTo(rawHeadQ);
          if(gap>=best)continue;
          buildHeadView(viewTrialQ);
          if(viewClearance(displayM)>=min){best=gap;viewBestQ.copy(viewTrialQ);}
        }
      }
    }
    if(!Number.isFinite(best))return false;
    buildHeadView(viewBestQ);
    displayHeadQ.copy(viewBestQ);S.displayHeadDetours++;return true;
  }

  function visibleHead(dt) {
    const current=displayBack>0?phasePose:S.headM;
    if(!P.viewHeadRate){viewOriented=false;S.displayHeadDeg=0;return current;}
    rawHeadQ.setFromRotationMatrix(S.headM);
    if(!viewOriented)displayHeadQ.copy(rawHeadQ);
    const swing=displayHeadQ.angleTo(rawHeadQ);
    let cap=deg(P.viewHeadRate)*Math.min(dt,1/45);
    if(swing>cap){
      // Keep opening the turn near a collision before it becomes blocked;
      // otherwise penetration fallback could release the entire lag at once.
      const speedMix=1-sst(.025,.17,viewClearance(S.headM));
      cap*=1+.65*speedMix;
    }
    if(P.viewSweepLimit>0)cap=Math.min(cap,deg(P.viewSweepLimit));
    S.displayHeadDeg=THREE.MathUtils.radToDeg(swing);
    if(swing<=cap){displayHeadQ.copy(rawHeadQ);viewOriented=true;return current;}
    else{
      S.displayHeadLimited++;
      displayM.copy(S.headM);
      const min=Math.min(0,viewClearance(S.headM))-.002;
      // Use the largest needed catch-up only when the slower displayed pose
      // would push the head or its two rigid pins into the avatar.
      const k=cap/swing;
      if(P.viewContactProbe>0){
        const clear=f=>{
          viewCandidateQ.copy(displayHeadQ).slerp(rawHeadQ,f);
          buildHeadView(viewCandidateQ);
          return viewClearance(displayM)>=min;
        };
        if(clear(k)){displayHeadQ.copy(viewCandidateQ);viewOriented=true;return displayM;}
        if(P.viewSweepLimit>0&&alternateClearTurn(cap,min)){viewOriented=true;return displayM;}
        const mix=firstClearHeading(k,P.viewContactProbe,clear,false);
        S.displayHeadContact++;
        viewCandidateQ.copy(displayHeadQ).slerp(rawHeadQ,mix);
        buildHeadView(viewCandidateQ);
        displayHeadQ.copy(viewCandidateQ);
      }else{
        for(const mix of [k,k+(1-k)*.25,k+(1-k)*.5,k+(1-k)*.75,1]){
          viewCandidateQ.copy(displayHeadQ).slerp(rawHeadQ,mix);
          buildHeadView(viewCandidateQ);
          if(mix===1||viewClearance(displayM)>=min){
            if(mix!==k)S.displayHeadContact++;
            displayHeadQ.copy(viewCandidateQ);break;
          }
        }
      }
    }
    viewOriented=true;
    return displayM;
  }
  if(P.renderClearanceAudit)S.viewClearance=viewClearance;
  const tailTangent=new V3(),tailSample=new V3(),tailBefore=new V3(),tailDelta=new V3();
  // displayTau(秒,0 = 关):显示用龙身节点最后加一层时间平滑(插值、抹平、贴身避让都做完之后;物理状态不改,跟真龙照样紧)。
  // 识别每秒 30 次、每次曲线都有点变形,分到各节的目标带着细碎抖动,龙身跟得越紧越明显;滤掉它,画面晚约 displayTau
  const Bf = Array.from({ length: NB }, () => new V3()); let BfOk = false;
  // displayStages(第十三轮,可选 ≥ 2):displayTau 那层一阶低通改成 N 级一阶串联(临界阻尼,每级时间常数都是 displayTau)。
  // 压细碎抖动差不多时,甩动(约 2 Hz)延迟更小、甩圈幅度保留更多(一阶 45 ms:延迟 33 ms、半径缩到 87%;两级 20 ms:25 ms、94%),
  // 增益处处 ≤ 1,龙身不会被甩长。前 N−1 级是纯低通,最后一级就是 Bf(含节长恢复、贴身避让,同原来)
  const Bs = [0, 1, 2].map(() => Array.from({ length: NB }, () => new V3()));
  const req=new V3(),neckStep=new V3(),lastNeck=new V3();
  const segL0 = new Float64Array(NB), keepLenD = new V3();
  function viewNodes(M) {
    for (let j = 0; j < NB; j++){Bv[j].copy(S.B[j]);if(displayBack)Bv[j].lerp(easing?easeSnapshot.b[j]:priorBody[j],displayBack);}
    if(M!==S.headM){
      for(let j=0;j<2;j++)pinPoint(viewNeck[j],bodyPins[j],M);
      const shift=viewShift.copy(viewNeck[1]).sub(Bv[1]);
      for(let j=0;j<2;j++)Bv[j].copy(viewNeck[j]);
      for(let j=2;j<Math.min(5,NB);j++)Bv[j].addScaledVector(shift,(5-j)/4);
    }
    for (let pass = 0; pass < (P.renderSmooth | 0); pass++) {
      let prev = _e.copy(Bv[1]);
      for (let j = 2; j < NB - 1; j++) { _c.copy(Bv[j]); Bv[j].multiplyScalar(2).add(prev).add(Bv[j + 1]).multiplyScalar(0.25); prev = _e.copy(_c); }
    }
    protectSurface(Bv,2,P.bodyRadius);
    if(P.tailEnvelope!==false) {
      // Display-only tail contact: distribute the repair over an arc,
      // retaining the full flame and keeping contact out of Verlet velocity.
      for(let pass=0;pass<6;pass++) {
        const tangent=tailTangent.subVectors(Bv[Math.min(NB-1,tailIndex+1)],Bv[Math.max(0,tailIndex-1)]).normalize();
        if(tangent.lengthSq()<.5)break;
        const length=Bv[tailIndex].distanceTo(Bv[Math.min(NB-1,tailIndex+1)]);
        const sy=THREE.MathUtils.clamp(length/(SEG*P.U),.45,P.bodyK*1.2);
        const wk=1+(P.widthK-1)*sst(0,3,tailIndex);
        const radius=Math.max(P.bodyRadius,Math.hypot(tailBound.x,tailBound.z*wk)*P.U);
        let moved=false;
        for(let k=0;k<=8;k++) {
          const y=tailBound.lo+(tailBound.hi-tailBound.lo)*k/8;
          tailSample.copy(Bv[tailIndex]).addScaledVector(tangent,y*sy*P.U);tailBefore.copy(tailSample);
          collide(tailSample,radius);tailDelta.subVectors(tailSample,tailBefore);
          if(tailDelta.lengthSq()>1e-16){
            moved=true;
            // Distribute tail contact over an arc, not a discontinuous three-node step.
            const end=Math.max(2,tailIndex-1), start=Math.max(2,end-(P.tailContactSpan??12));
            for(let j=start+1;j<NB;j++){
              const u=Math.min(1,(j-start)/Math.max(1,end-start));
              Bv[j].addScaledVector(tailDelta,u*u*(3-2*u));
            }
          }
        }
        if(!moved)break;
        protectSurface(Bv,2,P.bodyRadius,2);
      }
    }
    const tau = P.displayTau || 0;
    if (tau > 0) {
      const dt=THREE.MathUtils.clamp(S.lastDt||1/60,.001,.05);
      const shift=neckStep.copy(Bv[1]).sub(lastNeck);
      lastNeck.copy(Bv[1]);
      // One blend for the entire free chain keeps adjacent link lengths coherent.
      // A bad distal measurement must never look like a tracking epoch reset.
      let peak=0;
      if(BfOk)for(let j=2;j<NB;j++){
        const carry=Math.exp(-(j-1)/7);
        req.copy(Bf[j]).addScaledVector(shift,carry);
        peak=Math.max(peak,req.distanceTo(Bv[j]));
      }
      const k=BfOk?Math.min(1-Math.exp(-dt/tau),(P.displayCap ?? 8.0)*dt/Math.max(peak,.00001)):1;   // displayCap(m/s,可选):追赶速度上限
      if (P.displayKeepLen) for (let j = 2; j < NB; j++) segL0[j] = Bv[j].distanceTo(Bv[j - 1]);
      for(let j=0;j<NB;j++){
        const NS=Math.min(4,P.displayStages|0);
        if(j<2||!BfOk){Bf[j].copy(Bv[j]);for(let q=0;q<NS-1;q++)Bs[q][j].copy(Bv[j]);continue;}
        const cj=Math.exp(-(j-1)/7);
        for(let q=0;q<NS-1;q++)Bs[q][j].addScaledVector(shift,cj).lerp(q?Bs[q-1][j]:Bv[j],k);
        Bf[j].addScaledVector(shift,cj);
        Bv[j].copy(Bf[j].lerp(NS>1?Bs[NS-2][j]:Bv[j],k));
      }
      // displayKeepLen(可选):两条链之间按点插值,链在转动时节会变短(弦比弧短)。按平滑前的节长局部恢复:每节两端各让一半
      // (脖子那两节钉住),正反来回扫 6 遍;不从脖子一节节往外接 —— 那样方向上的小噪声会累积到龙尾,尾巴抖成两倍
      if (P.displayKeepLen && BfOk) for (let it = 0; it < 6; it++) for (let q = 0; q < NB - 2; q++) {
        const j = it % 2 ? NB - 1 - q : q + 2; keepLenD.subVectors(Bv[j], Bv[j - 1]); const l = keepLenD.length(); if (l < 1e-9) continue;
        const e = (l - segL0[j]) / l;
        if (j - 1 >= 2) { Bv[j - 1].addScaledVector(keepLenD, 0.5 * e); Bv[j].addScaledVector(keepLenD, -0.5 * e); } else Bv[j].addScaledVector(keepLenD, -e);
      }
      protectSurface(Bv,2,P.bodyRadius,2);
      for(let j=2;j<NB;j++) Bf[j].copy(Bv[j]);
      BfOk = true;
    } else BfOk = false;
    // faceClear + faceClearView(默认开):显示用龙身在头前半边、从镜头看挡在脸前的节点平滑地推开 —— 离中心 d < 2R 的点径向映射到
    // R + d²/(4R)(d = 0 → R,d = 2R → 2R,斜率连续);前后方向也平滑:头中心往后 r 以外不推、头中心往前全推
    if (P.faceClear > 0 && P.faceClearView !== false) {
      const hc = colliders.find((c) => c.part === "head");
      if (hc) {
        const cx = (hc.a.x + hc.b.x) / 2, cy = (hc.a.y + hc.b.y) / 2, cz = (hc.a.z + hc.b.z) / 2, r = hc.r + hc.a.distanceTo(hc.b) / 2, R0 = r + P.bodyRadius * 0.6;
        // faceChain(第六轮):逐节沿各自径向推开时,龙身正好从脸心附近穿过就被劈成两半(上面的节推到上面、下面的推到下面),
        // 相邻两节之间的绸带斜穿过脸(客户视频约 0.7% 的帧)。连续落在影响圈(2R)里的一段,相邻节径向夹角超过 split 度(会劈开)时,
        // 整段推向同一侧 —— 这段折线上离脸心最近的点所在的一侧,各节沿该方向推到圆边;正好从脸心穿过时沿用上一帧的一侧。其余照旧逐节推
        const FC = P.faceChain;
        if (FC) {
          const FB = P.faceViewBody;
          for (let j = 2; j < NB; j++) {
            fcR[j] = FB ? Math.max(R0, r + ribbonHW(j) * FB.bk + FB.pad) : R0; fcW[j] = sst(cz - r, cz, Bv[j].z);
            fcIn[j] = fcW[j] > 0 && Math.hypot(Bv[j].x - cx, Bv[j].y - cy) < 2 * fcR[j];
          }
          let any = false;
          for (let j = 2; j < NB; j++) {
            if (!fcIn[j]) continue;
            let k = j; while (k + 1 < NB && fcIn[k + 1]) k++;
            let best = Infinity, qx = cx, qy = cy;
            for (let m = Math.max(2, j - 1); m < Math.min(NB - 1, k + 1); m++) {
              const a = Bv[m], b = Bv[m + 1], abx = b.x - a.x, aby = b.y - a.y, L2 = abx * abx + aby * aby;
              const t = L2 > 1e-12 ? Math.min(1, Math.max(0, ((cx - a.x) * abx + (cy - a.y) * aby) / L2)) : 0, x = a.x + abx * t, y = a.y + aby * t, dd = Math.hypot(x - cx, y - cy);
              if (dd < best) { best = dd; qx = x; qy = y; }
            }
            if (j === k) { best = Math.hypot(Bv[j].x - cx, Bv[j].y - cy); qx = Bv[j].x; qy = Bv[j].y; }
            let maxAng = 0;
            for (let m = j; m < k; m++) {
              const a = Bv[m], b = Bv[m + 1], ax = a.x - cx, ay = a.y - cy, bx = b.x - cx, by = b.y - cy;
              maxAng = Math.max(maxAng, Math.acos(Math.min(1, Math.max(-1, (ax * bx + ay * by) / Math.max(Math.hypot(ax, ay) * Math.hypot(bx, by), 1e-9)))) * 180 / Math.PI);
            }
            if (!(maxAng > FC.split)) {                   // 不会劈开:照旧逐节沿径向平滑推开
              for (let m = j; m <= k; m++) {
                const p = Bv[m], R = fcR[m], dx = p.x - cx, dy = p.y - cy, d = Math.hypot(dx, dy); if (d >= 2 * R) continue;
                const ux = d > 1e-6 ? dx / d : 0, uy = d > 1e-6 ? dy / d : 1, nd = d + (R + d * d / (4 * R) - d) * fcW[m];
                p.x = cx + ux * nd; p.y = cy + uy * nd;
              }
              fcSide.ok = false; j = k; continue;
            }
            let ux = qx - cx, uy = qy - cy;
            if (best < FC.hold && fcSide.ok) { ux = fcSide.x; uy = fcSide.y; } else { const ul = Math.hypot(ux, uy) || 1; ux /= ul; uy /= ul; fcSide.x = ux; fcSide.y = uy; fcSide.ok = true; }
            for (let m = j; m <= k; m++) {
              const p = Bv[m], px = p.x - cx, py = p.y - cy, e = px * ux + py * uy, qpx = px - e * ux, qpy = py - e * uy, t = Math.hypot(qpx, qpy), R = fcR[m];
              if (t >= R) continue;
              const eT = Math.sqrt(R * R - t * t); if (e >= eT) continue;
              const ne = e + (eT - e) * fcW[m]; p.x = cx + qpx + ux * ne; p.y = cy + qpy + uy * ne;
            }
            any = true; j = k;
          }
          if (!any) fcSide.ok = false;
        } else
        for (let j = 2; j < NB; j++) {
          // faceViewBody(第六轮):推开半径按这一节绸带的实际半宽(面朝镜头时 8–9 cm)+ pad,以前 6.6 cm,绸带边缘压在脸上
          const FB = P.faceViewBody, R = FB ? Math.max(R0, r + ribbonHW(j) * FB.bk + FB.pad) : R0;
          const p = Bv[j], wz = sst(cz - r, cz, p.z); if (wz <= 0) continue;
          const dx = p.x - cx, dy = p.y - cy, d = Math.hypot(dx, dy); if (d >= 2 * R) continue;
          const ux = d > 1e-6 ? dx / d : 0, uy = d > 1e-6 ? dy / d : 1, nd = d + (R + d * d / (4 * R) - d) * wz;
          p.x = cx + ux * nd; p.y = cy + uy * nd;
        }
      }
    }
    return Bv;
  }
  // A shared rotation-minimizing frame prevents independently filtered
  // neighbouring normals from converging through opposite half-turns.
  const materialBase=mk(NB),materialTwist=new Float64Array(NB),materialTarget=new Float64Array(NB),materialPrior=new Float64Array(NB);
  const materialCross=new V3(),materialPrevious=new V3();
  const signedMaterialAngle=(base,w,t)=>Math.atan2(materialCross.crossVectors(base,w).dot(t),base.dot(w));
  function coherentMaterialFrame(dt,W,tans){
    materialBase[0].copy(W[0]);
    for(let j=1;j<NB;j++)perp(transport(materialBase[j],materialBase[j-1],tans[j-1],tans[j]),tans[j]);
    // Express transported previous frames in THIS frame's reference basis.
    // Keeping last frame's scalar twist would carry a root rotation instantly
    // along the entire strip, creating exactly the temporal flip we avoid.
    for(let j=0;j<NB;j++){
      const old=S.rollOk?perp(transport(materialPrevious,S.Wl[j],S.Tl[j],tans[j]),tans[j]):W[j];
      let prior=signedMaterialAngle(materialBase[j],old,tans[j]);
      if(j)prior+=2*Math.PI*Math.round((materialPrior[j-1]-prior)/(2*Math.PI));
      materialPrior[j]=prior;
      const target=signedMaterialAngle(materialBase[j],W[j],tans[j]);
      materialTarget[j]=target+Math.PI*Math.round((prior-target)/Math.PI);
      materialTwist[j]=prior;
    }
    materialTwist[0]=0;
    const temporal=S.rollOk?1/Math.max(1e-4,1-Math.exp(-18*dt)):0,spatial=P.materialCoupling||48;
    const limit=deg(P.materialTwistLimit||25),turnBudget=deg(P.materialTwistRate||1080)*dt;
    // Solve a scalar torsional spring chain with temporal inertia, instead
    // of independently low-pass filtering vector normals into opposite signs.
    for(let pass=0;pass<(P.materialPasses||48);pass++){
      for(let q=1;q<NB;q++){
        const j=pass%2?NB-q:q,left=materialTwist[j-1],right=j<NB-1?materialTwist[j+1]:left;
        const neighbours=j<NB-1?2:1;
        materialTwist[j]=(temporal*materialPrior[j]+materialTarget[j]+spatial*(left+(neighbours===2?right:0)))/(temporal+1+spatial*neighbours);
        if(S.rollOk)materialTwist[j]=THREE.MathUtils.clamp(materialTwist[j],materialPrior[j]-turnBudget,materialPrior[j]+turnBudget);
      }
    }
    for(let j=1;j<NB;j++){
      if(!S.rollOk)materialTwist[j]=THREE.MathUtils.clamp(materialTwist[j],materialTwist[j-1]-limit,materialTwist[j-1]+limit);
      perp(W[j].copy(materialBase[j]).applyAxisAngle(tans[j],materialTwist[j]),tans[j]);
    }
  }

  const whipN = new V3();
  function bodyFrames(dt,M) {
    const B = viewNodes(M), W = S.W, tans = S.tans;
    for (let j = 0; j < NB - 1; j++) {
      tans[j].subVectors(B[j+1],B[Math.max(0,j-1)]).normalize();
      if(tans[j].lengthSq()<.5)tans[j].copy(j?tans[j-1]:new V3(0,-1,0));
    }
    tans[NB - 1].copy(tans[NB - 2]);
    const hr = new THREE.Matrix3().setFromMatrix4(M);
    perp(W[0].copy(w0Local).applyMatrix3(hr), tans[0]);
    S.phase += dt * (4 + 8 * sst(0.4, 2.5, S.speed));
    const flut = sst(0.4, 2.5, S.speed) * P.flutter;
    for (let j = 1; j < NB; j++) {
      perp(transport(W[j], W[j - 1], tans[j - 1], tans[j]), tans[j]);
      // 往后逐渐让绸面背离手(铺在甩动平面里,和 ar.js 一样:离手越远、越偏离转环的径向,越完全铺开)
      _w.subVectors(B[j], S.sw);
      const full = _w.length();
      _w.addScaledVector(tans[j], -_w.dot(tans[j]));
      const k = sst(0, 0.25 * (NB - 1), j) * sst(0.15, 0.45, _w.length() / Math.max(full, 1e-6));
      if (k > 0 && _w.lengthSq() > 1e-10) { _w.normalize(); if (_w.dot(W[j]) < 0) _w.negate(); perp(W[j].lerp(_w, k), tans[j]); }
      if (flut > 0) W[j].applyAxisAngle(tans[j], 0.3 * flut * (j / (NB - 1)) * Math.sin(j * 0.45 - S.phase));
    }
    for (let pass = 0; pass < 2; pass++) for (let j = 1; j < NB - 1; j++) perp(W[j].lerp(_w.addVectors(W[j - 1], W[j + 1]).multiplyScalar(0.5), 0.5), tans[j]);
    // Spatial roll alignment chooses the target material frame; temporal limits follow it.
    // (实测相邻两节绸面平均差 61°,最严重的接近 180°)。这里从龙头往后把相邻两节对齐:绸带正反面看着一样,差过 90° 的那节直接翻回来,再抹平
    if (P.rollAlign > 0) {
      for (let j = 1; j < NB; j++) { transport(_w, W[j - 1], tans[j - 1], tans[j]); if (_w.dot(W[j]) < 0) W[j].negate(); }
      for (let pass = 0; pass < (P.rollAlign | 0); pass++) for (let j = 1; j < NB - 1; j++) perp(W[j].lerp(_w.addVectors(W[j - 1], W[j + 1]).multiplyScalar(0.5), 0.5), tans[j]);
    }
    // Apply the temporal limit LAST. A spatial sign flip after this limit used
    // to turn the ribbon by almost 180 degrees in a single rendered frame.
    // Signed twist around the current tangent also handles opposite vectors,
    // for which cross(old,target) alone has no usable rotation axis.
    if(P.coherentMaterial)coherentMaterialFrame(dt,W,tans);
    else if(S.rollOk) {
      const maxStep=deg(360)*dt;
      for(let j=1;j<NB;j++) {
        perp(transport(_w,S.Wl[j],S.Tl[j],tans[j]),tans[j]);
        const angle=Math.atan2(_n.crossVectors(_w,W[j]).dot(tans[j]),_w.dot(W[j]));
        const turn=THREE.MathUtils.clamp(angle,-maxStep,maxStep);
        perp(W[j].copy(_w).applyAxisAngle(tans[j],turn),tans[j]);
      }
    }
    for (let j = 0; j < NB; j++) { S.Wl[j].copy(W[j]); S.Tl[j].copy(tans[j]); }
    S.rollOk = true;
    // 甩尾(只改显示位置,不回写物理):尾部 45% 沿绸面法向加一道往后传的波。挥得快时起波,手停下后 0.7 秒内慢慢收,像鞭梢的余劲
    if (P.tailWhip > 0) {
      S.whipEnv = Math.max(sst(0.5, 2.5, S.speed), (S.whipEnv || 0) * Math.exp(-dt / 0.7));
      S.whipPh = (S.whipPh || 0) + dt * 2 * Math.PI * (1.6 + 1.2 * S.whipEnv);
      const j0 = Math.floor(NB * 0.55), amp = 0.08 * P.tailWhip * S.whipEnv;
      if (amp > 1e-4) for (let j = j0; j < NB; j++) {
        const u = (j - j0) / Math.max(1, NB - 1 - j0);
        whipN.crossVectors(tans[j], W[j]); if (whipN.lengthSq() < 1e-10) continue;
        B[j].addScaledVector(whipN.normalize(), amp * u * u * Math.sin(S.whipPh - j * 0.5));
      }
    }
    if(P.edgeContact!==false)protectEdges(B,W);
    for (let j = 0; j < NB; j++) frameInto(BF[j], toM(_m, B[j]), tans[j], W[j]);
    return BF;
  }

  // 绸面两侧边缘:中心线只保证离身体 bodyRadius,绸面竖着贴过去时边缘会切进裙子 / 地面。
  // 每节两侧各取一个边缘点做碰撞,把推出量加回这一节(两侧都碰到时合成),只改显示位置,不回写物理。
  const edgeP=new V3(), edgeBefore=new V3(), edgeShift=new V3();
  function protectEdges(B,W){
    for(let pass=0;pass<2;pass++){
      let moved=false;
      for(let j=2;j<NB;j++){
        const half=ribbonHalf[j]*P.U*(1+(P.widthK-1)*sst(0,3,j))*(P.edgeScale??1);
        if(!(half>0))continue;
        edgeShift.set(0,0,0);
        for(const s of [-1,1]){
          edgeP.copy(B[j]).addScaledVector(W[j],s*half);edgeBefore.copy(edgeP);
          collide(edgeP,P.edgePad??.012);edgeShift.add(edgeP.sub(edgeBefore));
        }
        if(edgeShift.lengthSq()>1e-12){B[j].add(edgeShift);moved=true;}
      }
      if(!moved)break;
    }
  }

  // 握把避让:握把整根是刚体、跟着手走,以前完全不做碰撞,垂手时下半截插进裙子。
  // 以握持中心为支点转动握把方向,让木柄沿线的采样点都离开身体胶囊(握着它的那只手臂除外)。
  // 碰上立即转开;离开后按 handleRelease 秒的时间常数转回手腕给的方向,不会一下弹回去。最多偏离 handleClearMax。
  const hcAxis=new V3(), hcP=new V3(), hcBefore=new V3(), hcSum=new V3(), hcQ=new THREE.Quaternion(), hcTarget=new THREE.Quaternion();
  const hcOut={pos:new V3(),axis:new V3(),up:new V3(),raw:null,side:null}, hcRaw={pos:new V3(),axis:new V3(),up:new V3()};
  const hcState={q:new THREE.Quaternion(),angle:0};
  S.handleClear={angle:0,hits:0,frames:0,maxAngle:0,gripInside:0,residual:0};
  // 某个点陷进身体胶囊多深(不推动它;诊断用)
  const probeP=new V3();
  function insideDepth(p,pad){probeP.copy(p);collide(probeP,pad);return probeP.distanceTo(p);}
  function clearHandleAxis(pos,axis,out,side){
    const k=P.handleK*P.U, gs=P.gripS*k, rad=Math.max(.008,handleSpan.r*k*(P.handleRadiusK??1));
    out.copy(axis);
    if(!colliders.length)return 0;
    skipArm=side;
    let hit=0;
    for(let it=0;it<6;it++){
      hcSum.set(0,0,0);let any=false;
      for(let i=0;i<=8;i++){
        // 采样从转环一端(t=lo)到柄尾(t=hi);s 是到握持中心的有符号距离(沿 axis),握持处附近 3 cm 不采
        const t=(handleSpan.lo+(handleSpan.hi-handleSpan.lo)*i/8)*k, sd=gs-t;
        if(Math.abs(sd)<.03)continue;
        hcP.copy(pos).addScaledVector(out,sd);hcBefore.copy(hcP);
        collide(hcP,rad);
        hcP.sub(hcBefore);
        if(hcP.lengthSq()>1e-12){any=true;hcSum.addScaledVector(hcP,1/sd);}
      }
      if(!any)break;
      hit=1;out.add(hcSum).normalize();
    }
    skipArm=null;
    return hit;
  }
  function clearHandle(grip,dt){
    if(P.handleClear===false||!colliders.length)return grip;
    const side=grip.side||S.holdSide||null;
    const hit=clearHandleAxis(grip.pos,grip.axis,hcAxis,side);
    // 目标修正量(从手腕给的方向转到避让后的方向),限制最大角度
    hcTarget.setFromUnitVectors(grip.axis,hcAxis);
    let angle=2*Math.acos(Math.min(1,Math.abs(hcTarget.w)));
    const max=P.handleClearMax??deg(75);
    if(angle>max){hcTarget.slerp(hcQ.identity(),1-max/angle);angle=max;}
    // handleClearRate(弧度/秒,第六轮):避让转动限角速度(以前碰上立即转开,一帧最多 75°,杆头一跳十几厘米)
    if(P.handleClearRate>0){
      const lim=P.handleClearRate*dt,want=hit&&angle>=hcState.angle?Infinity:(1-Math.exp(-dt/(P.handleRelease??.08)))*hcState.q.angleTo(hcTarget);
      hcState.q.rotateTowards(hcTarget,Math.min(lim,want));hcState.angle=2*Math.acos(Math.min(1,Math.abs(hcState.q.w)));
    }
    else if(hit&&angle>=hcState.angle){hcState.q.copy(hcTarget);hcState.angle=angle;}
    else{hcState.q.slerp(hcTarget,1-Math.exp(-dt/(P.handleRelease??.08)));hcState.angle=2*Math.acos(Math.min(1,Math.abs(hcState.q.w)));}
    const hc=S.handleClear;hc.angle=hcState.angle;hc.frames++;if(hit)hc.hits++;hc.maxAngle=Math.max(hc.maxAngle,hcState.angle);
    if(P.handleTrace){skipArm=side;hc.gripInside=Math.max(hc.gripInside,insideDepth(grip.pos,0));
      // 转完以后杆身还剩多深
      const k=P.handleK*P.U,gs=P.gripS*k;hcSum.copy(grip.axis).applyQuaternion(hcState.q);
      for(let i=0;i<=8;i++){const sd=gs-(handleSpan.lo+(handleSpan.hi-handleSpan.lo)*i/8)*k;if(Math.abs(sd)<.03)continue;hcP.copy(grip.pos).addScaledVector(hcSum,sd);hc.residual=Math.max(hc.residual,insideDepth(hcP,0));}
      skipArm=null;}
    hcOut.pos.copy(grip.pos);hcOut.axis.copy(grip.axis).applyQuaternion(hcState.q).normalize();hcOut.up.copy(grip.up).applyQuaternion(hcState.q);hcOut.side=side;
    hcOut.raw=null;
    if(grip.raw){
      hcRaw.pos.copy(grip.raw.pos);hcRaw.axis.copy(grip.raw.axis).applyQuaternion(hcState.q).normalize();hcRaw.up.copy(grip.raw.up).applyQuaternion(hcState.q);
      hcOut.raw=hcRaw;
    }
    return hcOut;
  }

  // 绳子管子:沿 S.R 节点 + 五金件起点画一根细管
  const RSIDES = 8, RSAMP = 48, ropeR = 0.0045;
  const ropePos = new Float32Array((RSAMP + 1) * RSIDES * 3), ropeNor = new Float32Array((RSAMP + 1) * RSIDES * 3);
  { const idx = [];
    for (let i = 0; i < RSAMP; i++) for (let k = 0; k < RSIDES; k++) {
      const a = i * RSIDES + k, b = i * RSIDES + (k + 1) % RSIDES, c = a + RSIDES, d = b + RSIDES;
      idx.push(a, c, b, b, c, d);
    }
    ropeTube.geometry.setIndex(idx);
    ropeTube.geometry.setAttribute("position", new THREE.BufferAttribute(ropePos, 3));
    ropeTube.geometry.setAttribute("normal", new THREE.BufferAttribute(ropeNor, 3));
  }
  const ropeCurve = new THREE.CatmullRomCurve3(S.R.map((p) => p.clone()), false, "centripetal");
  function updateRopeTube() {
    ropeCurve.points.forEach((p, i) => p.copy(S.Rv[i]));
    let nrm = new V3(0, 0, 1), prevT = null;
    const p = new V3(), t = new V3(), b = new V3();
    for (let i = 0; i <= RSAMP; i++) {
      const u = i / RSAMP;
      // Parameter sampling avoids stale cached arc lengths after control points move.
      ropeCurve.getPoint(u, p); ropeCurve.getTangent(u, t);
      if(i>1)collide(p,ropeR);
      if (prevT) transport(nrm, nrm, prevT, t);
      perp(nrm, t); b.crossVectors(t, nrm);
      prevT = (prevT || new V3()).copy(t);
      for (let k = 0; k < RSIDES; k++) {
        const a = (k / RSIDES) * Math.PI * 2, ca = Math.cos(a), sa = Math.sin(a), o = (i * RSIDES + k) * 3;
        const nx = nrm.x * ca + b.x * sa, ny = nrm.y * ca + b.y * sa, nz = nrm.z * ca + b.z * sa;
        ropeNor[o] = nx; ropeNor[o + 1] = ny; ropeNor[o + 2] = nz;
        ropePos[o] = p.x + nx * ropeR; ropePos[o + 1] = p.y + ny * ropeR; ropePos[o + 2] = p.z + nz * ropeR;
      }
    }
    ropeTube.geometry.attributes.position.needsUpdate = true;
    ropeTube.geometry.attributes.normal.needsUpdate = true;
    ropeTube.geometry.computeBoundingSphere();
  }

  // A brief display correction is intentionally separate from setGuide. It
  // must approach actual pixels without storing energy in A/Ap, R/Rp or B/Bp.
  const cueOffset=new V3(),cueGoal=new V3(),cueTest=new V3(),cueDelta=new V3(),cueAnchor=new V3(),cueMat=new M4();
  const cuePoint=new V3(),cueLink=new V3(),cueAB=new V3(),cueNearest=new V3(),cueRel=new V3();
  const cuePreviousBase=new V3(),cuePreviousShown=new V3(),cueCurrentBase=new V3();
  const viewRopeFit=new ViewRopeFit();
  const glueForFit=new V3();
  const residualDesired=new V3(), residualCarry=new V3(), residualStep=new V3(), residualTrial=new V3(), residualBest=new V3();
  let residualActive=false;
  let cueIK=false;
  let cueHadPrevious=false,cueHadSwing=false,cueHistory=false;
  S.foregroundView=null;
  function cueClearance(p,radius){
    let gap=p.y-P.floor-radius;
    for(const col of colliders){
      cueAB.subVectors(col.b,col.a);
      const u=Math.max(0,Math.min(1,cueRel.subVectors(p,col.a).dot(cueAB)/Math.max(cueAB.lengthSq(),1e-9)));
      const r=col.r+(col.r2!=null?u*(col.r2-col.r):0);
      gap=Math.min(gap,p.distanceTo(cueNearest.copy(col.a).addScaledVector(cueAB,u))-r-radius);
    }
    return gap;
  }
  function resetCue(){
    cueOffset.set(0,0,0);cueHadPrevious=cueHadSwing=false;cueIK=false;residualActive=false;S.foregroundView=null;
  }
  function applyViewCue(base,dt,cue,grip){
    S.foregroundView=null;S.viewRopeFitAtTick=false;S.residualAtTick=null;S.residualAudit=null;
    const rejection={};let rejected="none";
    if((!cue&&!cueHadPrevious)||!S.inited)return base;
    const liveExtension=cue?.kind==="extended-tip";
    const useResidual=P.viewResidualStep>0&&P.viewRopeFit>0&&(liveExtension||residualActive);
    const fading=useResidual&&residualActive&&!liveExtension;
    const tryIK=P.viewRopeFit>0&&(liveExtension||(!cue&&cueIK)||fading);
    let fitted=null,fitFirst=3;

    // Compare dye/face detection to the visible marked head, not to the
    // articulated rope pin. Bias is translation-only, after orientation.
    const visualCenter=liveExtension&&P.extensionAnchorCenter===true;
    const cx=visualCenter?base.elements[12]*P.U-viewAnchor.x:0;
    const cy=visualCenter?base.elements[13]*P.U-viewAnchor.y:0;
    const lease=tryIK&&P.viewLeaseStart>0&&liveExtension&&Number.isFinite(cue.age)?
       1-(1-(P.viewLeaseFloor||.40))*sst(P.viewLeaseStart,46,cue.age):1;
    const maxView=liveExtension?(tryIK?P.viewRopeFit*lease:P.extensionMaxCap||.055):.055;
    const cap=Math.max(0,Math.min(liveExtension?(tryIK?P.viewRopeFit:P.extensionMaxCap||P.foregroundViewCap||.055):(P.foregroundViewCap||.055),maxView));
    cueGoal.set(0,0,0);
    if(cue){
      const {a,b,c,d}=cue.camera,[u,v]=cue.image;
      const dx=(u-b)/a-viewAnchor.x-cx,dy=(v-d)/c-viewAnchor.y-cy;
      const err=Math.hypot(dx,dy);
      // A large image mismatch is unresolved identity/depth, not permission
      // to drag the display through the person. A nearly taut tether wins too.
      if(err>=.012&&err<=(liveExtension?(P.extensionMaxError||.40):.40)&&Number.isFinite(err)){
        if(cue.kind==="confirmed-turn"||cue.kind==="proved-swing"){
          // A head already ahead on the outgoing swing shouldn't be pulled
          // backwards simply because the latest confirmed point is behind.
          const vx=cue.dir[0]/a,vy=cue.dir[1]/(c*cue.ratio),len=Math.hypot(vx,vy);
          const ux=vx/len,uy=vy/len,along=dx*ux+dy*uy;
          const swing=cue.kind==="proved-swing";
          const threshold=swing?.035:.135;
          const alongThreshold=swing?.020:.045;
          if(err>=threshold&&along>alongThreshold)cueGoal.set(ux,uy,0).multiplyScalar(Math.min(
              swing?Math.min(cap,P.swingViewCap??.037):cap,(swing?.68:.82)*along));
        }else cueGoal.set(dx,dy,0).clampLength(0,cue.kind==="extended-tip"?Math.min(tryIK?P.viewRopeFit:(P.extensionMaxCap||.038),cap):cap).multiplyScalar(.82);
      }
    }
    if(fading)cueGoal.set(0,0,0);
    if(!Number.isFinite(dt)||dt<.010||dt>.027||easing){
      resetCue();return base;
    }
    const governed=cue?.kind==="proved-swing"||cue?.kind==="extended-tip"||(!cue&&cueHadSwing);
    // Across a fast real swing, a small tracking correction must not
    // manufacture a larger visual hop on top of the already fast solver.
    const baseStep=cueHistory?viewAnchor.distanceTo(cuePreviousBase):0;
    let stepLimit=governed&&cueHistory?Math.max(.106,baseStep):Infinity;
    if(useResidual&&cueHistory)stepLimit=Math.min(stepLimit,baseStep+P.viewResidualStep);
    if(P.viewStepExtra>0&&tryIK&&cueHistory)
      stepLimit=Math.min(stepLimit,baseStep+P.viewStepExtra);
    const shorten=tryIK?Math.min(.021,(P.viewRopeSpeed||1.20)*dt):
      Math.min(governed?.010:.013,(governed?.63:.77)*dt);
    const d0=grip.distanceTo(viewAnchor), ropeLimit=segR()*NR+segHW();
    // In a taut swing, discard the outward part of the cue rather than
    // lengthening the tether or throwing out valid sideways information.
    const xy=Math.sqrt(Math.max(0,Math.max(ropeLimit,d0)**2-(viewAnchor.z-grip.z)**2));
    const limitXY=(delta)=>{
      const x=viewAnchor.x-grip.x,y=viewAnchor.y-grip.y;
      let px=x+delta.x,py=y+delta.y,r=Math.hypot(px,py);
      if(useResidual&&P.viewResidualDepth>0&&(fading||Math.abs(cueOffset.z)>1e-8)){
        // Small unobserved depth is a render-only tether feasibility degree
        // of freedom, not a captured 3D coordinate or physical impulse.
        const z=viewAnchor.z-grip.z,reach=Math.max(ropeLimit,d0);
        const length=Math.hypot(px,py,z+delta.z);
        if(length>reach&&length>1e-8){
          const k=reach/length;
          delta.set(px*k-x,py*k-y,Math.max(-P.viewResidualDepth,Math.min(P.viewResidualDepth,(z+delta.z)*k-z)));
        }
        px=x+delta.x;py=y+delta.y;r=Math.hypot(px,py);
        const xyDepth=Math.sqrt(Math.max(0,reach*reach-(z+delta.z)**2));
        if(r>xyDepth&&r>1e-8){delta.x=px*xyDepth/r-x;delta.y=py*xyDepth/r-y;}
      }else if(r>xy&&r>1e-8)delta.set(px*xy/r-x,py*xy/r-y,0);
      return delta;
    };
    limitXY(cueGoal);
    cueDelta.subVectors(cueGoal,cueOffset).clampLength(0,shorten);
    limitXY(cueTest.copy(cueOffset).add(cueDelta));
    if(cueTest.lengthSq()<1e-8){resetCue();return base;}
    const beforeClear=viewClearance(base), margin=Math.min(0,beforeClear);
    const link=S.Rv[NR].distanceTo(viewAnchor);
    const lastRope=S.Rv[NR],prevRope=S.Rv[NR-1];
    function safe(){
      fitted=null;rejected="none";
      cueAnchor.copy(viewAnchor).add(cueTest);
      if(cueAnchor.distanceTo(cuePreviousShown)>stepLimit+1e-7){rejected="step";return false;}
      if(grip.distanceTo(cueAnchor)>Math.max(ropeLimit,d0)+.001){rejected="reach";return false;}
      cueMat.copy(base);cueMat.elements[12]+=cueTest.x/P.U;cueMat.elements[13]+=cueTest.y/P.U;cueMat.elements[14]+=cueTest.z/P.U;
      if(viewClearance(cueMat)<margin-.0008){rejected="head-contact";return false;}
      if(tryIK&&(fitted=viewRopeFit.fit(S.Rv,fitFirst,viewAnchor,cueAnchor,segR(),segHW(),cueClearance,
             Math.min(.16,Math.max(.08,cueTest.length()*1.27)),.003,
             (S.showOn||displayBack)?glueForFit.subVectors(grip,S.Rv[0]):null,ROPE_EASE)))return true;
      rejected="rope-fit";
      if(cuePoint.copy(lastRope).addScaledVector(cueTest,.84).distanceTo(cueAnchor)>Math.max(segHW(),link)+.0015)return false;
      if(cueLink.copy(prevRope).addScaledVector(cueTest,.54).distanceTo(cuePoint)>prevRope.distanceTo(lastRope)+.003)return false;
      // Probe the affected last rope segment and fitting before either is
      // moved. viewNodes also checks the translated neck/body after blending.
      for(const f of [.25,.5,.75,1]){
        cuePoint.lerpVectors(prevRope,lastRope,f);
        const prev=cueClearance(cuePoint,.009);
        cuePoint.addScaledVector(cueTest,.54+.30*f);
        if(cueClearance(cuePoint,.009)<Math.min(0,prev)-.0008)return false;
        cuePoint.lerpVectors(lastRope,viewAnchor,f);
        const hw=cueClearance(cuePoint,.009);
        cuePoint.addScaledVector(cueTest,.84+.16*f);
        if(cueClearance(cuePoint,.009)<Math.min(0,hw)-.0008)return false;
      }
      return true;
    }
    function photoError(){
      const {a,b,c,d}=cue.camera,[u,v]=cue.image;
      const error=q=>Math.hypot((a*(q.x+cx)+b-u)/Math.abs(a),(c*(q.y+cy)+d-v)/Math.abs(c));
      return [error(viewAnchor),error(cueAnchor)];
    }
    let usedCue=cue;
    if(useResidual){
      // Continuity is a constraint on feasible render offsets, not a binary
      // gate that releases the entire last offset. When a reliable image
      // stops, only taper the applied displacement: the PBD trajectory is
      // still current, so never retain the actual point from the old image.
      const deltaBound=P.viewResidualDelta||.014;
      residualDesired.copy(cueTest);
      residualCarry.copy(cueOffset);
      const mag=residualCarry.length();
      residualCarry.multiplyScalar(mag>0?Math.max(0,1-(P.viewResidualDecay||.75)*dt/mag):0);
      let applied=false,fromImage=false;
      function trial(v,fromPhoto){
        cueTest.copy(v);
        residualStep.subVectors(cueTest,cueOffset).clampLength(0,deltaBound);
        limitXY(cueTest.copy(cueOffset).add(residualStep));
        // The moving attachment can force a larger minimal reach projection.
        // Enforce visible step separately; do not reset solely on the offset change.
        if(!safe()){rejection[rejected]=(rejection[rejected]||0)+1;return false;}
        if(fromPhoto){
          const [before,after]=photoError();
          if(after>before-1e-7){rejection.photo=(rejection.photo||0)+1;return false;}
        }else if(cueTest.length()>mag+.00001)return false;
        return true;
      }
      if(liveExtension&&cueGoal.lengthSq()>1e-8){
        for(const w of [1,.70,.40,.18]){
          residualTrial.lerpVectors(cueOffset,residualDesired,w);
          if(trial(residualTrial,true)){applied=fromImage=true;break;}
        }
      }
      if(!applied&&mag>1e-8){
        // A nearly taut or newly obstructed tether may rule out the first
        // choice. Sample feasible decays before falling back to its solve.
        for(const w of [1,.72,.38,.12,1.28,1.54,2,3,4,6,0]){
          residualTrial.lerpVectors(cueOffset,residualCarry,w);
          if(trial(residualTrial,false)){applied=true;break;}
        }
      }
      if(!applied&&mag>1e-8){
        // Position continuity is soft; collision/reach remain hard. Search
        // the least-jumping feasible decay before dropping all compensation.
        const savedLimit=stepLimit;
        stepLimit=Math.max(savedLimit,cuePreviousShown.distanceTo(viewAnchor));
        let best=stepLimit;
        for(const retain of [.92,.80,.65,.50,.35,.20,.10,.04]){
          cueTest.copy(cueOffset).multiplyScalar(retain);
          limitXY(cueTest);
          if(cueTest.length()>mag+.00001||!safe())continue;
          const jump=cueAnchor.distanceTo(cuePreviousShown);
          if(jump<best-1e-6){best=jump;residualBest.copy(cueTest);}
        }
        // The feasible region is not necessarily on the ray of the old
        // offset. Search nearby tangential decays as well as its closest
        // point to the last rendered head, keeping magnitude non-increasing.
        residualDesired.subVectors(cuePreviousShown,viewAnchor);residualDesired.z=0;
        residualDesired.clampLength(0,mag);
        for(const origin of [residualDesired,cueOffset]){
          for(const angle of [0,-.26,.26,-.52,.52,-1.05,1.05]){
            const ca=Math.cos(angle),sa=Math.sin(angle);
            for(const scale of [1,.65,.32]){
              cueTest.set((origin.x*ca-origin.y*sa)*scale,(origin.x*sa+origin.y*ca)*scale,0);
              limitXY(cueTest);
              if(cueTest.length()>mag+.00001||!safe())continue;
              const jump=cueAnchor.distanceTo(cuePreviousShown);
              if(jump<best-1e-6){best=jump;residualBest.copy(cueTest);}
            }
          }
        }
        if(best<stepLimit-1e-6){
          cueTest.copy(residualBest);
          if(safe())applied=true;
        }
        stepLimit=savedLimit;
      }
      if(P.viewResidualAudit)S.residualAudit={rejection,applied,offset:cueOffset.toArray(),candidate:cueTest.toArray(),liveExtension,base:viewAnchor.toArray(),last:cuePreviousShown.toArray(),margin};
      if(!applied||cueTest.lengthSq()<1e-8){resetCue();return base;}
      if(!fromImage)usedCue=null;
      S.residualAtTick=fromImage?"measured":"decay";
      residualActive=true;
    }else{
      if(!safe()){
        // Stay closer to the unconstrained solve only if both states clear
        // the current torso/floor. A moving hand can force immediate release.
        limitXY(cueTest.multiplyScalar(.5));
        if(!safe()){resetCue();return base;}
      }
    }
    if(usedCue){
      const {a,c}=usedCue.camera;
      const [before,after]=photoError();
      if(after>before||((usedCue.kind==="confirmed-turn"||usedCue.kind==="proved-swing")&&
          cueTest.x*a*usedCue.dir[0]+cueTest.y*c*usedCue.ratio*usedCue.dir[1]<=0)){resetCue();return base;}
      S.foregroundView={t:usedCue.t,before,after,m:cueTest.length(),carried:false,kind:usedCue.kind||"foreground"};
    }else S.foregroundView={t:null,before:null,after:null,m:cueTest.length(),carried:true};
    cueOffset.copy(cueTest);cueHadPrevious=true;cueHadSwing=governed;cueIK=!!fitted;
    if(fitted){
      for(let i=fitFirst+1;i<=NR;i++)S.Rv[i].copy(fitted[i]);
      S.viewRopeFitAtTick=true;
      S.viewRopeFits=(S.viewRopeFits||0)+1;
    }else for(let i=Math.max(2,NR-3);i<=NR;i++){
      const j=NR-i,weight=[.84,.54,.30,.12][j];
      S.Rv[i].addScaledVector(cueOffset,weight);
    }
    viewAnchor.copy(cueAnchor);
    return cueMat;
  }
  function pose(cue) {
    group.updateMatrixWorld(true);
    // 握把:Y = 转环 → 柄尾,按 handleK 放大到手握的尺寸(以转环为中心)
    const hsw = S.showOn ? S.show.sw : S.sw, hup = S.showOn ? S.show.up : S.up;
    _y.copy(S.showOn ? S.show.hv : S.hv).negate();
    _hs.makeScale(P.handleK, P.handleK, P.handleK);
    poseBone("handle", frameInto(_G, toM(_m, hsw), _y, hup).multiply(_hs).multiply(HANDLE_REST_INV));
    // The connector and rendered rope use the same interpolation as the head.
    prepareDisplayStep();
    if(P.contactEase){
      chooseEasedAnchor();
      easePrev.copy(viewAnchor);easePrevOK=true;
    }
    for(let i=0;i<=NR;i++){S.Rv[i].copy(S.R[i]);if(displayBack)S.Rv[i].lerp(easing?easeSnapshot.r[i]:priorRope[i],displayBack);}
    const dt=S.lastDt||1/60;
    const base=visibleHead(dt);
    cueCurrentBase.copy(viewAnchor);
    const M=applyViewCue(base,dt,cue,hsw);
    cuePreviousBase.copy(cueCurrentBase); cuePreviousShown.copy(viewAnchor); cueHistory=true;
    // 下巴端五金件:从最后一个绳节指向下巴挂点
    _y.subVectors(viewAnchor, S.Rv[NR]).normalize();
    _z.copy(latR); perp(_z, _y);
    poseBone("rope", frameInto(_G, toM(_m, S.Rv[NR]), _y, _z).multiply(HW_REST_INV));
    S.displayHeadM=M;
    poseBone("head", _G.copy(M).multiply(HEAD_REST_INV));
    const F = bodyFrames(dt,M);
    // 龙身:沿身体方向拉长 bodyK 倍;绸面宽度(骨骼 Z 方向)放宽 widthK 倍,接龙头的前几节逐渐放宽
    for (let j = 0; j < rig.body.names.length; j++) {
      const wk = 1 + (P.widthK - 1) * sst(0, 3, j);
      const length = j < NB-1 ? Bv[j].distanceTo(Bv[j+1]) : Bv[j-1].distanceTo(Bv[j]);
      _bs.makeScale(1, THREE.MathUtils.clamp(length / (SEG*P.U), .45, P.bodyK*1.2), wk);
      poseBone(rig.body.names[j], _G.copy(F[j]).multiply(_bs).multiply(BODY_REST_INV[j]));
    }
    const back = new V3(1, 0, 0).applyMatrix3(new THREE.Matrix3().setFromMatrix4(M));
    let tas=S.T;
    if(M!==S.headM){
      tas=viewTassel;
      for(let i=0;i<2;i++)pinPoint(tas[i],tasPins[i],M);
      viewProbe.copy(S.T[1]);if(displayBack)viewProbe.lerp(easing?easeSnapshot.t[1]:priorTassel[1],displayBack);
      viewPos.subVectors(tas[1],viewProbe);
      for(let i=2;i<NT;i++){
        tas[i].copy(S.T[i]);if(displayBack)tas[i].lerp(easing?easeSnapshot.t[i]:priorTassel[i],displayBack);
        tas[i].addScaledVector(viewPos,Math.max(0,(5-i)/4));
      }
      protectSurface(tas,2,.016,1);
    }
    for (let i = 0; i < rig.tassel.names.length; i++)
      poseBone(rig.tassel.names[i], frameInto(_G, toM(_m, tas[i]), _d.subVectors(tas[i + 1], tas[i]), back).multiply(TAS_REST_INV[i]));
    // 绳子从(画出来的)握把顶端开始。握把直接跟手、绳子的物理跟的是平滑过的位置,两者差出来的那一点分摊到头几节绳子上
    // (越靠近握把挪得越多),不然握把顶端会有一个直角小折
    if(S.showOn||displayBack) {
      _keep.subVectors(hsw,S.Rv[0]);
      for(let i=0;i<ROPE_EASE;i++) {const w=1-i/ROPE_EASE;S.Rv[i].addScaledVector(_keep,w*w);}
    }
    // Unity receives Rv, not the JS tube vertices. Protect the transmitted path too.
    protectSurface(S.Rv,2,.009,2);
    // ropeFace(第六轮):画出来的绳子在头前半边、从镜头看挡脸的节点平滑推开(同龙身 faceClearView 的映射),两端 ends 节渐弱、挂点不动
    if (P.ropeFace) {
      const hc = colliders.find((c) => c.part === "head");
      if (hc) {
        const RF = P.ropeFace, cx = (hc.a.x + hc.b.x) / 2, cy = (hc.a.y + hc.b.y) / 2, cz = (hc.a.z + hc.b.z) / 2, r = hc.r + hc.a.distanceTo(hc.b) / 2, R = r + (RF.pad ?? 0.02);
        const E = RF.ends ?? 2;
        for (let i = 1; i < NR; i++) {
          const p = S.Rv[i], wz = sst(cz - r, cz, p.z) * Math.min(1, i / E, (NR - i) / E); if (wz <= 0) continue;
          const dx = p.x - cx, dy = p.y - cy, d = Math.hypot(dx, dy); if (d >= 2 * R) continue;
          const ux = d > 1e-6 ? dx / d : 0, uy = d > 1e-6 ? dy / d : 1, nd = d + (R + d * d / (4 * R) - d) * wz;
          p.x = cx + ux * nd; p.y = cy + uy * nd;
        }
      }
    }
    // Native mode already draws its own rope; do not rebuild an invisible JS mesh.
    if(P.renderRope!==false)updateRopeTube();
  }

  // ---------------- 每帧:grip = {pos, axis(指向转环一端), up} 世界坐标
  const _swTo = new V3(), _swFrom = new V3(), _keep = new V3();
  const ROPE_EASE = Math.min(6, NR); S.Rv = mk(NR + 1);   // Rv:画出来的绳子节点(给外面取用)
  let physicsClock = 0;
  const evidenceStart=new V3(), evidenceSolve=new V3(), evidenceFinal=new V3(), evidenceAxis=new V3(), evidenceCurrent=new V3();
  const physicsEvidence={initialised:false,teleport:0,pivot:0,solve:0,final:0,noseDeg:0,headAxisDeg:0,integrate:0,constraints:0,subContact:0,guide:0,limited:0,coneOver:0,coneApplied:0};
  S.coneRepairs=0;
  S.physicsEvidence=null;
  S.delayedDepthFrames=0;
  let usedDelayDepth=false;
  function update(dt, grip, guide = null, cue = null) {
    dt = Math.min(Math.max(dt, 1 / 240), 1 / 20);
    S.holdSide = grip.side || null;
    grip = clearHandle(grip, dt);
    if(P.contactSource)sourceMm.fill(0);
    usedDelayDepth=false;
    S.lastDt = dt; if(P.trace) S.trace=[];
    fastContact=P.fastContact===true;countWork=P.contactWork===true;
    if(fastContact)prepareCapsules();
    const evidence=(P.evidence||P.contactEase)?physicsEvidence:null;
    S.physicsEvidence=evidence;
    if(evidence){
      evidence.initialised=!S.inited;evidence.teleport=0;evidence.coneOver=0;evidence.coneApplied=0;evidenceStart.copy(S.nose);evidenceAxis.subVectors(S.C,S.A);
      phaseSum.fill(0);evidence.limited=S.visualClamp.n;
    }
    const gs = P.gripS * P.handleK * P.U;                      // 握持中心到转环(米)
    _swTo.copy(grip.pos).addScaledVector(grip.axis, gs);
    S.hv.copy(grip.axis); S.up.copy(grip.up);
    // grip.raw(可选):没有平滑过的握持位置,只用来“画”握把 —— 握把要一直在手里。
    // 传进来的 grip 是平滑过的(给绳子的物理用,免得一抖一抖),手动得快时它会落后手几厘米,握把就飘到手外面去了
    S.showOn = !!grip.raw;
    // showSmoothAxis(第六轮):画出来的杆子位置跟手(原始),方向用平滑 + 限速过的(原始方向每帧直接转向龙头目标,画出来一抽一抽)
    if (grip.raw) { S.show ||= { sw: new V3(), hv: new V3(), up: new V3() }; const ga = P.showSmoothAxis ? grip : grip.raw; S.show.sw.copy(grip.raw.pos).addScaledVector(ga.axis, gs); S.show.hv.copy(ga.axis); S.show.up.copy(ga.up); }
    if(!S.inited){clearEase();resetCue();cueHistory=false;}
    beginEase(guide);
    if (!S.inited) {BfOk=false;priorValid=false;reset(_swTo, grip.axis);RD?.invalidate();}
    _swFrom.copy(S.sw);
    if(evidence)evidence.pivot=_swFrom.distanceTo(_swTo);
    // 手瞬移(比如刚开始跟踪、跟丢后找回):整条龙跟着平移,避免被猛地一拽
    if (_swFrom.distanceTo(_swTo) > 0.6) {
      BfOk=false;
      _d.subVectors(_swTo, _swFrom);
      if(evidence)evidence.teleport=_d.length();
      for (const arr of [S.R, S.Rp, S.B, S.Bp, S.T, S.Tp]) for (const p of arr) p.add(_d);
      for (const p of [S.A, S.Ap, S.C, S.Cp]) p.add(_d);
      if (HT.ok) { HT.x += _d.x; HT.y += _d.y; }
      clearEase();resetCue();cueHistory=false;cue=null;
      _swFrom.copy(_swTo); _prevA.copy(S.A); S.speed = 0; S.rollOk = false; viewOriented=false; priorValid=false; RD?.invalidate();
    }
    coneOnWeak=guide?.heldPivot===true;
    S.guideHit = guide ? setGuide(guide) : setGuide(null);

    physicsClock = Math.min(physicsClock + dt, .075);
    const n = Math.floor((physicsClock+1e-9) / P.fixedStep), h = P.fixedStep;
    if(evidence)evidenceSolve.copy(S.A);
    const useRapier = RD && P.useRapier !== false && !guideK;
    if (useRapier && n > 0) {
      if (!rapierUsed) RD.invalidate();                           // 从 Verlet 切过来:按当前点重建
      RD.step(S, n, _swFrom, _swTo, colliders, (c) => P.rapierNoAvatar ? 0 : c.arm && c.side === S.holdSide ? 2 : 1, rapierHeadQ.setFromRotationMatrix(headFrame(S.headM)),
        P.interpolateDisplayStep ? () => { rapierTail(h, n - 1); saveDisplayStep(); } : null);
      if (globalThis.__rapierStats) globalThis.__rapierStats.r++;
      rapierTail(h, P.interpolateDisplayStep ? 1 : n);
      rapierUsed = true;
    } else if (!useRapier) {
      if (globalThis.__rapierStats && RD) globalThis.__rapierStats.v++;
      rapierUsed = false;
      for (let i = 0; i < n; i++) {
        if(i===n-1&&P.interpolateDisplayStep)saveDisplayStep();
        step(h, _swFrom, _swTo, i/n, (i+1)/n);
      }
    }
    if(evidence){
      evidence.solve=evidenceSolve.distanceTo(S.A);
      const size=i=>Math.hypot(phaseSum[i],phaseSum[i+1],phaseSum[i+2]);
      evidence.integrate=size(0);evidence.constraints=size(3);evidence.subContact=size(6);evidence.guide=size(9);
      evidence.limited=S.visualClamp.n-evidence.limited;
      evidenceFinal.copy(S.A);
    }
    physicsClock -= n*h;
    restDamp(dt);
    S.sw.copy(_swTo);
    if(usedDelayDepth)S.delayedDepthFrames++;
    steerNose(dt);
    if (!rapierUsed) collideHead();   // Rapier 自己处理碰撞;这里再挪点只改显示,刚体不知道,下一帧又被拉回去,来回抖
    if(evidence) {
      evidence.final=evidenceFinal.distanceTo(S.A);
      evidence.noseDeg=evidence.initialised?0:THREE.MathUtils.radToDeg(evidenceStart.angleTo(S.nose));
      evidence.headAxisDeg=evidence.initialised?0:THREE.MathUtils.radToDeg(evidenceAxis.angleTo(evidenceCurrent.subVectors(S.C,S.A)));
    }
    if(P.contactSource&&evidence)evidence.contactSourceMm=sourceMm;
    headFrame(S.headM);
    pose(cue);
  }

  group.add(ropeTube);
  ropeTube.position.set(0, 0, 0);
  ropeTube.scale.setScalar(1 / P.U);                           // 管子顶点是世界坐标(米),抵消龙的整体缩放
  return { group, update, reset: () => { S.inited = false; HT.ok = false; physicsClock = 0; priorValid=false; clearEase(); resetCue(); cueHistory=false; }, params: P, state: S, colliders, view: Bv,
           sizes: () => ({ rope: (Lrope + LHW) * P.U, seg: SEG * P.U, nb: NB, handle: [handleSpan.lo * P.handleK * P.U, handleSpan.hi * P.handleK * P.U, handleSpan.r * P.handleK * P.U], ribbonHalf: Math.max(...ribbonHalf) * P.U }), setScale(u) { P.U = u; group.scale.setScalar(u); ropeTube.scale.setScalar(1 / u); S.inited = false; } };
}
