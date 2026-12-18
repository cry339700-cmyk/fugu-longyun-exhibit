// 汉服人物(带骨骼的 glb)+ 动作重定向:MediaPipe 姿态 33 点 + 手部 21 点(世界坐标,米)→ 每根骨骼的旋转。
// 做法:每根骨骼在静止姿态下有一个“参考坐标系”(例如上臂:Y = 肩→肘,X = 肘关节转轴),从关键点算出同样定义的
// 目标坐标系,两者之差就是这根骨骼在世界里要转的量 R(R = 目标 · 静止⁻¹);再按父子关系换成局部旋转。
// 这样不会出现骨骼“拧麻花”,左右手、镜像也只是换一下关键点。
// 坐标:人物空间,米,Y 向上,+Z 朝观众,+X 是人物自己的左边(骨骼名后缀 _L)。
import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";

const V3 = THREE.Vector3, Q = THREE.Quaternion;
const b2t = (a) => new V3(a[0], a[2], -a[1]);                // Blender(Z 向上)→ three(Y 向上)
const sst = (a, b, x) => { const t = Math.min(Math.max((x - a) / (b - a), 0), 1); return t * t * (3 - 2 * t); };
const FINGERS = { thumb: [1, 2, 3, 4], index: [5, 6, 7, 8], middle: [9, 10, 11, 12], ring: [13, 14, 15, 16], pinky: [17, 18, 19, 20] };
const LM = { L: { sh: 11, el: 13, wr: 15, pinky: 17, index: 19, thumb: 21, hip: 23, knee: 25, ankle: 27, heel: 29, toe: 31 },
             R: { sh: 12, el: 14, wr: 16, pinky: 18, index: 20, thumb: 22, hip: 24, knee: 26, ankle: 28, heel: 30, toe: 32 } };
const FWD = new V3(0, 0, 1), UP = new V3(0, 1, 0), RIGHT = new V3(1, 0, 0);

// 坐标系 → 四元数。exact = 'y':Y 精确、X 由 xHint 正交化;'x':X 精确、Y 由 yHint 正交化
const _bx = new V3(), _by = new V3(), _bz = new V3(), _bm = new THREE.Matrix4();
function basisQ(out, x, y, exact = "y") {
  if (exact === "y") {
    _by.copy(y).normalize(); _bx.copy(x).addScaledVector(_by, -x.dot(_by));
    if (_bx.lengthSq() < 1e-10) _bx.set(1, 0, 0).addScaledVector(_by, -_by.x);
    _bx.normalize();
  } else {
    _bx.copy(x).normalize(); _by.copy(y).addScaledVector(_bx, -y.dot(_bx));
    if (_by.lengthSq() < 1e-10) _by.set(0, 1, 0).addScaledVector(_bx, -_bx.y);
    _by.normalize();
  }
  _bz.crossVectors(_bx, _by);
  return out.setFromRotationMatrix(_bm.makeBasis(_bx, _by, _bz));
}
const _iq = new Q();
const delta = (out, target, rest) => out.copy(target).multiply(_iq.copy(rest).invert());   // R = 目标 · 静止⁻¹

export async function loadAvatar(glbUrl, jointsUrl) {
  const [gltf, J] = await Promise.all([new GLTFLoader().loadAsync(glbUrl), fetch(jointsUrl).then((r) => r.json())]);
  const root = gltf.scene;
  root.traverse((o) => { if (o.isMesh) { o.frustumCulled = false; o.castShadow = true; o.receiveShadow = false; } });
  root.updateMatrixWorld(true);
  return new Avatar(root, J);
}

export class Avatar {
  // M = 模型参数(<人物>-model.json,可选):鞋底在脚踝 / 脚掌下方多少米、鼻尖比头骨高多少米。没有时用汉服少女的值
  constructor(root, J, M = {}) {
    this.root = root;
    this.model = M;
    this.hairTrace = process.env.HANFU_HAIR_TRACE === "1";
    this.hairParams = (() => { try { return JSON.parse(process.env.HANFU_HAIR_JSON || "{}"); } catch { return {}; } })();   // 头发物理调参(不设 = 默认值)
    this.soleAnkle = M.ankle_above_sole ?? 0.072; this.soleBall = M.ball_above_sole ?? 0.016; this.noseAboveHead = M.nose_above_head ?? 0.09;
    this.bones = {};
    root.traverse((o) => { if (o.isBone) this.bones[o.name] = o; });
    const B = this.bones;
    // 静止数据(人物空间)
    this.rest = {};
    const inv = root.matrixWorld.clone().invert(), m = new THREE.Matrix4();
    for (const [n, b] of Object.entries(B)) {
      const p = new V3(), q = new Q(), s = new V3();
      m.multiplyMatrices(inv, b.matrixWorld).decompose(p, q, s);
      this.rest[n] = { q, p, local: b.quaternion.clone(), head: J[n] ? b2t(J[n].head) : p, tail: J[n] ? b2t(J[n].tail) : p.clone().add(UP) };
    }
    { const top = B.hips.parent, p = new V3(), q = new Q(), s = new V3();   // 骨架对象本身(hips 的父节点)
      m.multiplyMatrices(inv, top.matrixWorld).decompose(p, q, s); this.topQ = q; }
    // 按层级排序(父在前)
    this.order = []; this.parent = {};
    const walk = (b, par) => { if (!b.isBone) return; this.order.push(b.name); this.parent[b.name] = par; b.children.forEach((c) => walk(c, b.name)); };
    walk(B.hips, null);
    // 这套重定向不认识的骨骼(福珑儿的掌骨、扭转骨、脸、头发、发饰、衣服辅助骨)保持相对父骨骼的静止姿态,跟着父骨骼刚性转动;
    // 汉服少女的骨骼全都认识,这个集合是空的,行为不变
    const DRIVEN = /^(hips|spine|spine_2|chest|chest_2|neck|head|hair_[1-4]|skirt_\d+_[12]|sleeve_[LR]|shoulder_[LR]|upper_arm_[LR]|forearm_[LR]|hand_[LR]|(thumb|index|middle|ring|pinky)[123]_[LR]|thigh_[LR]|shin_[LR]|foot_[LR])$/;
    this.followSet = new Set(this.order.filter((n) => !DRIVEN.test(n) && this.parent[n]));
    // 头发骨链物理(福珑儿:高马尾 12 股 R12_wave、刘海 / 鬓发 / 卷发)。按父子顺序排好,每节记链上的深度
    const HAIR = /^(R12_wave_\d+_\d+|hair_(fringe|temple|curl)_.+)$/;
    const hairBones = this.order.filter((n) => HAIR.test(n) && this.followSet.has(n));
    if (hairBones.length) {
      const set = new Set(hairBones);
      for (const n of hairBones) this.followSet.delete(n);
      this.hc = { bones: hairBones.map((n) => {
        let depth = 0; for (let q = this.parent[n]; set.has(q); q = this.parent[q]) depth++;
        const long = /^R12_wave/.test(n);                     // 马尾发束(长、垂在背后)/ 脸边发丝(短、要保持形状)
        return { n, par: this.parent[n], depth, long, L: this.rest[n].tail.distanceTo(this.rest[n].head),
                 p: new V3(), pp: new V3(), h: new V3(), minHead: 0, minBody: 0 };
      }), ok: false, clock: 0, prevRoot: new V3(), rootOk: false };
      this.hcIndex = Object.fromEntries(this.hc.bones.map((b, i) => [b.n, i]));
      // 碰撞体:头部球(导出时量的,相对 head 骨骼头部;没有就用头骨长度估)、躯干胶囊(胯 → 颈)
      const hc = M.head_center ? b2t(M.head_center) : new V3(0, 0.2, 0);
      this.hc.headOff = hc; this.hc.headR = M.head_r ?? 0.18; this.hc.torsoR = M.clear_torso_r ?? 0.12;
    }
    this.R = Object.fromEntries(this.order.map((n) => [n, new Q()]));
    this.W = Object.fromEntries(this.order.map((n) => [n, new Q()]));     // 当前世界旋转(人物空间)
    this.dirRest = (n) => this.rest[n].tail.clone().sub(this.rest[n].head).normalize();
    const H = (n) => this.rest[n].head, T = (n) => this.rest[n].tail;
    // ---- 静止参考坐标系
    this.restF = {};
    const sh = (s) => H(`upper_arm_${s}`);
    const mid = (a, b) => a.clone().add(b).multiplyScalar(0.5);
    const hipMid = mid(H("thigh_L"), H("thigh_R")), shMid = mid(sh("L"), sh("R"));
    this.restF.hips = basisQ(new Q(), H("thigh_L").clone().sub(H("thigh_R")), UP, "x");
    this.restF.chest = basisQ(new Q(), sh("L").clone().sub(sh("R")), shMid.clone().sub(hipMid), "y");
    this.restF.head = basisQ(new Q(), RIGHT, new V3(0, 1, 0.32).normalize(), "x");   // 鼻尖比耳朵低约 18°(看正前方时)
    this.hinge = {};
    for (const s of ["L", "R"]) {
      const du = this.dirRest(`upper_arm_${s}`), df = this.dirRest(`forearm_${s}`);
      const hb = du.clone().cross(FWD).normalize();             // 肘关节转轴:前臂朝前弯
      this.hinge[`arm_${s}`] = hb;
      this.restF[`upper_arm_${s}`] = basisQ(new Q(), hb, du);
      this.restF[`forearm_${s}`] = basisQ(new Q(), hb, df);
      const dt = this.dirRest(`thigh_${s}`), ds = this.dirRest(`shin_${s}`);
      const kb = dt.clone().cross(FWD.clone().negate()).normalize();   // 膝关节转轴:小腿朝后弯
      this.hinge[`leg_${s}`] = kb;
      this.restF[`thigh_${s}`] = basisQ(new Q(), kb, dt);
      this.restF[`shin_${s}`] = basisQ(new Q(), kb, ds);
      // 手:Y = 手腕 → 中指根,X = 小指根 → 食指根
      const across = H(`index1_${s}`).clone().sub(H(`pinky1_${s}`));
      this.restF[`hand_${s}`] = basisQ(new Q(), across, H(`middle1_${s}`).clone().sub(H(`hand_${s}`)));
      // 掌心法线(指向掌心一侧:拇指尖在这一侧)
      const n = H(`index1_${s}`).clone().sub(H(`hand_${s}`)).cross(H(`pinky1_${s}`).clone().sub(H(`hand_${s}`))).normalize();
      if (n.dot(T(`thumb3_${s}`).clone().sub(H(`hand_${s}`))) < 0) n.negate();
      this[`palmN_${s}`] = n;
      this[`across_${s}`] = across.clone().normalize();
    }
    // 弯手指用的转轴(静止,世界):d × 掌心法线 → 绕它转正角 = 朝掌心弯
    this.curl = {};
    for (const s of ["L", "R"]) for (const f of Object.keys(FINGERS)) for (let k = 1; k <= 3; k++) {
      const n = `${f}${k}_${s}`; if (!B[n]) continue;
      this.curl[n] = this.dirRest(n).clone().cross(this[`palmN_${s}`]).normalize();
    }
    // 握把(给甩龙):握持中心 = 手掌中间偏掌心一侧;握把方向 = 小指 → 食指一侧(转环在虎口上方)
    this.grip = {};
    for (const s of ["L", "R"]) {
      const c = H(`hand_${s}`).clone().lerp(H(`middle1_${s}`), 0.62).addScaledVector(this[`palmN_${s}`], this.model.grip_palm ?? 0.024);   // 往掌心偏(福珑儿手小一半,按比例)
      const qi = this.rest[`hand_${s}`].q.clone().invert();
      this.grip[s] = { local: c.clone().sub(this.rest[`hand_${s}`].p).applyQuaternion(qi), axis: this[`across_${s}`].clone().applyQuaternion(qi),
                       up: this[`palmN_${s}`].clone().applyQuaternion(qi) };
    }
    // 马尾钟摆
    // (2 节的旧模型、4 节的新模型都可以)
    this.hairN = ["hair_1", "hair_2", "hair_3", "hair_4"].filter((n) => B[n]);
    this.hair = { p: this.hairN.map(() => new V3()), pp: this.hairN.map(() => new V3()), ok: false,
                  L: this.hairN.map((n) => T(n).distanceTo(H(n))) };
    // 裙摆骨骼链(新模型:8 条、每条 2 节,绕裙一圈):每个节点是一个带惯性的质点,被拉向“跟着髋部的静止形状”,腿抬起时把它顶出去
    this.skirt = [];
    for (let k = 0; B[`skirt_${k}_1`] && B[`skirt_${k}_2`]; k++) {
      const a = `skirt_${k}_1`, b = `skirt_${k}_2`;
      this.skirt.push({ a, b, A: H(a).clone(), J: T(a).clone(), E: T(b).clone(), L1: T(a).distanceTo(H(a)), L2: T(b).distanceTo(H(b)),
                        p: [new V3(), new V3()], pp: [new V3(), new V3()] });
    }
    this.skirtOk = false; this.prevRoot = new V3(); this.rootOk = false;
    // 袖子下垂的那一兜(新模型:每只前臂中段挂一根骨骼):像钟摆一样跟着重力和手臂的甩动
    this.sleeves = ["L", "R"].filter((s) => B[`sleeve_${s}`]).map((s) => ({ s, n: `sleeve_${s}`, L: T(`sleeve_${s}`).distanceTo(H(`sleeve_${s}`)), p: new V3(), pp: new V3(), ok: false }));
    this.hold = { L: false, R: false };     // 握着甩龙的手:手指固定成握拳
    this.prevHinge = {};
    this.legsOn = 0;
    this.motionTime = 0;
    this.hairClock = 0;
    this.stableJoints = false;  // 关节防翻(见 followDir / solveBody);默认走原路径,core 按滤波开关(propStable / propFilter)打开
    this.smoothedWorld = Object.fromEntries(this.order.map(n => [n, this.rest[n].q.clone()]));
    this.cloth = { p: new THREE.Vector2(), v: new THREE.Vector2(), previous: new V3(), velocity: new V3(), accel: new V3(), ready: false };
    this.clothUniform = { value: new THREE.Vector2() };
    root.traverse(o => {
      if (this.skirt.length) return;                 // 有裙摆骨骼时不再用整体平移的着色器摆动
      if (!o.isMesh || !o.name.startsWith("Skirt · mamian")) return;
      o.material = o.material.clone();
      o.material.onBeforeCompile = shader => {
        shader.uniforms.uClothSway = this.clothUniform;
        shader.vertexShader = "uniform vec2 uClothSway;\n" + shader.vertexShader;
        shader.vertexShader = shader.vertexShader.replace("#include <begin_vertex>", `#include <begin_vertex>
          float skirtFall = clamp((1.075 - position.y) / .97, 0.0, 1.0);
          skirtFall = skirtFall * skirtFall;
          transformed.xz += uClothSway * skirtFall;
          float clothRipple = sin(position.y * 9.0 + atan(position.z, position.x) * 3.0);
          transformed.xz += normalize(position.xz + vec2(.00001)) * clothRipple * length(uClothSway) * .18 * skirtFall;
        `);
      };
      o.material.customProgramCacheKey = () => "hanfu-soft-cloth-v1";
    });
  }

  // ------------------------------------------------------------ 每帧
  // T = { P: V3[33] | null, vis: number[33], hands: { L: V3[21] | null, R: V3[21] | null } }(人物空间、已镜像)
  update(T, dt, k = 18) {
    const R = this.R, rest = this.rest;
    const P = T && T.P;
    for (const n of this.order) R[n].identity();
    if (P) this.solveBody(P, T.vis || [], T.hands || {});
    else this.idle();
    this.fingers(T && T.hands ? T.hands : {});
    if (this.armClear !== false) this.clearArms();
    if (this.handEase) { this.handEase.L -= dt; this.handEase.R -= dt; }
    this.frameDt = dt;
    this.hairSim(dt);
    this.motionTime += dt;
    this.clothSim(dt);
    // Filter in world space first; then derive locals from the filtered parent.
    // This avoids parent/child lag fighting each other at low detector frame rates.
    const loc = new Q();
    for (const n of this.order) {
      if (this.followSet.has(n)) {              // 跟随父骨骼:局部旋转 = 静止值,世界旋转 = 父 × 静止局部(不单独平滑,和父骨骼严格同步)
        this.W[n].copy(this.W[this.parent[n]]).multiply(rest[n].local);
        this.bones[n].quaternion.copy(rest[n].local);
        continue;
      }
      // fingerLocal(core 的 HANFU_FINGER_LOCAL):手指按「相对手掌的局部目标」平滑,再接到手掌平滑后的朝向上。
      // 以前手指追的是手掌的目标朝向(没平滑,手掌朝向一帧能跳 30–100°),手掌自己却在弹簧里慢慢转,手指相对手掌来回甩
      if (this.fingerLocal && /^(thumb|index|middle|ring|pinky)[123]_[LR]$/.test(n)) {
        // 「驱动父骨骼」:福珑儿的指根挂在掌骨(palm_*,只跟随手、自己不驱动)下面,要跳过跟随骨骼找到真正被驱动的手 / 上一节手指
        const FL = (this.fingerLoc ||= {}), DP = (this.fingerDP ||= {});
        let dp = DP[n]; if (!dp) { dp = this.parent[n]; while (dp && this.followSet.has(dp)) dp = this.parent[dp]; DP[n] = dp; }
        const lt = new Q().copy(R[dp]).multiply(rest[dp].q).invert().multiply(new Q().copy(R[n]).multiply(rest[n].q));
        if (!FL[n]) FL[n] = lt.clone();
        const ease = this.handEase && this.handEase[n.slice(-1)] > 0, e = FL[n].angleTo(lt);
        FL[n].slerp(lt, 1 - Math.exp(-Math.min(dt, .1) * (ease ? 7 : 23 + Math.min(e * 7, 10))));
        const cur = this.smoothedWorld[n].copy(this.W[dp]).multiply(FL[n]);
        this.W[n].copy(cur); this.bones[n].quaternion.copy(loc.copy(this.W[this.parent[n]]).invert().multiply(cur));
        continue;
      }
      const target = new Q().copy(R[n]).multiply(rest[n].q);
      const current = this.smoothedWorld[n];
      if (this.twistClamp && /^(upper_arm|forearm|hand)_[LR]$/.test(n)) this.clampTwist(n, target, current);
      // rateFn(可选,live.html 用):输入已经平滑 + 预测过时,骨骼跟得更紧,少一层延迟;返回 undefined 用默认值
      const rate = (this.rateFn && this.rateFn(n)) || (/^(hair|skirt|sleeve)/.test(n) ? 60 : /hand|thumb|index|middle|ring|pinky/.test(n) ? 23 : /arm/.test(n) ? 20 : 14);
      const error = current.angleTo(target);
      const ease = this.handEase && /^(hand|thumb|index|middle|ring|pinky)/.test(n) && this.handEase[n.slice(-1)] > 0;
      const sp = !ease && this.springFn && this.springFn(n);
      if (sp) this.springStep(n, current, target, Math.min(dt, .05), sp);   // 弹簧跟随(live.html 用):有一点跟随、回弹,不那么僵
      else current.slerp(target, 1 - Math.exp(-Math.min(dt, .1) * (ease ? 7 : rate + Math.min(error * 7, 10))));
      this.W[n].copy(current);
      const p = this.parent[n], pw = p ? this.W[p] : this.topQ;
      loc.copy(pw).invert().multiply(current);
      this.bones[n].quaternion.copy(loc);
    }
    if (this.armClear !== false) {
      this.clearArms(true);
      for (const n of this.order) if (/_[LR]$/.test(n) && !/^(shoulder|thigh|shin|foot)/.test(n)) {
        if (this.followSet.has(n)) { this.W[n].copy(this.W[this.parent[n]]).multiply(this.rest[n].local); continue; }
        const p = this.parent[n], pw = p ? this.W[p] : this.topQ;
        this.bones[n].quaternion.copy(loc.copy(pw).invert().multiply(this.W[n]));
      }
    }
    if (this.hc) this.hairChains(dt);
    // 平滑后重新求世界旋转(握把要用)
    this.root.updateMatrixWorld(true);
  }

  // ---- 头发骨链物理(福珑儿)。每节骨骼的末端是一个质点:
  //   被拉回「跟着头的自然形状」(越靠发梢拉力越弱,摆得越开)+ 一点重力 + 阻尼(偏大,不来回甩);
  //   长度不变;不比静止时更深地插进头部球 / 躯干胶囊(刘海本来就贴着脸,不能一碰就推开);
  //   人物走位 / 起跳时质点留在原地(惯性),马尾会跟着晚一点、弹一下。
  // 用平滑后实际显示的头部姿态 W 来算,直接写骨骼的局部旋转(不再经过骨骼平滑),发根和头严格贴合。
  hairChains(dt) {
    const H = this.hc, W = this.W, rest = this.rest, B = H.bones;
    const qd = (n) => W[n].clone().multiply(rest[n].q.clone().invert());          // 当前相对静止的世界转动
    const headQ = qd("head"), headPos = this.currentPos("head"), headRest = rest.head.head;
    const neckP = this.currentPos("neck"), hipsP = this.currentPos("hips");
    const headC = H.headOff.clone().applyQuaternion(headQ).add(headPos);
    const rigid = (v) => v.clone().sub(headRest).applyQuaternion(headQ).add(headPos);   // 整股头发跟着头刚性转时的位置
    // 人物整体平移(走位、起跳):质点在人物空间里反向平移
    const rp = this.root.position, d = new V3();
    if (H.rootOk) d.subVectors(rp, H.prevRoot).clampLength(0, 0.12);
    H.prevRoot.copy(rp); H.rootOk = true;
    const pos = {}, dq = {};
    const frame = (b) => {                                     // 这一节的根位置(挂在父骨骼当前的转动上)
      const par = b.par, pq = dq[par] || qd(par), pp = pos[par] || this.currentPos(par);
      b.h.copy(rest[b.n].head).sub(rest[par].head).applyQuaternion(pq).add(pp);
      return this.dirRest(b.n).clone().applyQuaternion(pq);
    };
    const toCaps = (p) => { const ab = neckP.clone().sub(hipsP), t = THREE.MathUtils.clamp(p.clone().sub(hipsP).dot(ab) / Math.max(ab.lengthSq(), 1e-9), 0, 1); return hipsP.clone().addScaledVector(ab, t); };
    if (!H.ok) {                                               // 第一次 / 复位:质点放在造型位置上,记下静止时离头、离躯干多远
      for (const b of B) {
        b.p.copy(rigid(rest[b.n].tail)); b.pp.copy(b.p);
        b.minHead = Math.min(H.headR, b.p.distanceTo(headC) - 0.004);
        b.minBody = Math.min(H.torsoR, b.p.distanceTo(toCaps(b.p)) - 0.004);
      }
      H.ok = true;
    }
    for (const b of B) { b.p.sub(d); b.pp.sub(d); }
    // 头部一帧里挪得太远(视频接头、识别跳变):超出正常速度的那部分让头发跟着整体平移 / 转过去,不甩
    if (H.prevHeadC) {
      const mv = headC.clone().sub(H.prevHeadC), ml = mv.length(), lim = 0.03;
      // 第九轮 hairSteady(HANFU_HAIR_STEADY):超出量改成平滑函数 x − L·tanh(x / L)(没有拐点:头速度在门限上下起伏时,头发不会一帧被拖、一帧不拖),转动门限 6° → 4°
      if (this.hairSteady) { const exL = ml - lim * Math.tanh(ml / lim); if (ml > 1e-9) { const ex = mv.multiplyScalar(exL / ml); for (const b of B) { b.p.add(ex); b.pp.add(ex); } } }
      else if (ml > lim) { const ex = mv.multiplyScalar(1 - lim / ml); for (const b of B) { b.p.add(ex); b.pp.add(ex); } }
      const dqh = headQ.clone().multiply(H.prevHeadQ.clone().invert()), ang = 2 * Math.acos(Math.min(1, Math.abs(dqh.w)));
      const alim = THREE.MathUtils.degToRad(this.hairSteady ? 4 : 6);
      const fA = this.hairSteady ? (ang > 1e-9 ? 1 - alim * Math.tanh(ang / alim) / ang : 0) : (ang > alim ? 1 - alim / ang : 0);
      if (fA > 0) {
        const ex = new Q().slerp(dqh, fA);
        for (const b of B) for (const v of [b.p, b.pp]) v.sub(headC).applyQuaternion(ex).add(headC);
      }
    }
    H.prevHeadC = headC.clone(); H.prevHeadQ = headQ.clone();
    if (process.env.HANFU_HANDHEAD_TRACE === "1") {          // 诊断:手腕 / 拳心离头部球多远(负数 = 插进头里)
      const out = [];
      for (const s of ["L", "R"]) { const w = this.currentPos(`hand_${s}`), f = w.clone().lerp(this.currentPos(`middle1_${s}`), 0.5);
        out.push((w.distanceTo(headC) - H.headR).toFixed(3), (f.distanceTo(headC) - H.headR).toFixed(3)); }
      console.log("HANDHEAD " + out.join(" "));
    }
    // 第九轮 hairSteady:按这一帧的实际间隔走 round(dt × 60) 个等长子步(至少 1 步)。以前固定 1/60 秒一步、余数攒着,
    // 核心帧间隔 15–18 ms 起伏时约 2% 的帧走 0 步或 2 步,快速转头时头发一顿一甩;变步长时上一步的位移按步长比例换算成速度
    let steps = 0, h = 1 / 60, hr = 1;
    if (this.hairSteady) { const d = Math.min(dt, 0.1); steps = Math.max(1, Math.round(d * 60)); h = d / steps; hr = H.hPrev ? h / H.hPrev : 1; H.hPrev = h; }
    else {
      H.clock = Math.min(H.clock + Math.min(dt, 0.1), 0.1);
      while (H.clock >= 1 / 60) { H.clock -= 1 / 60; steps++; }
    }
    const cur = new V3(), dir = new V3(), tmp = new Q(), dR = new V3();
    const P = this.hairParams || {};
    for (const b of B) {
      const dr = frame(b), tgt = rigid(rest[b.n].tail);
      dR.copy(this.dirRest(b.n)).applyQuaternion(headQ);       // 整股刚性跟头时这一节的方向
      // 马尾:刚度 16 → 发梢(每节 ×0.87)、阻尼 6、重力 0.2 g、最多偏 14° + 5°×深度(发梢约 35°);脸边发丝:刚度 30、阻尼 10、重力 0.08 g、最多偏 12°
      const k = b.long ? (P.k ?? 16) * Math.pow(P.kDecay ?? 0.87, b.depth) : (P.kFace ?? (this.hairSteady ? 45 : 30)), damp = b.long ? (P.damp ?? 6) : (P.dampFace ?? 10);
      const g = (b.long ? (P.g ?? 0.2) : (P.gFace ?? 0.08)) * 9.8;
      const maxA = THREE.MathUtils.degToRad(b.long ? (P.a0 ?? 14) + (P.aStep ?? 5) * b.depth : (P.aFace ?? 12));
      for (let i = 0; i < steps; i++) {
        const vel = b.p.clone().sub(b.pp).multiplyScalar(Math.exp(-damp * h) * (i === 0 ? hr : 1)).clampLength(0, (P.vmax ?? 3) * h);   // 质点最快 3 m/s:人物被识别 / 视频接头突然挪一下时,头发不会被甩飞
        b.pp.copy(b.p); b.p.add(vel); b.p.y -= g * h * h;
        b.p.lerp(tgt, 1 - Math.exp(-k * h));
        const toH = b.p.clone().sub(headC), lh = toH.length();
        if (lh < b.minHead) b.p.copy(headC).addScaledVector(toH, b.minHead / Math.max(lh, 1e-6));
        const cp = toCaps(b.p), toB = b.p.clone().sub(cp), lb = toB.length();
        if (lb < b.minBody) b.p.copy(cp).addScaledVector(toB, b.minBody / Math.max(lb, 1e-6));
        // 方向限幅:和整股刚性跟头的方向最多差 maxA
        let seg = b.p.clone().sub(b.h); const l = seg.length() || 1e-6; seg.divideScalar(l);
        if (seg.angleTo(dR) > maxA) { const ax = new V3().crossVectors(dR, seg); seg = ax.lengthSq() > 1e-12 ? dR.clone().applyAxisAngle(ax.normalize(), maxA) : dR.clone(); }
        b.p.copy(b.h).addScaledVector(seg, b.L);
      }
      // 骨骼朝向:静止方向(跟父骨骼)转到质点方向,叠在父骨骼的转动上
      cur.copy(dr); dir.subVectors(b.p, b.h).normalize();
      const q = tmp.setFromUnitVectors(cur, dir).clone().multiply(dq[b.par] || qd(b.par));
      dq[b.n] = q; pos[b.n] = b.h.clone();
      W[b.n].copy(q).multiply(rest[b.n].q);
      this.bones[b.n].quaternion.copy(W[b.par].clone().invert().multiply(W[b.n]));
      if (this.hairTrace) b.dev = THREE.MathUtils.radToDeg(dir.angleTo(dR));
    }
    if (this.hairTrace) {                                     // HANFU_HAIR_TRACE=1:每帧打印头发偏离刚性跟头的角度(最大 / 马尾中位)、发梢速度
      const devs = B.map((b) => b.dev || 0), longs = B.filter((b) => b.long).map((b) => b.dev || 0).sort((a, b) => a - b);
      const sp = Math.max(...B.map((b) => b.p.distanceTo(b.pp))) * 60;
      if (process.env.HANFU_HAIR_TRACE_BONES && Math.round(this.motionTime * 60) % 120 === 0) console.log('HAIRB ' + B.map((b) => b.n + ':' + (b.dev || 0).toFixed(0) + ':' + (b.L * 100).toFixed(1)).join(' '));
      console.log(`HAIR t=${(this.motionTime).toFixed(3)} maxDev=${Math.max(...devs).toFixed(1)} longMed=${longs[longs.length >> 1].toFixed(1)} tipSpeed=${sp.toFixed(2)}`);
    }
  }

  // 拧转限幅(core 开 HANFU_ARM_TWIST 时给 twistClamp,弧度):把「目标相对当前」的转动拆成绕骨骼自身轴的拧转 + 其余(摆),
  // 拧转超过 twistClamp 的部分去掉,摆不动。真的慢慢拧还是跟得上(每帧追一部分,目标跟着往前挪),一帧翻过去的拧转被压住
  clampTwist(n, target, current) {
    const rq = this.rest[n].q, rqi = rq.clone().invert();
    const Rc = current.clone().multiply(rqi), Rt = target.clone().multiply(rqi);
    const D = Rt.multiply(Rc.clone().invert()); if (D.w < 0) D.set(-D.x, -D.y, -D.z, -D.w);
    const a = this.dirRest(n).applyQuaternion(Rc).normalize(), p = D.x * a.x + D.y * a.y + D.z * a.z;
    const tw = new Q(a.x * p, a.y * p, a.z * p, D.w), l = Math.hypot(tw.x, tw.y, tw.z, tw.w); if (l < 1e-9) return;
    tw.set(tw.x / l, tw.y / l, tw.z / l, tw.w / l);
    const ang = 2 * Math.acos(Math.min(1, Math.abs(tw.w))); if (ang <= this.twistClamp) return;
    const sw = D.clone().multiply(tw.clone().invert());
    target.copy(sw.multiply(new Q().slerp(tw, this.twistClamp / ang)).multiply(Rc).multiply(rq));
  }

  // 角弹簧:误差 e(轴 × 角)→ 角速度 w += (k·e − c·w)·dt,c = 2ζ√k。f 为固有频率(Hz),z 为阻尼比(< 1 有轻微回弹)。
  // 误差很大(突然换姿势)时直接追一大半,不甩过头
  springStep(n, cur, target, dt, { f, z }) {
    const W = (this.angVel ||= {}), w = (W[n] ||= new V3());
    const dq = new Q().copy(target).multiply(new Q().copy(cur).invert());
    if (dq.w < 0) { dq.x = -dq.x; dq.y = -dq.y; dq.z = -dq.z; dq.w = -dq.w; }
    const ang = 2 * Math.acos(Math.min(1, dq.w)), sn = Math.sqrt(Math.max(1 - dq.w * dq.w, 1e-12));
    const e = new V3(dq.x / sn, dq.y / sn, dq.z / sn).multiplyScalar(ang);
    // Closed-form critically damped response. The legacy semi-implicit
    // update damps the just-added acceleration too, producing extra latency
    // at high damping. Integrate the error/velocity pair without that artifact.
    if(z===1 && this.criticalSpring===true){
      const omega=2*Math.PI*f,decay=Math.exp(-omega*dt);
      const nextError=e.clone().addScaledVector(e,omega*dt).addScaledVector(w,-dt).multiplyScalar(decay);
      const nextVelocity=w.clone().multiplyScalar(1-omega*dt).addScaledVector(e,omega*omega*dt).multiplyScalar(decay);
      const step=e.clone().sub(nextError),angle=step.length();
      if(angle>1e-10)cur.premultiply(new Q().setFromAxisAngle(step.multiplyScalar(1/angle),angle));
      w.copy(nextVelocity);cur.normalize();return;
    }
    // Preserve the same arm spring at large errors; no 60% teleport.
    if (ang > 1.2 && !/^(upper_arm|forearm|hand)_[LR]$/.test(n) && !(this.torsoNoJump && /^(hips|spine|spine_2|chest|chest_2|neck|head)$/.test(n)) && !(this.shoulderNoJump && /^shoulder_[LR]$/.test(n))) { cur.slerp(target, 0.6); w.set(0, 0, 0); return; }
    const k = (2 * Math.PI * f) ** 2, c = 2 * z * Math.sqrt(k);
    const steps = Math.max(1, Math.ceil(dt / (1 / 240))), h = dt / steps;
    for (let i = 0; i < steps; i++) {
      w.addScaledVector(e, k * h).addScaledVector(w, -c * h);
      const a = w.length() * h;
      if (a > 1e-9) { const r = new Q().setFromAxisAngle(w.clone().normalize(), a); cur.premultiply(r); e.addScaledVector(w, -h); }
    }
    cur.normalize();
  }

  // 没人时:双臂自然垂下(静止姿态是两臂外展 28° 的 A 字)
  idle() {
    const breath = Math.sin(this.motionTime * 1.65) * .003;
    this.R.chest.setFromAxisAngle(RIGHT, breath);
    if (this.R.chest_2) this.R.chest_2.copy(this.R.chest);
    this.R.neck.copy(this.R.chest);
    const q = new Q();
    for (const [s, sg] of [["L", -1], ["R", 1]]) {
      q.setFromAxisAngle(FWD, sg * THREE.MathUtils.degToRad(22));
      for (const n of [`upper_arm_${s}`, `forearm_${s}`, `hand_${s}`]) this.R[n].copy(q);
    }
  }

  solveBody(P, vis, hands) {
    const R = this.R, v = (i) => vis[i] ?? 1;
    const tmp = new Q(), F = new Q();
    const mid = (a, b) => a.clone().add(b).multiplyScalar(0.5);
    const hipMid = mid(P[23], P[24]), shMid = mid(P[11], P[12]);
    const hipsSeen = v(23) > 0.4 && v(24) > 0.4;
    // 胸:Y = 髋中点 → 肩中点(身体前倾 / 侧弯),X = 右肩 → 左肩
    // 胸的左右朝向:开转身跟踪时限制在跟踪到的身体朝向 ±(70° → 看不清时 20°)以内(背身时 lite 的肩线会乱跳);没有跟踪时不管,和以前一样
    const sxv = P[11].clone().sub(P[12]);
    if (this.turnU != null && this.yawRef != null) { const L = Math.hypot(sxv.x, sxv.z), a0 = Math.atan2(sxv.z, sxv.x), ref = this.yawRef, lim = (70 - 50 * this.turnU) * Math.PI / 180;
      const a = ref + Math.min(Math.max(a0 - ref - 2 * Math.PI * Math.round((a0 - ref) / (2 * Math.PI)), -lim), lim); if (L > 1e-4) { sxv.x = L * Math.cos(a); sxv.z = L * Math.sin(a); } }
    basisQ(F, sxv, shMid.clone().sub(hipMid), "y");
    const Rchest = delta(new Q(), F, this.restF.chest);
    // 髋:X = 右髋 → 左髋,Y 尽量向上(骨盆基本不前倾);看不到髋时只跟胸转身(水平)
    const Rhips = new Q();
    if (hipsSeen) {
      // maxHipRoll(弧度,可选):骨盆侧倾上限。左右胯有一个点被挡住跳一下,连线就歪,整个人会斜着“飘”一下(实测一次歪了 30°、持续 0.15 秒)
      const hx = P[23].clone().sub(P[24]);
      if (this.maxHipRoll != null) { const lim = Math.tan(this.maxHipRoll) * Math.max(Math.hypot(hx.x, hx.z), 0.05); hx.y = Math.min(Math.max(hx.y, -lim), lim); }
      // maxHipYaw(弧度,可选):身体左右转动的上限。面向镜头表演时,识别偶尔会把人认成侧身(胯的前后深度估错),人物就突然转过去
      // yawRef(弧度,core 的转身跟踪给):上限改成相对身体朝向 ±maxHipYaw,人可以整圈转;没有跟踪时是 0,和以前一样只能面向镜头 ±40°
      if (this.maxHipYaw != null) { const L = Math.hypot(hx.x, hx.z), a0 = Math.atan2(hx.z, hx.x), ref = this.yawRef || 0;
        const lim = this.turnU ? this.maxHipYaw * (1 - 0.75 * this.turnU) : this.maxHipYaw;   // 转身看不清(turnU → 1)时胯几乎只跟跟踪到的朝向(±10°)
        const a = ref || this.turnU ? ref + Math.min(Math.max(a0 - ref - 2 * Math.PI * Math.round((a0 - ref) / (2 * Math.PI)), -lim), lim) : Math.min(Math.max(a0, -this.maxHipYaw), this.maxHipYaw);
        if (L > 1e-4) { hx.x = L * Math.cos(a); hx.z = L * Math.sin(a); } }   // 按角度夹住(连线几乎正对镜头、左右分量接近 0 或为负时也管得住)
      delta(Rhips, basisQ(F, hx, UP, "x"), this.restF.hips);
    }
    else { const x = P[11].clone().sub(P[12]); x.y = 0; delta(Rhips, basisQ(F, x, UP, "x"), this.restF.hips); }
    R.hips.copy(Rhips);
    if (R.spine_2 && R.chest_2) {            // 新模型:躯干 5 节,弯腰 / 转身沿脊柱逐节分摊,不再是“一块板”
      R.spine.copy(Rhips).slerp(Rchest, 0.22);
      R.spine_2.copy(Rhips).slerp(Rchest, 0.48);
      R.chest.copy(Rhips).slerp(Rchest, 0.76);
      R.chest_2.copy(Rchest);
    } else if (R.spine_2) {                  // 福珑儿:躯干 3 节(spine / spine_2 / chest),同样沿脊柱分摊
      R.spine.copy(Rhips).slerp(Rchest, 0.33);
      R.spine_2.copy(Rhips).slerp(Rchest, 0.66);
      R.chest.copy(Rchest);
    } else {
      R.spine.copy(Rhips).slerp(Rchest, 0.5);
      R.chest.copy(Rchest);
    }
    // 头:X = 右耳 → 左耳,Z = 两耳中点 → 鼻尖
    const ears = mid(P[7], P[8]);
    const xh = P[7].clone().sub(P[8]), zh = P[0].clone().sub(ears);
    basisQ(F, xh, zh.clone().cross(xh), "x");                // Y = Z × X
    const Rhead = delta(new Q(), F, this.restF.head);
    // neckMax(弧度,core 开转身跟踪时给):头相对胸最多转这么多。背对镜头时 lite 的鼻子、耳朵是猜的,头会被算成拧到身后、一帧翻过去
    if (this.neckMax) { const nm = this.neckMax * (1 - 0.75 * (this.turnU || 0)), rel = Rchest.clone().invert().multiply(Rhead), ang = 2 * Math.acos(Math.min(1, Math.abs(rel.w))); if (ang > nm) Rhead.copy(Rchest).multiply(new Q().slerp(rel, nm / ang)); }
    R.neck.copy(Rchest).slerp(Rhead, 0.45);
    R.head.copy(Rhead);
    // 锁骨:跟胸,手臂抬过水平时略微耸起
    for (const s of ["L", "R"]) R[`shoulder_${s}`].copy(Rchest);
    // 手臂
    for (const s of ["L", "R"]) {
      const i = LM[s];
      const du = P[i.el].clone().sub(P[i.sh]).normalize(), df = P[i.wr].clone().sub(P[i.el]).normalize();
      const fb = this.hinge[`arm_${s}`].clone().applyQuaternion(Rchest);            // 伸直时的默认转轴(随身体转)
      fb.addScaledVector(du, -fb.dot(du)).normalize();
      // Avoid a visibly locked elbow when the detector reports a perfectly straight arm.
      const bend = du.angleTo(df);
      if (bend < .065) df.applyAxisAngle(fb, .065 - bend);
      const meas = du.clone().cross(df), sinA = meas.length();
      // stableJoints:测出来的弯曲平面和默认转轴反向(肘往“反关节”方向弯)时不采用,退回默认转轴。手臂近乎伸直时叉积方向会随识别抖动反过来,
      // 整条手臂绕自己的轴翻 180°(离线重放:半伸直的帧里 17% 是反向的,明显弯曲时 96% 同向)
      const w = sst(0.12, 0.38, sinA) * (this.stableJoints ? sst(-0.05, 0.25, meas.clone().normalize().dot(fb)) : 1);
      const b = fb.clone().lerp(meas.normalize(), w);
      if (this.prevHinge[s]) b.lerp(this.prevHinge[s], 0.35);
      b.addScaledVector(du, -b.dot(du)).normalize();
      this.prevHinge[s] = b.clone();
      delta(R[`upper_arm_${s}`], basisQ(F, b, du), this.restF[`upper_arm_${s}`]);
      const bf = b.clone().addScaledVector(df, -b.dot(df)).normalize();
      delta(R[`forearm_${s}`], basisQ(F, bf, df), this.restF[`forearm_${s}`]);
      // Clavicle follows the lifted arm, with bounded shoulder roll/protraction.
      const bodyArm = du.clone().applyQuaternion(Rchest.clone().invert());
      const elevation = sst(-.35, .85, bodyArm.y) * .14;
      const sideSign = s === "L" ? 1 : -1;
      const protraction = THREE.MathUtils.clamp(bodyArm.z * .09, -.07, .09);
      R[`shoulder_${s}`].multiply(new Q().setFromEuler(new THREE.Euler(0, -sideSign * protraction, sideSign * elevation)));
      // 手:有手部关键点用手部的,没有就用姿态里手腕、食指、小指三个点
      const H = hands[s];
      let y, x;
      if (H) { y = H[9].clone().sub(H[0]); x = H[5].clone().sub(H[17]); }
      else { y = mid(P[i.index], P[i.pinky]).sub(P[i.wr]); x = P[i.index].clone().sub(P[i.pinky]); }
      const reliablePalm = H || (v(i.index) > .55 && v(i.pinky) > .55 && x.length() > .012 && y.length() > .018);
      const Rh = reliablePalm ? delta(new Q(), basisQ(F, x, y), this.restF[`hand_${s}`]) : R[`forearm_${s}`].clone();
      // Pose-only palm estimates are unstable at long range; damp wrist-only deviation.
      if (!H && reliablePalm) Rh.copy(R[`forearm_${s}`]).slerp(delta(new Q(), basisQ(F, x, y), this.restF[`hand_${s}`]), this.stableJoints ? .25 : .60);
      // stableJoints:只靠两点估的手掌,和上一帧相对前臂的朝向比一帧转超过 60° 就当认翻了,沿用上一帧
      if (this.stableJoints) { const PR = (this.palmRel ||= {}), rel0 = new Q().copy(R[`forearm_${s}`]).invert().multiply(Rh);
        if (!H && PR[s] && rel0.angleTo(PR[s]) > 1.05) Rh.copy(R[`forearm_${s}`]).multiply(PR[s]); else PR[s] = rel0; }
      if (H && this.hold[s]) {
        // 握龙的手:识别到的手掌朝向只取一半,另一半用姿态估计(更稳),把手不会跟着单帧的识别误差乱转
        const y2 = mid(P[i.index], P[i.pinky]).sub(P[i.wr]), x2 = P[i.index].clone().sub(P[i.pinky]);
        const ok2 = v(i.index) > .55 && v(i.pinky) > .55 && x2.length() > .012 && y2.length() > .018;
        const Rp = R[`forearm_${s}`].clone();
        if (ok2) Rp.slerp(delta(new Q(), basisQ(F, x2, y2), this.restF[`hand_${s}`]), .60);
        Rh.slerp(Rp, .5);
      }
      // stableJoints:手相对前臂最多偏 75°(真手腕转不了更多;超过的是识别把手掌正反认反了,手会一帧翻面)
      if (this.stableJoints) { const Rf = R[`forearm_${s}`], dev = Rf.angleTo(Rh), lim = H ? 1.31 : 0.79; if (dev > lim) Rh.copy(Rf).slerp(Rh.clone(), lim / dev); }
      // 前臂分担一半的旋前 / 旋后(绕前臂轴的扭转),手腕不会拧得像麻花
      const rel = new Q().copy(R[`forearm_${s}`]).invert().multiply(Rh);
      const ax = this.dirRest(`forearm_${s}`);
      const tw = new Q(rel.x, rel.y, rel.z, rel.w), proj = ax.x * rel.x + ax.y * rel.y + ax.z * rel.z;
      tw.set(ax.x * proj, ax.y * proj, ax.z * proj, rel.w).normalize();
      const half = new Q().slerp(tw, this.stableJoints && !H ? 0 : 0.5);   // stableJoints:只有两点估的手掌时扭转不可靠,前臂不跟着拧
      R[`forearm_${s}`].multiply(half);
      R[`hand_${s}`].copy(Rh);
    }
    // 腿:看不到腿(半身入镜)时保持站立
    const legsSeen = [25, 26, 27, 28].every((k) => v(k) > 0.5);
    this.legsOn += ((legsSeen ? 1 : 0) - this.legsOn) * 0.15;
    for (const s of ["L", "R"]) {
      const i = LM[s];
      R[`thigh_${s}`].copy(Rhips); R[`shin_${s}`].copy(Rhips); R[`foot_${s}`].copy(Rhips);
      if (this.legsOn < 0.02) continue;
      const dt_ = P[i.knee].clone().sub(P[i.hip]).normalize(), ds = P[i.ankle].clone().sub(P[i.knee]).normalize();
      const fb = this.hinge[`leg_${s}`].clone().applyQuaternion(Rhips);
      fb.addScaledVector(dt_, -fb.dot(dt_)).normalize();
      const meas = dt_.clone().cross(ds), w = sst(0.15, 0.4, meas.length());
      const b = fb.clone().lerp(meas.normalize(), meas.dot(fb) > 0 ? w : 0);    // 膝盖只朝后弯
      b.addScaledVector(dt_, -b.dot(dt_)).normalize();
      const Rt = delta(new Q(), basisQ(F, b, dt_), this.restF[`thigh_${s}`]);
      const Rs = delta(new Q(), basisQ(F, b.clone().addScaledVector(ds, -b.dot(ds)).normalize(), ds), this.restF[`shin_${s}`]);
      R[`thigh_${s}`].slerp(Rt, this.legsOn); R[`shin_${s}`].slerp(Rs, this.legsOn);
      // 脚:脚踝 → 脚尖,只在小腿基础上转最短弧
      const toe = P[i.toe].clone().sub(P[i.ankle]).normalize();
      const cur = this.dirRest(`foot_${s}`).applyQuaternion(R[`shin_${s}`]);
      tmp.setFromUnitVectors(cur, toe);
      R[`foot_${s}`].copy(R[`shin_${s}`]).premultiply(new Q().slerp(tmp, this.legsOn * 0.8));
    }
  }

  // 手指:有手部关键点时每节对准关键点方向(在父骨骼当前朝向上转最短弧);握着甩龙的手固定成握拳;没有数据时放松
  fingers(hands) {
    const R = this.R, tmp = new Q(), cur = new V3(), tgt = new V3();
    const GRIP = { thumb: [20, 35, 30], index: [75, 85, 35], middle: [80, 88, 35], ring: [82, 88, 35], pinky: [85, 85, 35] };
    for (const s of ["L", "R"]) {
      const H = hands[s];                        // 握龙的手也用识别到的手指(识别不到时才固定握拳)
      this.handHad = this.handHad || {}; this.handEase = this.handEase || { L: 0, R: 0 };
      if (!!H !== !!this.handHad[s]) { this.handHad[s] = !!H; this.handEase[s] = 0.5; }      // 认到 ↔ 没认到:接下来半秒手指慢慢过渡
      for (const [f, ids] of Object.entries(FINGERS)) {
        let parent = `hand_${s}`;
        for (let k = 1; k <= 3; k++) {
          const n = `${f}${k}_${s}`;
          if (!R[n]) continue;
          const Rp = R[parent];
          if (H) {
            cur.copy(this.dirRest(n)).applyQuaternion(Rp);
            tgt.subVectors(H[ids[k]], H[ids[k - 1]]).normalize();
            tmp.setFromUnitVectors(cur, tgt);
            R[n].copy(Rp).premultiply(tmp);
            if (this.hold[s]) {                    // 握着把手:往握拢的姿势靠(holdGrip:握拢占多少,默认一半);识别到的手指常常是张开的,握把就像没被握住
              const g = new Q().copy(Rp).premultiply(new Q().setFromAxisAngle(this.curl[n].clone().applyQuaternion(Rp), THREE.MathUtils.degToRad(GRIP[f][k - 1])));
              R[n].slerp(g, this.holdGrip ?? 0.5);
            }
          } else if (this.hold[s]) {
            const ax = this.curl[n].clone().applyQuaternion(Rp);
            tmp.setFromAxisAngle(ax, THREE.MathUtils.degToRad(GRIP[f][k - 1]));
            R[n].copy(Rp).premultiply(tmp);
          } else {
            // A relaxed hand is not a straight A-pose hand. Preserve captured fingers when present.
            const relaxed = { thumb: [7, 10, 7], index: [13, 17, 9], middle: [16, 21, 11], ring: [20, 26, 14], pinky: [24, 30, 17] };
            tmp.setFromAxisAngle(this.curl[n].clone().applyQuaternion(Rp), THREE.MathUtils.degToRad(relaxed[f][k - 1]));
            R[n].copy(Rp).premultiply(tmp);
          }
          parent = n;
        }
      }
    }
  }

  hairSim(dt) {
    this.secDt = Math.min(dt, 0.1);
    // Fixed physics step: identical damping/gravity at 30, 60 and 120 Hz render rates.
    // 人物整体在台上移动(走位)时,质点留在原地:相当于在人物空间里反向平移,惯性就出来了
    const rp = this.root.position, d = new V3();
    if (this.rootOk) d.subVectors(rp, this.prevRoot).clampLength(0, 0.12);
    this.prevRoot.copy(rp); this.rootOk = true;
    if (d.lengthSq() > 0) {
      for (const c of this.skirt) for (let i = 0; i < 2; i++) { c.p[i].sub(d); c.pp[i].sub(d); }
      for (const sl of this.sleeves) { sl.p.sub(d); sl.pp.sub(d); }
    }
    this.hairClock = Math.min(this.hairClock + Math.min(dt, .1), .1);
    while (this.hairClock >= 1 / 60) {
      this.hairStep(1 / 60);
      this.skirtStep(1 / 60);
      this.sleeveStep(1 / 60);
      this.hairClock -= 1 / 60;
    }
    this.applySecondary();
  }

  // 裙摆:节点被拉向跟着髋部的静止位置(上节紧、下节松),带惯性;腿(大腿、小腿胶囊)把它往外顶
  skirtStep(dt) {
    if (!this.skirt.length) return;
    const Rh = this.R.hips, hipsP = this.rest.hips.p, hp = this.worldPos("hips");
    const at = (v) => v.clone().sub(hipsP).applyQuaternion(Rh).add(hp);
    // 腿上的采样点(膝、小腿中段、踝、脚尖):裙子在这个方位、这个高度上至少要比腿远 6 cm
    const pts = [];
    for (const s of ["L", "R"]) {
      const k = this.worldPos(`shin_${s}`), a = this.worldPos(`foot_${s}`), th = this.worldPos(`thigh_${s}`);
      const toe = this.rest[`foot_${s}`].tail.clone().sub(this.rest[`foot_${s}`].head).applyQuaternion(this.R[`foot_${s}`]).add(a);
      pts.push(th.clone().lerp(k, 0.55), k, k.clone().lerp(a, 0.5), a, toe);
    }
    const leg = pts.map((q) => ({ y: q.y, r: Math.hypot(q.x - hp.x, q.z - hp.z), az: Math.atan2(q.x - hp.x, q.z - hp.z) }));
    const dd = new V3(), out = new V3();
    for (const c of this.skirt) {
      const A = at(c.A), tg = [at(c.J), at(c.E)];
      if (!this.skirtOk) { for (let i = 0; i < 2; i++) { c.p[i].copy(tg[i]); c.pp[i].copy(tg[i]); } }
      for (let i = 0; i < 2; i++) {
        const p = c.p[i], pp = c.pp[i], vel = p.clone().sub(pp).multiplyScalar(Math.exp(-(i ? 3.2 : 5.0) * dt));
        pp.copy(p); p.add(vel);
        p.lerp(tg[i], 1 - Math.exp(-(i ? 9 : 22) * dt));
      }
      const caz = Math.atan2(tg[1].x - hp.x, tg[1].z - hp.z); out.set(Math.sin(caz), 0, Math.cos(caz));
      for (let it = 0; it < 2; it++) {
        const a = [A, c.p[0]], L = [c.L1, c.L2];
        for (let i = 0; i < 2; i++) {
          dd.subVectors(c.p[i], a[i]); const l = dd.length() || 1e-6;
          c.p[i].copy(a[i]).addScaledVector(dd, L[i] / l);
        }
        for (const q of leg) {
          let da = q.az - caz; da = Math.atan2(Math.sin(da), Math.cos(da));
          const w = Math.max(0, Math.cos(da * 1.25)) ** 2;                 // 方位差超过 72° 就不管
          if (w <= 0 || q.y > A.y) continue;
          // 这条链在腿这个高度上的点:在 A→p0→p1 上按高度插值
          const top = q.y >= c.p[0].y ? A : c.p[0], bot = q.y >= c.p[0].y ? c.p[0] : c.p[1];
          const u = THREE.MathUtils.clamp((top.y - q.y) / Math.max(top.y - bot.y, 1e-4), 0, 1.25);
          const cr = Math.hypot(top.x + (bot.x - top.x) * u - hp.x, top.z + (bot.z - top.z) * u - hp.z);
          const need = (q.r * Math.cos(da) + 0.085 - cr) * w;
          if (need <= 0) continue;
          if (q.y >= c.p[0].y) c.p[0].addScaledVector(out, need * u);
          else { c.p[0].addScaledVector(out, need * (1 - Math.min(u, 1)) * 0.6); c.p[1].addScaledVector(out, need * Math.min(u, 1.25)); }
        }
      }
    }
    this.skirtOk = true;
  }

  // 袖兜:挂在前臂中段的钟摆;和“跟着前臂转”的方向最多差 sleeveLimit 度(默认 25°)。
  // 以前是 70°(按宽袖下垂设计),这件是收口的灯笼袖:前臂横在身前时袖兜被重力拉偏 70°,Unity 袖子链条末两节跟着它坠到前臂下面,
  // 袖口又固定在手腕上,中间的布就挤成一团、翻出灰色内里。25° 时袖子始终裹着前臂,仍有一点下坠和甩动
  sleeveStep(dt) {
    for (const sl of this.sleeves) {
      const A = this.worldPos(sl.n), carried = this.dirRest(sl.n).applyQuaternion(this.R[`forearm_${sl.s}`]);
      if (!sl.ok) { sl.p.copy(A).addScaledVector(carried, sl.L); sl.pp.copy(sl.p); sl.ok = true; sl.A0 = null; }
      // 挂点(前臂中段)动的时候,袖兜跟着走七成,只留三成惯性。袖兜只有 10 厘米长,挂点一步动 5 厘米(手臂快速动,或识别抖一下)
      // 它就要甩 26°;实测 40 秒里这样的单步大甩 30 次,27 次都是挂点在动
      if (sl.A0) { const mv = A.clone().sub(sl.A0).multiplyScalar(this.sleeveCarry ?? 0.7); sl.p.add(mv); sl.pp.add(mv); }
      sl.A0 = (sl.A0 || new V3()).copy(A);
      const vel = sl.p.clone().sub(sl.pp).multiplyScalar(Math.exp(-(this.sleeveDamp ?? 9) * dt) * (sl.hit ? 0.8 : 1));      // sl.hit:上一步贴在限位上(布贴着前臂,有摩擦)
      sl.pp.copy(sl.p); sl.p.add(vel); sl.p.y -= 9.8 * 0.7 * dt * dt;
      const d = sl.p.clone().sub(A).normalize();
      const ang = d.angleTo(carried), lim = THREE.MathUtils.degToRad(this.sleeveLimit ?? 25);
      // 超过限位:拉回到限位边上(从 carried 朝 d 只转 70°)。
      // 以前写成 d.copy(carried).applyQuaternion(setFromUnitVectors(carried, d)…):d 先被覆盖成 carried,后面算出来的转动就是“不转”,
      // 袖兜每次碰到限位都直接弹回 carried,再被重力拉下去、再弹回(每 3–4 步一轮,袖子不停地抖;前臂抬起来时一直触发)
      sl.hit = ang > lim;
      if (ang > lim) {
        const back = new Q().setFromUnitVectors(carried, d).slerp(new Q(), 1 - lim / ang); d.copy(carried).applyQuaternion(back).normalize();
        // 碰到限位不反弹:把“往限位外冲”的那部分速度去掉,沿着限位边滑的部分留着(不去掉的话拉回来的这一下会被当成反向速度,在限位上一下一下地弹)
        const pn = A.clone().addScaledVector(d, sl.L), corr = pn.clone().sub(sl.p), cl = corr.lengthSq();
        if (cl > 1e-12) { const v = sl.p.clone().sub(sl.pp), out = v.dot(corr) / cl; if (out < 0) v.addScaledVector(corr, -out); sl.pp.copy(pn).sub(v); }
      }
      sl.p.copy(A).addScaledVector(d, sl.L);
    }
  }

  // stableJoints 用:骨骼 n 指向 want(世界方向),在父骨骼朝向上转最短弧,再按时间常数 tau(秒)平滑输出(方向一抖不会一帧翻过去)
  followDir(n, par, want, tau) {
    const R = this.R, S = (this.secState ||= {}), st = (S[n] ||= { local: null, shown: null });
    // 每帧从“父骨骼当前朝向下的静止方向”转最短弧:不带累积扭转。以前接着上一帧转,扭转越积越多(离线重放:袖子 47° → 85°、头发 11° → 132°),
    // 袖口网格被拧成麻花、内侧黑面翻出来。乱翻的真正来源(质点乱跳、后背硬推)已另外修掉,这里只靠下面的输出平滑
    const cur = this.dirRest(n).applyQuaternion(par);
    R[n].copy(par).premultiply(new Q().setFromUnitVectors(cur, want));
    if (st.shown && this.secDt > 0) R[n].copy(st.shown.slerp(R[n], 1 - Math.exp(-this.secDt / tau)));
    st.shown = (st.shown || new Q()).copy(R[n]);
    st.local = (st.local || new Q()).copy(par).invert().multiply(R[n]);
  }

  // 质点位置 → 骨骼旋转(在父骨骼当前朝向上转最短弧)
  applySecondary() {
    const R = this.R, tmp = new Q(), cur = new V3(), dir = new V3();
    if (this.hair.ok && this.hairN.length) {       // 每个渲染帧都算(物理步没跑到的帧也要有朝向)
      const h = this.hair;
      let par = R.head, a = this.rest.hair_1.head.clone().sub(this.rest.head.head).applyQuaternion(R.head).add(this.worldPos("head"));
      for (let i = 0; i < this.hairN.length; i++) {
        if (this.stableJoints) this.followDir(this.hairN[i], par, dir.subVectors(h.p[i], a).normalize(), 0.05);
        else {
          cur.copy(this.dirRest(this.hairN[i])).applyQuaternion(par);
          tmp.setFromUnitVectors(cur, dir.subVectors(h.p[i], a).normalize());
          R[this.hairN[i]].copy(par).premultiply(tmp);
        }
        par = R[this.hairN[i]]; a = h.p[i];
      }
    } else for (const n of this.hairN) R[n].copy(R.head);
    if (!this.skirtOk) for (const c of this.skirt) { R[c.a].copy(R.hips); R[c.b].copy(R.hips); }
    if (this.skirtOk) {
      const hipsP = this.rest.hips.p, hp = this.worldPos("hips");
      for (const c of this.skirt) {
        const A = c.A.clone().sub(hipsP).applyQuaternion(R.hips).add(hp);
        cur.copy(this.dirRest(c.a)).applyQuaternion(R.hips); dir.subVectors(c.p[0], A).normalize();
        R[c.a].copy(R.hips).premultiply(tmp.setFromUnitVectors(cur, dir));
        cur.copy(this.dirRest(c.b)).applyQuaternion(R[c.a]); dir.subVectors(c.p[1], c.p[0]).normalize();
        R[c.b].copy(R[c.a]).premultiply(tmp.setFromUnitVectors(cur, dir));
      }
    }
    for (const sl of this.sleeves) {
      const Rf = R[`forearm_${sl.s}`];
      if (!sl.ok) { R[sl.n].copy(Rf); continue; }
      dir.subVectors(sl.p, this.worldPos(sl.n)).normalize();
      if (this.stableJoints) { this.followDir(sl.n, Rf, dir, 0.04); continue; }
      cur.copy(this.dirRest(sl.n)).applyQuaternion(Rf);
      R[sl.n].copy(Rf).premultiply(tmp.setFromUnitVectors(cur, dir));
    }
  }

  clothSim(dt) {
    const c = this.cloth;
    dt = Math.min(dt, 1 / 30);
    if (!c.ready) { c.previous.copy(this.root.position); c.ready = true; }
    const velocity = this.root.position.clone().sub(c.previous).divideScalar(Math.max(dt, .001));
    c.previous.copy(this.root.position);
    const accel = velocity.clone().sub(c.velocity).divideScalar(Math.max(dt, .001));
    c.velocity.copy(velocity);
    c.accel.lerp(accel, 1 - Math.exp(-dt * 10));
    // Secondary cloth only: driven by actual locomotion / pelvis tilt, never replaces tracked pose.
    const lean = UP.clone().applyQuaternion(this.R.hips);
    // 髋部转身:裙摆朝转动的反方向甩一点(以前只看整体位移,原地转身、扭胯时裙子不动,显得僵)
    const fwd = new V3(0, 0, 1).applyQuaternion(this.W.hips || this.R.hips); const yaw = Math.atan2(fwd.x, fwd.z);
    let dyaw = c.yaw == null ? 0 : yaw - c.yaw; if (dyaw > Math.PI) dyaw -= 2 * Math.PI; if (dyaw < -Math.PI) dyaw += 2 * Math.PI;
    c.yaw = yaw; c.yawV = (c.yawV || 0) + (dyaw / Math.max(dt, .001) - (c.yawV || 0)) * (1 - Math.exp(-dt * 8));
    const side = new V3(1, 0, 0).applyQuaternion(this.W.hips || this.R.hips);
    const twist = THREE.MathUtils.clamp(-c.yawV * .012, -.03, .03);
    const target = new THREE.Vector2(
      THREE.MathUtils.clamp(-c.accel.x * .015 + lean.x * .04 + side.x * twist, -.05, .05),
      THREE.MathUtils.clamp(-c.accel.z * .015 + lean.z * .04 + side.z * twist, -.05, .05));
    const steps = Math.max(1, Math.ceil(dt / (1 / 120))), h = dt / steps;
    for (let i=0;i<steps;i++) {
      c.v.addScaledVector(target.clone().sub(c.p), h * 55).multiplyScalar(Math.exp(-h * 9));
      c.p.addScaledVector(c.v, h);
    }
    c.p.clampLength(0, .055);
    this.clothUniform.value.copy(c.p);
  }

  hairStep(dt) {
    const R = this.R, h = this.hair, rest = this.rest, N = this.hairN.length;
    if (!N) return;
    dt = Math.min(dt, 1 / 30);
    // 发根跟头
    const q = R.head, headPos = this.worldPos("head");
    const anchor = rest.hair_1.head.clone().sub(rest.head.head).applyQuaternion(q).add(headPos);
    const dR = this.hairN.map((n) => this.dirRest(n));
    if (!h.ok) {
      let a = anchor;
      for (let i = 0; i < N; i++) { h.p[i].copy(a).addScaledVector(dR[i].clone().applyQuaternion(q), h.L[i]); h.pp[i].copy(h.p[i]); a = h.p[i]; }
      h.ok = true;
    }
    const top = R.chest_2 ? "chest_2" : "chest";
    const neckC = this.worldPos("neck"), chestA = this.worldPos(top), back = new V3(0, 0, -1).applyQuaternion(R[top]);
    for (let i = 0; i < N; i++) {
      const p = h.p[i], pp = h.pp[i], vel = p.clone().sub(pp).multiplyScalar(Math.exp(-6.5 * dt));
      pp.copy(p); p.add(vel); p.y -= 9.8 * dt * dt;
    }
    // stableJoints:刚度,每步把每段往“随头转动的自然下垂位置”拉回一点,头部识别的小抖动不再被放大成甩鞭子
    if (this.stableJoints) { let ra = anchor; for (let i = 0; i < N; i++) { const tgt = ra.clone().addScaledVector(dR[i].clone().applyQuaternion(q), h.L[i]); h.p[i].lerp(tgt, 0.2); h.pp[i].lerp(tgt, 0.1); ra = tgt; } }
    for (let it = 0; it < 3; it++) {
      for (let i = 0; i < N; i++) {
        const a = i ? h.p[i - 1] : anchor;
        const d = h.p[i].clone().sub(a), l = d.length() || 1e-6;
        h.p[i].copy(a).addScaledVector(d, h.L[i] / l);
        // 不穿进后背:离颈 / 胸中轴至少 9 cm,且在身体后面
        for (const c of [neckC, chestA]) {
          const r = h.p[i].clone().sub(c); r.y = 0;
          const lb = r.dot(back);
          if (lb < 0.085) h.p[i].addScaledVector(back, this.stableJoints ? Math.min(0.085 - lb, 0.01) : 0.085 - lb);
        }
      }
    }
  }

  // 骨骼比例(T 字校准用):arm / leg 是上臂 + 前臂、大腿 + 小腿的长度倍数。只改骨骼长度(骨骼的局部位置)和静止数据里的位置,
  // 旋转、骨骼映射都不变;arm = leg = 1 就是原样。
  setProportions(arm = 1, leg = 1) {
    if (!this.restOrig) {
      this.restOrig = {};
      for (const n of this.order) { const r = this.rest[n]; this.restOrig[n] = { p: r.p.clone(), head: r.head.clone(), tail: r.tail.clone(), local: this.bones[n].position.clone() }; }
    }
    const own = (n) => (/^(upper_arm|forearm)_/.test(n) ? arm : /^(thigh|shin)_/.test(n) ? leg : 1);   // 这根骨骼自己的长度
    const at = (n) => (/^(forearm|hand)_/.test(n) ? arm : /^(shin|foot)_/.test(n) ? leg : 1);       // 它挂在父骨骼尾端:位置随父骨骼长度
    for (const n of this.order) {
      const o = this.restOrig[n], par = this.parent[n], r = this.rest[n];
      this.bones[n].position.copy(o.local).multiplyScalar(at(n));
      if (par) r.p.copy(this.rest[par].p).add(o.p.clone().sub(this.restOrig[par].p).multiplyScalar(at(n))); else r.p.copy(o.p);
      r.head.copy(o.head).add(r.p.clone().sub(o.p));
      r.tail.copy(r.head).add(o.tail.clone().sub(o.head).multiplyScalar(own(n)));
    }
    this.toeLocal = null; this.tailLocal = null;
    this.proportions = { arm, leg };
  }
  // 模型自己的臂长 / 腿长 / 躯干长(米,按原始骨骼量;和 MediaPipe 的关节位置对应:肩 = 上臂根、胯 = 大腿根)
  bodyMetrics() {
    const o = this.restOrig || Object.fromEntries(this.order.map((n) => [n, { head: this.rest[n].head }]));
    const H = (n) => o[n].head, d = (a, b) => H(a).distanceTo(H(b));
    const arm = (d("upper_arm_L", "forearm_L") + d("forearm_L", "hand_L") + d("upper_arm_R", "forearm_R") + d("forearm_R", "hand_R")) / 2;
    const leg = (d("thigh_L", "shin_L") + d("shin_L", "foot_L") + d("thigh_R", "shin_R") + d("shin_R", "foot_R")) / 2;
    const torso = H("upper_arm_L").clone().add(H("upper_arm_R")).multiplyScalar(0.5).distanceTo(H("thigh_L").clone().add(H("thigh_R")).multiplyScalar(0.5));
    return { arm, leg, torso };
  }

  // 最低的鞋底离地多高(人物空间;静止站立时为 0):脚踝往下 7.2 cm、脚尖往下 1.6 cm 是鞋底
  groundOffset() {
    if (!this.toeLocal) {
      this.toeLocal = {};
      for (const s of ["L", "R"]) { const r = this.rest[`foot_${s}`]; this.toeLocal[s] = r.tail.clone().sub(r.head).applyQuaternion(r.q.clone().invert()); }
    }
    const inv = new THREE.Matrix4().copy(this.root.matrixWorld).invert(), p = new V3();
    let low = Infinity;
    for (const s of ["L", "R"]) {
      const b = this.bones[`foot_${s}`];
      p.setFromMatrixPosition(b.matrixWorld).applyMatrix4(inv); low = Math.min(low, p.y - this.soleAnkle);
      p.copy(this.toeLocal[s]).applyMatrix4(b.matrixWorld).applyMatrix4(inv); low = Math.min(low, p.y - this.soleBall);
    }
    return low;
  }

  // 骨骼头部在人物空间的位置(按当前目标旋转 R 做正向运动学)
  worldPos(name) {
    const chain = [];
    for (let n = name; n; n = this.parent[n]) chain.unshift(n);
    const pos = this.rest[chain[0]].p.clone();
    for (let i = 1; i < chain.length; i++) {
      const a = chain[i - 1], b = chain[i];
      const off = this.rest[b].p.clone().sub(this.rest[a].p).applyQuaternion(this.R[a]);
      pos.add(off);
    }
    return pos;
  }

  // 握把:握持中心、握把方向(指向转环)、掌心法线;世界坐标(读骨骼当前矩阵)
  gripOf(s, out) {
    const b = this.bones[`hand_${s}`], g = this.grip[s];
    const q = new Q(), p = new V3(), sc = new V3();
    b.matrixWorld.decompose(p, q, sc);
    out.pos.copy(g.local).multiply(sc).applyQuaternion(q).add(p);
    out.axis.copy(g.axis).applyQuaternion(q).normalize();
    out.up.copy(g.up).applyQuaternion(q).normalize();
    return out;
  }

  // 手不进身体:动捕把手臂直直垂在身侧时,手会落进宽大的马面裙 / 躯干里(实测最深 17 cm),握把跟着手也插在裙子里。
  // 在重定向之后、平滑之前修正目标姿态:手腕或拳心陷进躯干胶囊 / 裙子锥体时,整条手臂绕肩关节转出来(只改这一侧手臂的目标旋转,
  // 不改识别结果,也不改骨骼映射;后面的骨骼平滑照常,所以不会一下弹开)。每侧每帧最多转 armClearMax 弧度。
  // 当前(平滑后)姿态下骨骼头部的位置:和 worldPos 一样做正向运动学,只是用平滑后的世界旋转 W
  currentPos(name) {
    const chain = [];
    for (let n = name; n; n = this.parent[n]) chain.unshift(n);
    const pos = this.rest[chain[0]].p.clone(), d = new Q();
    for (let i = 1; i < chain.length; i++) {
      const a = chain[i - 1], b = chain[i];
      d.copy(this.W[a]).multiply(_iq.copy(this.rest[a].q).invert());
      pos.add(this.rest[b].p.clone().sub(this.rest[a].p).applyQuaternion(d));
    }
    return pos;
  }
  // after = true:作用在平滑以后的当前姿态上(硬约束,手碰到身体就挡住);false:作用在目标姿态上(平滑之前,减少硬约束的跳动)
  clearArms(after = false) {
    const R = this.R, pos = after ? (n) => this.currentPos(n) : (n) => this.worldPos(n);
    const hips = pos("hips"), neck = pos("neck");
    const M = this.model, caps = M.clear_torso_r ? [            // 福珑儿:躯干 + 灯笼裤(导出时从网格量的半径),没有马面裙
      { a: hips.clone().add(new V3(0, 0.06, 0)), b: neck, r: M.clear_torso_r },
      { a: hips.clone(), b: new V3(hips.x, M.clear_knee_y, hips.z), r: M.clear_hip_r, r2: M.clear_knee_r },
    ] : [
      { a: hips.clone().add(new V3(0, 0.12, 0)), b: neck, r: 0.15 },
      { a: hips.clone().add(new V3(0, 0.16, 0)), b: new V3(hips.x, 0.08, hips.z), r: 0.2, r2: 0.48 },
    ];
    const hk = M.grip_palm ? M.grip_palm / 0.024 : 1;              // 手的大小(汉服少女 = 1):手腕 / 拳头的半径按比例
    if (M.head_r && M.head_center && process.env.HANFU_ARM_HEAD !== "0") {   // 福珑儿头大:手也不能插进头部球(举龙到脸前时);HANFU_ARM_HEAD=0 关
      const hq = after ? this.W.head.clone().multiply(this.rest.head.q.clone().invert()) : this.R.head;
      const hc = b2t(M.head_center).applyQuaternion(hq).add(pos("head"));
      caps.push({ a: hc, b: hc, r: M.head_r });
    }
    const push = (p, pad, out) => {                       // p 陷进胶囊的话,返回推出去的位移(否则长度为 0)
      out.set(0, 0, 0);
      const q = p.clone();
      for (let it = 0; it < 2; it++) for (const c of caps) {
        const ab = c.b.clone().sub(c.a), t = THREE.MathUtils.clamp(q.clone().sub(c.a).dot(ab) / Math.max(ab.lengthSq(), 1e-9), 0, 1);
        const r = c.r + (c.r2 != null ? (c.r2 - c.r) * t : 0) + pad, center = c.a.clone().addScaledVector(ab, t), d = q.clone().sub(center), l = d.length();
        if (l < r) { if (l < 1e-6) d.set(0, 0, 1); else d.divideScalar(l); q.addScaledVector(d, r - l); }
      }
      return out.subVectors(q, p);
    };
    // stableJoints:平滑之后这一遍(after)每秒最多推 300°,手臂慢慢让开;以前一帧最多推 60°,垂在裙边的手进进出出,手臂一抽一抽
    const max = after && this.stableJoints ? Math.min(this.armClearMax ?? 60 * Math.PI / 180, 300 * Math.PI / 180 * Math.min(this.frameDt || 1 / 60, .05)) : this.armClearMax ?? 60 * Math.PI / 180, dp = new V3(), q = new Q();
    this.armClearDeg = this.armClearDeg || { L: 0, R: 0 }; this.armHoldDeg = this.armHoldDeg || { L: 0, R: 0 };
    for (const s of ["L", "R"]) {
      const chain = this.order.filter((n) => n.endsWith(`_${s}`) && n !== `shoulder_${s}` && !/^(thigh|shin|foot)/.test(n));
      const sh = pos(`upper_arm_${s}`);
      let total = 0;
      for (let it = 0; it < 3; it++) {
        const wrist = pos(`hand_${s}`), fist = wrist.clone().lerp(pos(`middle1_${s}`), 0.5);
        const a = push(wrist, 0.035 * hk + 0.02, new V3()), b = push(fist, 0.045 * hk + 0.02, dp);
        const pick = b.lengthSq() >= a.lengthSq() ? { p: fist, d: b } : { p: wrist, d: a };
        if (pick.d.lengthSq() < 1e-8) break;
        const from = pick.p.clone().sub(sh), to = pick.p.clone().add(pick.d).sub(sh);
        q.setFromUnitVectors(from.normalize(), to.normalize());
        let ang = 2 * Math.acos(Math.min(1, Math.abs(q.w)));
        if (total + ang > max) { q.slerp(new Q(), 1 - Math.max(0, max - total) / ang); ang = Math.max(0, max - total); }
        if (ang < 1e-5) break;
        for (const n of chain) (after ? this.W[n] : R[n]).premultiply(q);
        if (after) for (const n of chain) this.smoothedWorld[n].copy(this.W[n]);   // 写回平滑状态,下一帧不会被拉回身体里
        total += ang;
      }
      if (after) this.armHoldDeg[s] = total * 180 / Math.PI; else this.armClearDeg[s] = total * 180 / Math.PI;
    }
  }

  // 骨骼尾端的世界坐标(读当前骨骼矩阵;静止时的头→尾向量换到骨骼局部,和 groundOffset 的脚尖同一做法)
  tailOf(n, out = new V3()) {
    this.tailLocal ||= {};
    if (!this.tailLocal[n]) { const r = this.rest[n]; this.tailLocal[n] = r.tail.clone().sub(r.head).applyQuaternion(r.q.clone().invert()); }
    return out.copy(this.tailLocal[n]).applyMatrix4(this.bones[n].matrixWorld);
  }

  // 身体碰撞胶囊(给甩龙):{a, b, r, r2?, part, side?, arm?}。part/side 给握把避让用:握着杆子的那只手臂不挡杆子。
  // 半径 = 模型实测表面 + 1–2 cm 余量;龙身 / 绳子另带自己的厚度(dragon.js 里的 pad)。
  colliders(list) {
    const B = this.bones, w = (n) => B[n].getWorldPosition(new V3());
    const hips = w("hips"), neck = w("neck"), head = w("head");
    const top = head.clone().add(new V3(0, 0.12, 0).applyQuaternion(B.head.getWorldQuaternion(new Q())));
    list.length = 0;
    const M = this.model;
    if (M && M.clear_torso_r && M.head_r && M.head_center && process.env.HANFU_DRAGON_BODYFIT !== "0") {
      // 福珑儿(HANFU_DRAGON_BODYFIT=0 关):按导出时从网格量的体型(和手臂防穿模同一套数)—— 躯干、灯笼裤(胯 → 膝)、小腿、大头部球。
      // 原来用的是汉服少女的尺寸:头只是半径 0.11 m 的小胶囊(福珑儿头部球半径 0.2 m、球心在头骨上方 0.22 m),龙身会直接穿过脸;
      // 马面裙圆锥底部半径 0.48 m,把龙挡在腿外很远
      list.push({ a: hips.clone().add(new V3(0, 0.06, 0)), b: neck, r: M.clear_torso_r, part: "torso" });
      list.push({ a: neck, b: head.clone().add(new V3(0, 0.03, 0)), r: 0.065, part: "neck" });
      const hc = b2t(M.head_center).applyQuaternion(this.rest.head.q.clone().invert()).applyQuaternion(B.head.getWorldQuaternion(new Q())).add(head);
      list.push({ a: hc, b: hc.clone(), r: M.head_r, part: "head" });
      for (const n of this.hairN || []) list.push({ a: w(n), b: this.tailOf(n), r: 0.06, part: "hair" });
      const knee = w("shin_L").add(w("shin_R")).multiplyScalar(0.5);
      list.push({ a: hips.clone(), b: new V3(hips.x, knee.y, hips.z), r: M.clear_hip_r, r2: M.clear_knee_r, part: "skirt" });
      for (const sd of ["L", "R"]) list.push({ a: w(`shin_${sd}`), b: w(`foot_${sd}`), r: 0.09, part: "leg" + sd });
    } else {
    // 尺寸按模型实测(马面裙:裙摆底 0.43 m、腿中间 0.33 m;外加裙摆摆动约 0.05 m),以前偏小 5–7 cm,龙身会从裙子外层穿过去
    list.push({ a: hips.clone().add(new V3(0, 0.12, 0)), b: neck, r: 0.15, part: "torso" });
    // 脖子单独一段:以前只靠躯干胶囊顶端的半球兜着,龙头贴着脖子甩过时会擦进下巴
    list.push({ a: neck, b: head.clone().add(new V3(0, 0.03, 0)), r: 0.065, part: "neck" });
    list.push({ a: head.clone().add(new V3(0, 0.03, 0)), b: top, r: 0.11, part: "head" });
    // 马尾:每节一段
    for (const n of this.hairN || []) list.push({ a: w(n), b: this.tailOf(n), r: 0.06, part: "hair" });
    // 裙子:锥形实体兜住裙内,再沿 8 条裙摆骨骼链的下半段(膝 → 裙脚)各加一段胶囊 —— 腿抬起、转身时裙摆鼓出锥形的部分也挡得住。
    // 上半段(腰 → 膝)在锥形里面,不重复加(每多一段胶囊,龙身每个节点每次迭代都要多算一次)
    list.push({ a: hips.clone().add(new V3(0, 0.16, 0)), b: new V3(hips.x, 0.08, hips.z), r: 0.2, r2: 0.48, part: "skirt" });
    for (const c of this.skirt || []) list.push({ a: w(c.b), b: this.tailOf(c.b), r: 0.06, part: "skirt" });
    }
    for (const side of ["L","R"]) {
      list.push({a:w(`upper_arm_${side}`), b:w(`forearm_${side}`),r:.09, part:"upperArm", side, arm:true});
      const elbow=w(`forearm_${side}`), wrist=w(`hand_${side}`);
      list.push({a:elbow,b:elbow.clone().lerp(wrist,.82),r:.07,r2:.05, part:"forearm", side, arm:true});
      // 手掌:腕 → 中指根;握龙的那只手由 dragon.js 按 side 跳过(杆子本来就在手心里)
      list.push({a:wrist,b:w(`middle1_${side}`),r:.045, part:"hand", side, arm:true});
      if (B[`sleeve_${side}`]) list.push({a:w(`sleeve_${side}`),b:this.tailOf(`sleeve_${side}`),r:.06, part:"sleeve", side, arm:true});
    }
    return list;
  }
}
