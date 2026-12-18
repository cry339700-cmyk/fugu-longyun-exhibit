// 龙的物理换成 Rapier(https://rapier.rs,@dimforge/rapier3d-compat,WASM):绳子 / 龙头 / 龙身都是刚体胶囊,球形关节相连。
// 和原来的 Verlet 用同一套物理规则,只是换成刚体求解(碰撞、关节都由 Rapier 解):
// - 空气阻力:每个子步按 Verlet 的公式改刚体速度。龙身顺着身体方向阻力小、横向阻力大(平方阻力:慢时垂下、快时飘出去)
// - 弯曲:关节硬限位(绳子每节 45°、龙身每节 32°、龙头相对绳子 80°),各节刚体的坐标系沿链平行传递,直的时候相对转角为 0;
//   扭转锁住(胶囊绕自己的轴转看不出来,锁住才能让限位按“弯”来算)。龙身关节再加阻尼马达(= Verlet 的 ribbonInternalDamping)
// - 龙头朝向:刚体坐标系就是 dragon.js 的龙头矩阵(Y = A→C,Z = 鼻子)。鼻子转向运动方向在物理里做(直接给绕轴角速度),
//   显示读刚体朝向,所以龙身挂点、流苏和画出来的龙头始终对得上
// 握把转环是运动学刚体(跟手),人物身体是运动学胶囊碰撞体,地面是固定方块。坐标:世界坐标,米,y 朝上。
import * as THREE from "three";
const V3 = THREE.Vector3, Q = THREE.Quaternion;

export function createRapierDragon(R, cfg) {
  // cfg: { NR, NB, g, dt, floor, ropeRadius, headColRadius, bodyColRadius, friction, bodyFriction, contactHz, iters,
  //        mass: {rope, head, neck, body}, aero: {...}, limit: {rope, neck, body}, ribbonDamp, headTurn, noseTurnRate,
  //        headLocal() → {A, C, B0, B1}(龙头局部坐标,米), segHW(), ropeHitsBody,
//        live() → {stiff, restSleep, restSpeed}(运行中会被开关改的参数,每帧读;stiff=false 时不加抗弯) }
  let world = null, swivel = null, rope = [], head = null, neck = null, body = [], avatar = [], built = false;
  const G_DRAGON = 0x0001, G_BODY = 0x0002, G_FLOOR = 0x0004, G_ARM = 0x0008;   // G_ARM:握龙那只手臂(握把在手心里,靠近握把的部分不和它碰)
  const groups = (member, filter) => (member << 16) | filter;
  const Y = new V3(0, 1, 0), tmpQ = new Q(), tmpQ2 = new Q(), tmpV = new V3(), tmpW = new V3(), tmpU = new V3();
  const rq = (q) => ({ x: q.x, y: q.y, z: q.z, w: q.w });
  const rv = (v) => ({ x: v.x, y: v.y, z: v.z });
  const qOf = (rb, out = tmpQ) => { const q = rb.rotation(); return out.set(q.x, q.y, q.z, q.w); };
  const A = cfg.aero, LIM = cfg.limit;
  let HL = null, neckLocal = null;                                  // 龙头局部点(米),建世界时按当前尺寸取

  // 一节胶囊刚体:从 a 到 b,朝向 q(局部 Y = a→b),半径 r,质量 m
  function segment(a, b, q, r, m, ccd, filter, friction) {
    const len = Math.max(a.distanceTo(b), 1e-3), mid = tmpW.addVectors(a, b).multiplyScalar(0.5);
    const rb = world.createRigidBody(R.RigidBodyDesc.dynamic().setTranslation(mid.x, mid.y, mid.z).setRotation(rq(q))
      .setLinearDamping(0).setAngularDamping(0).setCcdEnabled(!!ccd).setCanSleep(false));
    const hh = Math.max(len / 2 - r, 0.002);
    const vol = Math.PI * r * r * (2 * hh) + 4 / 3 * Math.PI * r ** 3;
    world.createCollider(R.ColliderDesc.capsule(hh, r).setDensity(m / vol).setFriction(friction)
      .setCollisionGroups(groups(G_DRAGON, filter)), rb);
    return { rb, half: len / 2 };
  }
  // 球形关节:扭转锁住、两个弯曲轴限位 ±lim(弧度,0 = 不限);damp / stiff > 0 时加马达(拉回伸直 + 阻尼,按加速度算,和质量无关)
  function joint(b1, a1, b2, a2, lim, damp = 0, stiff = 0) {
    const j = world.createImpulseJoint(R.JointData.spherical(rv(a1), rv(a2)), b1, b2, true);
    j.setContactsEnabled(false);
    if (lim > 0) {
      const raw = world.impulseJoints.raw;
      raw.jointSetLimits(j.handle, R.JointAxis.AngY, 0, 0);
      raw.jointSetLimits(j.handle, R.JointAxis.AngX, -lim, lim);
      raw.jointSetLimits(j.handle, R.JointAxis.AngZ, -lim, lim);
    }
    if (damp > 0 || stiff > 0) for (const ax of [R.JointAxis.AngX, R.JointAxis.AngZ]) R.SphericalImpulseJoint.prototype.configureMotor.call(j, ax, 0, 0, stiff, damp);
    return j;
  }
  // 平行传递:把坐标系 q 从方向 from 转到方向 to(最小转动,不引入扭转)
  const transport = (q, from, to, out) => out.setFromUnitVectors(tmpU.copy(from).normalize(), tmpV.copy(to).normalize()).multiply(q);

  // 用 dragon.js 当前的点建世界(第一次、复位、手瞬移、从“跟真龙”切回来时)。headQ = 当前龙头矩阵的朝向
  function build(S, headQ) {
    if (world) world.free();
    world = new R.World({ x: 0, y: -cfg.g, z: 0 }); swOk = false; swP.copy(S.R[0]); swOk = true; swV.set(0, 0, 0);
    world.timestep = cfg.dt; world.numSolverIterations = cfg.iters ?? 8;
    world.integrationParameters.contact_natural_frequency = cfg.contactHz ?? 8;   // 接触软一点:重叠时慢慢推开,不一下弹飞
    world.createCollider(R.ColliderDesc.cuboid(30, 0.5, 30).setTranslation(0, cfg.floor - 0.5, 0)
      .setCollisionGroups(groups(G_FLOOR, G_DRAGON)).setFriction(cfg.friction ?? 0.3));
    swivel = world.createRigidBody(R.RigidBodyDesc.kinematicPositionBased().setTranslation(S.R[0].x, S.R[0].y, S.R[0].z));
    rope = []; body = []; avatar = [];
    HL = cfg.headLocal(); const fr = cfg.friction ?? 0.3;
    // 龙头:刚体原点 = 龙头矩阵原点,朝向 = 龙头矩阵;碰撞胶囊沿 A→C
    const hq = headQ.clone(), hA = HL.A.clone().applyQuaternion(hq);
    const ho = new V3().subVectors(S.A, hA);
    const hrb = world.createRigidBody(R.RigidBodyDesc.dynamic().setTranslation(ho.x, ho.y, ho.z).setRotation(rq(hq))
      .setLinearDamping(0).setAngularDamping(0).setCcdEnabled(true).setCanSleep(false));
    {
      const r = cfg.headColRadius, len = HL.A.distanceTo(HL.C), hh = Math.max(len / 2 - r, 0.002), vol = Math.PI * r * r * 2 * hh + 4 / 3 * Math.PI * r ** 3;
      const mid = new V3().addVectors(HL.A, HL.C).multiplyScalar(0.5);
      world.createCollider(R.ColliderDesc.capsule(hh, r).setTranslation(mid.x, mid.y, mid.z).setDensity(cfg.mass.head / vol).setFriction(fr)
        .setCollisionGroups(groups(G_DRAGON, G_BODY | G_FLOOR)), hrb);
    }
    head = { rb: hrb };
    // 绳子:R[i] → R[i+1],坐标系从龙头往上平行传递(绳子末节和龙头直的时候相对转角为 0)
    // 和 Verlet 一样:绳子前 4 节、龙头、龙身前 armSkip 节不和握龙手臂碰,其余都碰(否则绳子垂下来穿进前臂,显示层每帧再把它推出来,绳子中段直抖)
    const rr = cfg.ropeRadius, ropeFilter = (i) => cfg.ropeHitsBody === false ? G_FLOOR : G_BODY | G_FLOOR | (i >= 4 ? G_ARM : 0);
    const headAxis = new V3(0, 1, 0).applyQuaternion(hq), rq_ = new Array(cfg.NR);
    let prevQ = hq, prevDir = headAxis;
    for (let i = cfg.NR - 1; i >= 0; i--) {
      const dir = new V3().subVectors(S.R[i + 1], S.R[i]); if (dir.lengthSq() < 1e-10) dir.copy(prevDir);
      rq_[i] = transport(prevQ, prevDir, dir, new Q()); prevQ = rq_[i]; prevDir = dir.normalize();
    }
    for (let i = 0; i < cfg.NR; i++) rope.push(segment(S.R[i], S.R[i + 1], rq_[i], rr, cfg.mass.rope / cfg.NR, false, ropeFilter(i), fr));
    joint(swivel, { x: 0, y: 0, z: 0 }, rope[0].rb, { x: 0, y: -rope[0].half, z: 0 }, 0);
    for (let i = 1; i < cfg.NR; i++) joint(rope[i - 1].rb, { x: 0, y: rope[i - 1].half, z: 0 }, rope[i].rb, { x: 0, y: -rope[i].half, z: 0 }, LIM.rope, cfg.ropeDamp ?? 0, cfg.ropeStiff ?? 0);
    // 绳端 → 龙头:挂点在 A 下方 segHW(沿龙头轴),对应 Verlet 里绳端到下巴挂点那一段
    const last = rope[cfg.NR - 1], hang = HL.A.clone().addScaledVector(Y, -cfg.segHW());
    joint(last.rb, { x: 0, y: last.half, z: 0 }, hrb, rv(hang), LIM.neck);
    // 脖子:B0 → B1,固定在龙头上(局部 Y = B0→B1);龙身从 B1 开始一节节挂上去
    const nd = new V3().subVectors(HL.B1, HL.B0).normalize(), nq = new Q().setFromUnitVectors(Y, nd);
    const neckQ = hq.clone().multiply(nq), nlen = HL.B0.distanceTo(HL.B1);
    const nB0 = HL.B0.clone().applyQuaternion(hq).add(ho), nB1 = HL.B1.clone().applyQuaternion(hq).add(ho);
    // oneWay:脖子是运动学刚体,每个子步摆到龙头下一步的位置 —— 龙身被龙头带着走,但拽不动龙头(和 Verlet 一样单向;
    // 否则两米多长的龙身挂在下巴后面,力臂很长,龙头被拽得低头,龙身只能竖直垂着)
    neckLocal = { p: HL.B0.clone().add(new V3(0, nlen / 2, 0).applyQuaternion(nq)), q: nq.clone() };
    if (cfg.oneWay) {
      const mid = new V3().addVectors(nB0, nB1).multiplyScalar(0.5);
      neck = { rb: world.createRigidBody(R.RigidBodyDesc.kinematicPositionBased().setTranslation(mid.x, mid.y, mid.z).setRotation(rq(neckQ))), half: nlen / 2 };
    } else {
      neck = segment(nB0, nB1, neckQ, 0.005, cfg.mass.neck ?? 0.004, false, 0, fr);
      world.createImpulseJoint(R.JointData.fixed(rv(HL.B0), rq(nq), { x: 0, y: -nlen / 2, z: 0 }, { x: 0, y: 0, z: 0, w: 1 }), hrb, neck.rb, true).setContactsEnabled(false);
    }
    // 龙身:B[1] → B[2] …,坐标系从脖子往后平行传递
    prevQ = neckQ; prevDir = nd.clone().applyQuaternion(hq);
    for (let j = 1; j < cfg.NB - 1; j++) {
      const dir = new V3().subVectors(S.B[j + 1], S.B[j]); if (dir.lengthSq() < 1e-10) dir.copy(prevDir);
      const q = transport(prevQ, prevDir, dir, new Q()); prevQ = q; prevDir = dir.normalize();
      const a = j === 1 ? nB1 : S.B[j];
      body.push(segment(a, S.B[j + 1], q, cfg.bodyColRadius, cfg.mass.body / (cfg.NB - 2), true, G_BODY | G_FLOOR | (j - 1 >= (cfg.armSkip ?? 4) ? G_ARM : 0), cfg.bodyFriction ?? fr));
    }
    if (body.length) {
      joint(neck.rb, { x: 0, y: neck.half, z: 0 }, body[0].rb, { x: 0, y: -body[0].half, z: 0 }, LIM.body);
      for (let j = 1; j < body.length; j++) joint(body[j - 1].rb, { x: 0, y: body[j - 1].half, z: 0 }, body[j].rb, { x: 0, y: -body[j].half, z: 0 }, LIM.body);
    }
    motors = []; motorsOn = null;
    const motor = (a, b) => {
      const g = world.createImpulseJoint(R.JointData.generic({ x: 0, y: a.half, z: 0 }, { x: 0, y: -b.half, z: 0 }, { x: 1, y: 0, z: 0 }, 0), a.rb, b.rb, true);
      g.setContactsEnabled(false);
      for (const ax of [R.JointAxis.AngX, R.JointAxis.AngZ]) R.SphericalImpulseJoint.prototype.configureMotorModel.call(g, ax, R.MotorModel.ForceBased);
      return g;
    };
    if (cfg.bodyStiff > 0 || cfg.ribbonDamp > 0) for (let j = 1; j < body.length; j++) motors.push(motor(body[j - 1], body[j]));
    // 绳子:一点点抗弯(真绳子松的时候是顺滑的弧,不会像链条一样皱成锯齿),刚度按后面那段绳子自己的重量算,不管下面挂的龙头
    ropeMotors = [];
    if (cfg.ropeStiff > 0) for (let i = 1; i < cfg.NR; i++) ropeMotors.push(motor(rope[i - 1], rope[i]));
    ropeMotors.forEach((g, i) => {
      const nd = cfg.NR - 1 - i, md = cfg.mass.rope / cfg.NR * nd, Ld = rope[0].half * 2 * nd;
      const k = cfg.ropeStiff * md * cfg.g * Ld / 2, d = (cfg.ropeDampM ?? cfg.ribbonDamp ?? 0) * md * Ld * Ld / 3;
      for (const ax of [R.JointAxis.AngX, R.JointAxis.AngZ]) R.SphericalImpulseJoint.prototype.configureMotor.call(g, ax, 0, 0, k, d);
    });
    built = true;
  }

  // 人物身体胶囊(世界坐标 {a, b, r, r2?}):上下半径不同的(裙子锥)拆成 3 段渐变胶囊。数量变了就重建。
  // kind(c):0 = 不要,1 = 身体,2 = 握龙手臂(进 G_ARM 组)
  // 刚建 / 一帧挪了 20 cm 以上:直接放过去(setTranslation,不带速度);平时按运动学移动。
  // 以前新建的胶囊从原点一步“瞬移”到人身上,被当成几十米每秒撞向龙,整条龙炸飞
  const pieces = []; let avatarN = 0;
  function avatarStep(u) {
    for (let i = 0; i < avatarN; i++) { const a = avatar[i];
      a.rb.setNextKinematicTranslation(rv(tmpW.lerpVectors(a.p0, a.p1, u))); a.rb.setNextKinematicRotation(rq(tmpQ2.slerpQuaternions(a.q0, a.q1, u))); }
  }
  function syncAvatar(colliders, kind) {
    pieces.length = 0;
    for (const c of colliders) {
      const kd = kind(c); if (!kd) continue;
      if (c.r2 == null || Math.abs(c.r2 - c.r) < 0.02) { pieces.push([c.a, c.b, c.r, kd]); continue; }
      for (let k = 0; k < 3; k++) {
        const a = new V3().lerpVectors(c.a, c.b, k / 3), b = new V3().lerpVectors(c.a, c.b, (k + 1) / 3);
        pieces.push([a, b, c.r + (c.r2 - c.r) * (k + 0.5) / 3, kd]);
      }
    }
    if (avatar.length !== pieces.length) {
      for (const a of avatar) world.removeRigidBody(a.rb);
      avatar = pieces.map(() => {
        const rb = world.createRigidBody(R.RigidBodyDesc.kinematicPositionBased());
        const col = world.createCollider(R.ColliderDesc.capsule(0.1, 0.1).setCollisionGroups(groups(G_BODY, G_DRAGON)).setFriction(cfg.friction ?? 0.3), rb);
        return { rb, col, fresh: true, kind: 1, p0: new V3(), p1: new V3(), q0: new Q(), q1: new Q() };
      });
    }
    avatarN = pieces.length;
    pieces.forEach(([pa, pb, r, kd], i) => {
      const a = avatar[i], len = pa.distanceTo(pb);
      if (a.kind !== kd) { a.col.setCollisionGroups(groups(kd === 2 ? G_ARM : G_BODY, G_DRAGON)); a.kind = kd; }
      const mid = tmpW.addVectors(pa, pb).multiplyScalar(0.5), q = len > 1e-4 ? rq(tmpQ.setFromUnitVectors(Y, tmpV.subVectors(pb, pa).normalize())) : null;
      // 子步之间插值(avatarStep):一帧只设一次目标的话,第一个子步胶囊一下走完整帧(速度 = 实际的 n 倍)、后面几步速度为 0,
      // 接触冲量每帧尖一下,贴着人的龙身就一直被拍着抖
      const t = a.rb.translation(), jump = Math.hypot(t.x - mid.x, t.y - mid.y, t.z - mid.z) > 0.2;
      a.p0.set(t.x, t.y, t.z); qOf(a.rb, a.q0); a.p1.copy(mid); if (q) a.q1.set(q.x, q.y, q.z, q.w); else a.q1.copy(a.q0);
      if (a.fresh || jump) { a.rb.setTranslation(rv(mid), true); if (q) a.rb.setRotation(q, true); a.p0.copy(mid); a.q0.copy(a.q1); a.fresh = false; }
      a.col.setHalfHeight(Math.max(len / 2, 0.001)); a.col.setRadius(r);
    });
  }

  // ---------------- 空气阻力(每个子步,和 Verlet 的 integrate 同一个公式:v ← v·e^(−lin·h) / (1 + quad·|v|·h))
  const vv = new V3(), ww = new V3(), ax = new V3(), vt = new V3(), vn = new V3();
  const fac = (lin, quad, sp, h) => Math.exp(-lin * h) / (1 + quad * sp * h);
  function dragSeg(seg, h, linN, quadN, linT, quadT, angLin, angQuad) {
    const rb = seg.rb, v = rb.linvel(), w = rb.angvel();
    ax.copy(Y).applyQuaternion(qOf(rb));
    vv.set(v.x, v.y, v.z); vt.copy(ax).multiplyScalar(vv.dot(ax)); vn.subVectors(vv, vt);
    vn.multiplyScalar(fac(linN, quadN, vn.length(), h)); vt.multiplyScalar(fac(linT, quadT, vt.length(), h));
    vv.addVectors(vn, vt); rb.setLinvel(rv(vv), false);
    // 转动:两端的横向速度 = ω × 半长,阻力按端点速度算;绕自己轴的转动(锁住的扭转)不管
    ww.set(w.x, w.y, w.z); const wa = ww.dot(ax); ww.addScaledVector(ax, -wa);
    ww.multiplyScalar(fac(angLin, angQuad, ww.length() * (seg.half ?? 0.05), h)).addScaledVector(ax, wa);
    rb.setAngvel(rv(ww), false);
  }
  // 龙头:平移阻力各向同性;横向转动用 headAngularDamping(Verlet 里 C 相对 A 的横向速度阻尼);绕轴转 = 鼻子转向运动方向
  const nose = new V3(), want = new V3(), pA = new V3(), hv = new V3();
  function steerHead(h) {
    const rb = head.rb, q = qOf(rb), v = rb.linvel(), w = rb.angvel();
    vv.set(v.x, v.y, v.z).multiplyScalar(fac(A.head[0], A.head[1], vv.set(v.x, v.y, v.z).length(), h)); rb.setLinvel(rv(vv), false);
    ax.copy(Y).applyQuaternion(q); nose.set(0, 0, 1).applyQuaternion(q);
    ww.set(w.x, w.y, w.z); let wa = ww.dot(ax); ww.addScaledVector(ax, -wa).multiplyScalar(Math.exp(-A.headAng * h));
    // 下巴挂点的速度(去掉沿龙头轴的分量)决定鼻子朝哪
    pA.copy(HL.A).applyQuaternion(q); const t = rb.translation(); pA.x += t.x; pA.y += t.y; pA.z += t.z;
    const pv = rb.velocityAtPoint(rv(pA)); hv.set(pv.x, pv.y, pv.z); hv.addScaledVector(ax, -hv.dot(ax));
    const sp = hv.length();
    let target = 0;
    if (sp > 0.25) {
      want.copy(hv).divideScalar(sp);
      const err = Math.atan2(tmpV.crossVectors(nose, want).dot(ax), nose.dot(want));     // 鼻子转到运动方向还差多少(绕龙头轴,弧度)
      const k = cfg.headTurn * THREE.MathUtils.smoothstep(sp, 0.25, 1.5);
      target = THREE.MathUtils.clamp(err * k, -cfg.noseTurnRate, cfg.noseTurnRate);
    }
    wa += (target - wa) * Math.min(1, 40 * h);
    ww.addScaledVector(ax, wa); rb.setAngvel(rv(ww), false);
  }
  // 龙身抗弯:每对相邻节之间另加一个不锁任何自由度、只带马达的通用关节(Rapier 的马达和限位放在同一个关节上时马达不起作用)。
  // 马达按力矩算,刚度 = bodyStiff × 这个关节后面挂着的龙身重量 × 半长(每弯 1 弧度正好撑住 bodyStiff 倍的自重力矩),
  // 阻尼 = ribbonDamp × 后面那段的转动惯量。马达是隐式求解的,龙身躺在地上和摩擦力互相顶时也稳定
  // (之前试过每个子步自己改速度的显式做法:龙身贴地时会越抖越厉害)
  let motors = [], motorsOn = null, ropeMotors = [];
  function setMotors(on) {
    if (on === motorsOn) return; motorsOn = on;
    const nb = body.length, segM = cfg.mass.body / Math.max(nb, 1), segL = nb ? body[0].half * 2 : 0;
    motors.forEach((g, i) => {
      const nd = nb - 1 - i, md = segM * nd, Ld = segL * nd;             // 关节 i 后面:nd 节
      const k = on ? (cfg.bodyStiff || 0) * md * cfg.g * Ld / 2 : 0, d = (cfg.ribbonDamp || 0) * md * Ld * Ld / 3;
      for (const ax of [R.JointAxis.AngX, R.JointAxis.AngZ]) R.SphericalImpulseJoint.prototype.configureMotor.call(g, ax, 0, 0, k, d);
    });
  }
  // 静止入睡(和 Verlet 的 restDamp 一样):握把几乎不动时逐渐吃掉所有速度,人站着不动龙一两秒内停稳;握把一动马上醒
  let restStill = 0, restPrev = null;
  function restFactor(sw1, dtFrame, sleep, speed) {
    if (!(sleep > 0)) { restPrev = null; restStill = 0; return 0; }
    const sp = restPrev ? sw1.distanceTo(restPrev) / Math.max(dtFrame, 1e-3) : 1e9; restPrev = (restPrev || new V3()).copy(sw1);
    const target = sp < speed ? 1 : sp < 2 * speed ? (2 * speed - sp) / speed : 0;
    restStill += (target - restStill) * (1 - Math.exp(-dtFrame / (target > restStill ? 0.35 : 0.05)));
    return restStill < 1e-3 ? 0 : sleep * restStill;
  }
  function sleepAll(rate, h) {
    const k = Math.exp(-rate * h);
    for (const s of [...rope, head, ...body]) { const v = s.rb.linvel(), w = s.rb.angvel(); s.rb.setLinvel({ x: v.x * k, y: v.y * k, z: v.z * k }, false); s.rb.setAngvel({ x: w.x * k, y: w.y * k, z: w.z * k }, false); }
  }
  function aero(h) {
    for (const s of rope) dragSeg(s, h, A.rope[0], A.rope[1], A.rope[0], A.rope[1], A.rope[0], A.rope[1]);
    for (const s of body) dragSeg(s, h, A.bodyN[0], A.bodyN[1], A.bodyT[0], A.bodyT[1], A.bodyN[0], A.bodyN[1]);
    steerHead(h);
  }

  // 运动学脖子:按龙头当前速度外推一步,放到龙头下一步的位姿上
  const nq_ = new Q(), dq = new Q(), np_ = new V3();
  function moveNeck(h) {
    const rb = head.rb, t = rb.translation(), v = rb.linvel(), w = rb.angvel(), q = qOf(rb, nq_);
    const wl = Math.hypot(w.x, w.y, w.z);
    if (wl > 1e-9) dq.setFromAxisAngle(tmpV.set(w.x / wl, w.y / wl, w.z / wl), wl * h).multiply(q); else dq.copy(q);
    np_.copy(neckLocal.p).applyQuaternion(dq).add(tmpW.set(t.x + v.x * h, t.y + v.y * h, t.z + v.z * h));
    neck.rb.setNextKinematicTranslation(rv(np_)); neck.rb.setNextKinematicRotation(rq(dq.multiply(neckLocal.q)));
  }
  // 握把端跟手(swivelHz,0 = 直接跟):临界阻尼二阶跟随 + 速度上限 swivelVmax。识别出来的握把方向在手里没拿东西 / 手腕看不清时会抖,
  // 实拍里手不动、握把却在相邻帧之间来回跳 20–25 cm(相当于 15 m/s)。刚体绳子不可伸长,龙头又轻,跳一下就被甩出去几十厘米;
  // 真实挥舞(几 Hz、几 m/s)照样跟得上
  const swP = new V3(), swV = new V3(), swA = new V3(); let swOk = false;
  function swivelStep(target, h) {
    const w = cfg.swivelHz > 0 ? 2 * Math.PI * cfg.swivelHz : 0;
    if (!w || !swOk) { swV.subVectors(target, swP).divideScalar(swOk ? h : 1e9); swP.copy(target); swOk = true; return swP; }
    swA.subVectors(target, swP).multiplyScalar(w * w).addScaledVector(swV, -2 * w);
    swV.addScaledVector(swA, h); if (cfg.swivelVmax > 0) swV.clampLength(0, cfg.swivelVmax);
    return swP.addScaledVector(swV, h);
  }
  const p0 = new V3(), p1 = new V3();
  function ends(seg, out0, out1) {                 // 胶囊两端(世界坐标)
    const t = seg.rb.translation(); tmpV.set(0, seg.half, 0).applyQuaternion(qOf(seg.rb));
    out0.set(t.x - tmpV.x, t.y - tmpV.y, t.z - tmpV.z); out1.set(t.x + tmpV.x, t.y + tmpV.y, t.z + tmpV.z);
  }
  const local = (rb, p, out) => { const t = rb.translation(); return out.copy(p).applyQuaternion(qOf(rb, tmpQ2)).add(tmpW.set(t.x, t.y, t.z)); };
  // 写回 dragon.js 的点:当前位置和“上一步位置”(位置 − 速度 × h,别的代码按 Verlet 习惯用 p − pp 当速度);鼻子方向读刚体
  function writeBack(S, h) {
    const vel = (rb, p, out) => { const v = rb.velocityAtPoint(rv(p)); out.set(p.x - v.x * h, p.y - v.y * h, p.z - v.z * h); };
    for (let i = 0; i < cfg.NR; i++) { ends(rope[i], p0, p1); if (i > 0) { S.R[i].copy(p0); vel(rope[i].rb, S.R[i], S.Rp[i]); } if (i === cfg.NR - 1) { S.R[i + 1].copy(p1); vel(rope[i].rb, S.R[i + 1], S.Rp[i + 1]); } }
    const hrb = head.rb;
    local(hrb, HL.A, S.A); vel(hrb, S.A, S.Ap); local(hrb, HL.C, S.C); vel(hrb, S.C, S.Cp);
    S.nose.set(0, 0, 1).applyQuaternion(qOf(hrb)); S.noseY.subVectors(S.C, S.A).normalize();
    for (let j = 0; j < body.length; j++) { ends(body[j], p0, p1); S.B[j + 2].copy(p1); vel(body[j].rb, S.B[j + 2], S.Bp[j + 2]); }
  }

  return {
    get built() { return built; },
    invalidate() { built = false; },
    // 走 n 步(每步 cfg.dt);sw0 / sw1 是这一帧开头 / 结尾的转环位置,子步里插值;headQ = 当前龙头矩阵朝向(只在重建时用)。
    // beforeLast(可选):最后一步之前先把状态写回 S 再调用 —— 显示要在“最后两个子步”之间插值(和 Verlet 一样),
    // 不能拿整帧开头的状态当上一步,否则插值跨度变成好几步,画面来回跳
    step(S, n, sw0, sw1, colliders, kind, headQ, beforeLast) {
      if (!built) build(S, headQ);
      syncAvatar(colliders, kind);
      // 静止判定用滤过的握把(swP,上一帧的位置):原始握把在手不动时也有 ±几毫米/帧的识别噪声,正好卡在阈值附近,只睡一半
      const L = cfg.live?.() || {}, rest = restFactor(cfg.swivelHz > 0 ? swP : sw1, n * cfg.dt, L.restSleep, L.restSpeed ?? 0.06);
      setMotors(L.stiff !== false);
      for (let i = 0; i < n; i++) {
        tmpU.lerpVectors(sw0, sw1, (i + 1) / n);
        swivel.setNextKinematicTranslation(rv(swivelStep(tmpU, cfg.dt)));
        avatarStep((i + 1) / n);
        if (i === n - 1 && beforeLast) { writeBack(S, cfg.dt); S.R[0].copy(swP); S.Rp[0].copy(swP); beforeLast(); }
        aero(cfg.dt);
        if (rest > 0) sleepAll(rest, cfg.dt);
        if (cfg.oneWay) moveNeck(cfg.dt);
        world.step();
      }
      S.R[0].copy(swP); S.Rp[0].copy(swP);
      writeBack(S, cfg.dt);
    },
    // 诊断:脖子 / 龙身各关节的实际折角(度)
    debugAngles() { const ax = (rb) => new V3(0, 1, 0).applyQuaternion(qOf(rb, new Q())); const segs = [neck, ...body];
      return segs.slice(1).map((s, i) => Math.round(THREE.MathUtils.radToDeg(ax(segs[i].rb).angleTo(ax(s.rb))))); },
    dispose() { if (world) world.free(); world = null; built = false; },
  };
}
