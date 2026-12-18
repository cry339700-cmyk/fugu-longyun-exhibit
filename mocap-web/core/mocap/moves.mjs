// 第二阶段 · 舞龙动作库:实时识别持龙手在做哪个标准动作,并把标准动作按权重混合进去(真人做得不到位,角色也做得漂亮)。
// 看龙头的轨迹(身体坐标系,以肩中点为原点、按 0.8 m 归一化),最近 2.4 秒。不看手腕:舞龙时手腕只画 10 cm 左右的小圈、抖动大,
// 画出“绕圆 / 8 字”的是龙头。
//   穿花 figure8:身前 8 字(左右一个来回,上下两个来回,净绕圈 ≈ 0)
//   绕身 around :水平面里绕身体转圈(轨迹平面接近水平、圈把身体中轴包在里面)
//   翻腾 tumble :竖直平面里的大圈(净绕圈 ≥ 0.8 圈、平面竖直)
//   游龙 wave   :左右 S 形摆动(左右一个来回、上下也一个来回或几乎不动,净绕圈小)
// 混合:按龙头当前的相位取标准动作同一相位的位置,换算成手腕该在的位置(手腕轨迹 ≈ 龙头轨迹缩小 0.3 倍,绕手腕的平均位置),
// 手腕往那里拉 weight × 置信度 × 手在动的程度(人停下时不混合,避免龙按模板自己一直转),再用两节 IK 重算手肘。

const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const mul = (a, k) => [a[0] * k, a[1] * k, a[2] * k];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const len = (a) => Math.hypot(a[0], a[1], a[2]);
const norm = (a) => { const l = len(a) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };
const mix = (a, b, t) => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
const clamp01 = (x) => Math.max(0, Math.min(1, x));
const gauss = (x, m, s) => Math.exp(-0.5 * ((x - m) / s) ** 2);

export const MOVES = { figure8: "穿花", around: "绕身", tumble: "翻腾", wave: "游龙" };
export const MOVE_KEYS = Object.keys(MOVES);

// 3×3 对称矩阵特征分解(Jacobi),返回按特征值从大到小的 [值, 向量]
function eig3(A) {
  const a = A.map((r) => r.slice()), V = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
  for (let sweep = 0; sweep < 12; sweep++) for (const [p, q] of [[0, 1], [0, 2], [1, 2]]) {
    if (Math.abs(a[p][q]) < 1e-12) continue;
    const th = 0.5 * Math.atan2(2 * a[p][q], a[q][q] - a[p][p]), c = Math.cos(th), s = Math.sin(th);
    for (let k = 0; k < 3; k++) { const x = a[k][p], y = a[k][q]; a[k][p] = c * x - s * y; a[k][q] = s * x + c * y; }
    for (let k = 0; k < 3; k++) { const x = a[p][k], y = a[q][k]; a[p][k] = c * x - s * y; a[q][k] = s * x + c * y; }
    for (let k = 0; k < 3; k++) { const x = V[k][p], y = V[k][q]; V[k][p] = c * x - s * y; V[k][q] = s * x + c * y; }
  }
  return [0, 1, 2].map((i) => [a[i][i], [V[0][i], V[1][i], V[2][i]]]).sort((x, y) => y[0] - x[0]);
}

// pts:[[x,y,z],…] 身体坐标(x 右、y 上、z 前,按臂长归一化);返回特征和四个动作的打分
export function trajectoryFeatures(raw) {
  if (raw.length < 12) return null;
  // 先做 5 点滑动平均(30 帧/秒时约 0.17 秒):真人数据逐帧抖动,不平滑的话“来回次数”会被抖动数多好几倍
  const pts = raw.map((_, i) => { const a = [0, 0, 0]; let m = 0; for (let j = Math.max(0, i - 2); j <= Math.min(raw.length - 1, i + 2); j++) { m++; for (let k = 0; k < 3; k++) a[k] += raw[j][k]; } return a.map((v) => v / m); });
  const n = pts.length;
  const c = [0, 0, 0]; for (const p of pts) for (let k = 0; k < 3; k++) c[k] += p[k] / n;
  const C = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  for (const p of pts) { const d = sub(p, c); for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) C[i][j] += d[i] * d[j] / n; }
  const E = eig3(C), s1 = Math.sqrt(Math.max(E[0][0], 0)), s2 = Math.sqrt(Math.max(E[1][0], 0)), s3 = Math.sqrt(Math.max(E[2][0], 0));
  let e1 = E[0][1], e2 = E[1][1]; const nrm = E[2][1];
  // 平面内的两个轴:e1 尽量取“左右”,e2 尽量朝上 / 朝前,让相位有固定的含义
  if (e1[0] < 0) e1 = mul(e1, -1);
  if (e2[1] + e2[2] < 0) e2 = mul(e2, -1);
  const q = pts.map((p) => { const d = sub(p, c); return [dot(d, e1), dot(d, e2)]; });
  // 净绕圈:切线方向的总转角 / 2π(圆每圈 ±1;8 字两个瓣一正一负抵消 ≈ 0;S 形 ≈ 0)。不用“绕重心的角度”:8 字每次穿过中心会被算成半圈
  let wind = 0, prevA = null;
  for (let i = 1; i < n - 1; i++) {
    const vx = q[i + 1][0] - q[i - 1][0], vy = q[i + 1][1] - q[i - 1][1];
    if (Math.hypot(vx, vy) < 0.02 * s1) continue;
    const a = Math.atan2(vy, vx);
    if (prevA != null) { let d = a - prevA; if (d > Math.PI) d -= 2 * Math.PI; if (d < -Math.PI) d += 2 * Math.PI; wind += d; }
    prevA = a;
  }
  const turns = wind / (2 * Math.PI);
  // 两个轴上来回的次数(过零,带滞回),比值 ≈ 2 是 8 字
  const crossings = (k, s) => { let cnt = 0, side = 0; for (const v of q) { const t = v[k] > 0.5 * s ? 1 : v[k] < -0.5 * s ? -1 : 0; if (t && side && t !== side) cnt++; if (t) side = t; } return cnt; };
  const cx = crossings(0, s1), cy = crossings(1, s2), ratio = cy / Math.max(cx, 1);
  const horiz = Math.abs(nrm[1]);                                   // 轨迹平面法线朝上 = 水平面
  const encircle = clamp01(1 - Math.hypot(c[0], c[2]) / Math.max(1.2 * s1, 1e-6));   // 圈的中心在身体中轴附近
  const amp = s1, round = s2 / Math.max(s1, 1e-6), flat = s3 / Math.max(s1, 1e-6);
  const big = clamp01((amp - 0.22) / 0.15);                         // 大圈类动作要有足够的幅度,小幅乱晃不算
  // 窗口不是整数个周期,会残留半个瓣 → 按“每个来回的绕圈数”算;圆的上下 / 左右频率比 ≈ 1,8 字 ≈ 2
  const cycles = Math.max(cx / 2, 0.75), tpc = Math.abs(turns) / cycles;
  const ratioOk = cx + cy >= 5;                                     // 来回次数太少时频率比不可信,不拿它判断
  const loop = clamp01((tpc - 0.45) / 0.35) * clamp01((round - 0.3) / 0.3) * (ratioOk ? gauss(ratio, 1, 0.55) : 1) * big;
  const open = clamp01(1 - tpc / 0.6);
  const thin = clamp01((0.35 - round) / 0.15);                       // 很扁的来回(扁椭圆)也算“开放”的摆动
  const moving = clamp01((amp - 0.12) / 0.12) * clamp01((cx + cy - 1) / 2);
  const scores = {
    figure8: moving * open * (ratioOk ? gauss(ratio, 2, 0.5) : 0) * clamp01((round - 0.15) / 0.15) * (1 - 0.6 * horiz),
    around: loop * clamp01((horiz - 0.55) / 0.3) * (0.4 + 0.6 * encircle),
    tumble: loop * clamp01((0.75 - horiz) / 0.3),
    wave: moving * Math.max(open, thin) * (ratioOk ? gauss(ratio, 1, 0.45) : 0) * clamp01((cx - 1) / 1.5) * clamp01((0.5 - round) / 0.15),
  };
  return { c, e1, e2, n: nrm, s1, s2, s3, turns, tpc, cx, cy, ratio, horiz, encircle, amp, round, flat, scores, q };
}

export function createMoveLibrary() {
  const O = { on: true, weight: 0.5 };
  const hist = [];                                           // [t, x, y, z] 身体坐标
  const smooth = Object.fromEntries(MOVE_KEYS.map((k) => [k, 0]));
  const WR = { c: null, v: 0, prev: null };                  // 手腕(身体坐标,米):滑动平均位置、速度
  const S = { label: null, conf: 0, since: 0, phase: 0, applied: 0, feat: null, counts: Object.fromEntries(MOVE_KEYS.map((k) => [k, 0])) };
  // 标准动作:相位 φ → 身体坐标里的手腕位置(按臂长归一化),c 为轨迹重心
  function standard(label, f, phi) {
    switch (label) {
      case "figure8": { const c = [f.c[0], Math.max(f.c[1], -0.25), Math.max(f.c[2], 0.45)], A = 0.55; return [c[0] + A * Math.sin(phi), c[1] + 0.5 * A * Math.sin(2 * phi), c[2] + 0.12 * Math.cos(phi)]; }
      case "around": { const r = 0.85, y = Math.max(f.c[1], 0.15); return [r * Math.cos(phi), y, r * Math.sin(phi)]; }
      case "tumble": { const R = 0.75, c = [f.c[0], Math.min(Math.max(f.c[1], -0.1), 0.25), f.c[2]]; return add(c, add(mul(f.e1, R * Math.cos(phi)), mul(f.e2, R * Math.sin(phi)))); }
      case "wave": { const c = [f.c[0], f.c[1], Math.max(f.c[2], 0.4)], A = 0.6; return [c[0] + A * Math.sin(phi), c[1] + 0.18 * Math.sin(phi - Math.PI / 2), c[2]]; }
    }
    return null;
  }
  // 当前手腕在轨迹上的相位
  function phaseOf(label, f) {
    const q = f.q, n = q.length, cur = q[n - 1], prev = q[Math.max(0, n - 4)];
    if (label === "around") return Math.atan2(f.lastBody[2], f.lastBody[0]);   // 绕身体中轴的方位角
    if (label === "tumble") return Math.atan2(cur[1], cur[0]);                 // 在轨迹平面 (e1,e2) 里的角度
    // 8 字 / S 形:左右分量当作 sin φ,按速度方向确定 cos φ 的符号
    const x = Math.max(-1, Math.min(1, cur[0] / Math.max(1.4 * f.s1, 1e-6))), vx = cur[0] - prev[0];
    return vx >= 0 ? Math.asin(x) : Math.PI - Math.asin(x);
  }
  return {
    O, S, standard,
    reset() { hist.length = 0; WR.c = WR.prev = null; WR.v = 0; for (const k of MOVE_KEYS) smooth[k] = 0; S.label = null; S.conf = 0; S.applied = 0; },
    // wristBody:持龙手腕的身体坐标(米);armLen:臂长(米);now 秒
    observe(wristBody, armLen, now, dt) {
      const L = Math.max(armLen, 0.3), p = mul(wristBody, 1 / L);
      hist.push([now, p[0], p[1], p[2]]);
      while (hist.length && now - hist[0][0] > 2.4) hist.shift();             // 2.4 秒:慢的绕身(约 0.5 圈/秒)也能看到一整圈
      // 30 帧 / 秒取样
      const pts = []; let lastT = -1;
      for (const h of hist) if (h[0] - lastT >= 1 / 30 - 1e-6) { pts.push([h[1], h[2], h[3]]); lastT = h[0]; }
      const f = trajectoryFeatures(pts);
      S.feat = f;
      if (!f) { S.label = null; S.conf = 0; return S; }
      f.lastBody = p;
      const k = 1 - Math.exp(-dt / 0.25);
      for (const key of MOVE_KEYS) smooth[key] += (f.scores[key] - smooth[key]) * k;
      let best = null, bv = 0;
      for (const key of MOVE_KEYS) if (smooth[key] > bv) { bv = smooth[key]; best = key; }
      // 滞回:换成别的动作要比当前的高出 0.1
      if (S.label && best !== S.label && smooth[S.label] > bv - 0.1) best = S.label;
      if (smooth[best] < 0.3) best = null;
      if (best !== S.label) { S.label = best; S.since = now; if (best) S.counts[best]++; }
      S.conf = best ? Math.min(1, smooth[best] / 0.7) : 0;
      if (best) S.phase = phaseOf(best, f);
      return S;
    },
    // 真人手腕(身体坐标,米,混合之前的原始值)
    noteWrist(p, dt) {
      if (!WR.c) { WR.c = p.slice(); WR.prev = p.slice(); return; }
      const k = 1 - Math.exp(-dt / 1.2); WR.c = add(WR.c, mul(sub(p, WR.c), k));
      const v = len(sub(p, WR.prev)) / Math.max(dt, 1e-3); WR.prev = p.slice(); WR.v += (v - WR.v) * (1 - Math.exp(-dt / 0.2));
    },
    // 返回手腕该去的身体坐标(米)和权重;没认出动作 / 手没在动时权重为 0。scale:龙头轨迹归一化用的长度
    target(scale = 0.8, k = 0.3) {
      const f = S.feat; if (!O.on || !S.label || !f || !WR.c) { S.applied = 0; return null; }
      const t = standard(S.label, f, S.phase), gate = clamp01((WR.v - 0.15) / 0.35);
      S.applied = O.weight * S.conf * gate;
      return { pos: add(WR.c, mul(sub(t, f.c), k * scale)), w: S.applied };
    },
  };
}

// 两节 IK:肩 S、原肘 E0(定弯的方向)、目标腕 T、上臂 lu、前臂 lf → [肘, 腕]
export function solveArm(S, E0, T, lu, lf) {
  let d = sub(T, S); const dl = Math.min(Math.max(len(d), Math.abs(lu - lf) + 1e-3), (lu + lf) * 0.999); d = norm(d);
  const a = (lu * lu - lf * lf + dl * dl) / (2 * dl), h = Math.sqrt(Math.max(0, lu * lu - a * a));
  let pole = sub(E0, S); pole = sub(pole, mul(d, dot(pole, d))); if (len(pole) < 1e-6) pole = cross(d, [0, 1, 0]);
  const E = add(add(S, mul(d, a)), mul(norm(pole), h));
  return [E, add(S, mul(d, dl))];
}
