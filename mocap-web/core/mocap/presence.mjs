// 第一阶段:在场判断 + 待机动作 + T 字校准。全部工作在“识别结果 → 重定向”之间,不改识别,也不改骨骼映射:
//   - 在场判断:人走出画面 / 被遮挡 / 置信度太低 / 换了一个人时,0.5 秒内从实时动作平滑过渡到待机动作;有人站稳 0.25 秒后再淡入实时动作。
//   - 待机动作:没人的时候循环“轻舞龙 → 招手 → 整理衣服”。输出和识别结果同一种 33 点世界坐标,走同一套重定向,所以龙、红绸物理照常。
//   - T 字校准:3 秒倒计时后量 1.2 秒,按“臂长 / 躯干长”“腿长 / 躯干长”和模型的比例差调整手臂、腿的骨骼长度。
// 坐标:MediaPipe 世界坐标约定(米,胯为原点,y 朝下)。core 负责镜像成人物空间。

const SWAP = (() => { const m = Array.from({ length: 33 }, (_, i) => i); [[1, 4], [2, 5], [3, 6], [7, 8], [9, 10]].forEach(([a, b]) => { m[a] = b; m[b] = a; }); for (let i = 11; i < 33; i += 2) { m[i] = i + 1; m[i + 1] = i; } return m; })();
const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const mul = (a, k) => [a[0] * k, a[1] * k, a[2] * k];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const len = (a) => Math.hypot(a[0], a[1], a[2]);
const norm = (a) => { const l = len(a) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };
const mix = (a, b, t) => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
const dist = (P, i, j) => len(sub(P[i], P[j]));
const mid = (a, b) => mul(add(a, b), 0.5);
const smooth = (x) => { x = Math.min(1, Math.max(0, x)); return x * x * (3 - 2 * x); };
// 绕单位轴 k 转 a 弧度(Rodrigues)
const rot = (v, k, a) => { const c = Math.cos(a), s = Math.sin(a); return add(add(mul(v, c), mul(cross(k, v), s)), mul(k, dot(k, v) * (1 - c))); };

// 镜像一个 33 点姿态(左右互换、x 取反):待机数据是右手持龙,要左手持龙时整体镜像
export function mirrorPose(P, out = P.map((p) => [0, 0, 0])) {
  const src = P.map((p) => p.slice());
  for (let i = 0; i < 33; i++) { const q = src[SWAP[i]]; out[i][0] = -q[0]; out[i][1] = q[1]; out[i][2] = q[2]; }
  return out;
}

// ------------------------------------------------------------------ 待机动作
// 一个循环 IDLE_CYCLE 秒:轻舞龙(0–7)→ 招手(7–12)→ 整理衣服(12–17)→ 轻舞龙(17–22)。段与段之间 0.9 秒交叉淡化。
export const IDLE_CYCLE = 22;
const SEGMENTS = [["dance", 0, 7], ["wave", 7, 12], ["tidy", 12, 17], ["dance", 17, 22]];
export function createIdle(data) {
  const stand = data.stand.map((p) => p.slice());
  const dance = data.dance;
  const hip = mid(stand[23], stand[24]), sh = mid(stand[11], stand[12]);
  const up = norm(sub(sh, hip));                                          // y 朝下的坐标里,“上”是 -y 方向
  const right = norm(sub(stand[12], stand[11]));                          // 人自己的右边
  let fwd = norm(cross(up, right));
  if (dot(fwd, sub(stand[0], mid(stand[7], stand[8]))) < 0) fwd = mul(fwd, -1);   // 朝向鼻尖一侧 = 面朝前
  const L = { 11: [dist(stand, 11, 13), dist(stand, 13, 15)], 12: [dist(stand, 12, 14), dist(stand, 14, 16)] };
  const SIDE = { 11: { e: 13, w: 15, h: [17, 19, 21], s: -1 }, 12: { e: 14, w: 16, h: [18, 20, 22], s: 1 } };

  function arm(P, shoulder, ud, fd) {
    const A = SIDE[shoulder], [lu, lf] = L[shoulder], S = P[shoulder];
    const E = add(S, mul(norm(ud), lu)), f = norm(fd), W = add(E, mul(f, lf));
    P[A.e] = E; P[A.w] = W;
    // 手掌三点:小指根 / 食指根 / 拇指,掌心朝身体内侧
    const inward = norm(sub(mul(right, -A.s), mul(f, dot(mul(right, -A.s), f))));
    const thumbDir = norm(cross(f, inward)), t = dot(thumbDir, fwd) < 0 ? mul(thumbDir, -1) : thumbDir;
    P[A.h[0]] = add(W, add(mul(f, 0.07), mul(t, -0.02)));
    P[A.h[1]] = add(W, add(mul(f, 0.08), mul(t, 0.02)));
    P[A.h[2]] = add(W, add(mul(f, 0.035), mul(t, 0.04)));
  }
  // 两节手臂 IK:手腕到 target,肘往 pole 方向弯
  function reach(P, shoulder, target, pole) {
    const [lu, lf] = L[shoulder], S = P[shoulder];
    let d = sub(target, S); const dl = Math.min(len(d), (lu + lf) * 0.995); d = norm(d);
    const a = (lu * lu - lf * lf + dl * dl) / (2 * dl), h = Math.sqrt(Math.max(0, lu * lu - a * a));
    const perp = norm(sub(pole, mul(d, dot(pole, d))));
    const E = add(add(S, mul(d, a)), mul(perp, h));
    arm(P, shoulder, sub(E, S), sub(add(S, mul(d, dl)), E));
  }
  function relaxed(P, shoulder, t, phase = 0) {
    const s = SIDE[shoulder].s, sway = 0.08 * Math.sin(2 * Math.PI * (t / 3.1) + phase);
    arm(P, shoulder, add(add(mul(up, -0.96), mul(right, s * 0.16)), mul(fwd, 0.1 + sway)), add(add(mul(up, -0.62), mul(fwd, 0.72)), mul(right, s * 0.12)));
  }
  function breathe(P, t) {
    const k = 0.006 * Math.sin(2 * Math.PI * t / 3.6), yaw = 0.05 * Math.sin(2 * Math.PI * t / 7.3);
    for (let i = 0; i <= 22; i++) { const r = add(sub(rot(sub(P[i], hip), up, yaw), sub(P[i], hip)), mul(up, k)); P[i] = add(P[i], r); }
  }
  function headLook(P, down, turn) {
    const pivot = add(mid(P[11], P[12]), mul(up, 0.08));
    for (let i = 0; i <= 10; i++) P[i] = add(pivot, rot(rot(sub(P[i], pivot), right, down), up, turn));
  }
  const poses = {
    dance(t, P) {
      const n = dance.length, x = (t * 0.85 * 30) % n, i = Math.floor(x), j = (i + 1) % n, u = x - i;
      for (let p = 0; p < 33; p++) {
        const d = mix(dance[i][p], dance[j][p], u);
        P[p] = mix(stand[p], d, p >= 11 && p <= 22 ? 1 : 0.55);            // 手臂完全跟样本数据(画圈的幅度要看得出来),身体只取 55%:站得稳
      }
    },
    wave(t, P) {                                                           // 空手(左手)招手,持龙手垂在身侧带一点小圈
      for (let p = 0; p < 33; p++) P[p] = stand[p].slice();
      const th = 0.42 * Math.sin(2 * Math.PI * 1.35 * t);
      arm(P, 11, add(add(mul(right, -0.82), mul(up, 0.3)), mul(fwd, 0.38)), add(add(mul(up, Math.cos(th)), mul(right, -Math.sin(th))), mul(fwd, 0.22)));
      relaxed(P, 12, t);
      headLook(P, 0.05, -0.12);
    },
    tidy(t, P) {                                                           // 左手顺着裙子前面往下抚平,右手(持龙)收在腰侧,低头看
      for (let p = 0; p < 33; p++) P[p] = stand[p].slice();
      const s = 0.5 - 0.5 * Math.cos(2 * Math.PI * t / 2.4);
      reach(P, 11, add(add(add(hip, mul(up, 0.04 - 0.26 * s)), mul(fwd, 0.19)), mul(right, -0.05 + 0.04 * s)), add(add(mul(fwd, -0.3), mul(right, -1)), mul(up, -0.4)));
      reach(P, 12, add(add(add(hip, mul(up, 0.07)), mul(fwd, 0.16)), mul(right, 0.16)), add(mul(right, 1), mul(fwd, -0.4)));
      headLook(P, -0.32, -0.08);
    },
  };
  const tmp = Array.from({ length: 33 }, () => [0, 0, 0]);
  return {
    stand,
    // t:秒;holdWrist:持龙的 MediaPipe 手腕编号(16 右 / 15 左);out:33×[x,y,z]
    sample(t, holdWrist, out) {
      const c = ((t % IDLE_CYCLE) + IDLE_CYCLE) % IDLE_CYCLE, fade = 0.9;
      let wsum = 0;
      for (let p = 0; p < 33; p++) out[p][0] = out[p][1] = out[p][2] = 0;
      for (const [name, a, b] of SEGMENTS) {
        // 段的权重:进入前 fade/2 开始升,结束后 fade/2 降完(首尾两段在循环接缝处互相淡化)
        let w = Math.min(smooth((c - a + fade / 2) / fade), smooth((b + fade / 2 - c) / fade));
        if (a === 0) w = Math.max(w, smooth((c - (IDLE_CYCLE - fade / 2)) / fade));
        if (b === IDLE_CYCLE) w = Math.max(w, smooth((fade / 2 - c) / fade));
        if (w <= 1e-3) continue;
        poses[name](c, tmp); wsum += w;
        for (let p = 0; p < 33; p++) for (let k = 0; k < 3; k++) out[p][k] += tmp[p][k] * w;
      }
      for (let p = 0; p < 33; p++) for (let k = 0; k < 3; k++) out[p][k] /= wsum || 1;
      breathe(out, t);
      if (holdWrist === 15) mirrorPose(out, out);
      return out;
    },
    segment(t) { const c = ((t % IDLE_CYCLE) + IDLE_CYCLE) % IDLE_CYCLE; return (SEGMENTS.find(([, a, b]) => c >= a && c < b) || SEGMENTS[0])[0]; },
  };
}

// ------------------------------------------------------------------ 在场判断
// good:这一帧的识别可用(有人、没被遮挡、置信度够)。人来了要连续可用 enterS 秒才淡入(防止路人一闪而过);
// 人没了 graceS 秒后开始淡出,outS 秒淡完(识别丢失判定 0.1 秒 + graceS + outS ≤ 0.5 秒)。
// bridge:换人 / 识别跳变时,从“刚才画着的样子”在 bridgeS 秒内过渡到新姿态,不硬切。
export function createPresence(o = {}) {
  const P = Object.assign({ enterS: 0.25, graceS: 0.05, inS: 0.5, outS: 0.35, bridgeS: 0.45 }, o);
  const S = { w: 0, target: 0, goodFor: 0, badFor: 0, reason: "no-person", bridgeW: 0, bridge: null, enters: 0, exits: 0 };
  return {
    S, P,
    step(dt, good, reason) {
      if (good) { S.goodFor += dt; S.badFor = 0; } else { S.badFor += dt; S.goodFor = 0; S.reason = reason; }
      if (S.target === 0 && S.goodFor >= P.enterS) { S.target = 1; S.enters++; }
      if (S.target === 1 && S.badFor >= P.graceS) { S.target = 0; S.exits++; }
      const rate = S.target ? 1 / P.inS : 1 / P.outS;
      S.w += Math.max(-rate * dt, Math.min(rate * dt, S.target - S.w));
      if (S.bridgeW > 0) S.bridgeW = Math.max(0, S.bridgeW - dt / P.bridgeS);
      return smooth(S.w);
    },
    // 记下当前画着的 33 点,接下来 bridgeS 秒从它过渡过去
    jump(shown) { if (!shown) return; S.bridge = shown.map((p) => p.slice()); S.bridgeW = 1; },
    // 把 bridge 叠到输出上
    blendBridge(out) {
      if (!(S.bridgeW > 0) || !S.bridge) return out;
      const k = smooth(S.bridgeW);
      for (let i = 0; i < 33; i++) out[i] = mix(out[i], S.bridge[i], k);
      return out;
    },
    get weight() { return smooth(S.w); },
  };
}

// 识别质量:返回 { good, reason }。vis:33 个可见度;age:最新可用结果距今毫秒
const CORE_JOINTS = [11, 12, 13, 14, 23, 24];
// lostMs:多久没有新结果算“识别不到”。按识别帧率自适应(3.5 个识别间隔,100–450 ms):机器忙、识别掉到 15 帧时,
// 结果间隔本来就会超过 100 ms,固定 100 ms 会在“跟踪 / 丢失”之间来回跳
export function poseQuality(vis, age, gate, lostMs = 100) {
  if (!(age < lostMs)) return { good: false, reason: "lost" };                    // 人走出画面 / 识别不到
  if (gate === "orientation-rejected") return { good: false, reason: "unstable" };
  let sum = 0, low = 0;
  for (const j of CORE_JOINTS) { const v = vis[j] ?? 0; sum += v; if (v < 0.35) low++; }
  if (low >= 3) return { good: false, reason: "occluded" };                       // 肩肘胯里一半以上看不清:被遮挡
  if (sum / CORE_JOINTS.length < 0.55) return { good: false, reason: "low-confidence" };
  return { good: true, reason: "ok" };
}

// ------------------------------------------------------------------ T 字校准
// P:33×[x,y,z](任意一致的米制坐标),vis:可见度
export function measureBody(P) {
  const arm = (dist(P, 11, 13) + dist(P, 13, 15) + dist(P, 12, 14) + dist(P, 14, 16)) / 2;
  const leg = (dist(P, 23, 25) + dist(P, 25, 27) + dist(P, 24, 26) + dist(P, 26, 28)) / 2;
  const sh = mid(P[11], P[12]), hp = mid(P[23], P[24]), ear = mid(P[7], P[8]);
  const torso = len(sub(sh, hp));
  const span = dist(P, 15, 16) + 2 * 0.185;                                       // 手腕到中指尖约 18.5 cm
  const height = leg + torso + len(sub(ear, sh)) + 0.12 + 0.08;                   // 耳到头顶约 12 cm,脚踝到鞋底约 8 cm
  return { arm, leg, torso, span, height };
}
export function isTPose(P, vis) {
  for (const j of [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]) if ((vis[j] ?? 0) < 0.5) return false;
  const angle = (a, b, c) => { const u = norm(sub(P[a], P[b])), v = norm(sub(P[c], P[b])); return Math.acos(Math.max(-1, Math.min(1, dot(u, v)))) * 180 / Math.PI; };
  const up = norm(sub(mid(P[11], P[12]), mid(P[23], P[24])));
  for (const [s, e, w] of [[11, 13, 15], [12, 14, 16]]) {
    if (angle(s, e, w) < 145) return false;                                       // 手臂伸直
    const d = norm(sub(P[w], P[s]));
    if (Math.abs(dot(d, up)) > 0.42) return false;                                // 和躯干大致垂直(±25°)
  }
  return true;
}
export function createCalibration() {
  const C = { state: "idle", until: 0, end: 0, samples: [], result: null, message: "" };
  return {
    C,
    start(now) { Object.assign(C, { state: "countdown", until: now + 3000, end: 0, samples: [], message: "请面向屏幕,双臂平举成 T 字" }); },
    cancel() { C.state = "idle"; C.message = ""; },
    tick(now) {
      if (C.state === "countdown" && now >= C.until) { C.state = "measure"; C.end = now + 1200; C.message = "保持不动……"; }
      if (C.state === "measure" && now >= C.end) {
        if (C.samples.length >= 12) {
          const med = (k) => { const a = C.samples.map((s) => s[k]).sort((x, y) => x - y); return a[a.length >> 1]; };
          C.result = { arm: med("arm"), leg: med("leg"), torso: med("torso"), span: med("span"), height: med("height"), n: C.samples.length };
          C.state = "done"; C.message = "校准完成";
        } else { C.state = "fail"; C.message = C.samples.length ? "T 字姿势不够稳定,请双臂平举、站直后重试" : "没有检测到 T 字姿势,请站到画面中间、双臂平举后重试"; }
        return C.state;
      }
      return null;
    },
    observe(P, vis, now) { if (C.state === "measure" && isTPose(P, vis)) C.samples.push(measureBody(P)); },
    countdown(now) { return C.state === "countdown" ? Math.max(0, (C.until - now) / 1000) : 0; },
  };
}
