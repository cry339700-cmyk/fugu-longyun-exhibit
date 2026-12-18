// 实时动捕核心算法(浏览器和 node 测试共用,不依赖 three.js / DOM):
//  1. pickPerson:画面里有多个人时,只跟锁定的那个人(按位置、身形连续性),不跳到旁人身上
//  2. JointFilter:按关节分组的 One Euro 平滑 + 速度预测(补识别延迟,手臂最多往前推 70 ms),看不清的关节保持不动
//  3. FootLock:脚着地时把它钉在地上,人物整体位移跟着支撑脚走,不再“滑步”
// 坐标:pickPerson 用画面坐标(0–1);JointFilter / FootLock 用人物空间(米,Y 向上)

// ------------------------------------------------------------ 1. 选人
// lm:33 个 [x, y, z, 可见度](画面坐标)。返回 {cx, cy, s, vis}:躯干中心、躯干大小(按画面高)、可见度
export function bodyInfo(lm, aspect) {
  const v = (i) => lm[i][3] ?? 1;
  const ids = [11, 12, 23, 24].filter((i) => v(i) > 0.3);
  const use = ids.length >= 2 ? ids : [11, 12, 23, 24];
  let cx = 0, cy = 0;
  for (const i of use) { cx += lm[i][0] / use.length; cy += lm[i][1] / use.length; }
  const sh = [(lm[11][0] + lm[12][0]) / 2, (lm[11][1] + lm[12][1]) / 2], hp = [(lm[23][0] + lm[24][0]) / 2, (lm[23][1] + lm[24][1]) / 2];
  const torso = Math.hypot((sh[0] - hp[0]) * aspect, sh[1] - hp[1]);
  const shw = Math.hypot((lm[11][0] - lm[12][0]) * aspect, lm[11][1] - lm[12][1]);
  let vis = 0; for (const i of [0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]) vis += v(i) / 13;
  return { cx, cy, s: Math.max(torso, shw, 0.02), vis };
}
// people:[lm, ...];prev:上一次跟的人 {cx, cy, s, age}(age 毫秒)或 null;click:点选的画面位置 {x, y} 或 null
// 返回 {index, why}:index = -1 表示这一帧不认(旁人、突然跳远)
export function pickPerson(people, aspect, prev, click = null) {
  if (!people.length) return { index: -1, why: "none" };
  const info = people.map((lm) => bodyInfo(lm, aspect));
  if (click) {                                       // 点选:离点击位置最近的那个人(按躯干大小归一)
    let bi = 0, bd = Infinity;
    info.forEach((b, i) => { const d = Math.hypot((b.cx - click.x) * aspect, b.cy - click.y) / b.s; if (d < bd) { bd = d; bi = i; } });
    return { index: bi, why: "click" };
  }
  if (!prev || prev.age > 2500) {                    // 还没锁定 / 丢了很久:挑最大、最靠中间、看得最清楚的
    let bi = 0, bs = -Infinity;
    info.forEach((b, i) => { const sc = b.s * (1 - 0.8 * Math.abs(b.cx - 0.5)) * (0.5 + b.vis); if (sc > bs) { bs = sc; bi = i; } });
    return { index: bi, why: "new" };
  }
  // 已锁定:位置(按躯干大小归一)+ 大小变化 的代价最小的那个
  const allow = 1.6 + (3 * Math.min(prev.age, 1000)) / 1000;    // 丢得越久允许偏离越远
  let bi = -1, bc = Infinity;
  info.forEach((b, i) => {
    const d = Math.hypot((b.cx - prev.cx) * aspect, b.cy - prev.cy) / prev.s;
    const ds = Math.abs(Math.log(b.s / prev.s));
    const c = d + 2.5 * ds;
    if (c < bc) { bc = c; bi = i; }
  });
  if (bc > allow) return { index: -1, why: "jump" };   // 只剩远处的人(旁人)/ 一帧跳远的误识别:不认
  return { index: bi, why: "track" };
}

// ------------------------------------------------------------ 2. 关节平滑 + 预测
// 分组参数:mc 最低截止频率(Hz,越低越稳)、beta 速度增益(越大动得快时越跟手)、lead 预测比例(0–1,乘以识别延迟)
export const GROUPS = {
  // acc:预测里加速度项的比例(手臂画圈、甩动是曲线运动,只按直线推会偏到圈外)
  arm: { mc: 1.4, beta: 10, dc: 4, lead: 1.0, acc: 1.5 },     // 肘、腕、手:最在意延迟
  torso: { mc: 1.0, beta: 1.5, dc: 2, lead: 0.6, acc: 0 },    // 头、肩、髋
  leg: { mc: 1.2, beta: 2.5, dc: 3, lead: 0.25, acc: 0 },     // 膝、踝、脚:预测多了脚会“漂”
};
export const groupOf = (i) => (i >= 13 && i <= 22 ? "arm" : i >= 25 ? "leg" : "torso");
const alpha = (cut, dt) => 1 / (1 + 1 / (2 * Math.PI * cut) / dt);

export class JointFilter {
  constructor(n = 33, maxLead = 0.07) {
    this.n = n; this.maxLead = maxLead;          // 最多往前推 70 ms
    this.x = new Float64Array(n * 3); this.dx = new Float64Array(n * 3); this.v = new Float64Array(n * 3); this.a = new Float64Array(n * 3);
    this.t = 0; this.ok = false; this.held = new Uint8Array(n); this.heldFor = new Float64Array(n); this.gap = 1 / 30;
    // 道具防抖(propStable)用:armDead = 肘 / 腕 / 手的软死区(米,0 = 关),armMc = 这组静止时的截止频率(null = 用分组默认)。
    // y = 对外的输出(死区之后);不开时 y 和 x 完全一样
    this.armDead = 0; this.armMc = null; this.y = new Float64Array(n * 3);
    // armLead = 手臂组的预测比例(null = 用分组默认 1.0)。手臂方向另有 ArmDirectionFilter 预测时设 0:两套预测按权重混合,
    // 这边往前推约 85 ms、那边握龙手最多 25 ms,权重随识别结果新旧变化,手就在两者之间来回跳(离线重放:手的高频抖动多出 1.5 倍,却没换来提前量)
    this.armLead = null;
    // legLead = 腿组的预测比例(null = 默认 0.25)。离线重放:腿的外推让小腿 / 脚偶尔一下跳 9–13 cm,设 0 后脚的高频抖动少近一半,没测出变慢
    this.legLead = null;
    this.calm = null; this.calmMc = 0.5; this.calmBeta = 2;   // calm 那只手臂的截止频率 = calmMc + calmBeta × 速度
    // interpSlow:识别慢(结果间隔 > 45 ms)时在上一次和这一次结果之间按到达后的时间插值,不再一走一停;arrive = 这次结果到达的时刻(秒,和 predict 的 tNow 同一时间轴)
    this.interpSlow = false; this.arrive = null; this.yPrev = new Float64Array(n * 3); this.hasPrev = false;
  }
  reset() { this.ok = false; this.dx.fill(0); this.v.fill(0); this.a.fill(0); }
  // P:n×3 数组(米),vis:n 个可见度,t:采集时刻(秒)
  update(P, vis, t) {
    const dt = this.ok ? t - this.t : 0;
    if (this.ok) { this.yPrev.set(this.y); this.hasPrev = true; } else this.hasPrev = false;
    if (this.ok && dt > 0 && dt < 0.5) this.gap += (dt - this.gap) * 0.2;   // 识别结果之间的平均间隔
    if (!this.ok || dt <= 0 || dt > 0.5) {         // 第一次 / 断了很久:直接对齐
      for (let k = 0; k < this.n * 3; k++) { this.x[k] = P[k]; this.y[k] = P[k]; this.dx[k] = 0; this.v[k] = 0; this.a[k] = 0; }
      this.t = t; this.ok = true; return;
    }
    for (let i = 0; i < this.n; i++) {
      // 看不清的关节:先保持 0.5 秒(一闪而过的遮挡不乱跳);一直看不清(出了画面、被挡住很久)就慢慢跟着模型的估计走,不永远冻住
      const g = GROUPS[groupOf(i)], low = (vis[i] ?? 1) < 0.35;
      this.heldFor[i] = low ? this.heldFor[i] + dt : 0;
      const hold = low && this.heldFor[i] < 0.5, slow = low && !hold;
      this.held[i] = low ? 1 : 0;
      for (let a = 0; a < 3; a++) {
        const k = i * 3 + a;
        if (hold) { this.v[k] *= 0.5; this.a[k] = 0; continue; } // 看不清:位置不动,速度衰减(不往前推)
        if (slow) { this.x[k] += (P[k] - this.x[k]) * alpha(0.8, dt); this.v[k] = 0; this.a[k] = 0; continue; }
        const raw = (P[k] - this.x[k]) / dt;
        this.dx[k] += (raw - this.dx[k]) * alpha(g.dc, dt);
        const prev = this.x[k];
        const calm = this.calm && this.calm.includes(i);   // calm:不握龙那只手臂的关节,平滑加重(它不牵动龙,不必追求低延迟)
        this.x[k] += (P[k] - this.x[k]) * alpha(calm ? this.calmMc + this.calmBeta * Math.abs(this.dx[k]) : (this.armMc != null && g === GROUPS.arm ? this.armMc : g.mc) + g.beta * Math.abs(this.dx[k]), dt);
        const pv = this.v[k];
        this.v[k] = (this.x[k] - prev) / dt;                        // 平滑后位置的速度(预测用)
        if (g.acc) this.a[k] += ((this.v[k] - pv) / dt - this.a[k]) * 0.3;
      }
    }
    // 软死区:关节平滑后的位置变化小于 armDead 时输出不动,超过的部分才跟(人站着不动时手就是静止的)
    for (let i = 0; i < this.n; i++) {
      const o = i * 3;
      const dead = this.armDead > 0 && groupOf(i) === "arm" ? this.armDead : 0;
      if (!dead) { this.y[o] = this.x[o]; this.y[o + 1] = this.x[o + 1]; this.y[o + 2] = this.x[o + 2]; continue; }
      const d0 = this.x[o] - this.y[o], d1 = this.x[o + 1] - this.y[o + 1], d2 = this.x[o + 2] - this.y[o + 2], m = Math.hypot(d0, d1, d2);
      if (m > dead) { const f = (m - dead) / m; this.y[o] += d0 * f; this.y[o + 1] += d1 * f; this.y[o + 2] += d2 * f; }
    }
    this.t = t;
  }
  // 预测到 tNow(秒):out = n×3,lead = min(tNow − 采集时刻, maxLead) × 分组比例
  predict(tNow, out) {
    const ahead = Math.min(Math.max(tNow - this.t, 0), this.maxLead);
    // 识别慢(结果间隔大)时,两次结果之间手已经走了很远,往前推会冲过头、一抽一抽:30 帧/秒全用,15 帧/秒及以下不预测;加速度项只在 25 帧/秒以上用
    const rateK = Math.min(Math.max((0.066 - this.gap) / 0.033, 0), 1), accK = Math.min(Math.max((0.042 - this.gap) / 0.008, 0), 1);
    for (let i = 0; i < this.n; i++) {
      // 慢的时候不预测(静止时预测只会把噪声放大成抖动);每秒 0.2 → 0.6 米之间逐渐用上
      const sp = Math.hypot(this.dx[i * 3], this.dx[i * 3 + 1], this.dx[i * 3 + 2]), u = Math.min(Math.max((sp - 0.2) / 0.4, 0), 1);
      const g = GROUPS[groupOf(i)], L = ahead * (this.armLead != null && g === GROUPS.arm ? this.armLead : this.legLead != null && g === GROUPS.leg ? this.legLead : g.lead) * rateK * u * u * (3 - 2 * u);
      for (let a = 0; a < 3; a++) {
        const k = i * 3 + a, lin = this.v[k] * L;
        let cur = g.acc * accK * 0.5 * this.a[k] * L * L;
        const lim = Math.abs(lin) * 0.6 + 0.004;                    // 加速度项最多是直线部分的 60%(急停时不甩过头)
        if (cur > lim) cur = lim; else if (cur < -lim) cur = -lim;
        out[k] = this.y[k] + lin + cur;
      }
    }
    // 识别慢:从上一次结果平滑过渡到这一次(gap 45 → 60 ms 之间逐渐启用;正常 25 帧/秒以上不参与)
    const slowK = this.interpSlow && this.hasPrev && this.arrive != null ? Math.min(Math.max((this.gap - 0.045) / 0.015, 0), 1) : 0;
    if (slowK > 0) {
      const u = Math.min(Math.max((tNow - this.arrive) / Math.max(this.gap, 1e-3), 0), 1), w = slowK * (1 - u);
      for (let k = 0; k < this.n * 3; k++) out[k] += (this.yPrev[k] - this.y[k]) * w;
    }
    return out;
  }
}

// ------------------------------------------------------------ 3. 脚步锁定
// 每帧给:两只脚鞋底在人物空间(相对人物根节点,不含整体位移)的位置 feet = {L:[x,y,z], R:[x,y,z]},
// 画面估计的整体位移目标 target = [x, z](米),dt(秒)。返回人物根节点的 [x, z]。
// 着地判定:鞋底离最低点不到 contactH,且这只脚在世界里的水平速度小于 vMax;着地的脚钉住,根节点 = 钉点 − 脚的相对位置。
// 两只脚都离地(跳、快速换步)时根节点向画面估计的目标靠;长时间偏离目标太多时慢慢拉回(防累积漂移)。
export class FootLock {
  constructor({ contactH = 0.035, vMax = 0.35, follow = 4, maxDrift = 0.35, pull = 0.6 } = {}) {
    Object.assign(this, { contactH, vMax, follow, maxDrift, pull });
    this.root = [0, 0]; this.anchor = null; this.side = null; this.prev = null; this.ok = false; this.tf = [0, 0];
  }
  reset(x = 0, z = 0) { this.root = [x, z]; this.anchor = null; this.side = null; this.prev = null; this.ok = false; this.tf = [x, z]; }
  step(feet, target, dt) {
    const r = this.root;
    if (!this.ok) { r[0] = target[0]; r[1] = target[1]; this.tf = target.slice(); this.ok = true; }
    const kt = 1 - Math.exp(-dt * 8);                 // 画面估计的位移有噪声:先平滑(约 0.12 秒)再拿来算脚速
    this.tf[0] += (target[0] - this.tf[0]) * kt; this.tf[1] += (target[1] - this.tf[1]) * kt;
    target = this.tf;
    const low = Math.min(feet.L[1], feet.R[1]);
    const speed = {};
    for (const s of ["L", "R"]) {                 // 世界水平速度 ≈ 相对位置的变化 + 根节点目标的变化
      if (!this.prev || dt <= 0) { speed[s] = 0; continue; }
      const dx = feet[s][0] - this.prev.feet[s][0] + target[0] - this.prev.target[0];
      const dz = feet[s][2] - this.prev.feet[s][2] + target[1] - this.prev.target[1];
      speed[s] = Math.hypot(dx, dz) / dt;
    }
    // 另一只脚明显抬起(高出 2 倍判定高度)时,低的那只就是支撑脚:速度放宽到 4 倍(身体晃、画面估计有误差时也钉住)
    const lifted = (s) => feet[s === "L" ? "R" : "L"][1] - feet[s][1] > this.contactH * 2;
    const down = (s, k = 1) => feet[s][1] - low < this.contactH * k && speed[s] < this.vMax * k * (lifted(s) ? 4 : 1);
    let side = this.side && down(this.side, 1.6) ? this.side : null;     // 已钉住的脚:放宽 1.6 倍才算抬起(滞后,不来回换)
    if (!side) { const c = ["L", "R"].filter((s) => down(s)); side = c.length === 2 ? (feet.L[1] <= feet.R[1] ? "L" : "R") : c[0] || null; }
    if (side) {
      if (side !== this.side || !this.anchor) this.anchor = [r[0] + feet[side][0], r[1] + feet[side][2]];   // 新钉点:就在脚现在的位置,不跳
      r[0] = this.anchor[0] - feet[side][0]; r[1] = this.anchor[1] - feet[side][2];
      const ex = target[0] - r[0], ez = target[1] - r[1], e = Math.hypot(ex, ez);   // 偏离画面估计太多:慢慢拉回(这时会有一点点滑)
      if (e > this.maxDrift) { const k = (1 - Math.exp(-dt * this.pull)) * (e - this.maxDrift) / e; r[0] += ex * k; r[1] += ez * k; this.anchor[0] += ex * k; this.anchor[1] += ez * k; }
    } else {
      this.anchor = null;
      const k = 1 - Math.exp(-dt * this.follow);
      r[0] += (target[0] - r[0]) * k; r[1] += (target[1] - r[1]) * k;
    }
    this.side = side;
    this.prev = { feet: { L: feet.L.slice(), R: feet.R.slice() }, target: target.slice() };
    return r;
  }
}
