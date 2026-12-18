// 第二阶段 · 动作增强:叠在动捕结果上的风格化层(人物空间 33 点,米)。不改识别,也不改骨骼映射;关掉就是原样输出。
//   amp    幅度 0.8–1.5:手臂每一节相对“最近 0.8 秒的平均方向”的偏离角度乘以 amp(放大的是挥动本身,和手臂基础姿势无关);
//          上身前后左右倾斜相对竖直方向乘以 amp
//   follow 缓冲和跟随 0–1:手肘、手腕跟目标之间加欠阻尼弹簧,动作停下时多走一点再回来(0 = 不加)
//   sway   延迟摆动 0–1:前臂比上臂慢半拍、上身转动比胯慢半拍(0 = 不加)
// 弹簧都在“身体坐标系”里算(以肩 / 胯为原点),人走动时整体不拖。

const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const mul = (a, k) => [a[0] * k, a[1] * k, a[2] * k];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const len = (a) => Math.hypot(a[0], a[1], a[2]);
const norm = (a) => { const l = len(a) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };
const mid = (a, b) => mul(add(a, b), 0.5);
const rot = (v, k, a) => { const c = Math.cos(a), s = Math.sin(a); return add(add(mul(v, c), mul(cross(k, v), s)), mul(k, dot(k, v) * (1 - c))); };
// 把单位向量 a 转到 b 的转轴和角度
const axisAngle = (a, b) => { const c = cross(a, b), s = len(c), d = Math.max(-1, Math.min(1, dot(a, b))); return s < 1e-9 ? [[1, 0, 0], 0] : [mul(c, 1 / s), Math.atan2(s, d)]; };

export const ARMS = [{ s: 11, e: 13, w: 15, h: [17, 19, 21] }, { s: 12, e: 14, w: 16, h: [18, 20, 22] }];

export function bodyFrame(P) {
  const hip = mid(P[23], P[24]), sh = mid(P[11], P[12]);
  const up = norm(sub(sh, hip));
  let right = sub(P[12], P[11]); right = norm(sub(right, mul(up, dot(right, up))));
  let fwd = cross(up, right);
  if (dot(fwd, sub(P[0], mid(P[7], P[8]))) < 0) fwd = mul(fwd, -1);   // “前”= 鼻尖那一侧(镜像开关不影响)
  return { hip, sh, up, right, fwd, toL: (v) => [dot(v, right), dot(v, up), dot(v, fwd)], toW: (l) => add(add(mul(right, l[0]), mul(up, l[1])), mul(fwd, l[2])) };
}

// neutral:人物空间的自然站姿 33 点(待机站姿),用来定义“没动的时候手臂朝哪”
export function createStylizer(neutral) {
  const N = bodyFrame(neutral);
  const rest = ARMS.map((a) => ({ upper: N.toL(norm(sub(neutral[a.e], neutral[a.s]))), fore: N.toL(norm(sub(neutral[a.w], neutral[a.e]))) }));
  const springs = ARMS.map(() => ({ e: null, ev: [0, 0, 0], w: null, wv: [0, 0, 0] }));
  const centre = ARMS.map(() => ({ upper: null, fore: null }));          // 每节手臂方向的滑动平均(身体坐标)
  const twist = { x: null, v: 0 };
  const O = { amp: 1.15, follow: 0.5, sway: 0.4 };
  const out = Array.from({ length: 33 }, () => [0, 0, 0]);
  function spring(st, key, vkey, target, f, zeta, dt) {
    if (!st[key]) { st[key] = target.slice(); st[vkey] = [0, 0, 0]; return st[key]; }
    const w = 2 * Math.PI * f, n = Math.max(1, Math.ceil(dt / (1 / 240))), h = dt / n;
    for (let i = 0; i < n; i++) for (let k = 0; k < 3; k++) {
      st[vkey][k] += (w * w * (target[k] - st[key][k]) - 2 * zeta * w * st[vkey][k]) * h;
      st[key][k] += st[vkey][k] * h;
    }
    return st[key];
  }
  return {
    O,
    stable: false,   // 稳定模式(core 按防抖开关设):不放大幅度、弹簧临界阻尼,只留平滑
    // 第七轮(core 的 HANFU_ARM_TUNE):稳定模式下哪只手臂不过这层弹簧("free" 不握龙那只 / "hold" 握龙那只 / "both";null = 都过),
    // holdK = 握龙手臂在 ARMS 里的序号(-1 = 没握);armSpring = 还过弹簧的手臂改用的频率 {fe, fw}(null = 原来的)
    armOff: null, holdK: -1, armSpring: null,
    reset() { springs.forEach((s) => { s.e = s.w = null; }); centre.forEach((c) => { c.upper = c.fore = null; }); twist.x = null; },
    // P:33×[x,y,z];返回新的 33 点(不改输入)
    apply(P, dt) {
      for (let i = 0; i < 33; i++) { out[i][0] = P[i][0]; out[i][1] = P[i][1]; out[i][2] = P[i][2]; }
      if (dt > 0.1) this.reset();
      const amp = this.stable ? Math.min(O.amp, 1) : O.amp, F = bodyFrame(P);
      // ---- 上身倾斜放大(绕胯转上半身 0–22 号点)
      if (Math.abs(amp - 1) > 1e-3) {
        const [ax, lean] = axisAngle([0, 1, 0], F.up), extra = Math.max(-0.7, Math.min(0.7, (amp - 1) * lean));
        if (Math.abs(extra) > 1e-4) for (let i = 0; i <= 22; i++) out[i] = add(F.hip, rot(sub(out[i], F.hip), ax, extra));
      }
      // ---- 上身转动的延迟(腰部摆动):肩线绕脊柱相对胯的转角加一个慢一点的弹簧
      const G = bodyFrame(out);
      if (O.sway > 1e-3) {
        const hipR = norm(sub(out[24], out[23])), hl = [dot(hipR, G.right), dot(hipR, G.fwd)];
        const yaw = -Math.atan2(hl[1], hl[0]);                      // 肩线相对胯线转过的角度
        if (twist.x == null || dt > 0.1) { twist.x = yaw; twist.v = 0; }
        const f = 5 - 3 * O.sway, w = 2 * Math.PI * f, n = Math.max(1, Math.ceil(dt * 240)), h = dt / n;
        for (let i = 0; i < n; i++) { twist.v += (w * w * (yaw - twist.x) - 2 * 0.75 * w * twist.v) * h; twist.x += twist.v * h; }
        const lag = (twist.x - yaw) * Math.min(1, O.sway * 1.2);
        if (Math.abs(lag) > 1e-4) for (let i = 0; i <= 22; i++) out[i] = add(G.hip, rot(sub(out[i], G.hip), G.up, lag));
      }
      const H = bodyFrame(out);
      // ---- 手臂:幅度 → 弹簧(跟随 + 延迟)→ 保持骨长重建
      ARMS.forEach((a, k) => {
        const S = out[a.s], E0 = out[a.e], W0 = out[a.w], lu = len(sub(E0, S)), lf = len(sub(W0, E0));
        if (!(lu > 1e-4 && lf > 1e-4)) return;
        // 幅度:每一节相对自然站姿方向的偏离角 × amp(最多 170°)
        let du = H.toL(norm(sub(E0, S))), df = H.toL(norm(sub(W0, E0)));
        const cen = centre[k], kc = 1 - Math.exp(-dt / 0.8);
        cen.upper = cen.upper ? norm(add(cen.upper, mul(sub(du, cen.upper), kc))) : du.slice();
        cen.fore = cen.fore ? norm(add(cen.fore, mul(sub(df, cen.fore), kc))) : df.slice();
        if (Math.abs(amp - 1) > 1e-3) {
          const [au, tu] = axisAngle(cen.upper, du); du = rot(cen.upper, au, Math.min(tu * amp, 2.97));
          const [af, tf] = axisAngle(cen.fore, df); df = rot(cen.fore, af, Math.min(tf * amp, 2.97));
        }
        let eL = add(mul(du, lu), [0, 0, 0]), wL = add(eL, mul(df, lf));                  // 相对肩、身体坐标系
        const off = this.stable && this.armOff && (this.armOff === "both" || (this.armOff === "free") === (k !== this.holdK));
        if ((O.follow > 1e-3 || O.sway > 1e-3) && !off) {
          let zeta = this.stable ? 1 : 1 - 0.55 * O.follow, fe = 11 - 4 * O.sway, fw = 8 - 4.5 * O.sway;   // 稳定模式临界阻尼:跟随但不过冲回弹
          if (this.stable && this.armSpring) { fe = this.armSpring.fe; fw = this.armSpring.fw; }
          const se = spring(springs[k], "e", "ev", eL, fe, zeta, dt), sw = spring(springs[k], "w", "wv", wL, fw, zeta, dt);
          eL = mul(norm(se), lu); wL = add(eL, mul(norm(sub(sw, eL)), lf));
        }
        const E = add(S, H.toW(eL)), W = add(S, H.toW(wL));
        // 手掌三点跟着前臂转
        const [ah, th] = axisAngle(norm(sub(W0, E0)), norm(sub(W, E)));
        for (const i of a.h) out[i] = add(W, rot(sub(out[i], W0), ah, th));
        out[a.e] = E; out[a.w] = W;
      });
      return out;
    },
  };
}
