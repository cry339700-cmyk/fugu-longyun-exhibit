// 转身跟踪(网格贝叶斯滤波)。lite 在人侧身、背对镜头时经常把人前后 / 左右认反:
//   原样 I、前后认反 B(左右标签对调 + 深度取反,朝向 y → 180° − y,最常见:背对时模型以为是正面)、
//   只左右对调 A(y → y + 180°)、只深度取反 D(y → −y,侧身时转向哪边认反)。
// 状态是「朝向 θ(120 格,每格 3°)× 转速 ω(19 格,−900…900°/s)」的概率表,每来一帧:
//   预测:按各自转速平移 + 扩散 + 转速随机变化(慢慢回落)+ 一点点「多半面朝观众」的偏好;
//   更新:四种解释各有先验(I 0.65、B 0.3、A/D 各 0.075)的朝向似然 × 画面宽度似然
//         (肩、胯在画面里的宽度 ÷ 3D 宽度 ≈ |cos θ|,不受模型深度估错影响,能分出「侧到 60° 又转回」和「转过侧面到背后」)。
// 输出:后验最可能的朝向、转速、这一帧该用哪种解释(离朝向最近,原样优先);四种都离得太远就标记 skip(这一帧不用)。
// 离线用 Multi-HMR 2 参照(样本视频 8 段录制、约 33 遍)调过:朝向错 90° 以上的帧 lite 原样 2.0% → 0.1%,中位误差 6.8° → 5.9°。
// 朝向约定和 core 里 poseFlipped 一样:原始世界坐标(不镜像),y = atan2(−(左.z − 右.z), 左.x − 右.x),0 = 正对镜头。
export const SWAP33 = [0, 4, 5, 6, 1, 2, 3, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 18, 17, 20, 19, 22, 21, 24, 23, 26, 25, 28, 27, 30, 29, 32, 31];
export const TURN_DEF = { N: 120, wmax: 900, M: 19, sth: 4, sw: 100, tau: 0.6, kfront: 0.02, pI: 0.65, pB: 0.3, pA: 0.075, pD: 0.075,
  s3: 20, p0: 0.03, s2: 0.2, q0: 0.1, calS: 0.96, calH: 0.86, vis: 0.5, lamk: 15, skipd: 50, gap: 0.6, hyst: 0 };   // hyst:换解释要多好这么多度(迟滞,0 = 不加)
const D2R = Math.PI / 180, R2D = 180 / Math.PI;
const wrapd = (a) => { a = (a + 180) % 360; if (a < 0) a += 360; return a - 180; };
const lineYaw = (P, a, b) => Math.atan2(-(P[a][2] - P[b][2]), P[a][0] - P[b][0]);
// 身体朝向(度):胯线、肩线各一半
export function bodyYaw(P) {
  const h = lineYaw(P, 23, 24), s = lineYaw(P, 11, 12);
  return Math.atan2(0.5 * Math.sin(h) + 0.5 * Math.sin(s), 0.5 * Math.cos(h) + 0.5 * Math.cos(s)) * R2D;
}
// 画面宽度比(带符号,用模型自己的左右标签,+ = 模型认为正面):肩、胯。asp = 画面宽 / 高
export function widthRatios(lm, wl, asp) {
  const hx = (lm[23][0] + lm[24][0]) / 2, hy = (lm[23][1] + lm[24][1]) / 2, sx = (lm[11][0] + lm[12][0]) / 2, sy = (lm[11][1] + lm[12][1]) / 2;
  const Limg = Math.hypot((sx - hx) * asp, sy - hy);
  const Lw = Math.hypot(wl[11][0] + wl[12][0] - wl[23][0] - wl[24][0], wl[11][1] + wl[12][1] - wl[23][1] - wl[24][1], wl[11][2] + wl[12][2] - wl[23][2] - wl[24][2]) / 2;
  if (Limg < 0.02) return [0, 0];
  const m = Lw / Limg, d = (a, b) => Math.hypot(wl[a][0] - wl[b][0], wl[a][1] - wl[b][1], wl[a][2] - wl[b][2]);
  return [(lm[11][0] - lm[12][0]) * asp * m / Math.max(d(11, 12), 0.15), (lm[23][0] - lm[24][0]) * asp * m / Math.max(d(23, 24), 0.1)];
}
// 按解释改写识别结果(复制,不动原数组):A/B 左右标签对调,B/D 深度取反(世界坐标 z、画面坐标的相对深度 z)
export function applyHyp(lm, wl, k) {
  if (k === "I") return [lm, wl];
  const sw = k === "A" || k === "B", fz = k === "B" || k === "D";
  const f = (arr) => arr.map((_, i) => { const p = arr[sw ? SWAP33[i] : i].slice(); if (fz) p[2] = -p[2]; return p; });
  return [f(lm), f(wl)];
}
export class TurnTracker {
  constructor(o = {}) {
    const P = this.P = Object.assign({}, TURN_DEF, o);
    this.N = P.N; this.M = P.M;
    this.th = Float64Array.from({ length: P.N }, (_, i) => i * 360 / P.N);
    this.cos = this.th.map((a) => Math.cos(a * D2R)); this.sin = this.th.map((a) => Math.sin(a * D2R));
    this.w = Float64Array.from({ length: P.M }, (_, j) => -P.wmax + 2 * P.wmax * j / (P.M - 1));
    this.p = new Float64Array(P.M * P.N); this.q = new Float64Array(P.M * P.N); this.L = new Float64Array(P.N);
    this.reset();
  }
  reset() {
    const { N, M } = this; this.p.fill(0); let s = 0;
    for (let i = 0; i < N; i++) { const v = Math.exp(3 * this.cos[i]); this.p[(M >> 1) * N + i] = v; s += v; }
    for (let i = 0; i < N; i++) this.p[(M >> 1) * N + i] /= s;
    this.t = null; this.yaw = 0; this.om = 0; this.hyp = "I"; this.skip = false; this.conf = 0; this.n = 0;
  }
  predict(dt) {
    const { N, M, P, p, q, w } = this, f = dt / 0.033, bw = 360 / N;
    // 按各自转速平移(分数格线性插值)
    for (let j = 0; j < M; j++) {
      const b = w[j] * dt / bw, i0 = Math.floor(b), fr = b - i0, o = j * N;
      for (let i = 0; i < N; i++) {
        const a = ((i - i0) % N + N) % N, c = ((i - i0 - 1) % N + N) % N;
        q[o + i] = (1 - fr) * p[o + a] + fr * p[o + c];
      }
    }
    // 朝向扩散
    const sg = Math.max(P.sth * Math.sqrt(f) / bw, 1e-3), r = Math.ceil(3 * sg), K = []; let ks = 0;
    for (let i = -r; i <= r; i++) { const v = Math.exp(-0.5 * (i / sg) ** 2); K.push(v); ks += v; }
    for (let j = 0; j < M; j++) {
      const o = j * N;
      for (let i = 0; i < N; i++) { let s = 0; for (let k = -r; k <= r; k++) s += K[k + r] * q[o + ((i - k) % N + N) % N]; p[o + i] = s / ks; }
    }
    // 转速:回落 + 随机变化(T[新][旧],每列归一)
    const rho = Math.exp(-dt / P.tau), sw = P.sw * Math.sqrt(f), T = new Float64Array(M * M);
    for (let a = 0; a < M; a++) {
      let s = 0;
      for (let b = 0; b < M; b++) { const v = Math.exp(-0.5 * ((w[b] - rho * w[a]) / sw) ** 2); T[b * M + a] = v; s += v; }
      for (let b = 0; b < M; b++) T[b * M + a] /= s;
    }
    q.fill(0);
    for (let b = 0; b < M; b++) for (let a = 0; a < M; a++) { const t = T[b * M + a]; if (t < 1e-12) continue; const ob = b * N, oa = a * N; for (let i = 0; i < N; i++) q[ob + i] += t * p[oa + i]; }
    // 一点点「面朝观众」的偏好
    let s = 0;
    for (let j = 0; j < M; j++) for (let i = 0; i < N; i++) { const v = q[j * N + i] * Math.exp(P.kfront * f * this.cos[i]); p[j * N + i] = v; s += v; }
    for (let k = 0; k < p.length; k++) p[k] /= s;
  }
  // t:采集时刻(秒);asp:画面宽 / 高。手、胯看不清(可见度 < vis)返回 null(状态不变)
  step(t, lm, wl, asp) {
    const P = this.P, { N, M, p, L } = this;
    if (!lm || !wl || Math.min(lm[11][3], lm[12][3], lm[23][3], lm[24][3]) < P.vis) return null;
    if (this.t != null && t - this.t > P.gap) this.reset();
    const dt = this.t == null ? 0.033 : Math.max(t - this.t, 1e-3); this.t = t;
    this.predict(dt);
    const [rs, rh] = widthRatios(lm, wl, asp), r = Math.min(Math.abs(0.5 * rs / P.calS + 0.5 * rh / P.calH), 1);
    const yI = bodyYaw(wl), ys = { I: yI, B: 180 - yI, A: yI + 180, D: -yI };
    let s = 0;
    for (let i = 0; i < N; i++) {
      const th = this.th[i];
      const l3 = P.pI * Math.exp(-0.5 * (wrapd(th - ys.I) / P.s3) ** 2) + P.pB * Math.exp(-0.5 * (wrapd(th - ys.B) / P.s3) ** 2)
        + P.pA * Math.exp(-0.5 * (wrapd(th - ys.A) / P.s3) ** 2) + P.pD * Math.exp(-0.5 * (wrapd(th - ys.D) / P.s3) ** 2) + P.p0;
      const l2 = Math.exp(-0.5 * ((Math.abs(this.cos[i]) - r) / P.s2) ** 2) + P.q0;
      L[i] = l3 * l2;
    }
    for (let j = 0; j < M; j++) for (let i = 0; i < N; i++) { const v = p[j * N + i] * L[i]; p[j * N + i] = v; s += v; }
    for (let k = 0; k < p.length; k++) p[k] /= s;
    // 后验最可能的朝向(峰值附近 ±15° 的加权圆周平均)、转速
    const pt = new Float64Array(N);
    for (let j = 0; j < M; j++) for (let i = 0; i < N; i++) pt[i] += p[j * N + i];
    let im = 0; for (let i = 1; i < N; i++) if (pt[i] > pt[im]) im = i;
    let ss = 0, cc = 0, mw = 0, mm = 0, conf = 0;
    for (let d = -9; d <= 9; d++) { const i = ((im + d) % N + N) % N; conf += pt[i]; if (Math.abs(d) > 5) continue; ss += pt[i] * this.sin[i]; cc += pt[i] * this.cos[i];
      for (let j = 0; j < M; j++) { mw += p[j * N + i] * this.w[j]; mm += p[j * N + i]; } }
    this.yaw = Math.atan2(ss, cc) * R2D; this.om = mw / Math.max(mm, 1e-12); this.conf = conf; this.n++;
    // 这一帧用哪种解释:离后验朝向最近(原样优先 lamk 度)
    let best = "I", bc = Infinity;
    for (const k of "IBAD") { const c = Math.abs(wrapd(ys[k] - this.yaw)) + (k === "I" ? 0 : P.lamk) + (P.hyst && this.n > 1 && k !== this.hyp ? P.hyst : 0); if (c < bc) { bc = c; best = k; } }
    this.hyp = best; this.skip = Math.abs(wrapd(ys[best] - this.yaw)) > P.skipd;
    return { yaw: this.yaw, om: this.om, hyp: best, skip: this.skip, conf, r, yI };
  }
  // 手、胯看不清的帧:不更新,只按当前朝向挑解释(状态太旧就原样)
  carry(t, wl) {
    if (this.t == null || t - this.t > this.P.gap || !wl) return null;
    const yI = bodyYaw(wl), ys = { I: yI, B: 180 - yI, A: yI + 180, D: -yI };
    let best = "I", bc = Infinity;
    for (const k of "IBAD") { const c = Math.abs(wrapd(ys[k] - this.yaw)) + (k === "I" ? 0 : this.P.lamk); if (c < bc) { bc = c; best = k; } }
    return { yaw: this.yaw, om: this.om, hyp: best, skip: false, conf: this.conf, carry: true };
  }
}
