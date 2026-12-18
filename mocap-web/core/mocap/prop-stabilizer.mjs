// 道具防抖处理层(只加在识别结果后面,不改识别逻辑和骨骼映射;opt.propStable = false 时整层不参与)
//
// 1. InputGuard —— 识别结果进关节滤波之前:
//    - 单帧异常跳变直接丢掉:这一帧手腕 / 肘 / 手的点离“按上一帧速度预测的位置”太远,先不认,用预测值顶上;
//      下一帧如果还在新位置附近,说明人真的动到那里了,再认(真动作最多晚一帧,单帧跳点被挡掉)
//    - 置信度低(被龙或身体挡住):不再原地冻住,按之前的速度往前推,速度逐渐衰减,最多推 0.3 秒,之后保持
// 2. GripStabilizer —— 骨骼和 IK 之后、龙的物理之前,只作用在握把(道具根部)上:
//    - 位置:One Euro(minCutoff / beta 可调)+ 软死区(移动小于 dead 米不动,超过的部分才跟)
//    - 朝向:握把轴 + 上方向组成四元数,用 slerp 平滑(One Euro 同样按角速度调截止频率)+ 角度死区
//    - 识别恢复(InputGuard 刚认下一次大跳变):0.25 秒内从当前位置平滑过渡过去,不瞬移
import * as THREE from "three";
const V3 = THREE.Vector3, Q = THREE.Quaternion, M4 = THREE.Matrix4;
const alpha = (fc, dt) => { const r = 2 * Math.PI * fc * dt; return r / (r + 1); };

export const PROP_DEFAULTS = {
  guardJoints: [13, 14, 15, 16, 17, 18, 19, 20, 21, 22],   // 肘、腕、手(MediaPipe 序号)
  jumpWorld: 0.22,        // 世界坐标:离预测位置超过 22 cm(另加 jumpSpeedK × 速度 × 间隔)算跳点
  jumpImage: 0.11,        // 画面坐标(按画面高归一化):超过 11% 画面高(另加 jumpSpeedK × 画面速度 × 间隔)算跳点;快甩换向时手腕每帧能走 6–11%
  jumpSpeedK: 4,          // 动得越快阈值放得越宽(× 速度 × 间隔):站着 / 慢动作时照样挡跳点,快甩时不把真实换向当跳点丢掉(丢一帧再追上手会一顿一冲)
  confirm: 0.06,          // 下一帧离被挡掉的那个点在 6 cm 以内 → 是真动作,认下
  lowVis: 0.35,           // 可见度低于这个算“看不清”
  predictMax: 0.3,        // 看不清时最多按速度往前推 0.3 秒
  minCutoff: 0.6,         // 握把位置 One Euro:静止时的截止频率(Hz),越低越稳
  beta: 6,                // 握把位置 One Euro:速度增益(越大动得快时越跟手)
  dCutoff: 1.5,           // 速度估计的截止频率
  dead: 0.003,            // 位置死区(米)
  rotMinCutoff: 0.8, rotBeta: 1.2, rotDead: 0.6 * Math.PI / 180,   // 朝向:截止频率、角速度增益、死区(弧度)
  recover: 0.25,          // 识别恢复时的过渡时长(秒)
};

export class InputGuard {
  constructor(cfg = {}) { this.c = Object.assign({}, PROP_DEFAULTS, cfg); this.reset(); }
  reset() { this.last = null; this.v = new Map(); this.pend = new Map(); this.lowFor = new Map(); this.t = null; this.recovered = 0; this.dropped = 0; this.predicted = 0; }
  // lm:[x,y,z,vis](画面归一化),wl:[x,y,z](米);w/h 画面尺寸;t 采集时刻(毫秒)。原地修改 lm / wl,返回这次认下的“大跳变”个数
  apply(lm, wl, w, h, t) {
    const c = this.c, asp = w / h;
    if (!this.last || this.t == null || t - this.t > 500 || t <= this.t) {          // 第一次 / 断太久:直接对齐
      this.last = { lm: lm.map((p) => p.slice()), wl: wl.map((p) => p.slice()) }; this.t = t; this.v.clear(); this.pend.clear(); this.lowFor.clear(); return 0;
    }
    const dt = (t - this.t) / 1000; let accepted = 0;
    for (const i of c.guardJoints) {
      const L = this.last.lm[i], W = this.last.wl[i], v = this.v.get(i) || [0, 0, 0, 0, 0];   // 世界速度 3 + 画面速度 2
      const pw = [W[0] + v[0] * dt, W[1] + v[1] * dt, W[2] + v[2] * dt], pi = [L[0] + v[3] * dt, L[1] + v[4] * dt];
      const vis = lm[i][3] ?? 1;
      if (vis < c.lowVis) {                                                      // 看不清:按速度短时预测
        const lf = (this.lowFor.get(i) || 0) + dt; this.lowFor.set(i, lf);
        const k = lf < c.predictMax ? Math.exp(-lf / c.predictMax) : 0;           // 速度逐渐衰减到 0
        for (let a = 0; a < 3; a++) wl[i][a] = W[a] + v[a] * dt * k;
        lm[i][0] = L[0] + v[3] * dt * k; lm[i][1] = L[1] + v[4] * dt * k;
        lm[i][3] = Math.max(vis, c.lowVis);                                       // 后面的滤波照常跟这个预测值,不再自己冻住
        this.predicted++;
        continue;
      }
      this.lowFor.set(i, 0);
      const ew = Math.hypot(wl[i][0] - pw[0], wl[i][1] - pw[1], wl[i][2] - pw[2]);
      const ei = Math.hypot((lm[i][0] - pi[0]) * asp, lm[i][1] - pi[1]);
      const sp = Math.hypot(v[0], v[1], v[2]);
      const spi = Math.hypot(v[3] * asp, v[4]);
      const jump = ew > c.jumpWorld + c.jumpSpeedK * sp * dt || ei > c.jumpImage + c.jumpSpeedK * spi * dt;
      if (jump) {
        const p = this.pend.get(i);
        // 上一帧挡掉过:这一帧离那个点比离预测还近(人真的到那边了),或者已经连着挡了 2 帧 → 认下,速度从零开始
        if (p && (Math.hypot(wl[i][0] - p[0], wl[i][1] - p[1], wl[i][2] - p[2]) < Math.max(c.confirm, ew) || p[3] >= 2)) {
          this.pend.delete(i); accepted++; this.v.set(i, [0, 0, 0, 0, 0]); continue;
        }
        // 单帧跳点:丢掉,用预测值
        this.pend.set(i, [wl[i][0], wl[i][1], wl[i][2], (p ? p[3] : 0) + 1]);
        for (let a = 0; a < 3; a++) wl[i][a] = pw[a];
        lm[i][0] = pi[0]; lm[i][1] = pi[1];
        this.dropped++; (this.byJoint ||= {})[i] = (this.byJoint[i] || 0) + 1;
        continue;
      } else this.pend.delete(i);
      const k = 0.5;                                                             // 速度:平滑一下(只用来预测和判断跳点)
      v[0] += ((wl[i][0] - W[0]) / dt - v[0]) * k; v[1] += ((wl[i][1] - W[1]) / dt - v[1]) * k; v[2] += ((wl[i][2] - W[2]) / dt - v[2]) * k;
      v[3] += ((lm[i][0] - L[0]) / dt - v[3]) * k; v[4] += ((lm[i][1] - L[1]) / dt - v[4]) * k;
      this.v.set(i, v);
    }
    for (const i of c.guardJoints) { this.last.lm[i] = lm[i].slice(); this.last.wl[i] = wl[i].slice(); }
    for (let i = 0; i < lm.length; i++) if (!c.guardJoints.includes(i)) { this.last.lm[i] = lm[i].slice(); this.last.wl[i] = wl[i].slice(); }
    this.t = t;
    if (accepted) this.recovered++;
    return accepted;
  }
}

export class GripStabilizer {
  constructor(cfg = {}) {
    this.c = Object.assign({}, PROP_DEFAULTS, cfg);
    this.pos = new V3(); this.f = new V3(); this.dx = new V3(); this.q = new Q(); this.fq = new Q(); this.ok = false;
    this.wq = 0; this.blendT = 0; this.blendFrom = new V3(); this.blendQ = new Q();
    this.out = { pos: new V3(), axis: new V3(0, 1, 0), up: new V3(0, 0, 1) };
    this._m = new M4(); this._x = new V3(); this._q = new Q(); this._p = new V3();
    this.jitter = 0;                                                             // 最近的逐帧位移(米,调试显示用)
  }
  reset() { this.ok = false; this.blendT = 0; }
  recover() { if (this.ok) { this.blendT = this.c.recover; this.blendFrom.copy(this.out.pos); this.blendQ.copy(this.q); } }
  static toQuat(axis, up, out) {
    const y = axis.clone().normalize(), z = up.clone().addScaledVector(y, -up.dot(y)).normalize(), x = new V3().crossVectors(y, z);
    return out.setFromRotationMatrix(new M4().makeBasis(x, y, z));
  }
  // g:{pos, axis, up}(世界坐标);返回平滑后的 {pos, axis, up}(同一对象复用)
  filter(g, dt) {
    const c = this.c, o = this.out;
    const q = GripStabilizer.toQuat(g.axis, g.up, this._q);
    if (!this.ok || dt <= 0) {
      this.f.copy(g.pos); this.pos.copy(g.pos); this.dx.set(0, 0, 0); this.fq.copy(q); this.q.copy(q); this.wq = 0; this.ok = true;
    } else {
      // 位置 One Euro(三个分量共用一个按速度大小算的截止频率,方向上不变形)
      const raw = this._x.copy(g.pos).sub(this.f).divideScalar(dt);
      this.dx.lerp(raw, alpha(c.dCutoff, dt));
      this.f.lerp(g.pos, alpha(c.minCutoff + c.beta * this.dx.length(), dt));
      // 软死区:小于 dead 的变化不动,超过部分才跟(不会一格一格跳)
      const d = this._p.copy(this.f).sub(this.pos), m = d.length();
      const before = this._x.copy(this.pos);
      if (m > c.dead) this.pos.addScaledVector(d, (m - c.dead) / m);
      // 朝向:四元数 One Euro(角速度估计 → 截止频率 → slerp)
      if (this.fq.dot(q) < 0) q.set(-q.x, -q.y, -q.z, -q.w);
      const ang = 2 * Math.acos(Math.min(1, Math.abs(this.fq.dot(q))));
      this.wq += (ang / dt - this.wq) * alpha(c.dCutoff, dt);
      this.fq.slerp(q, alpha(c.rotMinCutoff + c.rotBeta * this.wq, dt));
      const ra = 2 * Math.acos(Math.min(1, Math.abs(this.q.dot(this.fq))));
      if (ra > c.rotDead) this.q.slerp(this.fq, (ra - c.rotDead) / ra);
      this.jitter = this.pos.distanceTo(before);
    }
    o.pos.copy(this.pos);
    let qq = this.q;
    if (this.blendT > 0) {                                                       // 识别恢复:0.25 秒过渡过去
      this.blendT = Math.max(0, this.blendT - dt);
      const u = 1 - this.blendT / c.recover, s = u * u * (3 - 2 * u);
      o.pos.lerpVectors(this.blendFrom, this.pos, s);
      qq = this._q.copy(this.blendQ).slerp(this.q, s);
    }
    o.axis.set(0, 1, 0).applyQuaternion(qq); o.up.set(0, 0, 1).applyQuaternion(qq);
    return o;
  }
}
