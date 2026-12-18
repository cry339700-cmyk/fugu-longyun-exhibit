// 红绸手感参数(界面“红绸物理”里的滑块) → dragon.js 的物理参数。
// stiffness 弯曲刚度 0–1:换成单节最大弯折角,越小越软(0 → 70°,1 → 20°);
// damping   绸带内部阻尼(1/秒):抹掉相邻节点一正一反的抖动,太大就整条发僵;
// gravity   重力比例;drag 空气阻力比例(1 = 旧版 dragN 2.2 / dragQ 4,越小甩起来拖尾越长);
// iters     每个物理子步的约束迭代次数(越多绸带越不容易被拉长,耗时近似线性增加)。
export const SILK_OLD = Object.freeze({ stiffness: 0.76, damping: 70, gravity: 0.6, drag: 1, iters: 12 });
export const SILK_DEFAULT = Object.freeze({ stiffness: 0.44, damping: 40, gravity: 0.75, drag: 0.7, iters: 16 });
export const SILK = { ...SILK_DEFAULT, length: 0 };

const clamp = (x, a, b) => Math.min(b, Math.max(a, Number.isFinite(+x) ? +x : a));
export function applySilk(P, s) {
  const stiffness = clamp(s.stiffness, 0, 1);
  P.bodyBend = (70 - 50 * stiffness) * Math.PI / 180;
  P.ribbonInternalDamping = clamp(s.damping, 0, 120);
  P.ribbonG = clamp(s.gravity, 0.2, 2);
  const drag = clamp(s.drag, 0.2, 2);
  P.dragN = 2.2 * drag; P.dragQ = 4 * drag;
  P.iters = Math.round(clamp(s.iters, 4, 32));
  return P;
}
