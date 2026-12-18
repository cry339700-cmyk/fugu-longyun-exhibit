// 多机位三角测量(Unity 版专用,网页版没有)。
// 标定文件(tools/calib/calibrate.py 生成)格式:
//   { cams: [ { w, h, K: [fx,0,cx, 0,fy,cy, 0,0,1], dist: [k1,k2,p1,p2,k3], R: [9 个数,行优先], t: [x,y,z] }, ... ], square, rms: [...] }
//   R、t 把“主机位(第 0 台)坐标系”里的点变到这台相机的坐标系:Xc = R·X + t。主机位自己是 R = I、t = 0。
//   坐标系和 OpenCV 一样:x 向右、y 向下、z 朝前(离开相机),单位米 —— 和 MediaPipe 的“世界坐标”方向一致。
// 画面点用 MediaPipe 的归一化坐标(0–1,按当前画面的宽高),分辨率和标定时不同也行(按比例换算,长宽比要一样)。

export function makeRig(calib) {
  if (!calib || !Array.isArray(calib.cams) || calib.cams.length !== 2) throw new Error("标定需要两台相机");
  for (const c of calib.cams) {
    for (const [key, n] of [["K",9],["R",9],["t",3]])
      if (!Array.isArray(c[key]) || c[key].length !== n || !c[key].every(Number.isFinite)) throw new Error("标定矩阵无效: " + key);
    if (!(c.w > 0 && c.h > 0 && c.K[0] > 0 && c.K[4] > 0) || (c.dist && !c.dist.every(Number.isFinite))) throw new Error("标定尺寸/内参无效");
    const R = c.R;
    for (let i=0;i<3;i++) for (let j=0;j<3;j++)
      if (Math.abs([0,1,2].reduce((s,k)=>s+R[i*3+k]*R[j*3+k],0) - (i===j?1:0)) > .02) throw new Error("标定旋转非正交");
  }
  const centers = calib.cams.map(c => [0,1,2].map(i => -[0,1,2].reduce((s,k)=>s+c.R[k*3+i]*c.t[k],0)));
  if (Math.hypot(...centers[0].map((v,i)=>v-centers[1][i])) < .05) throw new Error("相机基线过短");
  const cams = calib.cams.map((c) => ({ ...c, K: c.K.slice(), dist: (c.dist || []).concat([0, 0, 0, 0, 0]).slice(0, 5), R: c.R.slice(), t: c.t.slice() }));

  // 归一化画面点(0–1)→ 去畸变后的“针孔坐标”(x/z, y/z)
  function unproject(ci, u, v) {
    const c = cams[ci], [fx, , cx, , fy, cy] = c.K, [k1, k2, p1, p2, k3] = c.dist;
    const x0 = (u * c.w - cx) / fx, y0 = (v * c.h - cy) / fy;
    let x = x0, y = y0;
    for (let i = 0; i < 12; i++) {                 // 和 OpenCV undistortPoints 一样的不动点迭代
      const r2 = x * x + y * y, rad = 1 + r2 * (k1 + r2 * (k2 + r2 * k3));
      const dx = 2 * p1 * x * y + p2 * (r2 + 2 * x * x), dy = p1 * (r2 + 2 * y * y) + 2 * p2 * x * y;
      x = (x0 - dx) / rad; y = (y0 - dy) / rad;
    }
    return [x, y];
  }
  // 主机位坐标系里的点 → 某台相机的归一化画面点(带畸变),用来算重投影误差、做测试
  function project(ci, X) {
    const c = cams[ci], R = c.R, t = c.t, [fx, , cx, , fy, cy] = c.K, [k1, k2, p1, p2, k3] = c.dist;
    const xc = R[0] * X[0] + R[1] * X[1] + R[2] * X[2] + t[0], yc = R[3] * X[0] + R[4] * X[1] + R[5] * X[2] + t[1], zc = R[6] * X[0] + R[7] * X[1] + R[8] * X[2] + t[2];
    const x = xc / zc, y = yc / zc, r2 = x * x + y * y, rad = 1 + r2 * (k1 + r2 * (k2 + r2 * k3));
    const xd = x * rad + 2 * p1 * x * y + p2 * (r2 + 2 * x * x), yd = y * rad + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y;
    return [(fx * xd + cx) / c.w, (fy * yd + cy) / c.h, zc];
  }
  // 一个点在几台相机里的观测 obs = [{ ci, u, v, w }] → 主机位坐标系里的 3D 点(加权最小二乘,DLT 的非齐次形式)
  function triangulate(obs) {
    const A = [0, 0, 0, 0, 0, 0, 0, 0, 0], b = [0, 0, 0];
    for (const o of obs) {
      const c = cams[o.ci], R = c.R, t = c.t, [x, y] = unproject(o.ci, o.u, o.v), w = o.w * o.w;
      // x·(r3·X + t3) − (r1·X + t1) = 0,y 同理
      const rows = [[x * R[6] - R[0], x * R[7] - R[1], x * R[8] - R[2], t[0] - x * t[2]], [y * R[6] - R[3], y * R[7] - R[4], y * R[8] - R[5], t[1] - y * t[2]]];
      for (const r of rows) for (let i = 0; i < 3; i++) { b[i] += w * r[i] * r[3]; for (let j = 0; j < 3; j++) A[i * 3 + j] += w * r[i] * r[j]; }
    }
    return solve3(A, b);
  }
  return { cams, unproject, project, triangulate };
}

function solve3(A, b) {
  const [a, bb, c, d, e, f, g, h, i] = A, det = a * (e * i - f * h) - bb * (d * i - f * g) + c * (d * h - e * g);
  if (!(Math.abs(det) > 1e-12)) return null;
  const inv = [e * i - f * h, c * h - bb * i, bb * f - c * e, f * g - d * i, a * i - c * g, c * d - a * f, d * h - e * g, bb * g - a * h, a * e - bb * d];
  return [0, 1, 2].map((r) => (inv[r * 3] * b[0] + inv[r * 3 + 1] * b[1] + inv[r * 3 + 2] * b[2]) / det);
}

// 两路人体识别结果 → 换掉主机位的“世界坐标”(33 个点,髋中点为原点,米)。
// lms[k]:第 k 台相机的 33 个归一化画面点 [x, y, z, 可见度];wl0:主机位 MediaPipe 自己估的世界坐标(三角测量不了的点拿它补)。
// 返回 { wl, root, n, err }:root = 髋中点在主机位坐标系里的位置(米);n = 三角测量成功的点数;err = 平均重投影误差(像素)
export function fusePose(rig, lms, wl0, opt = {}) {
  const minVis = opt.minVis ?? 0.5, maxErr = opt.maxErr ?? 8;
  const X = new Array(33).fill(null); let n = 0, errSum = 0;
  for (let j = 0; j < 33; j++) {
    const obs = [];
    lms.forEach((lm, ci) => { if (lm && lm[j] && lm[j].slice(0,4).every(Number.isFinite) && lm[j][3] >= minVis) obs.push({ ci, u: lm[j][0], v: lm[j][1], w: lm[j][3] }); });
    if (obs.length < 2) continue;
    const p = rig.triangulate(obs); if (!p) continue;
    let e = 0, bad = false;
    for (const o of obs) { const q = rig.project(o.ci, p), c = rig.cams[o.ci]; if (q[2] < 0.2) bad = true; e += Math.hypot((q[0] - o.u) * c.w, (q[1] - o.v) * c.h); }
    e /= obs.length; if (bad || !p.every(Number.isFinite) || !Number.isFinite(e) || e > maxErr || p[2] > 12) continue;
    X[j] = p; n++; errSum += e;
  }
  // 原点 = 髋中点。髋不在画面里(坐着、离得近)时,用三角测量到的点和 MediaPipe 自己的相对位置对齐出来
  let root = null;
  if (X[23] && X[24]) root = [0, 1, 2].map((k) => (X[23][k] + X[24][k]) / 2);
  else if (wl0 && n >= 4) { root = [0, 0, 0]; let c = 0; for (let j = 0; j < 33; j++) if (X[j]) { for (let k = 0; k < 3; k++) root[k] += X[j][k] - wl0[j][k]; c++; } root = root.map((v) => v / c); }
  if (!root || n < 8) return { wl: null, root: null, n, err: n ? errSum / n : 0 };
  // 身体相对髋的离群点不进入驱动,避免误匹配把胳膊/龙拉飞。
  for (let j=0;j<33;j++) if (X[j] && Math.hypot(...X[j].map((v,k)=>v-root[k])) > 2) { X[j]=null; n--; }
  if (n < 8) return {wl:null, root:null, n, err:0};
  const wl = new Array(33);
  for (let j = 0; j < 33; j++) {
    const v = wl0 ? wl0[j][3] : 1;
    wl[j] = X[j] ? [X[j][0] - root[0], X[j][1] - root[1], X[j][2] - root[2], v] : wl0 ? [wl0[j][0], wl0[j][1], wl0[j][2], v] : [0, 0, 0, 0];
  }
  return { wl, root, n, err: errSum / n };
}
