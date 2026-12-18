// 识别后台线程(MediaPipe,显卡优先):一个实例跑人体 33 点,另一个实例跑双手 21 点,和主线程的 3D / 物理互不卡。
// 消息:init {kind:'pose'|'hand', wasm, model} → ready {delegate};frame {bitmap, t} → result {t, w, h, ms, poses|hands};出错 → error
import { FilesetResolver, PoseLandmarker, HandLandmarker } from './vendor/mediapipe/vision_bundle.mjs';

let task = null, kind = '', fileset = null, lastTs = 0;
// 每建一个识别器 MediaPipe 都会用掉 self.ModuleFactory;ES 模块版加载器只执行一次,建之前从已加载的模块补回去
const refill = async () => { self.ModuleFactory ??= (await import(fileset.wasmLoaderPath)).default; };
const p4 = (arr) => arr.map((p) => [p.x, p.y, p.z, p.visibility ?? 1]);
const p3 = (arr) => arr.map((p) => [p.x, p.y, p.z]);

async function build(data, delegate) {
  await refill();
  if (data.kind === 'pose')
    // 和 Mac 版一样用 lite 模型;最多认 2 个人,主线程按「离画面中心最近 + 跟住原来那个人」挑一个
    return PoseLandmarker.createFromOptions(fileset, {
      baseOptions: { modelAssetPath: data.model, delegate }, runningMode: 'VIDEO', numPoses: data.numPoses || 2,
      minPoseDetectionConfidence: 0.5, minPosePresenceConfidence: 0.5, minTrackingConfidence: 0.5 });
  return HandLandmarker.createFromOptions(fileset, {
    baseOptions: { modelAssetPath: data.model, delegate }, runningMode: 'VIDEO', numHands: 2,
    minHandDetectionConfidence: 0.45, minHandPresenceConfidence: 0.45, minTrackingConfidence: 0.45 });
}

self.onmessage = async ({ data }) => {
  try {
    if (data.type === 'init') {
      kind = data.kind;
      fileset = await FilesetResolver.forVisionTasks(data.wasm, true);   // true:ES 模块版加载器(Worker 里可用)
      let delegate = 'GPU';
      if (data.cpu) { delegate = 'CPU'; task = await build(data, 'CPU'); }
      else try { task = await build(data, 'GPU'); } catch (e) { console.warn(kind, 'GPU 不可用,改用 CPU', e); delegate = 'CPU'; task = await build(data, 'CPU'); }
      // 预热:第一次识别要编译着色器、分配内存
      const warm = new OffscreenCanvas(640, 360); warm.getContext('2d').fillRect(0, 0, 640, 360);
      const bmp = warm.transferToImageBitmap(); lastTs = Math.round(performance.now()); task.detectForVideo(bmp, lastTs); bmp.close();
      self.postMessage({ type: 'ready', kind, delegate });
    } else if (data.type === 'frame') {
      const bmp = data.bitmap, w = bmp.width, h = bmp.height, t0 = performance.now();
      const ts = Math.max(Math.round(t0), lastTs + 1); lastTs = ts;   // VIDEO 模式要求时间戳递增
      const r = task.detectForVideo(bmp, ts);
      bmp.close();
      const out = { type: 'result', kind, t: data.t, w, h, ms: performance.now() - t0 };
      if (kind === 'pose') out.poses = (r.landmarks || []).map((L, i) => ({ lm: p4(L), wl: p4(r.worldLandmarks[i] || L) }));
      else out.hands = (r.landmarks || []).map((L, i) => ({ lm: p3(L), wl: p3(r.worldLandmarks[i] || L) }));
      self.postMessage(out);
    }
  } catch (e) {
    try { data.bitmap?.close(); } catch { /* 已经关了 */ }
    self.postMessage({ type: 'error', kind, message: String(e?.message || e), t: data.t });
  }
};
