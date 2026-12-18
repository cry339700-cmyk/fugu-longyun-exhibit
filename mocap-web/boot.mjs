// 网页版启动:准备 Node 环境的替身 → 预载核心同步读取的模型 / JSON → 原样加载 Mac 版的传输层(core/sidecar.mjs,内含计算核心)→ 启动页面(app.mjs)
import { Buffer } from './vendor/buffer.mjs';
import { FILES } from './shims/fs.mjs';

const $ = (id) => document.getElementById(id);
const say = (t, frac) => { $('loadText').textContent = t; if (frac != null) $('loadBar').style.width = `${Math.round(frac * 100)}%`; };
const qs = new URLSearchParams(location.search);

// 和 Mac 版 app 启动核心时一样的调优开关(Unity LaunchProfile.TunedEnv);
// 例外:HANFU_EXPLICIT_CLOCK=0 —— 网页里页面和核心共用一个时钟(performance.now),不需要 Unity ↔ Node 的对时
const ENV = {
  HANFU_CONTACT_EASE: '1', HANFU_DISPLAY_STEP: '1', HANFU_SYNC_VISIBLE_TETHER: '1', HANFU_LOOP_RIBBON: '1',
  HANFU_GRIP_HANDOFF: '1', HANFU_CAPTURE_RESUME: '1', HANFU_GUIDE_ACTUATOR: '2',
  HANFU_DEMO_HEAD: '1', HANFU_DEMO_ARC: '1', HANFU_DEMO_FAST_HEAD: '1', HANFU_FAST_CONTACT: '1',
  HANFU_CLIPPED_CORD: '1', HANFU_FOLDED_TETHER: '1', HANFU_HOLD_ARM_2D: '1',
  HANFU_EARLY_TIP: '1', HANFU_RIBBON_PREVIEW: '1', HANFU_RED_HEAD_PATCH: '1', HANFU_EXPLICIT_CLOCK: '0',
  HANFU_PROVED_SWING: '1', HANFU_INTERIOR_TIP: '1', HANFU_HEAD_FACE_FOLLOW: '1', HANFU_VISIBLE_ARC: '1',
  HANFU_VIEW_TETHER_FIT: '1', HANFU_WAIT_REAL_DRAGON: '1', HANFU_FRAGMENT_HEAD: '1', HANFU_COMPACT_LOOP: '1',
  HANFU_AVATAR: 'fulonger', HANFU_READY_PACKET: '0',
};
// 网址加 ?env=HANFU_DRAGON_FOLLOW13=0,HANFU_FOLLOW12=0 可临时关掉某一轮改动(同 Mac 版启动时加环境变量)
for (const kv of (qs.get('env') || '').split(',').filter(Boolean)) { const i = kv.indexOf('='); if (i > 0) ENV[kv.slice(0, i).trim()] = kv.slice(i + 1).trim(); }

globalThis.Buffer = Buffer;
globalThis.process = {
  env: ENV, argv: ['node', 'sidecar.mjs', '0'], platform: 'browser', versions: {}, cwd: () => '/',
  on() { return this; }, once() { return this; }, exit(code) { console.warn('[core] process.exit', code); },
  stdin: { on() {}, resume() {} }, nextTick: (f, ...a) => queueMicrotask(() => f(...a)),
};
globalThis.__HANFU_EXTERNAL_TICK__ = true;   // 核心每帧由页面的绘制循环推进(和画面刷新同步)

// 核心传出来的数据(Mac 版里发给 Unity 的那些包):[u32 长度][u8 类型][内容],拼好后按类型分发给页面
const listeners = new Map();
export const onCore = (type, fn) => listeners.set(type, fn);
let pend = new Uint8Array(0);
globalThis.__HANFU_OUT__ = (buf) => {
  const b = buf instanceof Uint8Array ? buf : new Uint8Array(buf);
  const all = new Uint8Array(pend.length + b.length); all.set(pend); all.set(b, pend.length); pend = all;
  while (pend.length >= 5) {
    const dv = new DataView(pend.buffer, pend.byteOffset, pend.byteLength), n = dv.getUint32(0, true);
    if (pend.length < 4 + n) break;
    const type = pend[4], body = pend.subarray(5, 4 + n);
    const fn = listeners.get(type); if (fn) try { fn(body); } catch (e) { console.error(e); }
    pend = pend.slice(4 + n);
  }
};

async function preload() {
  // 核心里同步读取的文件(core.mjs 的 fs.readFileSync):按网址路径存进 fs 替身
  const list = ['core/models/fulonger.glb', 'core/models/fulonger-joints.json', 'core/models/fulonger-model.json',
                'core/models/dragon.glb', 'core/models/dragon-rig.json', 'core/idle/idle-motion.json'];
  const total = { got: 0, size: 32e6 };
  await Promise.all(list.map(async (rel) => {
    const url = new URL(rel, document.baseURI), res = await fetch(url);
    if (!res.ok) throw new Error(`下载失败 ${rel}(${res.status})`);
    const len = +res.headers.get('content-length') || 0, reader = res.body.getReader(), parts = []; let got = 0;
    for (;;) { const { done, value } = await reader.read(); if (done) break; parts.push(value); got += value.length; total.got += value.length; say('正在下载人物和龙的模型…', Math.min(0.85, total.got / total.size)); }
    const b = new Uint8Array(got); let o = 0; for (const p of parts) { b.set(p, o); o += p.length; }
    FILES.set(decodeURIComponent(url.pathname), b);
    if (len && len !== got) console.warn('长度不符', rel, len, got);
  }));
}

const report = state => {
  if (window.parent !== window && qs.get('embed') === '1')
    parent.postMessage({channel:'gaohu-mocap',state}, location.origin);
};
try {
  say('正在下载人物和龙的模型…', 0.02);
  await preload();
  say('正在启动计算核心(人体重定向 + 龙物理)…', 0.88);
  await import('./core/sidecar.mjs');
  const core = globalThis.__HANFU_CORE__, socket = globalThis.__HANFU_SOCKET__;
  if (!core || !socket) throw new Error('计算核心没有启动');
  say('正在准备识别模型(MediaPipe)…', 0.92);
  const app = await import('./app.mjs');
  await app.start({ core, socket, onCore, env: ENV, say });
  $('loading').classList.add('done');
  report('ready');
} catch (e) {
  console.error(e);
  report('error');
  say(`启动失败:${e?.message || e}\n\n请用 Chrome / Edge / Safari 最新版打开;本地打开要通过「启动网页版」脚本(不能直接双击 html)。`, 1);
}
