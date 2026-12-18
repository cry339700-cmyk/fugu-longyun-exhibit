// 网页版主程序:摄像头 / 视频 → MediaPipe(后台线程)→ 和 Mac 版 Unity 一样的数据包 → 计算核心(同一份代码)→ three.js 画核心自己的场景
import * as THREE from 'three';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';

const $ = (id) => document.getElementById(id);
const B = globalThis.Buffer;
const MEDIA = { demo: 'media/demo-solo.mp4', client: 'media/client-fast.mp4' };   // 女生独舞(裁剪版)/ 客户视频(快速甩大圈);英文文件名,放到对象存储等网站上不出问题

export async function start({ core, socket, onCore, say }) {
  const qs = new URLSearchParams(location.search);
  const video = $('src'), workers = [];
  let disposed = false, sourceToken = 0, frameId = 0, videoFrameId = 0;
  let stream = null, fileURL = null, releaseScene = () => {};
  function dispose() {
    if (disposed) return;
    disposed = true; sourceToken++;
    stopSource();
    cancelAnimationFrame(frameId);
    workers.forEach(w => w.terminate());
    if (fileURL) URL.revokeObjectURL(fileURL);
    releaseScene();
  }
  addEventListener('gaohu-exhibit-dispose', dispose, {once:true});
  addEventListener('pagehide', dispose, {once:true});
  // ------------------------------------------------------------ 和核心通信(格式同 Unity CoreBridge)
  const send = (type, body) => { const b = B.allocUnsafe(5 + body.length); b.writeUInt32LE(body.length + 1, 0); b[4] = type; b.set(body, 5); socket.emit('data', b); };
  const S = { mode: 'video', mirror: false, paused: false, idle: true, dragonCap: true, started: false, epoch: 0, srcName: '', running: false };
  const optionsFor = () => {
    const cam = S.mode === 'camera';
    // 同 Director.SendOptions;base = 时钟零点(网页里核心和页面共用 performance.now)
    return { base: performance.timeOrigin, mirror: S.mirror, holdHand: 'auto', dragonCap: S.dragonCap, walk: true, blueMarker: false,
             markerFallback: cam, handKeep: 400, redPigment: cam ? [0.47, 0.12] : null, wristGuard: cam, paused: S.paused,
             previewSync: true, previewArm: true, videoDemo: !cam, calib: null };
  };
  const sendOptions = (o) => { send(4, B.from(JSON.stringify(o), 'utf8')); if (!S.started) S.started = true; };
  const sendReset = () => send(5, B.alloc(0));
  function sendPose(t, now, w, h, lm, wl) {
    const b = B.alloc(25 + 1056); b.writeDoubleLE(t, 0); b.writeDoubleLE(now, 8); b.writeFloatLE(w, 16); b.writeFloatLE(h, 20); b[24] = lm ? 1 : 0;
    if (lm) { const f = new Float32Array(264); for (let i = 0; i < 33; i++) for (let k = 0; k < 4; k++) { f[i * 4 + k] = lm[i][k]; f[132 + i * 4 + k] = wl[i][k]; } b.set(new Uint8Array(f.buffer), 25); }
    send(1, b);
  }
  function sendHands(t, now, hands) {
    const n = Math.min(hands.length, 2), b = B.alloc(17 + n * 504); b.writeDoubleLE(t, 0); b.writeDoubleLE(now, 8); b[16] = n;
    for (let k = 0; k < n; k++) { const f = new Float32Array(126); for (let i = 0; i < 21; i++) for (let c = 0; c < 3; c++) { f[i * 3 + c] = hands[k].lm[i][c]; f[63 + i * 3 + c] = hands[k].wl[i][c]; } b.set(new Uint8Array(f.buffer), 17 + k * 504); }
    send(2, b);
  }
  // 龙的识别画面:宽 192、按原画比例缩小的 RGBA(同 Unity GrabDragonDirect)
  const dc = document.createElement('canvas'), dctx = dc.getContext('2d', { willReadFrequently: true });
  function sendDragon(t) {
    const vw = video.videoWidth, vh = video.videoHeight; if (!vw || !vh) return;
    const W = 192, H = Math.max(8, Math.round(192 * vh / vw));
    if (dc.width !== W || dc.height !== H) { dc.width = W; dc.height = H; }
    dctx.imageSmoothingEnabled = true; dctx.imageSmoothingQuality = 'high'; dctx.drawImage(video, 0, 0, W, H);
    const px = dctx.getImageData(0, 0, W, H).data, b = B.allocUnsafe(20 + W * H * 4);
    b.writeDoubleLE(t, 0); b.writeFloatLE(vw, 8); b.writeFloatLE(vh, 12); b.writeUInt16LE(W, 16); b.writeUInt16LE(H, 18); b.set(px, 20);
    send(3, b);
  }

  // ------------------------------------------------------------ 核心传回来的:状态(12)、预览里的龙曲线(13)
  let status = null, dragonOverlay = null;
  onCore(12, (b) => { try { status = JSON.parse(new TextDecoder().decode(b)); } catch { /* 下一包 */ } });
  onCore(13, (b) => {
    const dv = new DataView(b.buffer, b.byteOffset, b.byteLength), n = b[9], pts = [];
    for (let i = 0; i < n; i++) pts.push([dv.getFloat32(10 + i * 8, true), dv.getFloat32(14 + i * 8, true)]);
    dragonOverlay = { t: dv.getFloat64(0, true), kind: b[8], pts, at: performance.now() };
  });

  // ------------------------------------------------------------ 识别(两个后台线程:人体 / 双手)
  say('正在准备识别模型(MediaPipe)…', 0.94);
  const wasm = new URL('./vendor/mediapipe/wasm', import.meta.url).href;
  const makeWorker = (kind, model) => new Promise((resolve, reject) => {
    const w = new Worker(new URL('./recog-worker.mjs', import.meta.url), { type: 'module' });
    workers.push(w);
    const R = { w, kind, busy: false, delegate: '', ms: 0, n: 0, fps: 0, fpsT: performance.now(), fpsN: 0 };
    w.onmessage = (e) => { if (e.data.type === 'ready') { R.delegate = e.data.delegate; w.onmessage = (ev) => onResult(R, ev.data); resolve(R); } else if (e.data.type === 'error') reject(new Error(e.data.message)); };
    w.onerror = (e) => reject(new Error(e.message || '识别线程出错'));
    w.postMessage({ type: 'init', kind, wasm, model: new URL(model, location.href).href, numPoses: +qs.get('poses') || 1, cpu: (qs.get('cpu') ?? 'pose') === kind || qs.get('cpu') === 'all' });
  });
  const [poseW, handW] = await Promise.all([makeWorker('pose', 'models/mp/pose_landmarker_lite.task'), makeWorker('hand', 'models/mp/hand_landmarker.task')]);

  // 识别默认:人体只认 1 个人(MediaPipe 会一直跟住认到的那个人,比认 2 人快一倍)、人体用 CPU、手用显卡(两个识别都挤显卡时互相等,
  // 实测 M4:人体 23 ms / 28 帧每秒,全用显卡 67 ms / 10 帧每秒)。人多的场合网址加 ?poses=2 → 下面按 Mac 版规则挑人;?cpu=none / all 可改
  // 多人时挑一个(同 Recognizer.PickPerson):离画面中心最近;跟住原来那个人,别人要近 0.12 以上、持续 1 秒才换
  const track = { x: -1, y: -1, at: -1e9, challenge: -1 };
  const center = (lm) => [(lm[11][0] + lm[12][0] + lm[23][0] + lm[24][0]) / 4, (lm[11][1] + lm[12][1] + lm[23][1] + lm[24][1]) / 4];
  function pick(poses, now) {
    const n = poses.length;
    if (n <= 1) { if (n === 1) { [track.x, track.y] = center(poses[0].lm); track.at = now; } return n ? 0 : -1; }
    let best = 0, keep = -1, bd = 1e9, kd = 1e9, bestD = 0, keepD = 0;
    poses.forEach((p, i) => {
      const [x, y] = center(p.lm), d = Math.hypot(x - 0.5, y - 0.5);
      if (d < bd) { bd = d; best = i; bestD = d; }
      if (track.x >= 0 && now - track.at < 600) { const t = Math.hypot(x - track.x, y - track.y); if (t < 0.15 && t < kd) { kd = t; keep = i; keepD = d; } }
    });
    let k;
    if (keep < 0) { k = best; track.challenge = -1; }
    else if (best !== keep && bestD < keepD - 0.12) { if (track.challenge < 0) track.challenge = now; k = now - track.challenge > 1000 ? best : keep; }
    else { track.challenge = -1; k = keep; }
    [track.x, track.y] = center(poses[k].lm); track.at = now; return k;
  }
  let lastPose = null, lastHands = [], people = 0;
  function onResult(R, d) {
    R.busy = false;
    if (d.type === 'error') { console.warn('识别出错', d.kind, d.message); return; }
    if (d.t < S.epochT || !S.running) return;        // 换输入之前送出去的那一帧,丢掉
    R.ms += (d.ms - R.ms) * 0.15; R.fpsN++;
    const now = performance.now();
    if (now - R.fpsT > 1000) { R.fps = R.fpsN * 1000 / (now - R.fpsT); R.fpsN = 0; R.fpsT = now; }
    if (d.kind === 'pose') {
      people = d.poses.length;
      const k = pick(d.poses, now), p = k >= 0 ? d.poses[k] : null;
      lastPose = p ? { lm: p.lm } : null;
      sendPose(d.t, now, d.w, d.h, p?.lm, p?.wl);
    } else { lastHands = d.hands; sendHands(d.t, now, d.hands); }
  }

  // ------------------------------------------------------------ 输入:摄像头 / 视频
  function stopSource() {
    S.running = false;
    if (videoFrameId) video.cancelVideoFrameCallback(videoFrameId);
    videoFrameId = 0;
    if (stream) { stream.getTracks().forEach((t) => t.stop()); stream = null; }
    video.pause(); video.removeAttribute('src'); video.srcObject = null; video.load();
  }
  async function useSource(kind, arg) {
    if (disposed) return;
    const token = ++sourceToken;
    stopSource(); lastPose = null; lastHands = []; dragonOverlay = null; status = null;
    S.mode = kind === 'camera' ? 'camera' : 'video'; S.mirror = S.mode === 'camera'; S.paused = false;
    try {
      if (kind === 'camera') {
        const want = { width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 30 } };
        if (arg) want.deviceId = { exact: arg };
        const input = await navigator.mediaDevices.getUserMedia({ video: want, audio: false });
        if (disposed || token !== sourceToken) { input.getTracks().forEach(t => t.stop()); return; }
        stream = input;
        video.srcObject = stream; video.loop = false; S.srcName = '摄像头 · ' + (stream.getVideoTracks()[0]?.label || '');
        listCameras(stream.getVideoTracks()[0]?.getSettings()?.deviceId);
      } else {
        video.srcObject = null; video.src = arg; video.loop = true;
        S.srcName = kind === 'file' ? '视频文件' : kind === 'client' ? '客户视频' : '演示视频';
      }
      await video.play();
    } catch (e) { if (disposed || token !== sourceToken) return; stopSource(); hint(kind === 'camera' ? `打不开摄像头:${e.message}\n(要在浏览器里允许访问相机)` : `打不开视频:${e.message}`); return; }
    if (disposed || token !== sourceToken) return;
    S.epoch++; S.epochT = performance.now(); S.running = true;
    sendOptions(optionsFor()); sendReset();
    track.x = -1; track.challenge = -1;
    refreshButtons(); hint('');
    videoFrameId = video.requestVideoFrameCallback(onVideoFrame);
  }
  // 每来一帧新画面:送龙的识别画面;识别线程空着就送一帧给它
  let lastMediaTime = -1;
  function onVideoFrame(_, meta) {
    if (disposed || !S.running) return;
    const t = performance.now();
    // 视频循环 / 拖进度(媒体时间往回跳 ≥ 6 帧):同 Mac 版 -cleanVideoLoops,作废在途的识别结果并复位核心,首尾两段的动作和龙的物理不硬接
    const mt = meta?.mediaTime ?? -1;
    if (S.mode === 'video' && mt >= 0 && lastMediaTime >= 8 / 30 && mt < lastMediaTime - 6 / 30) { S.epochT = t; lastPose = null; dragonOverlay = null; sendReset(); track.x = -1; }
    lastMediaTime = mt;
    if (!S.paused) {
      if (S.dragonCap) sendDragon(t);
      for (const R of [poseW, handW]) {
        if (R.busy) continue;
        R.busy = true;
        const token = sourceToken;
        createImageBitmap(video).then(bmp => {
          if (disposed || token !== sourceToken) { bmp.close(); R.busy = false; return; }
          R.w.postMessage({ type: 'frame', bitmap: bmp, t }, [bmp]);
        }).catch(() => { R.busy = false; });
      }
    }
    videoFrameId = video.requestVideoFrameCallback(onVideoFrame);
  }
  async function listCameras(current) {
    const sel = $('cams');
    try {
      const cams = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === 'videoinput');
      sel.innerHTML = cams.map((c, i) => `<option value="${c.deviceId}">${c.label || '摄像头 ' + (i + 1)}</option>`).join('');
      if (current) sel.value = current;
    } catch { /* 没权限时列不出名字 */ }
  }

  // ------------------------------------------------------------ 3D(直接画核心自己的场景;灯光、地面、机位同 Mac 版)
  const canvas = $('view');
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: 'high-performance' });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.outputColorSpace = THREE.SRGBColorSpace; renderer.toneMapping = THREE.ACESFilmicToneMapping; renderer.toneMappingExposure = 0.95;
  renderer.shadowMap.enabled = true; renderer.shadowMap.type = THREE.PCFShadowMap;
  const scene = core.avatar.root.parent;
  const pmrem = new THREE.PMREMGenerator(renderer);
  scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
  // 舞台:Mac 版默认的「祥云」场景(贴图同 Unity Resources/Scenery,几何、灯光照 StageScenery.cs 的 BuildClouds / Looks[2];Unity 坐标 X 取反)
  // 画面参数:灯光照 Mac 版「祥云」(Unity 强度 ×π);env / unlit / sat 是和 Mac 版截图逐区域比对后定的(天幕、远山、地台颜色最接近)
  const LOOK = { exp: 0.95, env: 0.12, hemi: 1.2, key: 0.78, fill: 0.18, rim: 1.05, unlit: 2.4, skin: 0.9, hair: 0.95, sat: 1.18 };
  for (const kv of (qs.get('look') || '').split(',').filter(Boolean)) { const [k, v] = kv.split(':'); if (k in LOOK && Number.isFinite(+v)) LOOK[k] = +v; }
  renderer.toneMappingExposure = LOOK.exp; scene.environmentIntensity = LOOK.env; canvas.style.filter = `saturate(${LOOK.sat})`;
  const stage = buildXiangyun(renderer, LOOK); scene.add(stage.root); scene.background = new THREE.Color(0x1a0a0c);
  // 人物、龙投影子;材质同 Mac 版:龙的漆面粗糙度 0.55(第九轮,甩到镜面角时不再整片白闪)、皮肤 0.9 / 头发 0.95(LOOK.skinRough / hairRough)
  for (const root of [core.avatar.root, core.dragon.group]) root.traverse((o) => {
    if (o.name === '甩绳_尾端绳套' || o.name === '甩绳_尾端环') o.visible = false;   // 同 Unity:挂到放大的握把上对不齐,看着像飘着的小红点
    if (!o.isMesh) return; o.castShadow = true;
    for (const m of [].concat(o.material || [])) {
      const n = m.name || '';
      if (/lacquer|fins/i.test(n) && m.roughness < 0.55) m.roughness = 0.55;
      if (/^Skin|^Mouth|^Brows|^Lashes/.test(n)) m.roughness = LOOK.skin;
      if (/^发色/.test(n)) m.roughness = LOOK.hair;
    }
  });
  const camera = new THREE.PerspectiveCamera(32, 1, 0.05, 60);
  // 机位同 Mac 版实际看到的「固定」机位:Build.cs 把相机放在 (−0.35, 1.25, 5.2),但 Director 启动时由位置反推俯仰角的正负号和每帧的约定相反,
  // 实际落在 1.02 − 0.23 = 0.79 m 高、略仰视人物 —— 这几周看惯的就是这个视角(地台是一条扁椭圆,月亮、远山偏低)
  const VIEW = { pos: new THREE.Vector3(0.35, 0.79, 5.2), target: new THREE.Vector3(0, 1.02, 0) };
  const orbit = makeOrbit(camera, canvas, VIEW);
  const stageEl = $('stage');
  function resize() { const w = stageEl.clientWidth || innerWidth, h = stageEl.clientHeight || innerHeight; renderer.setSize(w, h, false); camera.aspect = w / Math.max(h, 1); camera.updateProjectionMatrix(); }
  const resizeObserver = new ResizeObserver(resize);
  resizeObserver.observe(stageEl); resize();
  releaseScene = () => { resizeObserver.disconnect(); renderer.dispose(); renderer.forceContextLoss(); };

  // ------------------------------------------------------------ 主循环:核心每帧推进一次(≤60 次/秒)+ 画
  let lastTick = -1e9, frames = 0, fpsT = performance.now(), fps = 0, coreMs = 0;
  function loop() {
    if (disposed) return;
    frameId = requestAnimationFrame(loop);
    const now = performance.now();
    if (S.started && now - lastTick >= 15) {
      lastTick = now; const t0 = performance.now();
      try { globalThis.__HANFU_LOOP__(); } catch (e) { console.error('core', e); }
      coreMs += (performance.now() - t0 - coreMs) * 0.05;
    }
    stage.update(now); orbit.update(); renderer.render(scene, camera);
    frames++; if (now - fpsT > 1000) { fps = frames * 1000 / (now - fpsT); frames = 0; fpsT = now; showStatus(); }
    drawOverlay();
  }

  // ------------------------------------------------------------ 预览叠加:骨架(青)+ 识别到的真龙(红)
  const ov = $('overlay'), octx = ov.getContext('2d');
  const BONES = [[11, 12], [11, 13], [13, 15], [12, 14], [14, 16], [11, 23], [12, 24], [23, 24], [23, 25], [25, 27], [24, 26], [26, 28]];
  function drawOverlay() {
    const w = video.videoWidth || 16, h = video.videoHeight || 9;
    if (ov.width !== w || ov.height !== h) { ov.width = w; ov.height = h; }
    octx.clearRect(0, 0, w, h);
    if (lastPose) {
      octx.lineWidth = Math.max(2, w / 260); octx.strokeStyle = 'rgba(80,230,255,.9)';
      const L = lastPose.lm; octx.beginPath();
      for (const [a, b] of BONES) if (L[a][3] > 0.3 && L[b][3] > 0.3) { octx.moveTo(L[a][0] * w, L[a][1] * h); octx.lineTo(L[b][0] * w, L[b][1] * h); }
      octx.stroke();
    }
    if (dragonOverlay && performance.now() - dragonOverlay.at < 200 && dragonOverlay.pts.length > 1) {
      octx.lineWidth = Math.max(3, w / 160); octx.strokeStyle = 'rgba(255,70,50,.85)'; octx.beginPath();
      dragonOverlay.pts.forEach(([x, y], i) => (i ? octx.lineTo(x * w, y * h) : octx.moveTo(x * w, y * h))); octx.stroke();
    }
    $('preview').classList.toggle('mirror', S.mirror);
  }

  // ------------------------------------------------------------ 状态行 / 面板
  function showStatus() {
    const st = status || {};
    const pres = st.presence ? ({ tracking: '跟随中', absent: '没人', unstable: '不稳定' }[st.presence.reason] || st.presence.reason) : '';
    const calib = st.calib && st.calib.state && st.calib.state !== 'idle' ? ` · 校准 ${st.calib.message || st.calib.state}` : '';
    $('stat').textContent =
      `${S.srcName || '—'}${S.paused ? '(已暂停)' : ''}\n` +
      `识别 人体 ${poseW.fps.toFixed(0)} 帧/秒 ${poseW.ms.toFixed(0)} ms · 手 ${handW.ms.toFixed(0)} ms · ${people} 人 · ${poseW.delegate === 'GPU' ? '显卡' : 'CPU'}\n` +
      `核心 ${coreMs.toFixed(1)} ms · 画面 ${fps.toFixed(0)} 帧/秒 · ${st.dragonSeen ? '认到龙' : '没认到龙'}${pres ? ' · ' + pres : ''}${calib}`;
  }
  const hint = (t) => { $('hint').textContent = t; };
  function refreshButtons() {
    document.querySelectorAll('[data-src]').forEach((b) => b.classList.toggle('active', S.srcKind === b.dataset.src));
    $('pause').textContent = S.paused ? '继续' : '暂停';
    $('mirror').classList.toggle('on', S.mirror); $('idle').classList.toggle('on', S.idle); $('dragonCap').classList.toggle('on', S.dragonCap);
  }
  document.querySelectorAll('[data-src]').forEach((b) => b.onclick = () => { S.srcKind = b.dataset.src; useSource(b.dataset.src, b.dataset.src === 'camera' ? $('cams').value || undefined : MEDIA[b.dataset.src]); });
  $('cams').onchange = () => { S.srcKind = 'camera'; useSource('camera', $('cams').value); };
  $('file').onchange = (e) => { const f = e.target.files?.[0]; if (!f) return; if (fileURL) URL.revokeObjectURL(fileURL); fileURL = URL.createObjectURL(f); S.srcKind = 'file'; useSource('file', fileURL); };
  $('pause').onclick = () => { S.paused = !S.paused; if (S.mode === 'video') (S.paused ? video.pause() : video.play()); sendOptions(optionsFor()); refreshButtons(); };
  $('reset').onclick = () => { sendReset(); track.x = -1; hint('已复位'); };
  $('mirror').onclick = () => { S.mirror = !S.mirror; sendOptions(optionsFor()); refreshButtons(); };
  $('calib').onclick = () => { if (!S.running) return hint('先选摄像头或视频'); sendOptions({ tcalib: 'start' }); hint('校准:站正、双臂平举成 T 字,保持 3 秒'); };
  $('idle').onclick = () => { S.idle = !S.idle; sendOptions({ idle: S.idle }); refreshButtons(); };
  $('dragonCap').onclick = () => { S.dragonCap = !S.dragonCap; sendOptions(optionsFor()); refreshButtons(); };
  $('view-reset').onclick = () => orbit.reset();
  $('full').onclick = () => (document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen());
  $('hide').onclick = () => { document.body.classList.add('panel-hidden'); $('show').style.display = 'block'; };
  $('show').onclick = () => { document.body.classList.remove('panel-hidden'); $('show').style.display = 'none'; };
  addEventListener('keydown', (e) => { if (e.key === ' ') { e.preventDefault(); $('pause').click(); } });

  sendOptions({ idle: S.idle });
  frameId = requestAnimationFrame(loop);
  // 默认先放演示视频(不用摄像头权限);网址加 ?src=camera 直接开摄像头,?src=client 放客户视频
  const first = qs.get('embed') === '1' ? 'demo' : (['demo','client','camera'].includes(qs.get('src')) ? qs.get('src') : 'demo');
  S.srcKind = first; await useSource(first, first === 'camera' ? undefined : (MEDIA[first] || first));
  globalThis.__HANFU_WEB__ = { S, core, poseW, handW, get status() { return status; }, camera, renderer, scene, video };
}

// 「祥云」舞台(同 Mac 版 StageScenery.BuildClouds):暮色天幕 + 地雾 + 远近两层祥云(很慢地转)+ 三道淡光柱 + 朱漆金纹地台 + 金边台基
function buildXiangyun(renderer, LOOK) {
  const root = new THREE.Group(); root.name = 'web-stage·祥云';
  const loader = new THREE.TextureLoader(), aniso = renderer.capabilities.getMaxAnisotropy();
  const tex = (n, repeat = false) => { const t = loader.load(`scenery/${n}.webp`); t.colorSpace = THREE.SRGBColorSpace; t.anisotropy = aniso; if (repeat) t.wrapS = THREE.RepeatWrapping; return t; };
  // Unity 的不受光材质还要过后期曝光 +1.68 EV(≈×3.2)再 ACES;网页这里直接把颜色乘 3.2 再走同样的 ACES,亮度对得上
  const UNLIT = LOOK.unlit;
  const still = (map, fade, a = 1) => new THREE.MeshBasicMaterial({ map, color: new THREE.Color().setScalar(UNLIT), side: THREE.DoubleSide, transparent: fade, opacity: a, depthWrite: !fade, fog: false });
  // 天幕圆柱:半径 r、高 h、底 y0;u 绕一圈重复 4 次(同 Cyclorama)
  const cyc = (r, h, y0, m, seg = 96) => {
    const pos = [], uv = [], idx = [];
    for (let i = 0; i <= seg; i++) { const a = i / seg * Math.PI * 2, x = -Math.sin(a) * r, z = Math.cos(a) * r; pos.push(x, y0, z, x, y0 + h, z); uv.push(i / seg * 4, 0, i / seg * 4, 1); }
    for (let i = 0; i < seg; i++) { const a = i * 2; idx.push(a, a + 1, a + 2, a + 1, a + 3, a + 2); }
    const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3)); g.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2)); g.setIndex(idx);
    const mesh = new THREE.Mesh(g, m); root.add(mesh); return mesh;
  };
  const lit = (color, smooth, metal = 0, map = null) => new THREE.MeshStandardMaterial({ color, roughness: 1 - smooth, metalness: metal, map });
  const disc = (r, h, y, m) => { const c = new THREE.Mesh(new THREE.CylinderGeometry(r, r, h, 128), m); c.position.y = y; c.receiveShadow = true; root.add(c); return c; };
  // 地台(人物脚下,半径 2.6):朱漆台面带回纹金边;外面一圈金边、台基、金线,再外面是暗色场地
  // 台面、场地用不反光的漫反射材质(同 Unity 的 Matte):镜头几乎贴着地面斜看,标准材质掠射角会把亮的环境反进来,深红漆面泛成米灰
  const top = new THREE.Mesh(new THREE.CircleGeometry(2.6, 128), new THREE.MeshLambertMaterial({ map: tex('stage') }));
  top.rotation.x = -Math.PI / 2; top.receiveShadow = true; root.add(top);
  disc(2.71, 0.06, -0.035, lit(0x9a7038, 0.55, 0.85));
  disc(2.975, 0.18, -0.11, lit(0x3a100c, 0.45));
  disc(3.0, 0.024, -0.105, lit(0x8a6230, 0.5, 0.8));
  const ground = disc(15, 0.02, -0.21, new THREE.MeshLambertMaterial({ map: tex('ground') }));
  cyc(9.5, 14, -0.2, still(tex('sky', true), false));
  cyc(9.1, 1.8, -0.21, still(tex('mist', true), true));
  const far = cyc(8.8, 2.0, 3.4, still(tex('cloud_far', true), true)), near = cyc(7.6, 1.6, 2.6, still(tex('cloud_near', true), true));
  const shaft = tex('shaft');
  for (const [x, tilt, w, a] of [[-2.6, 7, 1.5, 0.18], [0.4, -3, 1.9, 0.14], [3.0, -8, 1.4, 0.17]]) {
    const m = still(shaft, true, a); m.blending = THREE.AdditiveBlending;   // 光柱叠加发光(Mac 版有 bloom,看着是一道道暖光)
    const q = new THREE.Mesh(new THREE.PlaneGeometry(w, 8), m); q.position.set(-x, 3.6, -7.2); q.rotation.z = -tilt * Math.PI / 180; root.add(q);
  }
  // 灯光(Looks[2]「祥云」;Unity 强度 ×π = three 强度):主光暖、补光压低、轮廓光加强勾边;环境光偏暗红
  const key = new THREE.DirectionalLight(0xffe6cc, LOOK.key * Math.PI); key.position.set(-2, 4, 5); key.castShadow = true;
  key.shadow.mapSize.set(2048, 2048); Object.assign(key.shadow.camera, { left: -3, right: 3, top: 3.5, bottom: -1, near: 0.5, far: 15 }); key.shadow.bias = -0.0004; key.shadow.normalBias = 0.02; key.shadow.radius = 3;
  const fill = new THREE.DirectionalLight(0xc8ccff, LOOK.fill * Math.PI); fill.position.set(3, 2, 1.5);
  const rim = new THREE.DirectionalLight(0xffcc88, LOOK.rim * Math.PI); rim.position.set(0.6, 2.2, -4);
  const hemi = new THREE.HemisphereLight(0x644440, 0x1a0c0c, LOOK.hemi);
  root.add(key, key.target, fill, rim, hemi);
  let last = performance.now();
  return { root, update(now) { const dt = Math.min(0.1, (now - last) / 1000); last = now; far.rotation.y += 0.35 * Math.PI / 180 * dt; near.rotation.y -= 0.6 * Math.PI / 180 * dt; } };
}

// 视角:拖动绕人物转、滚轮缩放、双击复位
function makeOrbit(camera, el, VIEW) {
  const o = { az: 0, el: 0, dist: 1, tAz: 0, tEl: 0, tDist: 1 };
  const base = new THREE.Spherical().setFromVector3(VIEW.pos.clone().sub(VIEW.target));
  const reset = () => { o.tAz = o.az = base.theta; o.tEl = o.el = base.phi; o.tDist = o.dist = base.radius; };
  reset();
  let drag = null;
  el.addEventListener('pointerdown', (e) => { drag = { x: e.clientX, y: e.clientY, az: o.tAz, el: o.tEl }; el.setPointerCapture(e.pointerId); });
  el.addEventListener('pointermove', (e) => {
    if (!drag) return;
    o.tAz = drag.az - (e.clientX - drag.x) / innerHeight * Math.PI * 1.2;
    o.tEl = Math.min(Math.PI * 0.62, Math.max(0.25, drag.el + (e.clientY - drag.y) / innerHeight * Math.PI * 0.7));
  });
  el.addEventListener('pointerup', () => { drag = null; });
  el.addEventListener('wheel', (e) => { e.preventDefault(); o.tDist = Math.min(12, Math.max(1.2, o.tDist * Math.exp(e.deltaY * 0.001))); }, { passive: false });
  el.addEventListener('dblclick', reset);
  const s = new THREE.Spherical();
  return {
    reset,
    update() {
      o.az += (o.tAz - o.az) * 0.2; o.el += (o.tEl - o.el) * 0.2; o.dist += (o.tDist - o.dist) * 0.2;
      s.set(o.dist, o.el, o.az); camera.position.setFromSpherical(s).add(VIEW.target); camera.lookAt(VIEW.target);
    },
  };
}
