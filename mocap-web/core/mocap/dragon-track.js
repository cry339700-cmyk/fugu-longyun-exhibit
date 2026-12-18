// 龙的动作捕捉(方案 A:颜色识别)。不依赖 three.js / DOM,浏览器和 node 测试共用。
// 每帧:缩小的画面(RGBA)→ 红橙色、高饱和的像素 → 去掉长时间不动的红色东西(鼓、背景)→ 连通区域里挑离握龙的手最近、面积够大的那块
// → 从离手最近的一端开始按“沿龙身走了多远”(测地距离)分段,取每段中心 → 一条从手往外、有顺序的龙身曲线(画面坐标 0–1)。
// 输出也用作训练专用识别模型(方案 C)的自动标注。

// 颜色:红到橙(色相 0–35° 和 335–360°),饱和度、亮度都够高(皮肤也偏橙,但饱和度低,会被排除)
export const COLOR = { hueLo: 335, hueHi: 35, sat: 0.5, val: 0.3 };
const STATIC_RED = globalThis.process?.env?.HANFU_STATIC_RED !== "0";
function isDragonColor(r, g, b) {
  const mx = Math.max(r, g, b), mn = Math.min(r, g, b), d = mx - mn;
  if (mx < COLOR.val * 255 || d < COLOR.sat * mx) return false;
  if (mx !== r) return false;                                  // 红橙色:红通道最大
  let h = (60 * (g - b)) / d; if (h < 0) h += 360;
  return h <= COLOR.hueHi || h >= COLOR.hueLo;
}

export function rgbRedDefault(r,g,b) {
  if(r<77||g>r||b>r)return false;
  const delta=r-(g<b?g:b),diff=g-b;
  if(delta+delta<r)return false;
  return diff>=0?60*diff<=35*delta:-60*diff<=25*delta;
}

// Width-normalized spatial veto from recent, visible face landmarks. This
// protects a nearby face even when saturation alone resembles red pigment.
export function faceExclusion(points, aspect) {
  if(!points||!(aspect>0))return null;
  const visible=(p)=>p&&p[3]>.5&&Number.isFinite(p[0]+p[1])&&p[0]>=0&&p[0]<=1&&p[1]>=0&&p[1]<=1;
  const part=[0,2,5,7,8,9,10].map(i=>points[i]).filter(visible);
  if(part.length<4||!visible(points[0]))return null;
  const xs=part.map(p=>p[0]),ys=part.map(p=>p[1]*aspect);
  const xl=Math.min(...xs),xr=Math.max(...xs),yt=Math.min(...ys),yb=Math.max(...ys);
  const dx=xr-xl,dy=yb-yt;
  if(dx<.012||Math.max(dx,dy)>.50)return null;
  const tall=Math.max(.027,dx*.84,dy*1.12);
  return {x:(xr+xl)/2,y:(yt+yb)/2+dy*.16,rx:Math.max(.021,dx*.70),ry:tall};
}

export function createDragonTracker() {
  let W = 0, H = 0, staticAt = null, still = null, mask = null, label = null, dist = null, queue = null, pix = null, step8 = null, frames = 0, lastTime = null, observedMs = 0;
  const STEP_MS = 1000 / 15;
  const hist = [], zones = [], AGE = 8 * STEP_MS; let lastComps = [], pigmentRejects = 0;   // 最近两帧各大块的位置、面积、连续出现的帧数(认“镜头在晃、但在画面里几乎不动”的鼓)
  function alloc(w, h) { W = w; H = h; hist.length = 0; zones.length = 0; const n = w * h; staticAt = new Float64Array(n).fill(-Infinity); still = new Float32Array(n); mask = new Uint8Array(n); label = new Int32Array(n); dist = new Float32Array(n); queue = new Int32Array(n); pix = new Int32Array(n); step8 = [-w-1,-w,-w+1,-1,1,w-1,w,w+1]; frames = 0; lastTime = null; observedMs = 0; }

  // img:{data, width, height};hand:握龙的手在画面里的位置 {x, y}(0–1)或 null;exclude:人身体的框 {x0,y0,x1,y1}(可选,只排除很靠近躯干中心的小块)
  function track(img, hand, opt = {}) {
    if (img.width !== W || img.height !== H) alloc(img.width, img.height);
    // Normalize legacy 15 FPS thresholds to observation time. A faster capture
    // cadence must not turn a briefly slow-moving dragon into background sooner.
    const stamp = Number.isFinite(opt.now) ? opt.now : (lastTime == null ? 0 : lastTime + STEP_MS);
    if (lastTime != null && stamp <= lastTime) return null;
    const gap = lastTime == null ? STEP_MS : stamp - lastTime;
    if (gap > 400) { hist.length = 0; still.fill(0); observedMs = 0; }
    const dt = gap > 400 ? STEP_MS : gap;
    lastTime = stamp; observedMs += dt;
    const alpha = 1 - Math.pow(0.95, dt / STEP_MS);
    for (let i = zones.length - 1; i >= 0; i--) if (stamp - zones[i].t > 6000) zones.splice(i, 1);
    const d = img.data, n = W * H; frames++; pigmentRejects=0;
    let count = 0;
    const standard=COLOR.hueLo===335&&COLOR.hueHi===35&&COLOR.sat===.5&&COLOR.val===.3;
    // Default integer hue bounds are exactly the former 0–35 and 335–360°
    // bounds for byte RGB. Keep the generic predicate for custom thresholds.
    for(let i=0,j=0;i<n;i++,j+=4){
      const r=d[j],g=d[j+1],b=d[j+2];
      const on=+(standard?rgbRedDefault(r,g,b):isDragonColor(r,g,b));
      const old=still[i];
      if(on||old)still[i]=old+(on-old)*alpha;
      // 0 blocked, 1 previously red (or not testing), 2 live appearance
      // this frame. All ordinary mask consumers only check presence.
      mask[i]=on?(opt.foreground && gap<=82 && mask[i]===0?2:1):0;
      count+=on;
    }
    const hx = hand ? hand.x * W : W / 2, hy = hand ? hand.y * H : H / 2;
    // 剔除最近被认成“不动的东西”的像素(STATIC_RED,HANFU_STATIC_RED=0 关):鼓单独出现时按整块认出它不动(位置、大小持续几乎不变,
    // 镜头晃也认得出),把那块的像素(外扩 1 像素抵消镜头抖动)记 3 秒;之后龙碰到鼓、两块红色连成一块时,先把这些像素去掉再分块。
    // 否则整块不算不动,鼓就被当成龙的一部分(样本视频里龙落地碰到鼓时,识别出的龙一端接到鼓和鼓架上)。离握龙的手很近的不去掉
    if (STATIC_RED && observedMs > 20 * STEP_MS + 1e-6) {
      const r2 = hand ? (W * 0.06) ** 2 : -1;
      for (let i = 0; i < n; i++) {
        if (!mask[i] || !(stamp - staticAt[i] < 3000)) continue;
        const x = i % W, y = (i - x) / W;
        if (r2 < 0 || (x - hx) ** 2 + (y - hy) ** 2 > r2) { mask[i] = 0; count--; }
      }
    }
    if (count < 15) return null;
    // 连通区域(8 邻接):记每块的像素、面积、离手最近的点
    label.fill(0);
    const comps = []; let nl = 0, qt = 0;
    const alt=opt.alternateHand, ax=alt?.x*W, ay=alt?.y*H;
    for (let s = 0; s < n; s++) {
      if (!mask[s] || label[s]) continue;
      nl++; const start = qt; let qh = qt; queue[qt++] = s; label[s] = nl;
      let best = Infinity, altBest=Infinity, altSeed=s, seed = s, st = 0, bx0 = W, bx1 = 0, by0 = H, by1 = 0, sr = 0, sg = 0, sb = 0, sxx = 0, syy = 0;
      while (qh < qt) {
        const p = queue[qh++], x = p % W, y = (p - x) / W; st += still[p]; sr += d[p * 4]; sg += d[p * 4 + 1]; sb += d[p * 4 + 2]; sxx += x; syy += y;
        if (x < bx0) bx0 = x; if (x > bx1) bx1 = x; if (y < by0) by0 = y; if (y > by1) by1 = y;
        const dd = (x - hx) ** 2 + (y - hy) ** 2; if (dd < best) { best = dd; seed = p; }
        if(alt){const aa=(x-ax)**2+(y-ay)**2;if(aa<altBest){altBest=aa;altSeed=p;}}
        if(x>0&&x<W-1&&y>0&&y<H-1) {
          for(let k=0;k<8;k++){const q=p+step8[k];if(mask[q]&&!label[q]){label[q]=nl;queue[qt++]=q;}}
        } else for(let dy=-1;dy<=1;dy++) for(let dx=-1;dx<=1;dx++){
          const xx=x+dx,yy=y+dy;
          if(xx<0||yy<0||xx>=W||yy>=H)continue;
          const q=yy*W+xx;if(mask[q]&&!label[q]){label[q]=nl;queue[qt++]=q;}
        }
      }
      const diag = Math.hypot(bx1 - bx0 + 1, by1 - by0 + 1);
      comps.push({ id: nl, start, end: qt, area: qt - start, seed, near: Math.sqrt(best), altNear:Math.sqrt(altBest), altSeed, still: st / (qt - start), compact: (qt - start) / (diag * diag), rgb: [sr, sg, sb].map((v) => Math.round(v / (qt - start))), cx: sxx / (qt - start) / W, cy: syy / (qt - start) / H });
    }
    // 静止的红色东西(鼓、红布、背景):整块几乎一直是红的,并且 ① 离手远(> 画面宽 25%),或 ② 是一团(不是细长的龙身)→ 不要。
    // 离手近、又细长的就算不动也是龙(拿着不甩的时候)
    // 判断“不动”有两种:① 像素一直是红的(固定机位);② 持续 AGE 毫秒在差不多同一位置都有一块差不多大的(手持 / 推拉镜头时鼓在画面里慢慢移,像素级判断失效)。
    // 龙一直在甩,碎块的位置、大小每帧都变,不会被当成不动。
    const minA = Math.max(12, n * 0.002);
    // 逐帧接力:上一帧(或上上帧)同一位置附近有一块差不多大的 → 累加两次观测的时间差。年龄 ≥ AGE 毫秒 = 在画面里几乎不动的东西(手持镜头会晃,所以只和前一两帧比)
    const prev = hist[hist.length - 1] || [], prev2 = hist[hist.length - 2] || [];
    const near = (o, c, tol) => Math.abs(o.x - c.cx) < tol && Math.abs(o.y - c.cy) < tol && o.a > c.area * 0.5 && o.a < c.area * 2;
    const current = [];
    for (const c of comps) {
      if (c.area < minA) { c.age = 0; continue; }
      const m = prev.find((o) => stamp - o.t <= 160 && near(o, c, 0.035)) || prev2.find((o) => stamp - o.t <= 200 && near(o, c, 0.05));
      c.age = m ? m.age + stamp - m.t : 0;
      // 记住不动的东西在哪:被龙挡住一会儿再露出来,不用重新累计 AGE 毫秒
      const z = zones.find((o) => near(o, c, 0.06));
      if (c.age >= AGE) { if (z) Object.assign(z, { x: c.cx, y: c.cy, a: c.area, t: stamp }); else zones.push({ x: c.cx, y: c.cy, a: c.area, t: stamp }); }
      else if (z) c.age = AGE;
      current.push({ x: c.cx, y: c.cy, a: c.area, age: c.age, t: stamp });
    }
    hist.push(current); if (hist.length > 2) hist.shift(); lastComps = current;
    const isStatic = (c, near=c.near) => observedMs > 20 * STEP_MS + 1e-6 && (c.still > 0.85 || c.age >= AGE) && (near > W * 0.25 || c.compact > 0.25);
    // 记下不动的整块(持续 1.5 秒以上)的像素,给下一帧分块前剔除用(见上面 STATIC_RED)
    if (STATIC_RED) for (const c of comps) {
      if (c.area < minA || !(c.age >= 1500 || c.still > 0.85) || !isStatic(c)) continue;
      for (let k = c.start; k < c.end; k++) { const p = queue[k], x = p % W, y = (p - x) / W;
        for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) { const xx = x + dx, yy = y + dy; if (xx >= 0 && yy >= 0 && xx < W && yy < H) staticAt[yy * W + xx] = stamp; } }
    }
    // In warm lighting MediaPipe's forearm can itself be a dark orange/red
    // component. Reject only the combination of skin-like chroma AND pixels
    // sitting overwhelmingly on the measured arm, before nearest-wrist
    // seeding. A genuinely red ribbon crossing an arm remains eligible.
    const armSegments=opt.armSegments||[];
    const armRadius2=(opt.armRadius??.035)**2, aspect=H/W;
    function onArm(x,y) {
      for (const [a,b] of armSegments) {
        const dx=b[0]-a[0],dy=(b[1]-a[1])*aspect,px=x-a[0],py=(y-a[1])*aspect;
        const t=Math.max(0,Math.min(1,(px*dx+py*dy)/(dx*dx+dy*dy||1)));
        if((px-t*dx)**2+(py-t*dy)**2<armRadius2)return true;
      }
      return false;
    }
    function isArmDistractor(c) {
      if (!armSegments.length) return false;
      const [r,g,b]=c.rgb;
      if (r>128 || g<.58*r || g-b<8 || b<.30*r || !onArm(c.cx,c.cy)) return false;
      const step=Math.max(1,Math.floor(c.area/48));let hit=0,count=0;
      for(let i=c.start;i<c.end;i+=step) {
        const p=queue[i];
        count++;
        if(onArm((p%W+.5)/W,(Math.floor(p/W)+.5)/H))hit++;
      }
      return hit>=.72*count;
    }
    function hasPigment(c) {
      if(!opt.pigment) return true;
      const [gap, fraction] = opt.pigment;
      const step=Math.max(1,Math.floor(c.area/72));let red=0,total=0;
      for(let i=c.start;i<c.end;i+=step) {
        const p=queue[i]*4,r=d[p],g=d[p+1],b=d[p+2];
        total++;
        if(r-g>=r*gap && r-b>=r*gap)red++;
      }
      const good=red>=Math.max(3,total*fraction);
      if(!good)pigmentRejects++;
      return good;
    }
    function isFaceDistractor(c) {
      const face=opt.face;
      if(!face)return false;
      const inside=(x,y)=>((x-face.x)/face.rx)**2+((y*aspect-face.y)/face.ry)**2<=1;
      if(!inside(c.cx,c.cy))return false;
      let hit=0,count=0;
      const step=Math.max(1,Math.floor(c.area/64));
      for(let i=c.start;i<c.end;i+=step){
        const p=queue[i];count++;
        if(inside((p%W+.5)/W,(Math.floor(p/W)+.5)/H))hit++;
      }
      // Even a vivid object is ambiguous if almost the whole region is on
      // the face. An observed long ribbon leaving the ellipse is retained.
      return hit>=.76*count;
    }
    const qualified=(c)=>c.area>=minA&&!isArmDistractor(c)&&!isFaceDistractor(c)&&hasPigment(c);
    const big=comps.filter(c=>!isStatic(c)&&qualified(c));
    const cand=big.filter(c=>c.near<W*.45);
    cand.sort((a,b)=>a.near-b.near||b.area-a.area);
    const main=cand[0];
    const searchOther=alt&&(!hand||!main||main.near>W*opt.primaryRadius);
    const altBig=searchOther?comps.filter(c=>!isStatic(c,c.altNear)&&qualified(c)):[];
    let other=null;
    for(const c of altBig)if(c.altNear<W*opt.alternateRadius&&(!other||c.altNear<other.altNear))other=c;
    // A long chain of *small*, coherent displacements can accidentally
    // inherit the background tag. Keep the primary selection untouched.
    // In a true gap, permit one prior-sized, moving pixel component only.
    let rescue=null,strongN=0,slowPick=null,slowFresh=0,slowN=0,slowRetry=false;
    if(!main&&!other&&opt.foreground&&gap<=82){
      const q=opt.foreground;
      for(const c of comps){
        if(c.area<Math.max(.0048*n,.23*q.area*n)||c.area>2.5*q.area*n||
           c.still>.42||c.near>W*q.reach||!isStatic(c)||!qualified(c))continue;
        let fresh=0,edge=0;
        for(let i=c.start;i<c.end;i++){
          const p=queue[i],x=p%W,y=Math.floor(p/W);
          fresh+=+(mask[p]===2);
          edge+=+(x<2||x>=W-2||y<2||y>=H-2);
        }
        if(edge>.15*c.area)continue;
        const slow=q.cordRequired||fresh<.23*c.area;
        if(slow&&(fresh<.070*c.area||!q.cord||c.still>.39||
                  c.area<Math.max(n*.0089,q.area*n*.47)||c.area>1.66*q.area*n))continue;
        if(slow){slowPick=c;slowFresh=fresh/c.area;slowN++;}
        else {rescue=c;strongN++;}
      }
      // The existing high-motion path takes precedence. A new backup cannot
      // steal its confirmed component or break its existing ambiguity rule.
      if(strongN>1)return null;
      if(strongN===0){
        if(slowN===1){rescue=slowPick;slowRetry=true;}
        else return null;
      
      }
    }
    if(!main&&!other&&!rescue)return null;
    // BFS below reuses queue; preserve the component traversal once in a
    // reusable buffer. Its ordering is used for deterministic tie breaks.
    pix.set(queue.subarray(0,qt));
    function trace(main,fromAlt,big,overrideSeed=null, wantEdge=false) {
      // 测地距离:从离手最近的点开始在龙的像素里走;走完一块,再跳到离这块末端最近、又在 GAP 以内的下一块(被手臂 / 身体挡开的龙身),接着走
      dist.fill(-1);
      const GAP = W * 0.15, used = new Set([main.id]);
      let cur=overrideSeed??(fromAlt?main.altSeed:main.seed), base=0,far=0,endP=cur;
      for (let hop = 0; hop < 6; hop++) {
        let qh = 0, qe = 0; const q2 = queue; q2[qe++] = cur; dist[cur] = base; if (base > far) far = base;
        const lab = label[cur];
        while (qh < qe) {
          const p = q2[qh++], x = p % W, y = (p - x) / W;
          const baseDist=dist[p];
          if(x>0&&x<W-1&&y>0&&y<H-1){
            for(let k=0;k<8;k++){
              const q=p+step8[k];if(dist[q]>=0||label[q]!==lab)continue;
              dist[q]=baseDist+(k===0||k===2||k===5||k===7?1.414:1);
              if(dist[q]>far){far=dist[q];endP=q;}q2[qe++]=q;
            }
          }else for (let dy=-1;dy<=1;dy++) for(let dx=-1;dx<=1;dx++){
            if(!dx&&!dy)continue;
            const xx=x+dx,yy=y+dy;if(xx<0||yy<0||xx>=W||yy>=H)continue;
            const q=yy*W+xx;if(dist[q]>=0||label[q]!==lab)continue;
            dist[q]=baseDist+(dx&&dy?1.414:1);
            if(dist[q]>far){far=dist[q];endP=q;}q2[qe++]=q;
          }
        }
        // 下一块:离当前末端最近、又大致顺着龙身方向(和末端走向夹角 < 70°)的未用大块 —— 不会拐个急弯接到鼓、衣服上
        const ex = endP % W, ey = (endP - ex) / W;
        let tx = 0, ty = 0, tn = 0;                       // 末端走向:离末端 8 个像素以内的点 → 末端
        for (let k = 0; k < qe; k++) { const p = q2[k]; if (dist[p] > far - 8) { tx += ex - p % W; ty += ey - Math.floor(p / W); tn++; } }
        const tl = Math.hypot(tx, ty);
        let nb = null, nd = Infinity, np = -1;
        for (const c of big) { if (used.has(c.id)) continue;
          for (let k = c.start; k < c.end; k += 2) {
            const p = pix[k], vx = p % W - ex, vy = Math.floor(p / W) - ey, d2 = vx * vx + vy * vy;
            if (d2 >= nd) continue;
            if (tl > 1 && d2 > 4 && (vx * tx + vy * ty) / (Math.sqrt(d2) * tl) < 0.34) continue;
            nd = d2; nb = c; np = p;
          } }
        if (!nb || Math.sqrt(nd) > GAP) break;
        used.add(nb.id); cur = np; base = far + Math.sqrt(nd);
      }
      const area = [...used].reduce((s, id) => s + comps[id - 1].area, 0);
      if (far < 6) return null;
      // 按测地距离分段,每段像素中心 = 龙身中心线上的一个点(手 → 尾)
      const NB = Math.min(24, Math.max(6, Math.round(far / 4)));
      const sx = new Float64Array(NB), sy = new Float64Array(NB), sc = new Float64Array(NB);
      for (let p = 0; p < n; p++) { if (dist[p] < 0) continue; const b = Math.min(NB - 1, Math.floor((dist[p] / far) * NB)); sx[b] += p % W; sy[b] += Math.floor(p / W); sc[b]++; }
      const curve = [];
      for (let b = 0; b < NB; b++) if (sc[b] > 0) curve.push([(sx[b] / sc[b] + 0.5) / W, (sy[b] / sc[b] + 0.5) / H]);
      if (curve.length < 3) return null;
      let len = 0; for (let i = 1; i < curve.length; i++) len += Math.hypot(curve[i][0] - curve[i - 1][0], (curve[i][1] - curve[i - 1][1]) * H / W);
      const parts = [...used].map((id) => { const c = comps[id - 1]; return { area: c.area, still: +c.still.toFixed(2), near: +(c.near / W).toFixed(2), compact: +c.compact.toFixed(2), rgb: c.rgb, c: [+c.cx.toFixed(2), +c.cy.toFixed(2)], age: c.age }; });
      return { curve, area: area / n, len, near: main.near / W, comps: comps.length, pieces: used.size, parts, ...(wantEdge?{endP}:null) };
    }
    let result=main?trace(main,false,big,null,opt.diameter===true||opt.interiorCurve===true||!!opt.span):null;
    if(opt.interiorCurve&&result?.parts.length===1&&main&&main.near<W*.112&&
        result.len>=.135&&result.area>=.0095&&result.area<=.064&&main.still<=.38&&
        main.rgb[0]-main.rgb[1]>=46&&main.rgb[0]-main.rgb[2]>=58){
      result.interiorCurve=trace(main,false,[],result.endP,false);
    }
    if(opt.diameter&&result?.parts.length===1&&main&&result.area>=.031&&main.still<=.37&&
       main.rgb[0]-main.rgb[1]>=44&&main.rgb[0]-main.rgb[2]>=62)
       result.diameter=trace(main,false,[],result.endP,true);
    // 第六轮(opt.span,core 的 HANFU_DRAGON_SPAN=0 关):整条龙身 + 哪头是龙头。以前只取「种子(离手最近)→ 最远端」那半截,
    // 手握在龙身中段时(举过头、甩过头顶)龙头那半截丢掉。整条:单块 = 从最远端 E1 再走一遍到 E2;多块 = 原来那条反过来。
    //   ① 只有一端在握把够得着的范围(reach + tol)里 → 那端(reach);② 都可能 → 离上一次的龙头近的那端,要近于 contMax 米、
    //   且不到另一端距离的 contRatio 倍(cont;只看龙头,识别出来的龙尾端最抖);③ 离手明显更近(差 ≥ margin)的那端(hand);
    //   ④ 离上次龙头近的那端(prev)
    const sp=opt.span;
    if(sp&&result?.curve?.length>=3){
      const one=result.parts.length===1&&result.endP!=null;
      const wide=one?trace(main,false,[],result.endP,false):null;
      const full=wide?wide.curve:result.curve.slice().reverse();          // full[0] = E1(离种子最远的那端)
      const asp=H/W,dst=(a,b)=>Math.hypot(a[0]-b[0],(a[1]-b[1])*asp),A=full[0],B=full.at(-1);
      const hp=sp.hand?[sp.hand.x,sp.hand.y]:null,R=sp.reach*sp.perM,tol=sp.tol*sp.perM,pv=sp.prev;
      const da=hp?dst(A,hp):0,db=hp?dst(B,hp):0,fa=!hp||da<=R+tol,fb=!hp||db<=R+tol;
      let head=0,why='';
      if(fa!==fb){head=fa?1:2;why='reach';}
      else{
        if(pv){const a=dst(A,pv),b=dst(B,pv),n=Math.min(a,b),f=Math.max(a,b);
          if(n<sp.contMax*sp.perM&&n<f*sp.contRatio){head=a<b?1:2;why='cont';}}
        if(!head&&hp&&Math.abs(da-db)>=sp.margin*sp.perM){head=da<db?1:2;why='hand';}
        if(!head&&pv){head=dst(A,pv)<=dst(B,pv)?1:2;why='prev';}
      }
      if(head)result={...result,curve:head===1?full:full.slice().reverse(),len:wide?wide.len:result.len,span:{why,head,one}};
    }
    // A moving red ribbon and a warm near-wrist spot may both pass the mask.
    // Only after the usual path looks like a weak short fragment, try the
    // strongest single displaced component, using the SAME labelled pixels.
    const sec=opt.ribbonRetry,pigment=(a)=>a.rgb[0]-a.rgb[1];
    if(sec&&hand&&main&&result&&result.parts.length===1&&result.area<.0075&&
       result.len<sec.minLength&&pigment(main)<46&&
       (main.rgb[1]>.50*main.rgb[0]||main.rgb[0]-main.rgb[2]<53)){
      let best=null;
      for(const c of cand){
        if(c===main||c.area<Math.max(main.area*4.5,n*.014)||
           c.still>.43||c.age>165||pigment(c)<Math.max(51,pigment(main)+22)||
           c.rgb[0]-c.rgb[2]<60||c.near/W>Math.min(.30,sec.reach))continue;
        if(!best||c.area>best.area)best=c;
      }
      if(best){
        const pick=trace(best,false,big);
        if(pick?.parts.length===1&&pick.curve.length>=8&&pick.len>=sec.minLength&&pick.len<=sec.maxLength){
          const [a,b]=[pick.curve[0],pick.curve.at(-1)];
          const gap=(p,q)=>Math.hypot(p[0]-q[0],(p[1]-q[1])*H/W);
          const g=[hand.x,hand.y],ga=gap(a,g),gb=gap(b,g);
          const head=ga<=gb?a:b;
          if(Math.min(ga,gb)<=sec.reach&&Math.abs(ga-gb)>=sec.margin&&
             gap(head,sec.previous)<=sec.maxMove)
            result={...result,retryRibbonCurve:ga<=gb?pick.curve:pick.curve.slice().reverse()};
        }
      }
    }
    if(rescue){
      const observed=trace(rescue,false,[]);
      const q=opt.foreground;
      if(!observed||observed.curve.length<6||observed.len<q.minLength)return null;
      const gap=(p,r)=>Math.hypot(p[0]-r[0],(p[1]-r[1])*H/W);
      const [a,b]=[observed.curve[0],observed.curve.at(-1)];
      const handPoint=[hand.x,hand.y];
      const head=gap(a,handPoint)<=gap(b,handPoint)?a:b;
      const near=gap(head,q.lastHead);
      // Let the pose/curve gate still enforce model reach, shape and orientation.
      if(near>q.maxMove||head[0]<.016||head[0]>.984||head[1]<.016||head[1]>.984)return null;
      if(slowRetry){
        const tail=head===a?b:a;
        // When the dyed cloth moves little, its current tether must
        // independently separate it from curtains, flowers and edges.
        const [cord,wrongEnd]=q.cord(head,tail)||[];
        if(near>.060||gap(head,handPoint)>q.reach||
           !cord||cord.score<.30||cord.visible<.38||cord.middle<.43||
           Math.min(cord.early,cord.late)<.15||cord.free<.72||
           cord.score-(wrongEnd?.score||0)<.10)return null;
        return {...observed,liveHead:head,foregroundRescue:true,foregroundCord:{fresh:slowFresh,score:cord.score,weak:q.cordRequired===true}};
      }
      return {...observed,liveHead:head,foregroundRescue:true};
    }
    const alternate=other?trace(other,true,altBig):null;
    if(!alternate)return result;
    // Never replace valid primary geometry merely to look for evidence of a
    // transfer. Alternate-only tracks remain quarantined until core commits.
    return result?{...result,alternateCandidate:alternate,sameComponent:main.id===other.id}:{alternateCandidate:alternate};
  }
  return { track, reset: () => alloc(0, 0), get debug() { return { still, mask, W, H, comps: lastComps, frames, observedMs, lastTime, pigmentRejects }; } };
}

// 3D 龙节点和画面里的龙身曲线对上:节点(已投影到画面)按顺序找曲线上最近的点,参数不能往回走(不会把龙身折回去)。
// pts:[[u, v]] 节点投影(画面 0–1);curve:曲线;aspect = 宽 / 高。返回每个节点的目标 [u, v] 或 null(太远不拉)
export function matchCurve(pts, curve, aspect, maxD = 0.25) {
  const seg = []; let total = 0;
  for (let i = 1; i < curve.length; i++) { const l = Math.hypot((curve[i][0] - curve[i - 1][0]) * aspect, curve[i][1] - curve[i - 1][1]); seg.push(l); total += l; }
  const out = []; let s0 = 0;
  for (const p of pts) {
    let best = null, bd = Infinity, bs = s0, acc = 0;
    for (let i = 1; i < curve.length; i++) {
      const a = curve[i - 1], b = curve[i], ex = (b[0] - a[0]) * aspect, ey = b[1] - a[1], L2 = ex * ex + ey * ey;
      let t = L2 > 1e-12 ? (((p[0] - a[0]) * aspect) * ex + (p[1] - a[1]) * ey) / L2 : 0; t = Math.min(Math.max(t, 0), 1);
      const s = acc + t * seg[i - 1]; acc += seg[i - 1];
      if (s < s0 - 1e-6) continue;
      const qx = a[0] + (b[0] - a[0]) * t, qy = a[1] + (b[1] - a[1]) * t, dd = Math.hypot((p[0] - qx) * aspect, p[1] - qy);
      if (dd < bd) { bd = dd; best = [qx, qy]; bs = s; }
    }
    if (best && bd < maxD) { out.push(best); s0 = bs; } else out.push(null);
  }
  return { targets: out, total };
}
