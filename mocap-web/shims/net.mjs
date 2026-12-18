// 浏览器替身:node:net。传输层 sidecar.mjs 原样跑在网页里,它以为自己连着 Unity:
//   网页往它送数据 = socket.emit('data', 一包或几包 [u32 长度][u8 类型][内容]);它发出的数据 = write() → 交给 globalThis.__HANFU_OUT__(网页按帧拆包)
class FakeSocket {
  constructor() { this.h = Object.create(null); this.writableLength = 0; }
  on(ev, fn) { (this.h[ev] ||= []).push(fn); return this; }
  once(ev, fn) { const g = (...a) => { this.off(ev, g); fn(...a); }; return this.on(ev, g); }
  off(ev, fn) { this.h[ev] = (this.h[ev] || []).filter((f) => f !== fn); return this; }
  emit(ev, ...a) { for (const f of [...(this.h[ev] || [])]) f(...a); }
  write(buf) { const out = globalThis.__HANFU_OUT__; if (out) out(buf); return true; }
  setNoDelay() {} end() {} destroy() {}
}
export function connect() { const s = new FakeSocket(); globalThis.__HANFU_SOCKET__ = s; queueMicrotask(() => s.emit('connect')); return s; }
export const createConnection = connect;
export default { connect, createConnection };
