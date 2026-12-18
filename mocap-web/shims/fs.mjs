// 浏览器替身:node:fs。核心同步读的模型 / JSON 由 boot.mjs 预先下载放进 FILES(键 = 网址路径,解码后);其余写文件的诊断功能一律空操作
export const FILES = new Map();
const key = (p) => { if (p instanceof URL) return decodeURIComponent(p.pathname); p = String(p); if (/^[a-z]+:\/\//i.test(p)) return decodeURIComponent(new URL(p).pathname); return p; };
export function readFileSync(p, enc) {
  const k = key(p); const b = FILES.get(k);
  if (!b) { const e = new Error(`ENOENT: 浏览器里没有预载这个文件 ${k}`); e.code = 'ENOENT'; throw e; }
  if (enc === 'utf8' || enc === 'utf-8' || (enc && enc.encoding)) return new TextDecoder().decode(b);
  return globalThis.Buffer ? globalThis.Buffer.from(b.buffer, b.byteOffset, b.byteLength) : b;
}
export function existsSync(p) { return FILES.has(key(p)); }
export function openSync() { return -1; }
export function writeSync() { return 0; }
export function closeSync() {}
export function writeFileSync() {}
export function appendFileSync() {}
export function mkdirSync() {}
export default { FILES, readFileSync, existsSync, openSync, writeSync, closeSync, writeFileSync, appendFileSync, mkdirSync };
