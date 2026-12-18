// 浏览器替身:node:crypto(只有诊断开关 HANFU_NATIVE_PROOF / HANFU_OPTICAL_HASH 才用到,网页版不开)
export function createHash() { let n = 0; return { update(d) { n = (n * 31 + (d?.length || 0)) >>> 0; return this; }, digest() { return n.toString(16).padStart(24, '0'); } }; }
export default { createHash };
