// 浏览器替身:node:url。file: 网址在浏览器里是 http(s) 网址,取路径部分当「文件路径」,和 fs 替身的键一致
export function fileURLToPath(u) { return decodeURIComponent(new URL(String(u)).pathname); }
export function pathToFileURL(p) { return new URL(p, location.origin); }
export const URL_ = globalThis.URL;
export default { fileURLToPath, pathToFileURL };
