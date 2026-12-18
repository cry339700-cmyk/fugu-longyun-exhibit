// 浏览器替身:node:path(只用到 posix 的 join / dirname / resolve / basename / extname)
function norm(p) { const abs = p.startsWith('/'); const out = []; for (const s of p.split('/')) { if (!s || s === '.') continue; if (s === '..') out.pop(); else out.push(s); } return (abs ? '/' : '') + out.join('/'); }
export const sep = '/';
export function join(...a) { return norm(a.filter(Boolean).join('/')); }
export function resolve(...a) { let p = ''; for (const s of a) p = s.startsWith('/') ? s : (p ? p + '/' + s : s); return norm(p.startsWith('/') ? p : '/' + p); }
export function dirname(p) { const n = norm(p); const i = n.lastIndexOf('/'); return i <= 0 ? (n.startsWith('/') ? '/' : '.') : n.slice(0, i); }
export function basename(p, ext) { let b = norm(p).split('/').pop() || ''; if (ext && b.endsWith(ext)) b = b.slice(0, -ext.length); return b; }
export function extname(p) { const b = basename(p); const i = b.lastIndexOf('.'); return i > 0 ? b.slice(i) : ''; }
export default { sep, join, resolve, dirname, basename, extname };
