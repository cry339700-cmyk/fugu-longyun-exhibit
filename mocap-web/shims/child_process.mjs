// 浏览器替身:node:child_process(异步龙头识别子进程,网页版不带;HANFU_TRIAL_APPEARANCE 不开就不会调用)
export function spawn() { throw new Error('浏览器里不能启动子进程'); }
export default { spawn };
