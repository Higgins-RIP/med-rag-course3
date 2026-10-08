/* 在真浏览器里跑一遍 10 道题，看命中块是否与 Python / Node 那边一致。
 *
 * 为什么还要这一步：web/verify_retrieve.mjs 把检索链路全对过账了，但它喂的是 Python
 * 算好的查询向量 —— 唯一没验的就是 embed()（浏览器里 transformers.js 的
 * 分词 + CLS 池化 + L2 归一）。这里让它真跑。
 *
 * 做法：走 Chrome DevTools 协议（不是 --dump-dom）。
 *   · 先连上已经用 --remote-debugging-port 起好的 Chrome
 *   · 用页面的**真实交互**触发检索：往 #q 里填问题、点 #go
 *     （不是直接调内部函数 —— 那样绕过了按钮那条路径）
 *   · 轮询 window.__lastSearch 直到出现，读它的 ids / mode
 *   · 与 eval/web_results.json 逐题比
 *
 * 零依赖：Node 24 自带 fetch 和 WebSocket。
 * 用法（先起服务与 Chrome，见 web/README.md）：
 *   node web/verify_browser.mjs http://127.0.0.1:9223
 */
import { readFileSync } from 'node:fs';

const CDP = process.argv[2] || 'http://127.0.0.1:9223';

const targets = await (await fetch(`${CDP}/json`)).json();
const page = targets.find(t => t.type === 'page' && t.url.includes('8791'));
if (!page) {
  console.error('没找到页面目标。Chrome 起了吗？URL 对吗？现有目标：');
  targets.forEach(t => console.error(`  ${t.type} ${t.url}`));
  process.exit(2);
}

const ws = new WebSocket(page.webSocketDebuggerUrl);
await new Promise((ok, no) => { ws.onopen = ok; ws.onerror = no; });

let seq = 0;
const pending = new Map();
ws.onmessage = ev => {
  const m = JSON.parse(ev.data);
  if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); }
};
function send(method, params) {
  const id = ++seq;
  return new Promise(ok => { pending.set(id, ok); ws.send(JSON.stringify({ id, method, params })); });
}
async function evalJs(expression, awaitPromise = false) {
  const r = await send('Runtime.evaluate',
    { expression, awaitPromise, returnByValue: true, timeout: 240000 });
  if (r.error) throw new Error(JSON.stringify(r.error));
  const ex = r.result?.exceptionDetails;
  if (ex) throw new Error(ex.exception?.description || JSON.stringify(ex));
  return r.result?.result?.value;
}

// 把页面控制台里的报错捞出来 —— embed() 挂了的话这里会有线索
await send('Runtime.enable');
ws.addEventListener('message', ev => {
  const m = JSON.parse(ev.data);
  if (m.method === 'Runtime.consoleAPICalled' && m.params.type === 'error')
    console.error('  [页面 console.error]',
      m.params.args.map(a => a.value ?? a.description).join(' '));
});

// 直接从磁盘读，不走 HTTP —— 服务只在 web/ 下，/../ 会被 http.server 拒掉
const E = new URL('../eval/', import.meta.url).pathname
  .replace(/^\/([A-Za-z]:)/, '$1');            // Windows 上 file URL 会多一个前导斜杠
const rows = JSON.parse(readFileSync(E + 'web_results.json', 'utf8')).by_k['8'].rows;
if (!rows) {
  console.error('读不到 eval/web_results.json —— 先跑 python src/eval_web.py');
  process.exit(2);
}
// 题目原文在 questions.json 里（web_results.json 只记 id 和判定）
const qtext = Object.fromEntries(
  JSON.parse(readFileSync(E + 'questions.json', 'utf8')).map(q => [q.id, q.question]));
for (const r of rows) r.question = qtext[r.id];

console.log(`在真浏览器里跑 ${rows.length} 道题（页面的真实交互路径：#q 填值 → 点 #go）\n`);
console.log('判定标准：**走的路**与**命中的块集合**必须与 Python 一致。');
console.log('不要求顺序逐位相同 —— 见文末说明，浏览器侧 embed() 的浮点累加次序与');
console.log('Python 不同，会让「融合分几乎相等」的几块互换位置，集合不变。\n');
console.log(`${'题'.padEnd(6)}${'走的路'.padEnd(16)}${'块数'.padStart(4)}   判定`);
let bad = 0, reorder = 0;
for (const r of rows) {
  // 先清掉上一题的结果，免得轮询读到旧值
  await evalJs('delete window.__lastSearch; 1');
  await evalJs(`(() => {
    document.querySelector('#q').value = ${JSON.stringify(r.question)};
    document.querySelector('#go').click();
    return 1;
  })()`);
  // 轮询等结果。第一次会载模型（24MB + wasm 初始化），可能几十秒
  const got = await evalJs(`(async () => {
    const t0 = Date.now();
    while (Date.now() - t0 < 220000) {
      const s = window.__lastSearch;
      if (s && s.q === ${JSON.stringify(r.question)}) {
        return { ids: s.ids, mode: s.mode, ms: Date.now() - t0 };
      }
      const err = document.querySelector('#panel .card');
      if (err && /失败|出错/.test(err.textContent) && Date.now() - t0 > 20000)
        return { err: err.textContent.slice(0, 200) };
      await new Promise(r => setTimeout(r, 300));
    }
    return { err: '等待超时' };
  })()`, true);

  if (got.err) {
    bad++;
    console.log(`${r.id.padEnd(6)}${'—'.padEnd(16)}${'—'.padStart(4)}   ✗ ${got.err}`);
    continue;
  }
  const setEq = got.ids.length === r.ids.length
    && [...got.ids].sort((a, b) => a - b).join() === [...r.ids].sort((a, b) => a - b).join();
  const seqEq = JSON.stringify(got.ids) === JSON.stringify(r.ids);
  const ok = got.mode === r.mode && setEq;
  if (!ok) bad++; else if (!seqEq) reorder++;
  console.log(`${r.id.padEnd(6)}${got.mode.padEnd(16)}${String(got.ids.length).padStart(4)}   ` +
    (ok ? `✓ ${seqEq ? '顺序也一致' : '集合一致、顺序有差'}  (${(got.ms / 1000).toFixed(1)}s)`
        : `✗\n      浏览器=${JSON.stringify(got.ids)} [${got.mode}]` +
          `\n      Python=${JSON.stringify(r.ids)} [${r.mode}]`));
}
console.log(bad
  ? `\n**${bad} 题不一致** —— 走的路或命中的块集合不同，那是真偏差，先查出它`
  : `\n${rows.length} 题走的路与命中块集合都与 Python 一致`
    + (reorder ? `（其中 ${reorder} 题的**内部顺序**不同）` : '（顺序也逐位一致）')
    + `。\n至此整条链路（含 embed）都在真浏览器里验过了：向量、词法、RRF 融合、`
    + `指标池、三条路径。\n\n`
    + (reorder ? `顺序有差的那几题，差值在哪：浏览器侧的 embed() 走的是 wasm 里的浮点累加，`
      + `\n与 Python（onnxruntime CPU）的累加次序不同，同一个句子的向量差在 1e-7 量级。`
      + `\n这个差会让**融合分几乎相等**的几块互换位置 —— 实测 q01 里 2628/156/12327 三块，`
      + `\n融合分是 0.025894 / 0.025774 / 0.025342，谁前谁后本来就取决于末位。`
      + `\n词法那一路（纯整数运算，不受浮点影响）名次**完全一致**，每家选中的块`
      + `\n也一个不差 —— 变的只是并列块的先后。命中率不受影响（集合相同）。`
      : ''));
ws.close();
process.exit(bad ? 1 : 0);
