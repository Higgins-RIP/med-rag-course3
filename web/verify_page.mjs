/* 验课件要的四件事，并留下截图当证据：
 *   ① 搜索能返回相关文本      ② 命中的块在地图上圈出来
 *   ③ 点开能看到整块原文（表格渲染成真表格）   ④ 问题点落到散点图上
 *
 * 全部走页面真实交互（填 #q → 点 #go → 点卡片 / 点画布），不调内部函数。
 * 画布那一项靠**找金色像素**定位：命中的圈和问题菱形都是 #ffd166，
 * 于是「点地图上的一个点」这件事可以被真正模拟出来，而不是假装点了一下。
 *
 * 用法：node web/verify_page.mjs [CDP地址]
 */
import { readFileSync, mkdirSync, writeFileSync } from 'node:fs';

const CDP = process.argv[2] || 'http://127.0.0.1:9223';
const OUT = new URL('../docs/shots/', import.meta.url).pathname
  .replace(/^\/([A-Za-z]:)/, '$1');

const targets = await (await fetch(`${CDP}/json`)).json();
const page = targets.find(t => t.type === 'page' && t.url.includes('8791'));
if (!page) { console.error('没找到页面'); process.exit(2); }
const ws = new WebSocket(page.webSocketDebuggerUrl);
await new Promise((ok, no) => { ws.onopen = ok; ws.onerror = no; });
let seq = 0; const pending = new Map();
ws.onmessage = ev => {
  const m = JSON.parse(ev.data);
  if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); }
};
function send(method, params = {}) {
  const id = ++seq;
  return new Promise(ok => { pending.set(id, ok); ws.send(JSON.stringify({ id, method, params })); });
}
async function evalJs(expression, awaitPromise = true) {
  const r = await send('Runtime.evaluate',
    { expression, awaitPromise, returnByValue: true, timeout: 240000 });
  const ex = r.result?.exceptionDetails;
  if (ex) throw new Error(ex.exception?.description || JSON.stringify(ex));
  return r.result?.result?.value;
}
async function shot(name) {
  const r = await send('Page.captureScreenshot', { format: 'png', captureBeyondViewport: true });
  mkdirSync(OUT, { recursive: true });
  writeFileSync(OUT + name, Buffer.from(r.result.data, 'base64'));
  console.log(`    截图 → docs/shots/${name}`);
}

await send('Page.enable');
// 把页面里的异常捞出来。不捞的话「点击没反应」只能靠猜 ——
// 真实情况往往就是模块里某一行抛了，而页面只是静静地什么都不做。
await send('Runtime.enable');
ws.addEventListener('message', ev => {
  const m = JSON.parse(ev.data);
  if (m.method === 'Runtime.exceptionThrown')
    console.error('  [页面异常] ' + JSON.stringify(m.params.exceptionDetails)
      .replace(/\\n/g, ' ').slice(0, 500));
  if (m.method === 'Runtime.consoleAPICalled' && m.params.type === 'error')
    console.error('  [页面 console.error] ' +
      m.params.args.map(a => a.value ?? a.description).join(' ').slice(0, 400));
});
// 用真实窗口尺寸截图。默认视口只有 800×600，地图会被压成一条、图例被裁掉 ——
// 那是截图设置的问题，不是页面的问题，但放到交付文档里会被误读成页面有毛病。
await send('Emulation.setDeviceMetricsOverride',
  { width: 1440, height: 900, deviceScaleFactor: 1, mobile: false });

// **必须强制重载**：不然浏览器会拿缓存里的 app.js/retrieve.js，
// 改了代码却还在验上一版 —— 这种「验了个寂寞」最难发现，因为一切照常通过。
await send('Page.reload', { ignoreCache: true });
// 等**模块真的跑起来**再点。踩过一次坑：#stat 的静态占位文字就是「载入中…」，
// 拿「非空」当就绪信号会立刻通过，于是点击发生在模块加载之前 —— 事件没有监听者，
// 就这么被丢掉了，然后干等 220 秒超时。所以要看 boot() 真正写进去的内容。
await evalJs(`(async () => {
  const t0 = Date.now();
  while (Date.now() - t0 < 90000) {
    const st = document.querySelector('#stat')?.textContent || '';
    if (st && !st.includes('载入中') && document.querySelector('#lg').children.length > 0)
      return st;
    await new Promise(r => setTimeout(r, 200));
  }
  throw new Error('页面 boot() 迟迟没完成');
})()`);
console.log('（已强制重载页面，确保验的是当前这份代码）');

const pass = [], fail = [];
const check = (ok, msg) => { (ok ? pass : fail).push(msg); console.log(`  ${ok ? '✓' : '✗'} ${msg}`); };

// —— ① 搜索返回相关文本，② 命中块在图上圈出来，④ 问题点落图 ————————————
const q = '2025年年报中，营业收入最高的三家医药公司分别是哪三家？各自的营业收入是多少？';
console.log(`\n① 搜索 + ② 命中圈出 + ④ 问题落图\n问题：${q}`);
await evalJs('document.querySelector("#reset").click(); delete window.__lastSearch; 1');
await evalJs(`document.querySelector('#q').value = ${JSON.stringify(q)};
            document.querySelector('#go').click(); 1`);
const res = await evalJs(`(async () => {
  const t0 = Date.now();
  while (Date.now() - t0 < 220000) {
    if (window.__lastSearch && window.__lastSearch.q === ${JSON.stringify(q)}) break;
    await new Promise(r => setTimeout(r, 300));
  }
  const s = window.__lastSearch;
  if (!s || s.q !== ${JSON.stringify(q)}) {
    // 卡住了：把现场带回去 —— 面板上写了什么、按钮是不是还按着、
    // 以及是不是模型压根没载起来（那种情况下 doSearch 会直接 return）
    return { stuck: { sec: Math.round((Date.now() - t0) / 1000),
      panel: document.querySelector('#panel').textContent.replace(/\\s+/g, ' ').slice(0, 300),
      goDisabled: document.querySelector('#go').disabled,
      hasStat: !!document.querySelector('#stat').textContent.trim() } };
  }
  const cards = [...document.querySelectorAll('#panel .card.click')];
  const snips = cards.map(c => c.querySelector('.snip')?.textContent ?? '');
  // 画布上找金色像素 = 命中的圈 + 问题菱形（都在 #ffd166 附近）
  const cv = document.querySelector('#cv');
  const g = cv.getContext('2d');
  const d = g.getImageData(0, 0, cv.width, cv.height).data;
  let gold = 0;
  for (let i = 0; i < d.length; i += 4)
    if (d[i] > 235 && d[i+1] > 190 && d[i+1] < 225 && d[i+2] < 140) gold++;
  return {
    mode: s?.mode, n: s?.ids.length,
    cards: cards.length,
    loaded: snips.filter(t => t && t !== '读取中…').length,
    empty: snips.filter(t => !t).length,
    snipSample: snips[0]?.slice(0, 90),
    gold,
    mapPoints: document.querySelector('#cv').width,
    hint: document.querySelector('#hint').textContent,
  };
})()`);
if (res.stuck) {
  console.error(`  ！检索卡住了，等了 ${res.stuck.sec}s。现场：`);
  console.error(`    面板：${res.stuck.panel}`);
  console.error(`    提问按钮 disabled=${res.stuck.goDisabled}  页面已初始化=${res.stuck.hasStat}`);
  ws.close();
  process.exit(3);
}
console.log(`  走的路=${res.mode}  命中 ${res.n} 块  结果卡片 ${res.cards} 张`);
check(res.cards === res.n, `结果列表与命中块一一对应（${res.cards} 张卡片）`);
check(res.loaded === res.cards, `每张卡片都取到了正文片段（${res.loaded}/${res.cards}）`);
check(res.gold > 500, `地图上画出了金色标记（命中圈 + 问题菱形，共 ${res.gold} 个金像素）`);
console.log(`    首条片段：${res.snipSample}…`);
await shot('public-1-search.png');

// —— ③ 点开看整块原文，表格必须是真表格 ————————————————————————
console.log('\n③ 点开看整块原文（表格要渲染成真 <table>）');
const tableCard = await evalJs(`(() => {
  const c = [...document.querySelectorAll('#panel .card.click')]
    .find(c => c.querySelector('.badge.tb'));
  return c ? c.dataset.i : null;
})()`);
check(!!tableCard, `结果里有一张「表格」块的卡片（块 ${tableCard}）`);
if (tableCard) {
  await evalJs(`document.querySelector('#panel .card.click[data-i="${tableCard}"]').click(); 1`);
  const t = await evalJs(`(async () => {
    const t0 = Date.now();
    while (Date.now() - t0 < 20000 && !document.querySelector('#panel table.md')) {
      if (/读取失败/.test(document.querySelector('#panel').textContent)) break;
      await new Promise(r => setTimeout(r, 200));
    }
    const tb = document.querySelector('#panel table.md');
    return {
      isTable: !!tb,
      rows: tb ? tb.querySelectorAll('tr').length : 0,
      cols: tb ? tb.querySelector('tr').querySelectorAll('th,td').length : 0,
      heading: document.querySelector('#panel .panel-h')?.textContent,
      noMarkdown: !/\\|\\s*-{3}/.test(document.querySelector('#panel')?.textContent || ''),
      text: (tb || document.querySelector('#panel .full'))?.textContent.slice(0, 100),
    };
  })()`);
  check(t.isTable, `原文渲染成了真正的 <table>（${t.rows} 行 × ${t.cols} 列）`);
  check(!/\|/.test(t.text || ''), '表格单元里没有残留的 markdown 竖线');
  check(/完整原文/.test(t.heading || ''), `面板标题切到了「${t.heading}」`);
  console.log(`    表格首行：${t.text}…`);
  await shot('public-2-fulltext.png');
}

// —— 点地图上的任意一点，也要能读出那一块原文（课件 slide 22）————————
console.log('\n（补充）点地图上的一个点，读出那一块原文');
const clickRes = await evalJs(`(async () => {
  const cv = document.querySelector('#cv');
  const rc = cv.getBoundingClientRect();
  const g = cv.getContext('2d');
  const d = g.getImageData(0, 0, cv.width, cv.height).data;
  const dpr = devicePixelRatio || 1;
  // 金色像素的客户端坐标（canvas 内部像素 → CSS 像素要除以 dpr）
  const pts = [];
  for (let y = 0; y < cv.height; y += 2)
    for (let x = 0; x < cv.width; x += 2) {
      const i = (y * cv.width + x) * 4;
      if (d[i] > 235 && d[i+1] > 190 && d[i+1] < 225 && d[i+2] < 140)
        pts.push([x / dpr, y / dpr]);
    }
  // 从采样到的金色像素里挑几个点点看，直到面板切到「完整原文」
  for (const [px, py] of pts.filter((_, i) => i % Math.max(1, Math.floor(pts.length / 40)) === 0)) {
    cv.dispatchEvent(new MouseEvent('click',
      { clientX: rc.left + px, clientY: rc.top + py, bubbles: true }));
    await new Promise(r => setTimeout(r, 60));
    const h = document.querySelector('#panel .panel-h')?.textContent || '';
    if (/完整原文/.test(h)) {
      await new Promise(r => setTimeout(r, 400));
      return { ok: true, at: [Math.round(px), Math.round(py)],
               body: document.querySelector('#panel').textContent.slice(0, 120) };
    }
  }
  return { ok: false, tried: pts.length };
})()`);
check(clickRes.ok, clickRes.ok
  ? `点中地图上一点（画布内 ${clickRes.at}）后读出了那一块原文`
  : `点击地图没能读出原文（试了 ${clickRes.tried} 个金像素位置）`);
if (clickRes.ok) console.log(`    读到：${clickRes.body?.replace(/\s+/g, ' ')}…`);
await shot('public-3-mapclick.png');

console.log(`\n通过 ${pass.length} 项，失败 ${fail.length} 项`);
fail.forEach(f => console.log(`  ✗ ${f}`));
ws.close();
process.exit(fail.length ? 1 : 0);
