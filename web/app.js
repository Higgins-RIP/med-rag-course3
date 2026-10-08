/* 医药生物年报知识库 · 公网演示版
 *
 * 纯静态：没有服务端、没有无服务器函数、没有任何密钥。
 * 检索全在这个文件里跑：把问题编码成向量，跟 2 万多个块跨度向量算余弦，
 * 取每个块的最大值排名。
 *
 * 与本机 Flask 版的关系：同一份语料、同一份 chunks.jsonl（所以点开看到的
 * 原文逐字一致），只有嵌入模型不同 ——
 *     公网页      bge-small-zh-v1.5   512 维   512 token 上限   24MB   浏览器内跑
 *     本机 Flask  Qwen3-Embedding-0.6B 1024 维 32K 上下文     613MB  服务端跑
 * 差别的原因是 Vercel 的 Serverless 函数上限 250MB，613MB 的 Qwen 装不进去。
 * 两个索引各自独立，准确率也各自独立，README 里分开陈述。
 */

import { env, AutoTokenizer, AutoModel } from '/vendor/transformers.web.min.js';
import { vectorScores, lexScores, makeLex, createSearcher } from './retrieve.js';

const MODEL_ID = 'Xenova/bge-small-zh-v1.5';
const DIM = 512;

// ---- 环境 ---------------------------------------------------------------
// 关掉远程模型：国内网络到 huggingface.co 是不通的（实测 http=000，21 秒超时），
// 模型已经从 hf-mirror 下好放在 /models/ 里。这一行是「永不访问 HF」的硬保证。
env.allowRemoteModels = false;
env.allowLocalModels = true;
env.localModelPath = '/models/';
env.backends.onnx.wasm.wasmPaths = '/vendor/';
try { env.backends.onnx.wasm.numThreads = 1; } catch (e) { /* 不支持的版本忽略 */ }

const $ = s => document.querySelector(s);
const esc = s => (s || '').replace(/[&<>]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;' }[c]));
const fmt = n => n.toLocaleString('en-US');

const COLORS = ["#4c8dff","#37c37a","#e0a33e","#c471ed","#ff6b81","#2ec4b6",
                "#ffa552","#8d99ff","#6fcf97","#e56b9f","#57c7ff","#b1b74a",
                "#d98cff","#5ecfa4","#ff9f6b","#9aa5ff"];

// ---- 状态 ---------------------------------------------------------------
let META = null, MAP = null, PCA = null;
let VEC = null, VSCALE = null, VOFF = null;     // 懒加载
let TOK = null, MODEL = null, modelReady = false, modelFailed = false, loading = null;
let HITS = [];                                   // 当前命中的块 id
let QPT = null;                                  // 问题在图上落点
let view = { s: 1, x: 0, y: 0 };                 // 地图缩放/平移
let base = { x0: 0, x1: 1, y0: 0, y1: 1 };       // 数据范围

// ---- 工具 ---------------------------------------------------------------
function decompressGz(buf) {
  // Vercel 对 text/* 会 brotli/gzip 压缩，但 fetch 已经解好了，
  // 这里只在浏览器没自动解压时兜底（Node/老浏览器不会走到）。
  return buf;
}

async function getArrayBuffer(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url} → HTTP ${r.status}`);
  return r.arrayBuffer();
}

function progress(txt, pct) {
  const el = $('#panel');
  if (!el) return;
  let box = document.getElementById('loadbox');
  if (!box) {
    box = document.createElement('div');
    box.id = 'loadbox';
    box.className = 'card';
    el.prepend(box);
  }
  box.innerHTML = `<div class="prog">${esc(txt)}</div>
    <div class="bar-bg"><div class="bar-fg" style="width:${pct || 0}%"></div></div>`;
}
function clearProgress() {
  const box = document.getElementById('loadbox');
  if (box) box.remove();
}

// ---- 载入 ---------------------------------------------------------------
async function boot() {
  META = await (await fetch('/data/meta.json')).json();
  MAP = await (await fetch('/data/map.json')).json();
  const pcaBuf = await getArrayBuffer('/data/pca.bin');
  PCA = {
    mu: new Float32Array(pcaBuf, 0, DIM),
    comp: [new Float32Array(pcaBuf, DIM * 4, DIM),
           new Float32Array(pcaBuf, DIM * 4 * 2, DIM)],
  };
  // text_offsets 现在就取（56KB），点开原文时要靠它算 Range
  const offBuf = await getArrayBuffer('/data/text_offsets.bin');
  TXT_OFF = new Uint32Array(offBuf);

  const exp = (META.pca_explained * 100).toFixed(1);
  $('#stat').innerHTML =
    `${fmt(META.n_chunks)} 块 · ${fmt(META.n_tables)} 张表 · ` +
    `${fmt(META.n_spans)} 个跨度 · ${META.companies.length} 家公司 · ` +
    `向量 <b>${fmt(META.dim)}</b> 维 · 建于 ${META.built_at}`;
  $('#hint').textContent =
    `前两主成分解释 ${exp}% 的方差；真正的检索用 ${fmt(META.dim)} 维向量，不是这张图`;

  // 图例
  $('#lg').innerHTML = MAP.companies.map((c, i) =>
    `<div><i style="background:${COLORS[i % COLORS.length]}"></i>${esc(c)}</div>`).join('');

  SEARCH = createSearcher(META);    // 指标池的三个查表也在里面建
  computeBase();
  draw();
}

let TXT_OFF = null;

// ---- 地图 ---------------------------------------------------------------
function computeBase() {
  let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
  for (const p of MAP.points) {
    if (p[0] < x0) x0 = p[0]; if (p[0] > x1) x1 = p[0];
    if (p[1] < y0) y0 = p[1]; if (p[1] > y1) y1 = p[1];
  }
  base = { x0, x1, y0, y1 };
}

function fitScale(cv) {
  const P = 24;
  const sx = (cv.clientWidth - 2 * P) / (base.x1 - base.x0 || 1);
  const sy = (cv.clientHeight - 2 * P) / (base.y1 - base.y0 || 1);
  return { P, sx, sy };
}

function toScreen(p) {
  const cv = $('#cv');
  const { P, sx, sy } = fitScale(cv);
  const cx = cv.clientWidth / 2, cy = cv.clientHeight / 2;
  const dx = (p[0] - (base.x0 + base.x1) / 2) * sx * view.s;
  const dy = (p[1] - (base.y0 + base.y1) / 2) * sy * view.s;
  return [cx + dx + view.x, cy - dy + view.y];
}
function fromScreen(mx, my) {
  const cv = $('#cv');
  const { P, sx, sy } = fitScale(cv);
  const cx = cv.clientWidth / 2, cy = cv.clientHeight / 2;
  return [((mx - view.x - cx) / (sx * view.s)) + (base.x0 + base.x1) / 2,
          -(((my - view.y - cy) / (sy * view.s)) - (base.y0 + base.y1) / 2)];
}

function draw() {
  const cv = $('#cv'), dpr = devicePixelRatio || 1;
  cv.width = cv.clientWidth * dpr; cv.height = cv.clientHeight * dpr;
  const g = cv.getContext('2d');
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, cv.clientWidth, cv.clientHeight);

  const cIdxOf = {};                       // 块 id → 公司序号
  const cmap = {};
  MAP.companies.forEach((c, i) => cmap[i] = COLORS[i % COLORS.length]);

  const pts = MAP.points;
  // 先画普通点
  for (let i = 0; i < pts.length; i++) {
    const [sx, sy] = toScreen(pts[i]);
    if (sx < -20 || sy < -20 || sx > cv.clientWidth + 20 || sy > cv.clientHeight + 20) continue;
    g.fillStyle = cmap[pts[i][2]] + 'aa';
    g.beginPath();
    g.arc(sx, sy, 2.2, 0, 6.2832);
    g.fill();
  }
  // 命中的块圈出来（画在普通点之上）
  HITS.forEach((id, n) => {
    const [sx, sy] = toScreen(pts[id]);
    g.beginPath();
    g.arc(sx, sy, 8.5, 0, 6.2832);
    g.strokeStyle = '#ffd166'; g.lineWidth = 2; g.stroke();
    g.fillStyle = '#ffd166'; g.font = 'bold 11px sans-serif';
    g.fillText(String(n + 1), sx + 10, sy - 9);
  });
  // 问题落点：金色菱形（课件 slide 26 的做法）
  if (QPT) {
    const [sx, sy] = toScreen(QPT);
    g.beginPath();
    g.moveTo(sx, sy - 9); g.lineTo(sx + 9, sy); g.lineTo(sx, sy + 9); g.lineTo(sx - 9, sy);
    g.closePath();
    g.fillStyle = '#ffd166'; g.fill();
    g.strokeStyle = '#fff'; g.lineWidth = 1.5; g.stroke();
    g.fillStyle = '#ffd166'; g.font = 'bold 12px sans-serif';
    g.fillText('你的问题', sx + 13, sy + 4);
  }
  $('#mzoom').textContent = `缩放 ${view.s.toFixed(2)}×`;
}

function hitTest(mx, my) {
  const pts = MAP.points;
  let best = -1, bd = 14 * 14;
  for (let i = 0; i < pts.length; i++) {
    const [sx, sy] = toScreen(pts[i]);
    const d = (sx - mx) ** 2 + (sy - my) ** 2;
    if (d < bd) { bd = d; best = i; }
  }
  return best;
}

// ---- 懒加载模型与向量 ----------------------------------------------------
async function loadIndex() {
  if (VEC) return;
  progress('载入向量（首次约 11MB，之后浏览器缓存）…', 10);
  const [vb, sb, ob] = await Promise.all([
    getArrayBuffer('/data/vec.bin'),
    getArrayBuffer('/data/vec_scale.bin'),
    getArrayBuffer('/data/vec_offsets.bin'),
  ]);
  VEC = new Int8Array(vb);
  VSCALE = new Float32Array(sb);
  VOFF = new Uint32Array(ob);
  progress('向量就绪', 30);
}

async function loadModel() {
  if (modelReady) return true;
  if (modelFailed) return false;
  if (loading) { await loading; return modelReady; }
  loading = (async () => {
    try {
      progress('载入中文嵌入模型（首次约 24MB + 运行时 14MB，之后浏览器缓存）…', 40);
      TOK = await AutoTokenizer.from_pretrained(MODEL_ID);
      progress('模型权重载入中…', 70);
      MODEL = await AutoModel.from_pretrained(MODEL_ID, { dtype: 'int8' });
      modelReady = true;
      clearProgress();
    } catch (e) {
      modelFailed = true;
      console.error('模型载入失败', e);
      clearProgress();
      panelNote('嵌入模型载入失败，检索不可用。' +
        '地图与「点开看原文」仍然可用 —— 它们不需要模型。');
    }
  })();
  await loading;
  return modelReady;
}

/* 把一段文字编码成 512 维单位向量。
 *
 * 这里刻意**不用 pipeline 的 pooling 选项**，而是 AutoTokenizer + AutoModel
 * 手动做 CLS 池化，两个原因：
 *   1. 与 Python 侧（src/build_web.py 的 SmallEmbedder）逐位对齐 ——
 *      两边都取 last_hidden_state 的第 0 位再 L2 归一化，行为完全一样。
 *   2. 社区已知 pipeline('feature-extraction') 不把 truncation 转发给
 *      tokenizer，超长输入会直接崩。我们自己控 padding/truncation。 */
async function embed(text) {
  const enc = await TOK(text, { padding: true, truncation: true, max_length: 512 });
  const out = await MODEL(enc);
  const data = out.last_hidden_state.data;
  const v = new Float32Array(DIM);
  let norm = 0;
  for (let d = 0; d < DIM; d++) { v[d] = data[d]; norm += v[d] * v[d]; }
  norm = Math.sqrt(norm) || 1;
  for (let d = 0; d < DIM; d++) v[d] /= norm;
  return v;
}

// ---- 检索 ---------------------------------------------------------------
/* 检索逻辑全在 `retrieve.js`（`src/web_search.py` 的浏览器版，逐段对应，
 * 那个文件头写了为什么不能各写各的）。这里只负责把数据搬进来、把结果画出去。 */
let SEARCH = null, LEX = null;

async function loadLex() {
  if (LEX) return;
  progress('载入词法倒排（首次约 8MB，之后浏览器缓存）…', 20);
  const [tj, ob, pb, db, sj] = await Promise.all([
    fetch('/data/lex_tokens.json').then(r => r.text()),
    getArrayBuffer('/data/lex_offsets.bin'),
    getArrayBuffer('/data/lex_postings.bin'),
    getArrayBuffer('/data/lex_dl.bin'),
    fetch('/data/lex_stats.json').then(r => r.json()),
  ]);
  LEX = makeLex({
    tokens: JSON.parse(tj),
    offsets: new Uint32Array(ob),
    postings: new Uint32Array(pb),
    dl: Float32Array.from(new Uint32Array(db)),
    stats: sj,
  });
}

async function doSearch(q, k) {
  const ok = await loadModel();
  if (!ok) return;
  await loadIndex();      // 先向量后词法，只为让进度条读起来是顺序的
  await loadLex();
  progress('检索中…', 85);

  const qv = await embed(META.query_prefix + q);
  const vs = vectorScores(VEC, VSCALE, VOFF, qv, DIM, META.n_chunks);
  // 词法那一路用**不加指令前缀的原问题**，与本机版 retrieve.py 调 tokenize(query) 一致；
  // 指令前缀只加在向量那一路。加错了两边成绩就对不上了。
  const ls = lexScores(LEX, q, META.n_chunks);
  const { ids, mode, label } = SEARCH.search(q, vs, ls, k);

  QPT = projectQuery(qv);
  HITS = ids;
  draw();
  await showResults(q, ids, vs, ls, mode, label);
  // 调试钩子：控制台里 `__lastSearch.ids` 跟 `python src/eval_web.py` 的同一题对账
  window.__lastSearch = { q, k, mode, ids, vs, ls };
  clearProgress();
}

// 把问题向量投到地图同一平面：PCA 是仿射变换，新点可精确投影。
// （这正是选 PCA 而非 UMAP 的原因 —— UMAP 没有可用的解析变换。）
function projectQuery(qv) {
  const c = new Float32Array(DIM);
  for (let d = 0; d < DIM; d++) c[d] = qv[d] - PCA.mu[d];
  const x = c.reduce((a, v, d) => a + v * PCA.comp[0][d], 0);
  const y = c.reduce((a, v, d) => a + v * PCA.comp[1][d], 0);
  // 缩放到与语料点相同的量纲：语料点是同样方式投影出来的，量纲天然一致
  return [x, y];
}

// ---- 原文（HTTP Range 只取这一块） ---------------------------------------
async function chunkText(i) {
  const a = TXT_OFF[i], b = TXT_OFF[i + 1];
  const r = await fetch('/data/text.bin', { headers: { Range: `bytes=${a}-${b - 1}` } });
  return new TextDecoder('utf-8').decode(await r.arrayBuffer());
}

/* 表格块画成真表格。逻辑照抄本机版 src/templates/index.html 的 renderText，
 * 这样两份交付物的表格观感一致。 */
function renderText(c) {
  if (!c.type) return `<div class="full">${esc(c.text)}</div>`;
  const rows = c.text.split('\n').filter(l => l.trim() && !/^\|\s*-{3}/.test(l));
  const body = rows.map((l, i) => '<tr>' + l.split('|').slice(1, -1)
    .map(x => `<${i ? 'td' : 'th'}>${esc(x.trim())}</${i ? 'td' : 'th'}>`).join('') + '</tr>').join('');
  // 「可横向滚动」这句是必要的：年报那张主要会计数据表有 5 列、每列都是长金额，
  // 在右侧这个窄面板里一定超出宽度。不写一句，看到的就是「数字被截断了」——
  // 会让人以为页面丢数据了，其实是 overflow:auto 可滚。
  return `<div class="full scroll" data-table="1"><table class="md">${body}</table></div>
    <div class="note" id="scrollhint" style="display:none">表格比面板宽，左右拖动可看全部列。</div>`;
}

/* 正文片段：把 markdown 表格的竖线和 `---` 分隔行都去掉，只留内容。
 * 不去分隔行的话，片段里会出现一串「--- --- ---」，像噪声。 */
function snippet(text) {
  return text.split('\n')
    .filter(l => !/^\s*\|?[\s|:-]*-{3}[\s|:-]*$/.test(l))       // 分隔行
    .map(l => l.replace(/\|/g, ' ').replace(/\s+/g, ' ').trim())
    .filter(Boolean)
    .join(' ')
    .slice(0, 300);
}

function meta(i) {
  const p = MAP.points[i];
  return {
    company: MAP.companies[p[2]], page: p[3], pageEnd: p[4],
    section: MAP.sections[p[5]] || '未标注', period: MAP.periods[p[6]],
    type: p[7] ? 'B' : 'A',
  };
}

async function showFull(i) {
  const m = meta(i);
  $('#panel').innerHTML = `
    <p class="panel-h">该块完整原文</p>
    <div class="card">
      <div class="top">
        <span class="badge co">${esc(m.company)}</span>
        <span class="badge">${esc(m.period)}</span>
        <span class="badge pg">第 ${m.page}${m.pageEnd > m.page ? '–' + m.pageEnd : ''} 页</span>
        ${m.type === 'B' ? '<span class="badge tb">表格</span>' : ''}
        <span class="badge">${esc(m.section.slice(0, 30))}</span>
      </div>
      <div id="fulltext" class="empty" style="padding:16px 0">读取中…</div>
    </div>`;
  try {
    const t = await chunkText(i);
    $('#fulltext').outerHTML = renderText({ text: t, type: m.type === 'B' });
    // 表格真的溢出时才提示可滚动（窄表、单列正文就不提示，免得是废话）
    const box = $('#panel [data-table]');
    const hint = $('#scrollhint');
    if (box && hint && box.scrollWidth > box.clientWidth + 4) hint.style.display = 'block';
  } catch (e) {
    $('#fulltext').textContent = '读取失败：' + e.message;
  }
}

async function showResults(q, ids, vs, ls, mode, label) {
  let html = `<p class="panel-h">检索结果 · ${ids.length} 块 · ${esc(label)}</p>`;
  html += `<div class="card">
    <div class="top"><span class="badge gold">你的问题</span></div>
    <div style="font-size:13.5px">${esc(q)}</div>
    <div class="note">问题已按 ${DIM} 维向量投到左侧地图上（金色菱形），
      命中的块在图上圈了号，与下面卡片一一对应。
      两路分数都列出来：<b>vec</b> 是向量余弦（每块取所有跨度的最大值），
      <b>lex</b> 是词法 BM25。排名靠的是两路的 <b>RRF 融合</b>，不是其中任一个 ——
      两者的量纲不可比（余弦 0~1，BM25 上不封顶），RRF 只用名次。</div>
  </div>`;

  // 先占位，文本用 Range 逐个取
  html += ids.map((id, n) => {
    const m = meta(id);
    return `<div class="card click" data-i="${id}">
      <div class="top">
        <span class="badge co">[${n + 1}] ${esc(m.company)}</span>
        <span class="badge">${esc(m.period)}</span>
        <span class="badge pg">第 ${m.page}${m.pageEnd > m.page ? '–' + m.pageEnd : ''} 页</span>
        ${m.type === 'B' ? '<span class="badge tb">表格</span>' : ''}
        <span class="badge">${esc(m.section.slice(0, 26))}</span>
        <span class="sc">vec <b>${vs[id].toFixed(3)}</b> · lex <b>${ls[id].toFixed(2)}</b></span>
      </div>
      <div class="snip" id="snip-${id}">读取中…</div>
    </div>`;
  }).join('');
  $('#panel').innerHTML = html;

  $('#panel').querySelectorAll('.card.click').forEach(el => {
    el.onclick = () => { showFull(+el.dataset.i); };
  });

  // 文本懒取：每块一次 Range 请求，约 1KB
  for (const id of ids) {
    try {
      const t = await chunkText(id);
      const el = document.getElementById('snip-' + id);
      if (el) el.textContent = snippet(t);
    } catch (e) { /* 单块失败不影响其余 */ }
  }
}

function panelNote(msg) {
  const d = document.createElement('div');
  d.className = 'card';
  d.textContent = msg;
  $('#panel').prepend(d);
}

// ---- 交互 ---------------------------------------------------------------
$('#cv').addEventListener('click', async e => {
  const cv = $('#cv'), rc = cv.getBoundingClientRect();
  const i = hitTest(e.clientX - rc.left, e.clientY - rc.top);
  if (i >= 0) showFull(i);
});

$('#cv').addEventListener('mousemove', e => {
  const cv = $('#cv'), rc = cv.getBoundingClientRect();
  const mx = e.clientX - rc.left, my = e.clientY - rc.top;
  const i = hitTest(mx, my);
  const tip = $('#tip');
  if (i >= 0) {
    const m = meta(i);
    tip.style.display = 'block';
    tip.style.left = (e.clientX + 14) + 'px';
    tip.style.top = (e.clientY + 14) + 'px';
    tip.innerHTML = `<b>${esc(m.company)}</b> · ${esc(m.period)} · 第 ${m.page} 页
      ${m.type === 'B' ? '· 表格' : ''}<br><span style="color:#8b93a7">${esc(m.section)}</span><br>
      <span style="color:#8b93a7">点击查看原文</span>`;
  } else tip.style.display = 'none';
});
$('#cv').addEventListener('mouseleave', () => { $('#tip').style.display = 'none'; });

// 滚轮缩放（以指针为中心）
$('#cv').addEventListener('wheel', e => {
  e.preventDefault();
  const cv = $('#cv'), rc = cv.getBoundingClientRect();
  const mx = e.clientX - rc.left, my = e.clientY - rc.top;
  const k = e.deltaY < 0 ? 1.15 : 1 / 1.15;
  const before = fromScreen(mx, my);
  view.s = Math.min(60, Math.max(0.2, view.s * k));
  const after = toScreen(before);
  view.x += mx - after[0];
  view.y += my - after[1];
  draw();
}, { passive: false });

// 拖拽平移
let drag = null;
$('#cv').addEventListener('mousedown', e => {
  const rc = $('#cv').getBoundingClientRect();
  drag = { x: e.clientX - rc.left, y: e.clientY - rc.top };
});
window.addEventListener('mousemove', e => {
  if (!drag) return;
  const rc = $('#cv').getBoundingClientRect();
  const nx = e.clientX - rc.left, ny = e.clientY - rc.top;
  view.x += nx - drag.x; view.y += ny - drag.y;
  drag = { x: nx, y: ny };
  draw();
});
window.addEventListener('mouseup', () => { drag = null; });

$('#zin').onclick = () => { view.s = Math.min(60, view.s * 1.3); draw(); };
$('#zout').onclick = () => { view.s = Math.max(0.2, view.s / 1.3); draw(); };
$('#zfit').onclick = () => { view = { s: 1, x: 0, y: 0 }; draw(); };

$('#go').onclick = async () => {
  const q = $('#q').value.trim();
  if (!q) return;
  $('#go').disabled = true;
  try { await doSearch(q, +$('#k').value); }
  catch (e) { panelNote('检索出错：' + e.message); console.error(e); }
  finally { $('#go').disabled = false; }
};
$('#q').addEventListener('keydown', e => { if (e.key === 'Enter') $('#go').click(); });
$('#reset').onclick = () => {
  HITS = []; QPT = null; draw();
  $('#panel').innerHTML = `<p class="panel-h">原文 / 结果</p>
    <div class="empty">点左边地图上的任意一点，这里显示那一块的完整原文。</div>`;
};

window.addEventListener('resize', () => draw());

// ?q=...&k=... 直接出结果 —— 给无头截图用（没法点按钮）。
const QP = new URLSearchParams(location.search);
boot().then(async () => {
  if (QP.get('q')) {
    $('#q').value = QP.get('q');
    if (QP.get('k')) $('#k').value = QP.get('k');
    $('#go').disabled = true;
    await doSearch($('#q').value, +$('#k').value);
    $('#go').disabled = false;
  }
});
