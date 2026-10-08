/* 对账：浏览器那条链路（retrieve.js）算出来的命中块，和 Python 那条
 * （src/web_search.py，由 src/eval_web.py 跑出来写进 eval/web_results.json）是不是同一批。
 *
 * 为什么要在 Node 里跑：光靠读两遍代码「确认两边一致」不算确认。
 * retrieve.js 没有任何 DOM / fetch / transformers.js 依赖，可以直接 import；
 * 查询向量由 Python 侧导出（跑 `src/eval_web.py` 会一并写 eval/query_vectors.json），
 * 于是**只差 embed() 的实现**，其余全是真代码在跑。
 *
 * 用法：python src/eval_web.py && node web/verify_retrieve.mjs
 * 零依赖，只用 node 内置的 fs。
 */
import { readFileSync } from 'node:fs';
import { vectorScores, lexScores, makeLex, createSearcher } from './retrieve.js';

const D = new URL('./data/', import.meta.url).pathname
  .replace(/^\/([A-Za-z]:)/, '$1');            // Windows 上 file URL 会多一个前导斜杠
const E = new URL('../eval/', import.meta.url).pathname
  .replace(/^\/([A-Za-z]:)/, '$1');

const read = f => readFileSync(D + f);
const json = f => JSON.parse(readFileSync(f, 'utf8'));
const buf = f => {
  const b = read(f);
  return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength);
};

const meta = json(D + 'meta.json');
const vec = new Int8Array(buf('vec.bin'));
const scale = new Float32Array(buf('vec_scale.bin'));
const voff = new Uint32Array(buf('vec_offsets.bin'));
const lex = makeLex({
  tokens: json(D + 'lex_tokens.json'),
  offsets: new Uint32Array(buf('lex_offsets.bin')),
  postings: new Uint32Array(buf('lex_postings.bin')),
  dl: Float32Array.from(new Uint32Array(buf('lex_dl.bin'))),
  stats: json(D + 'lex_stats.json'),
});
const S = createSearcher(meta);

const rows = json(E + 'web_results.json').by_k['8'].rows;
const qvec = json(E + 'query_vectors.json');     // {题号: [512 个浮点]}
const qtext = Object.fromEntries(
  json(E + 'questions.json').map(q => [q.id, q.question]));

let bad = 0;
console.log(`索引 ${meta.n_chunks} 块 / ${meta.n_spans} 跨度 / ${meta.dim} 维\n`);
console.log(`${'题'.padEnd(6)}${'走的路'.padEnd(16)}${'块数'.padStart(4)}   与 Python 逐位一致？`);
for (const r of rows) {
  const q = qtext[r.id];
  const v = Float32Array.from(qvec[r.id]);
  const vs = vectorScores(vec, scale, voff, v, meta.dim, meta.n_chunks);
  const ls = lexScores(lex, q, meta.n_chunks);
  const got = S.search(q, vs, ls, 8);
  const same = got.mode === r.mode && JSON.stringify(got.ids) === JSON.stringify(r.ids);
  if (!same) bad++;
  console.log(`${r.id.padEnd(6)}${got.mode.padEnd(16)}${String(got.ids.length).padStart(4)}   ` +
    (same ? '✓' : `✗\n      JS=${JSON.stringify(got.ids)} [${got.mode}]` +
                 `\n      PY=${JSON.stringify(r.ids)} [${r.mode}]`));
}
console.log(bad
  ? `\n**${bad} 题不一致** —— 两边链路有偏差，先查出它再谈准确率`
  : `\n${rows.length} 题逐位一致：浏览器侧跑的就是 Python 侧那条链路。` +
    `\n（唯一没在这里验的是 embed()，它得靠浏览器里真跑一次 —— 见 web/README.md 的「怎么验证」）`);
process.exit(bad ? 1 : 0);
