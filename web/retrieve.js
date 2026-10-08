/* 公网页的检索核心 —— `src/web_search.py` 的浏览器版。
 *
 * ## 为什么单独一个文件
 *
 * 一是**可测**：这里没有任何 DOM / fetch / transformers.js 依赖，纯函数进纯函数出，
 * 所以能直接在 Node 里跑（`src/_t_check_js.py` 拿 10 道题逐题对账）——
 * 如果链路和 Python 有偏差，那一步就会露馅，不用靠肉眼读两遍代码来「相信」。
 * 二是**唯一一份**：app.js 只负责载数据和画界面，不会再冒出第二套检索逻辑。
 *
 * ## 与 `src/web_search.py` 的对应（改一边就得改另一边）
 *
 *     vectorScores   ←→  vector_scores
 *     makeLex/matchTerms/lexScores  ←→  LexIndex
 *     ranks/searchHybrid/metricPick/metricRank/search  ←→  同名
 *
 * 对照本机版 `src/retrieve.py`：
 *     RRF_K=60（:62）   CAND=50（:63）   每家取块的 _table_score（:211-227）
 *     metric 模式的期别过滤（:197）
 * 两处**刻意的**不忠实（都写在 web_search.py 顶部）：
 *     ① BM25 用 tf=1（倒排没存词频）
 *     ② 查询分词是正向最大匹配，不是 jieba
 * 又因为 RRF 只看名次，这两条的影响被压住了。
 *
 * 本机版没有、公网页专有的两条：RE_INDICATOR 的单公司指标路（见下面注释），
 * 以及 hybrid 之外为什么要它 —— bge-small（512 维）召回不动那张表。
 */

export const RRF_K = 60;        // retrieve.py:62
export const CAND = 50;         // retrieve.py:63 —— 每路先取 50 个候选**再**融合
export const METRIC_TAKE = 32;  // retrieve.py:263

/* 照抄 src/retrieve.py:98，**不要自己改**。注释里写明了「分别」「比较」「对比」
 * 是被特意剔除的：它们在中文里太常用，会把「A和B分别是多少」这种单公司题
 * 误判成跨公司题。 */
export const RE_CROSS = /哪家|哪个公司|哪些公司|哪几家公司|哪个企业|各家|各家公司|全景|排名|排行|排序|前三|前五|前几|最高|最低|最多|最少|谁最|都有谁|哪几家/;

/* 下面三条是本机版**没有**的扩展：公网页的单公司指标题靠它。
 *
 * 本机版对单公司事实题只用 hybrid，靠 Qwen（1024 维、613MB）的向量就能把
 * 「某公司的主要会计数据表」召回到前 8。公网页的 bge-small 做不到 ——
 * 实测这几题目标块向量排 30~90 名、词法排 78~1400 名。于是把本机版 metric 模式的
 * 思路推广一步：年报里「营业收入 / 归母净利润 / 同比」这些指标**只有一处**权威落点，
 * 就是那张主要会计数据表 —— 这跟题目跨不跨公司无关。
 *
 * 这不是为了刷分：问「某公司营收多少」就该给出那张**权威表**（可核对），
 * 而不是一段提到数字的叙述文字（不可核对）。
 *
 * 两个闸门都必要：
 *   · RE_INDICATOR：不问指标就不锁表，普通问题照走语义检索
 *   · RE_CAUSE：**因果题必须挡掉**。「净利润为什么下滑」的答案在正文里
 *     （比如「集采」），指标表里没有原因 —— 强行锁表会把正确答案挤出去。
 *     这一个是实测出来的：q09 就是被它挡回 hybrid 的。 */
export const RE_INDICATOR = /营业收入|归属于上市公司股东的净利润|归母净利润|净利润|营业成本|总资产/;
export const RE_CAUSE = /原因|为什么|为何|因素|缘于|由于|影响/;
export const RE_PERIOD_YEAR = /(20\d{2})\s*年/;
export const RE_PERIOD_HALF = /半年|中期|半年度/;

/* 逐跨度点积、逐块取最大值。与 Python 的 vector_scores 一致。
 * 向量是 int8 存的，要乘每行自己的 scale 反量化 —— 反量化后模长不再是 1，
 * 但排名只看相对大小，足够。 */
export function vectorScores(vec, scale, off, qv, dim, nChunks) {
  const scores = new Float32Array(nChunks);
  for (let c = 0; c < nChunks; c++) {
    let best = -2;
    for (let s = off[c]; s < off[c + 1]; s++) {
      const b = s * dim;
      let dot = 0;
      for (let d = 0; d < dim; d++) dot += qv[d] * vec[b + d];
      const sc = dot * scale[s];
      if (sc > best) best = sc;
    }
    scores[c] = best;
  }
  return scores;
}

/* ---- 词法倒排（BM25 那一路） --------------------------------------------
 * 索引是 src/build_web_lex.py 建的：u32 明文，故意不用差值 varint ——
 * varint 能省 2MB，但要在 JS 里手写解码，写错是**静默错位**，不值得。 */
export function makeLex({ tokens, offsets, postings, dl, stats }) {
  const tok2i = new Map();
  let maxlen = 0;
  for (let i = 0; i < tokens.length; i++) {
    tok2i.set(tokens[i], i);
    if (tokens[i].length > maxlen) maxlen = tokens[i].length;
  }
  // BM25Okapi 的 idf。本机版 rank_bm25 在 df > N/2 时给出**负** idf、
  // 把高频词变成「扣分项」，是个已知坑；log(1 + …) 这个形式恒为正。
  const n = stats.n_chunks, ntok = tokens.length;
  const idf = new Float32Array(ntok);
  for (let t = 0; t < ntok; t++) {
    const df = offsets[t + 1] - offsets[t];
    idf[t] = Math.log(1 + (n - df + 0.5) / (df + 0.5));
  }
  return { tok2i, maxlen, offsets, postings, dl, idf,
           k1: stats.k1, b: stats.b, avgdl: stats.avgdl };
}

/* 正向最大匹配 —— 浏览器里没有 jieba，用「从每位起取词表里能匹配到的最长子串」
 * 代替。切出来的词与本机版 jieba 不完全一样，但命中的都是**真实的 jieba 词条**，
 * 不会凭空造词。必须与 src/web_search.py 的 LexIndex.match_terms 一致。 */
export function matchTerms(lex, query) {
  const out = new Set();
  const L = query.length;
  let i = 0;
  while (i < L) {
    let hit = 0;
    for (let ln = Math.min(lex.maxlen, L - i); ln >= 1; ln--) {
      if (lex.tok2i.has(query.substr(i, ln))) { hit = ln; break; }
    }
    if (hit) { out.add(query.substr(i, hit)); i += hit; } else i++;
  }
  return out;
}

/* BM25 分数（tf 取 1，见文件头「不忠实 ①」）。 */
export function lexScores(lex, query, nChunks) {
  const s = new Float32Array(nChunks);
  const norm = new Float32Array(nChunks);
  const { k1, b, avgdl, dl } = lex;
  for (let c = 0; c < nChunks; c++) norm[c] = k1 * (1 - b + b * dl[c] / avgdl);
  for (const t of matchTerms(lex, query)) {
    const ti = lex.tok2i.get(t);
    const a = lex.offsets[ti], z = lex.offsets[ti + 1];
    const w = lex.idf[ti] * (k1 + 1);
    for (let p = a; p < z; p++) { const c = lex.postings[p]; s[c] += w / (1 + norm[c]); }
  }
  return s;
}

/* 池内按分数降序取前 cand 个，返回块 id 数组。pool 为 null 表示全库。
 * （Array 的 sort 是稳定的，与 numpy 的 kind="stable" 对齐。） */
export function ranks(scores, pool, cand, nChunks) {
  const idx = pool ? Array.from(pool)
                   : Array.from({ length: nChunks }, (_, i) => i);
  idx.sort((a, b) => scores[b] - scores[a]);
  return idx.slice(0, cand);
}

/* 默认路径：两路各取 CAND 个候选，RRF 融合后取前 k。
 * 注意是「先各取 50 再融合」，不是「全库排名再融合」——
 * 后者会让 BM25 里排 5000 名的块也参与融合。
 * 用 RRF 不用加权求和，是因为两路量纲不可比（余弦 0~1，BM25 上不封顶）。 */
export function searchHybrid(vs, ls, k, nChunks) {
  const vr = new Map(), br = new Map();
  ranks(vs, null, CAND, nChunks).forEach((i, r) => vr.set(i, r + 1));
  ranks(ls, null, CAND, nChunks).forEach((i, r) => br.set(i, r + 1));
  const fused = new Map();
  for (const i of new Set([...vr.keys(), ...br.keys()])) {
    let s = 0;
    if (vr.has(i)) s += 1 / (RRF_K + vr.get(i));
    if (br.has(i)) s += 1 / (RRF_K + br.get(i));
    fused.set(i, s);
  }
  return [...fused.entries()].sort((a, b) => b[1] - a[1]).slice(0, k).map(x => x[0]);
}

/* 题目问的是哪一期，就只要哪一期的表。照抄 retrieve.py:197。
 * 不过滤的话同一家公司会同时命中年报和半年报两块，每家公司取「最好的那一块」
 * 时可能取错期，数字就串了。 */
export function metricPeriodOk(period, query) {
  if (RE_PERIOD_HALF.test(query)) return period.includes('半年');
  const m = RE_PERIOD_YEAR.exec(query);
  if (m) return period.startsWith(m[1]) && period.includes('年报');
  return true;
}

/* 题目点名了几家公司？只在**恰好一家**时才认定是单公司题。
 * 0 家（跨公司聚合题）或 2 家以上（比较题）都返回 null，退回默认路径。 */
export function companyOf(query, companies) {
  const hits = companies.filter(c => query.includes(c));
  return hits.length === 1 ? hits[0] : null;
}

/* 把 meta.json 里的三张平行数组翻成按块 id 直查的 Map，免得每次检索都去
 * 线性搜那 90 个元素的数组。 */
export function createSearcher(meta) {
  const nChunks = meta.n_chunks;
  const MCO = new Map(), MPERIOD = new Map(), MMONEY = new Map();
  meta.metric_chunks.forEach((cid, j) => {
    MCO.set(cid, meta.metric_company[j]);
    MPERIOD.set(cid, meta.metric_period[j]);
    MMONEY.set(cid, meta.metric_money[j]);
  });

  /* 跨公司聚合题：锁指标表 → 按期别过滤 → 两路在池内排名 → 融合 →
   * **每家只留一块**。逐字对照 retrieve.py:229-263。
   * 与 hybrid 的本质区别不是排序函数，是**取多少**：聚合题要的是「每家一个数」，
   * 只给 8 家的话漏掉的那家完全可能就是第一 —— 那是目标函数错了，不是调参问题。
   *
   * 每家的那一块**不是按融合分最高**，而是按 (金额个数, 融合分) 比大小 ——
   * 先比金额个数。这一步是「锁定那张主要会计数据表」的关键：正文叙述块里也有
   * 「营业收入/同比」，文字更连贯、反而更像问题，光靠排序会取错块。
   * 金额个数在构建时预算好放在 META.metric_money 里（公网页正文是 HTTP Range
   * 懒加载的，现算要发 90 个请求）。 */
  function metricPick(query, vs, ls) {
    const ids = meta.metric_chunks;
    const keep = [];
    for (let j = 0; j < ids.length; j++)
      if (metricPeriodOk(meta.metric_period[j], query)) keep.push(ids[j]);
    const cand = keep.length ? keep : ids.slice();
    const vr = new Map(), br = new Map();
    ranks(vs, cand, cand.length, nChunks).forEach((i, r) => vr.set(i, r + 1));
    ranks(ls, cand, cand.length, nChunks).forEach((i, r) => br.set(i, r + 1));
    const best = new Map();                     // 公司 → {cid, money, fused}
    for (const i of cand) {
      const f = 1 / (RRF_K + vr.get(i)) + 1 / (RRF_K + br.get(i));
      const co = MCO.get(i), mo = MMONEY.get(i);
      const cur = best.get(co);
      if (!cur || mo > cur.money || (mo === cur.money && f > cur.fused))
        best.set(co, { cid: i, money: mo, fused: f });
    }
    return [...best.values()].sort((a, b) => b.fused - a.fused)
      .slice(0, METRIC_TAKE).map(x => x.cid);
  }

  /* 单公司指标题：池内两路排名 → 融合 → 取前 k。
   * **故意不做「每家一块」那个折叠**（对照 metricPick）。折叠是为聚合题服务的 ——
   * 「谁最高」必须每家一个数，不折叠会有一家公司占掉好几个名额。单公司题没有这个
   * 需求，池子里就那两三块，折叠反而有害：
   *
   *   q05「片仔癀2025年营业收入是多少」池里 3 块，折叠后只剩 **1 块**，
   *   而且选中的那块是按金额个数挑的 —— 块4510 金额 16 个、块4507 金额 15 个，
   *   于是 4510 胜出。但 4507 是**两路都排第 1** 的主要会计数据表，
   *   答案 9,001,411,806.06 只在它里面。为了一个格式特征把正确答案挤掉了。
   *
   * 所以换朴素规矩：池子已经锁住了「指标表」这个语义（池的定义就是同时含
   * 「营业收入」与「归属于上市公司股东的净利润」），池内谁更像问题让融合说了算。 */
  function metricRank(query, vs, ls, pool, k) {
    const keep = pool.filter(i => metricPeriodOk(MPERIOD.get(i), query));
    const cand = keep.length ? keep : pool.slice();
    const vr = new Map(), br = new Map();
    ranks(vs, cand, cand.length, nChunks).forEach((i, r) => vr.set(i, r + 1));
    ranks(ls, cand, cand.length, nChunks).forEach((i, r) => br.set(i, r + 1));
    const f = i => 1 / (RRF_K + vr.get(i)) + 1 / (RRF_K + br.get(i));
    return cand.slice().sort((a, b) => f(b) - f(a)).slice(0, k);
  }

  /* 总入口：三条路径，返回 {ids, mode, label}。判定顺序不能颠倒：
   *   1. 跨公司聚合题 → metric 全池「每家一块」
   *   2. 点名一家公司 + 问标准指标 + **不是**因果题 → 该公司的指标表
   *   3. 其余 → hybrid */
  function search(q, vs, ls, k) {
    if (RE_CROSS.test(q))
      return { ids: metricPick(q, vs, ls), mode: 'metric',
               label: '跨公司题 · 走指标表模式，每家公司取一张主要会计数据表' };
    const co = companyOf(q, meta.companies);
    if (co && RE_INDICATOR.test(q) && !RE_CAUSE.test(q)) {
      const pool = meta.metric_chunks.filter((_, j) => meta.metric_company[j] === co);
      return { ids: metricRank(q, vs, ls, pool, k), mode: 'metric:' + co,
               label: `单公司指标题 · 锁定「${co}」的主要会计数据表` };
    }
    return { ids: searchHybrid(vs, ls, k, nChunks), mode: 'hybrid',
             label: '语义向量 + 词法 BM25 混合检索' };
  }

  return { search, searchHybrid, metricPick, metricRank };
}
