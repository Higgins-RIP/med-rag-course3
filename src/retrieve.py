"""第 5 步：检索 —— 向量 + BM25 混合，用 RRF 融合。

为什么融合用 RRF（Reciprocal Rank Fusion）而不是把分数加起来：
  向量的余弦相似度在 0~1 之间，BM25 的分数是无上界的（实际能到几十）。
  两者**量纲根本不同**，直接加权求和等于让 BM25 一家说了算。
  RRF 只看「排第几」，不看「分数多少」，天然免疫量纲问题：
      score(d) = Σ_methods 1 / (K + rank_method(d))     K 取 60（原论文默认）
  代价是丢掉了分差的绝对值信息 —— 但检索排序里，名次比分数稳得多。

模式：
  hybrid  两路都要，RRF 融合（默认）
  vector  只用向量   ┐ 留着是为了复现课件的「实验一」：
  bm25    只用 BM25  ┘ 对比单路和混合，看混合到底有没有用
  spread  「全景模式」——跨公司问题专用，见下
  metric  「指标表模式」——聚合题的正解。先锁「哪一节」再锁「哪几家」，见下方说明

三种跨公司模式是一条**逐步逼近根因**的链：
  hybrid  → 覆盖不全（目标函数错）
  spread  → 覆盖全了，但给的是随机页面（"哪一节"没锁）
  metric  → 先锁指标表这一节，再每家取一块（把两个问题一起解决）

---------------------------- 为什么还需要 spread ----------------------------
评测时撞上一个检索**原理上**解决不了的问题。题目是「2025 年归母净利润同比
下滑最多的是哪家公司」，BM25 和向量给回来的 top-8 是：

    圣湘生物、君实生物、健康元、华海药业、昭衍新药 …… 各一块

看着挺全，其实**根本不够**：这是要排名，而排名要求 16 家一个不少。
top-k 相似检索按定义只回答「哪些块最像这个问题」，
它**没有任何机制保证覆盖所有公司** —— 恰好漏掉的那家，可能正是答案。
加关键词、换模型都不解决，这是目标函数不对，不是调参问题。

spread 的做法：不按「块与问题的相似度」排序，改成**按公司轮转发牌**。
先把候选池放大（200 条），按公司分组，然后每一轮从每家公司取一条
（公司之间按各自最好名次排）。这样只要候选池里有这家公司的块，
它就能进结果，k=8 也不会被一家公司刷屏。
答聚合题时，材料才真的齐。

代价：不再按相似度排序，模型看到的材料里有相关的也有不相关的，
需要它自己筛。所以 spread 只在**跨公司问题**上用，单公司事实题还是
用 hybrid —— 那类问题 top-k 恰好是对的。
"""
from __future__ import annotations

import json
import pickle
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from settings import EMBED_MODEL, INDEX_DIR, TOP_K, fix_stdout  # noqa: E402
from build_index import tokenize  # noqa: E402

fix_stdout()

CHUNKS = INDEX_DIR / "chunks.jsonl"
EMB_NPY = INDEX_DIR / "embeddings.npy"
BM25_PKL = INDEX_DIR / "bm25.pkl"

RRF_K = 60
CAND = 50          # 每路先取这么多候选，再融合
SPREAD_CAND = 200  # 全景模式的候选池：要覆盖 16 家公司，池子得够大

# 聚合题真正对症的口径：**先把「哪一节」锁死，再谈「取哪几家」**。
#
# spread 只解决了「覆盖哪些公司」，没解决「覆盖哪一节」——
# 它给回的 8 块确实来自 8 家公司，但都是随机页面，不是那张「主要会计数据」表。
# 实测：3 道跨公司题的期望数字，spread 一块都没召回。
#
# 年报里这些指标的落点是**确定**的：一张同时含「营业收入」和
# 「归属于上市公司股东的净利润」的表（主要会计数据 / 分季度数据）。
# 全量 14109 块里这样的块只有 90 个，且**16 家公司一家不缺**，
# 每道题要的那个数字在其中恰好各占一块。所以正确做法是：
#   先把候选集限到这 90 块 → 按期别过滤 → 每家公司取一块 → 全部返回。
#
# 关键的一点：**聚合题的材料量不该由 top-k 决定，应由题目要求覆盖的实体数决定。**
# 问「营收最高的三家」，就必须把 16 家全摆出来 —— 少任何一家都可能恰好少掉前三。
RE_METRIC_ROW = re.compile(r"营业收入")
RE_METRIC_ROW2 = re.compile(r"归属于上市公司股东的净利润")
RE_PERIOD_YEAR = re.compile(r"(20\d{2})\s*年")
RE_PERIOD_HALF = re.compile(r"半年|中期|半年度")
# 带千分位、两位小数的金额（元）。用它认那张表，见 _table_score。
RE_MONEY = re.compile(r"\d{1,3}(?:,\d{3})+\.\d{2}")

# 判定「这是跨公司问题」的线索词。
#
# 原则：宁可漏判（退回 hybrid，对单公司题本来就是对的），
#       不可误判（单公司题被强行打散，唯一正确的那块被 7 个无关块稀释）。
#
# 这个「宁可」不是空话 —— 第一版把「分别」「比较」「对比」也收了进来，
# 结果「恒瑞医药2025年营业收入和归母净利润**分别是**多少？」这种典型的
# 单公司题被判成跨公司，正确答案（那块主要会计数据表）确实还在，但旁边
# 挤了 7 条不相关的，模型很容易被带偏。
# 「分别」「比较」「对比」在中文里太常用，做主谓都不一定跨公司，全部剔除。
# 只留**指代多个主体**或**要求排序**的词，这些几乎不会误伤。
RE_CROSS = re.compile(
    r"哪家|哪个公司|哪些公司|哪几家公司|哪几家公司|哪个企业|"
    r"各家|各家公司|全景|"
    r"排名|排行|排序|前三|前五|前几|"
    r"最高|最低|最多|最少|谁最|都有谁|哪几家")


def is_cross_company(question: str) -> bool:
    """问题是不是跨公司的聚合题。是就走 spread，否则走 hybrid。"""
    return bool(RE_CROSS.search(question))


class Retriever:
    """载入一次，反复查询。Flask 和评测脚本共用。"""

    def __init__(self, load_vectors: bool = True) -> None:
        self.chunks: list[dict] = []
        with open(CHUNKS, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    self.chunks.append(json.loads(line))
        print(f"载入 {len(self.chunks)} 块")

        self.vecs = None
        self.model = None
        self._model_loaded = False
        self.load_vectors = load_vectors

        self.bm25 = self.corpus = None
        if BM25_PKL.exists():
            with open(BM25_PKL, "rb") as f:
                d = pickle.load(f)
            self.bm25, self.corpus = d["bm25"], d["corpus"]
            print(f"载入 BM25（{d['n_chunks']} 块，词表 {d.get('vocab', '?')} 词）")
        if load_vectors and EMB_NPY.exists():
            import numpy as np
            self.vecs = np.load(EMB_NPY)
            print(f"载入向量 {self.vecs.shape}")

        # 指标池：同时含营业收入和归母净利润的那张表（见文件顶部说明）。
        # 一次算好，纯字符串扫描，14109 块一遍过，几毫秒。
        self.metric_idx = []
        for i, c in enumerate(self.chunks):
            t = re.sub(r"\s+", "", c["text"])
            if RE_METRIC_ROW.search(t) and RE_METRIC_ROW2.search(t):
                self.metric_idx.append(i)
        print(f"指标池 {len(self.metric_idx)} 块，覆盖 "
              f"{len({self.chunks[i]['company'] for i in self.metric_idx})} 家公司")

    # ------------------------------------------------------------ 向量
    def _ensure_model(self) -> None:
        if self._model_loaded:
            return
        from embedder import Qwen3Embedder
        print(f"加载 ONNX 向量模型 {EMBED_MODEL} ...")
        self.model = Qwen3Embedder()
        self._model_loaded = True

    def _vector_rank(self, query: str, cand: int = CAND) -> list[tuple[int, float]]:
        import numpy as np
        self._ensure_model()
        # 指令前缀在 embedder 内部按「查询侧」自动加，这里传纯问题
        qv = self.model.encode_query(query)
        sims = self.vecs @ qv
        order = np.argsort(-sims)[:cand]
        return [(int(i), float(sims[i])) for i in order]

    # ------------------------------------------------------------ BM25
    def _bm25_rank(self, query: str, cand: int = CAND) -> list[tuple[int, float]]:
        import numpy as np
        scores = self.bm25.get_scores(tokenize(query))
        order = np.argsort(-np.asarray(scores))[:cand]
        return [(int(i), float(scores[i])) for i in order]

    # ------------------------------------------------------------ 全景
    def _spread(self, fused: list[tuple[int, float]], k: int) -> list[tuple[int, float]]:
        """按公司轮转发牌，保证覆盖尽可能多的公司。"""
        by_co: dict[str, list[tuple[int, float]]] = {}
        for i, s in fused:
            by_co.setdefault(self.chunks[i]["company"], []).append((i, s))
        # 公司之间按「该公司最好的那块排第几」排
        order = sorted(by_co, key=lambda c: -by_co[c][0][1])

        out: list[tuple[int, float]] = []
        rnd = 0
        while len(out) < k:
            picked = False
            for co in order:
                if rnd < len(by_co[co]):
                    out.append(by_co[co][rnd])
                    picked = True
                    if len(out) >= k:
                        break
            if not picked:                       # 所有公司的块都发完了
                break
            rnd += 1
        return out

    # ------------------------------------------------------------ 指标池
    def _metric_period_ok(self, period: str, query: str) -> bool:
        """题目问的是哪一期，就只要哪一期的表。

        「2025年营收最高」要的是年报那张表，「2026年上半年」要的是半年报那张。
        不按期别过滤的话，同一家公司会同时命中年报和半年报两块，
        每家公司取「最好的那一块」时可能取错期，数字就串了。
        """
        if RE_PERIOD_HALF.search(query):
            return "半年" in period
        m = RE_PERIOD_YEAR.search(query)
        if m:
            return period.startswith(m.group(1)) and "年报" in period
        return True                                  # 没提期就别瞎过滤

    def _table_score(self, i: int, rrf: float) -> tuple[int, float]:
        """给块打「它是不是那张主要会计数据表」的分。

        试过的判据都不行：
          · 行标签个数 —— 800 字切块把表**横向切开**了，单块装不下 4 行标签
            （要求 ≥4 行时全语料只剩 7 块，且答案数字一个都不在里面）；
          · 单纯靠向量/BM25 排序 —— 正文叙述块里「营业收入/同比」也出现，
            而且文字更连贯，反而比表格更「像」问题。

        稳定的是**金额的形态**：年报里的元值写成 `41,661,612,748.15`。
        实测同一家公司同一期：
            主要会计数据表 21 个，分季度表 16 个，半年报表 14 个，正文块 0~3 个。
        「本期表 vs 分季度表」再由 _metric_period_ok 按期别分开，两张判据合起来
        就能唯一锁定 —— 而它不依赖任何语义模型，是纯格式特征，可复现、可解释。
        """
        t = re.sub(r"\s+", "", self.chunks[i]["text"])
        return (len(RE_MONEY.findall(t)), rrf)

    def _metric_search(self, query: str, k: int) -> list[dict]:
        """聚合题专用：锁定指标表 → 按期别过滤 → 每家公司取一块 → **全部**返回。

        与 hybrid 的本质区别不是排序函数，而是**取多少**：
        hybrid 取「最像的 8 条」，聚合题要的是「每家一个数」。
        问「谁最高」而只给 8 家，漏掉的那家完全可能就是第一 ——
        这是目标函数错了，不是调参问题。
        """
        import numpy as np

        self._ensure_model()
        qv = self.model.encode_query(query)
        sims = self.vecs @ qv
        bm = np.asarray(self.bm25.get_scores(tokenize(query)))

        cand = [i for i in self.metric_idx
                if self._metric_period_ok(self.chunks[i]["period"], query)]
        if not cand:                                 # 期别对不上就退回全池，别给空结果
            cand = list(self.metric_idx)

        vsorted = sorted(cand, key=lambda i: -float(sims[i]))
        bsorted = sorted(cand, key=lambda i: -float(bm[i]))
        vr = {i: r for r, i in enumerate(vsorted, 1)}
        br = {i: r for r, i in enumerate(bsorted, 1)}
        fused = sorted(((i, 1.0 / (RRF_K + vr[i]) + 1.0 / (RRF_K + br[i]))
                        for i in cand), key=lambda x: -x[1])

        score = dict(fused)
        best: dict[str, tuple[int, float]] = {}
        for i in cand:
            co = self.chunks[i]["company"]
            cur = best.get(co)
            if cur is None or self._table_score(i, score[i]) > self._table_score(cur[0], cur[1]):
                best[co] = (i, score[i])             # 每家公司只留「最像那张表」的一块
        picked = sorted(best.values(), key=lambda x: -x[1])[:32]

        # 全局排名照样给 —— 它能说明一件重要的事：
        # 这些「正确答案块」在全局 top-k 里往往排在几百名开外，
        # 所以 hybrid 漏掉它们不是运气差，是**必然**。
        gv = np.argsort(-sims)
        gb = np.argsort(-bm)
        grv = {int(i): r for r, i in enumerate(gv, 1)}
        grb = {int(i): r for r, i in enumerate(gb, 1)}

        return [{"rank_vec": grv.get(i), "rank_bm25": grb.get(i),
                 "score_sim": float(sims[i]), "score_bm25": float(bm[i]),
                 "rrf": s, "chunk": self.chunks[i]} for i, s in picked]

    # ------------------------------------------------------------ 融合
    def search(self, query: str, k: int = TOP_K, mode: str = "hybrid") -> list[dict]:
        if mode == "metric":                     # 走独立路径，不参与下面的 top-k 逻辑
            return self._metric_search(query, k)
        # spread 和 hybrid 走同一条融合路径，只是最后「怎么挑前 k 条」不同，
        # 所以候选池要按模式放大。
        cand = SPREAD_CAND if mode == "spread" else CAND
        vec = self._vector_rank(query, cand) if (mode in ("hybrid", "vector", "spread")
                                                 and self.vecs is not None) else []
        bm = self._bm25_rank(query, cand) if (mode in ("hybrid", "bm25", "spread")
                                              and self.bm25 is not None) else []

        vr = {i: r for r, (i, _) in enumerate(vec, 1)}
        br = {i: r for r, (i, _) in enumerate(bm, 1)}
        vs = dict(vec)
        bs = dict(bm)

        if mode == "vector":
            fused = [(i, 1.0 / (RRF_K + r)) for i, r in vr.items()]
        elif mode == "bm25":
            fused = [(i, 1.0 / (RRF_K + r)) for i, r in br.items()]
        else:
            fused = []
            for i in set(vr) | set(br):
                s = 0.0
                if i in vr:
                    s += 1.0 / (RRF_K + vr[i])
                if i in br:
                    s += 1.0 / (RRF_K + br[i])
                fused.append((i, s))
        fused.sort(key=lambda x: -x[1])

        chosen = self._spread(fused, k) if mode == "spread" else fused[:k]

        out = []
        for i, s in chosen:
            out.append({
                "rank_vec": vr.get(i), "rank_bm25": br.get(i),
                "score_sim": vs.get(i), "score_bm25": bs.get(i),
                "rrf": s, "chunk": self.chunks[i],
            })
        return out


_shared: Retriever | None = None


def shared() -> Retriever:
    """进程内单例，避免 Flask 每次请求都重载模型。"""
    global _shared
    if _shared is None:
        _shared = Retriever()
    return _shared


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "哪家公司研发投入最高"
    r = shared()
    for mode in ("hybrid", "vector", "bm25"):
        print(f"\n{'='*70}\n【{mode}】{q}\n{'='*70}")
        for h in r.search(q, k=5, mode=mode):
            c = h["chunk"]
            tag = f"向量#{h['rank_vec']}" if h["rank_vec"] else "向量—"
            tag += f" BM25#{h['rank_bm25']}" if h["rank_bm25"] else " BM25—"
            print(f"  [{tag:20s}] {c['company']} {c['period']} 第{c['page_start']}页 "
                  f"{c['section'][:24]}")
            print(f"      {c['text'][:90].replace(chr(10),' ')}")
