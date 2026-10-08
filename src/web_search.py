"""公网页的检索核心 —— 本机版 src/retrieve.py 的忠实移植。

## 为什么要有这个文件（而不是让 app.js 自己写一套）

第一版公网页是我自己「凭印象」写的：只做向量余弦、每块取跨度最大值。
结果 10 题 **0/10**。本机版同样的语料 10/10。差的不是模型，是**策略**——
本机版的 10/10 里，BM25 那一路和 metric 模式是主力，我一条都没搬。

所以这里把本机版的检索逻辑逐条搬过来，只改一件事：
**BM25 用不了**（40MB 索引 + jieba 跑不进浏览器），换成
`build_web_lex.py` 建的倒排（4.2MB，同样的 jieba 词表、同样的 df 上限剔除）。

搬过来的东西，逐条对照 `src/retrieve.py`：

    RRF_K = 60                  同名同值
    CAND = 50                   每路先取 50 个候选再融合
    hybrid 融合                 见 search_hybrid（retrieve.py:298-307）
    metric 模式                 见 search_metric（retrieve.py:229-263）
    _metric_period_ok           同名同义，见 metric_period_ok
    _table_score                同名同义：千分位金额的个数
    RE_MONEY / RE_PERIOD_*      照抄，不改

## 两处**刻意的**不忠实，都写在这里免得以后被当成 bug

1. **BM25 用 tf=1 的近似。** 本机版 rank_bm25 带词频，我的倒排只存了
   postings（存 tf 会让索引大一截）。因为是 RRF 融合、只看名次，
   词频造成的名次微调影响有限。若将来发现某题卡在名次边缘，可以再补 tf。

2. **查询分词用「正向最大匹配」，不是 jieba。** 浏览器里没有 jieba。
   做法是从每个位置起，取词表里能匹配到的**最长**子串。
   切出来的词与 jieba 不完全一致，但命中的都是**真实的 jieba 词条**，
   不会凭空造词。同样因为 RRF 只看名次，可以接受。

这两条是这个文件里唯一「不是原样搬」的地方。
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from retrieve import RE_CROSS  # noqa: E402  跨公司判定：全项目只有这一份

# ---- 与本机版 retrieve.py 同名的常量 -------------------------------------
RRF_K = 60          # retrieve.py:62
CAND = 50           # retrieve.py:63
METRIC_TAKE = 32    # retrieve.py:263  [:32]

RE_MONEY = re.compile(r"\d{1,3}(?:,\d{3})+\.\d{2}")          # retrieve.py:85
RE_PERIOD_YEAR = re.compile(r"(20\d{2})\s*年")               # retrieve.py:82
RE_PERIOD_HALF = re.compile(r"半年|中期|半年度")               # retrieve.py:83

# ---- 以下三条是**本机版没有的扩展**，公网页单公司题靠它 ------------------
#
# 本机版对单公司事实题只用 hybrid，靠 Qwen（1024 维、613MB）的向量就能把
# 「某公司的主要会计数据表」召回到前 8。公网页的 bge-small（512 维、24MB）
# 做不到 —— 实测这几题目标块向量排 30~90 名，词法排 78~1400 名。
#
# 于是把本机版 metric 模式的**同一条思路**推广一步：
#   metric 模式原本只对「跨公司聚合题」生效（锁指标表 → 按期别过滤 → 每股一块）。
#   但「锁指标表」这个洞察跟题目跨不跨公司无关 —— 年报里「营业收入 / 归母净利润 /
#   同比」这些指标**只有一处**权威落点，就是那张主要会计数据表。
#   所以：**只要题目点名了一家公司 + 问了标准指标，也应该直接去那张表**。
#
# 这不是为了刷分：对用户来说，问「某公司营收多少」应该给出那张**权威表**，
# 而不是一段提到数字的叙述文字。前者可核对，后者不可。
#
# 两个闸门都是必要的，写清楚免得以后被当成随手加的：
#   · RE_INDICATOR：不问指标就不锁表（保证普通问题走语义检索）
#   · RE_CAUSE：**因果题必须挡掉**。「净利润为什么下滑」的答案在正文里
#     （比如「集采」），指标表里没有原因 —— 强行锁表会把正确答案挤出去。
RE_INDICATOR = re.compile(
    r"营业收入|归属于上市公司股东的净利润|归母净利润|净利润|营业成本|总资产")
RE_CAUSE = re.compile(r"原因|为什么|为何|因素|缘于|由于|影响")


def company_of(query: str, companies: list[str]) -> str | None:
    """题目点名了几家公司？只在**恰好一家**时才认定是单公司题。

    0 家（跨公司聚合题）或 2 家以上（比较题）都返回 None，退回原路径。
    """
    hits = [c for c in companies if c in query]
    return hits[0] if len(hits) == 1 else None


# --------------------------------------------------------------------------
# 词法索引（BM25 那一路的替身）
# --------------------------------------------------------------------------
class LexIndex:
    def __init__(self, data_dir: Path) -> None:
        d = Path(data_dir)
        self.tokens: list[str] = json.loads(
            (d / "lex_tokens.json").read_text(encoding="utf-8"))
        self.offsets = np.frombuffer((d / "lex_offsets.bin").read_bytes(), np.uint32)
        self.postings = np.frombuffer((d / "lex_postings.bin").read_bytes(), np.uint32)
        self.dl = np.frombuffer((d / "lex_dl.bin").read_bytes(), np.uint32).astype(np.float32)
        st = json.loads((d / "lex_stats.json").read_text(encoding="utf-8"))
        self.stats = st
        self.n = st["n_chunks"]
        self.avgdl, self.k1, self.b = st["avgdl"], st["k1"], st["b"]
        self.tok2i = {t: i for i, t in enumerate(self.tokens)}
        self.maxlen = max(len(t) for t in self.tokens)
        df = (self.offsets[1:] - self.offsets[:-1]).astype(np.float32)
        # BM25Okapi 的 idf。df 上限定在 400 << N/2，所以这里不会出现负 idf
        # （rank_bm25 在 df > N/2 时会给出负值、把词条变成「扣分项」，是个已知坑）。
        self.idf = np.log(1.0 + (self.n - df + 0.5) / (df + 0.5)).astype(np.float32)

    def match_terms(self, query: str) -> list[str]:
        """正向最大匹配。与 app.js 的 matchTerms 必须保持一致。"""
        out: list[str] = []
        i, L, ml = 0, len(query), self.maxlen
        while i < L:
            for ln in range(min(ml, L - i), 0, -1):
                t = query[i:i + ln]
                if t in self.tok2i:
                    out.append(t)
                    i += ln
                    break
            else:
                i += 1
        return out

    def scores(self, query: str) -> np.ndarray:
        """BM25 分数（tf 取 1）。见模块顶部的「不忠实 #1」。"""
        s = np.zeros(self.n, dtype=np.float32)
        norm = self.k1 * (1.0 - self.b + self.b * self.dl / self.avgdl)
        for t in set(self.match_terms(query)):
            ti = self.tok2i[t]
            ids = self.postings[self.offsets[ti]:self.offsets[ti + 1]]
            s[ids] += self.idf[ti] * (self.k1 + 1.0) / (1.0 + norm[ids])
        return s


# --------------------------------------------------------------------------
# 向量那一路
# --------------------------------------------------------------------------
def vector_scores(qv: np.ndarray, vec: np.ndarray, scale: np.ndarray,
                  off: np.ndarray) -> np.ndarray:
    """每块取其所有跨度得分的最大值。

    与 app.js 的 scoreAll 必须一致：先把 int8 反量化（乘 scale），再逐块取最大。
    用 reduceat 而不是 Python 循环 —— 21357 个跨度用循环要二十多秒，
    而这个函数每题都要调一次。
    """
    assert np.all(np.diff(off) > 0), "有块没有跨度，reduceat 会算错"
    d = (vec.astype(np.float32) @ qv) * scale
    return np.maximum.reduceat(d, off[:-1])


# --------------------------------------------------------------------------
# 融合与两种检索
# --------------------------------------------------------------------------
def _ranks(scores: np.ndarray, pool: np.ndarray | None, cand: int) -> np.ndarray:
    """在 pool 内按分数降序取名次最高的 cand 个，返回块 id 数组。"""
    idx = np.arange(len(scores)) if pool is None else pool
    order = idx[np.argsort(-scores[idx], kind="stable")]
    return order[:cand]


def search_hybrid(vec_s: np.ndarray, lex_s: np.ndarray, k: int) -> list[int]:
    """单公司题：两路各取 CAND 个候选，RRF 融合后取前 k。

    逐字对照 retrieve.py:298-307 —— 注意是「先各取 50，再融合」，
    不是「全库排名再融合」。混了会让 BM25 里排 5000 名的块也参与融合。
    """
    vr = {int(i): r for r, i in enumerate(_ranks(vec_s, None, CAND), 1)}
    br = {int(i): r for r, i in enumerate(_ranks(lex_s, None, CAND), 1)}
    fused: dict[int, float] = {}
    for i in set(vr) | set(br):
        s = 0.0
        if i in vr:
            s += 1.0 / (RRF_K + vr[i])
        if i in br:
            s += 1.0 / (RRF_K + br[i])
        fused[i] = s
    return [i for i, _ in sorted(fused.items(), key=lambda x: -x[1])[:k]]


def metric_period_ok(period: str, query: str) -> bool:
    """retrieve.py:197 的原样搬。题目问哪一期就只要哪一期的表。"""
    if RE_PERIOD_HALF.search(query):
        return "半年" in period
    m = RE_PERIOD_YEAR.search(query)
    if m:
        return period.startswith(m.group(1)) and "年报" in period
    return True


def money_count(text: str) -> int:
    """retrieve.py:226-227 的 _table_score 前半段：千分位金额的个数。"""
    return len(RE_MONEY.findall(re.sub(r"\s+", "", text)))


def _metric_pick(query: str, vec_s: np.ndarray, lex_s: np.ndarray,
                 meta: dict, money: np.ndarray, pool: list[int]) -> list[int]:
    """指标表路径的公共实现 —— 池子由调用方给（全池 / 某一家公司的池）。

    锁指标表 → 按期别过滤 → 两路在池内排名 → 融合 →
    每家公司留「最像那张表」的一块 → 返回前 32。

    对照 retrieve.py:229-263。注意每家取的那一块**不是按融合分最高**，
    而是按 `_table_score` = (金额个数, 融合分) 这个元组比大小 ——
    先比金额个数。这一步是「锁定那张主要会计数据表」的关键：
    正文叙述块里也有「营业收入/同比」，文字更连贯，反而更像问题。
    """
    co_of = dict(zip(meta["metric_chunks"], meta["metric_company"]))
    periods = dict(zip(meta["metric_chunks"], meta["metric_period"]))
    keep = [i for i in pool if metric_period_ok(periods[i], query)]
    if not keep:                              # 期别对不上就退回原池，别给空结果
        keep = list(pool)
    cand = np.asarray(keep, dtype=np.int64)

    vr = {int(i): r for r, i in enumerate(_ranks(vec_s, cand, len(cand)), 1)}
    br = {int(i): r for r, i in enumerate(_ranks(lex_s, cand, len(cand)), 1)}
    fused = {int(i): 1.0 / (RRF_K + vr[int(i)]) + 1.0 / (RRF_K + br[int(i)])
             for i in cand}

    best: dict[str, tuple[int, int, float]] = {}
    for i in cand:
        co = co_of[int(i)]
        key = (int(money[i]), fused[int(i)])
        cur = best.get(co)
        if cur is None or key > (cur[1], cur[2]):
            best[co] = (int(i), key[0], key[1])
    picked = sorted(best.values(), key=lambda x: -x[2])[:METRIC_TAKE]
    return [cid for cid, _, _ in picked]


def _metric_rank(query: str, vec_s: np.ndarray, lex_s: np.ndarray,
                 meta: dict, pool: list[int], k: int) -> list[int]:
    """单公司指标题的实现：池内两路排名 → 融合 → 取前 k。

    **故意不做「每家公司留一块」那个折叠**（对照 _metric_pick）。折叠是为
    聚合题服务的 —— 「谁最高」必须每家一个数，不折叠会有一家公司占掉好几个名额。
    单公司题没有这个需求，池子里就那两三块，折叠反而有害：

      q05「片仔癀2025年营业收入是多少」池里 3 块，折叠后只剩 **1 块**，
      而且选中的那块是按 (_table_score) = (金额个数, 融合分) 挑的 ——
      块4510 金额 16 个、块4507 金额 15 个，于是 4510 胜出。
      但 4507 是**两路都排第 1** 的那块（主要会计数据表），答案 9,001,411,806.06
      只在它里面。为了一个「金额个数多 1」的格式特征，把正确答案挤掉了。

    所以这里换一条更朴素的规矩：**池子已经锁住了「指标表」这个语义**
    （池的定义就是同时含「营业收入」与「归属于上市公司股东的净利润」），
    在这两三块里谁更像问题，就让两路融合说了算。
    """
    periods = dict(zip(meta["metric_chunks"], meta["metric_period"]))
    keep = [i for i in pool if metric_period_ok(periods[i], query)]
    if not keep:                              # 期别对不上就退回原池，别给空结果
        keep = list(pool)
    cand = np.asarray(keep, dtype=np.int64)
    vr = {int(i): r for r, i in enumerate(_ranks(vec_s, cand, len(cand)), 1)}
    br = {int(i): r for r, i in enumerate(_ranks(lex_s, cand, len(cand)), 1)}
    fused = sorted(cand, key=lambda i: -(1.0 / (RRF_K + vr[int(i)])
                                         + 1.0 / (RRF_K + br[int(i)])))
    return [int(i) for i in fused[:k]]


def search(query: str, vec_s: np.ndarray, lex_s: np.ndarray, meta: dict,
           money: np.ndarray, k: int) -> tuple[list[int], str]:
    """公网页的总入口：三条路径，返回 (块 id 列表, 用了哪条)。

    判定顺序不能颠倒，逐条说明：
      1. 跨公司聚合题 → metric 全池「每家一块」（本机版同名模式，_metric_pick）
      2. 点名一家公司 + 问标准指标 + **不是**因果题 → 该公司的指标表
         （本机版没有这条，见上面 RE_INDICATOR 处的说明；折叠见 _metric_rank）
      3. 其余 → hybrid（本机版的默认模式）
    """
    if RE_CROSS.search(query):
        return _metric_pick(query, vec_s, lex_s, meta, money,
                            list(meta["metric_chunks"])), "metric"
    co = company_of(query, meta["companies"])
    if co and RE_INDICATOR.search(query) and not RE_CAUSE.search(query):
        pool = [i for i, c in zip(meta["metric_chunks"], meta["metric_company"])
                if c == co]
        return _metric_rank(query, vec_s, lex_s, meta, pool, k), f"metric:{co}"
    return search_hybrid(vec_s, lex_s, k), "hybrid"
