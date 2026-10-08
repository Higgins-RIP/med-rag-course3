"""公网页的词法倒排索引 —— BM25 的那一路。

## 为什么公网页必须有这个

本机版拿 10/10 靠的是 **vector + BM25 双向混合**（RRF 融合）。我第一版公网页
只搬了向量那一路，结果 0/10 —— 连「集采」都召不回来。

诊断之后才看清真正的原因，值得写下来，因为它推翻了计划里的一个假设：

    计划里写的是「加一路**数字**精确匹配，补偿小模型对长数字的短板」。
    但 10 道题的 must_contain 全是**答案值**，不是查询词 ——
    比如 q04 问「营业收入和归母净利润分别是多少」，期望命中的
    `31,629,416,193.83` 压根不在查询里。查询里一个数字都没有。

所以「查询里的数字去匹配正文」这条路对这些题是**无效的**：没有数字可匹配。
真正被 BM25 救回来的是**查询词本身** ——「营业收入」「归母净利润」「同比」
这些词把该公司的**主要会计数据表**那一块顶上来，而那张表里正好就写着答案数字。
换句话说：词法通道的作用不是「匹配答案」，是「锁对哪一块」。

结论：这里要做的是**通用 BM25 倒排**，不是数字匹配器。

## 体积

不设 df 上限（理由见 DF_CAP 处那段注释）。实测产物：63,851 词条 / 1,797,346 postings，
四个文件合计 8.3MB —— 比模型（24MB）便宜，且这一路是单公司题能不能答对的关键。

## 存法

故意用 **u32 明文** 而不是差值 varint：varint 能省 2MB，但要在 JS 里手写解码，
一旦写错是静默错位、结果全乱。这里 2MB 不值得换那个风险。

    lex_tokens.json     ["营业收入","归母净利润",...]  （顺序 = offsets 顺序）
    lex_offsets.bin     u32[n_tokens+1]，token i 的 postings 在 [off[i], off[i+1])
    lex_postings.bin    u32[总 postings]，块 id 升序
    lex_dl.bin          u32[n_chunks]，每块的**全文**词数（BM25 的长度归一化用）
    lex_stats.json      n_chunks / avgdl / k1 / b / df_cap
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_index import tokenize  # noqa: E402  与本机版 BM25 同一套分词
from settings import INDEX_DIR, WEB_DATA_DIR, fix_stdout  # noqa: E402

fix_stdout()

# BM25 标准参数。本机版用 rank_bm25 的 BM25Okapi 默认值 k1=1.5, b=0.75，
# 这里保持一致，好让「两套索引的 BM25 分数」至少在公式上是同一个东西。
K1 = 1.5
B = 0.75

DF_CAP = None         # 不设 df 上限 —— 见下方「为什么不能砍高频词」
DF_MIN = 2            # 只出现 1 次的词多半是 OCR 噪声或串行残渣，丢弃

# ------------------------ 为什么不能砍高频词 ------------------------------
# 我第一版设了 DF_CAP=400（「高频词没区分度，砍掉省空间」），结果公网页
# 单公司题从「勉强」变成**全灭**。教训值得留在这里：
#
#   被砍掉的恰恰是最有区分度的那些词 ——
#       「营业收入」 df 上千      「同比」 df 上千
#       公司名「片仔癀」 df ≈ 880（一家公司约 880 块，每块都带自己的名字）
#
#   砍完之后，查询「片仔癀2025年营业收入是多少」切出来的词只剩
#   单字「片」「癀」「营」这类稀有碎片，正确答案块（那张主要会计数据表）
#   的词法分是 **0.000** —— 它压根不含这些碎片。
#
# 关键误解在于：**「高频」不等于「没有区分度」**。判断区分度的正确尺子是
# IDF，而 IDF 本来就会自动给高频词低权重 —— 不需要靠**删除**来做，
# 删除是把这个词的信息直接归零。本机版 rank_bm25 没有任何 df 上限，
# 高频词只是权重低（负 idf 时 rank_bm25 还会把它兜到 eps），
# 「营业收入 + 公司名」两个词合起来照样能把那张表顶上来。
#
# 代价是索引从 4.2MB 涨到约 9MB。值 —— 4.2MB 的那个版本检索是坏的。

NUM = re.compile(r"-?\d[\d,]*\.?\d*")


def main() -> int:
    web_data = WEB_DATA_DIR
    web_data.mkdir(parents=True, exist_ok=True)

    chunks = [json.loads(l) for l in
              (INDEX_DIR / "chunks.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"读到 {len(chunks)} 块，jieba 分词中…")
    t0 = time.time()

    # 索引 embed_text 而不是 text：它的第一行是
    # 「公司：X ｜ 报告期：Y ｜ 章节：Z ｜ 第N页」，把公司名/报告期也变成可检索的词。
    # 报告期（2025年报 / 2026半年报）在单公司题里区分度很高，值得留着。
    postings: dict[str, list[int]] = {}
    dl = np.zeros(len(chunks), dtype=np.uint32)
    for i, c in enumerate(chunks):
        src = c.get("embed_text") or c["text"]
        toks = tokenize(src)
        dl[i] = len(toks)
        terms = set(toks)
        terms.update(m.group() for m in NUM.finditer(src))
        for t in terms:
            postings.setdefault(t, []).append(i)
    print(f"  分词完成 {time.time()-t0:.0f}s，词表 {len(postings):,} 词")

    keep = {k: v for k, v in postings.items()
            if len(v) >= DF_MIN and (DF_CAP is None or len(v) <= DF_CAP)}
    # 按词排序，让产物可比对（也方便人类肉眼 diff）
    tokens = sorted(keep)
    offsets = np.zeros(len(tokens) + 1, dtype=np.uint32)
    flat: list[int] = []
    for j, t in enumerate(tokens):
        flat.extend(keep[t])
        offsets[j + 1] = len(flat)
    flat_arr = np.asarray(flat, dtype=np.uint32)

    avgdl = float(dl.mean())
    (web_data / "lex_tokens.json").write_text(
        json.dumps(tokens, ensure_ascii=False), encoding="utf-8")
    (web_data / "lex_offsets.bin").write_bytes(offsets.tobytes())
    (web_data / "lex_postings.bin").write_bytes(flat_arr.tobytes())
    (web_data / "lex_dl.bin").write_bytes(dl.tobytes())
    (web_data / "lex_stats.json").write_text(json.dumps({
        "n_chunks": len(chunks), "n_tokens": len(tokens),
        "total_postings": int(flat_arr.shape[0]),
        "avgdl": avgdl, "k1": K1, "b": B,
        "df_cap": DF_CAP, "df_min": DF_MIN,
        "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "note": "df 在 [df_min, df_cap] 的词条；postings 存块 id 升序",
    }, ensure_ascii=False, indent=1), encoding="utf-8")

    tot = sum((web_data / f).stat().st_size
              for f in ("lex_tokens.json", "lex_offsets.bin", "lex_postings.bin", "lex_dl.bin"))
    print(f"  保留 {len(tokens):,} 词条 / {flat_arr.shape[0]:,} postings / "
          f"平均块长 {avgdl:.1f} 词")
    print(f"  合计 {tot/1e6:.2f}MB  → {web_data}")
    for f in ("lex_tokens.json", "lex_offsets.bin", "lex_postings.bin", "lex_dl.bin"):
        print(f"    {f:<22} {(web_data/f).stat().st_size/1e6:>7.2f}MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
