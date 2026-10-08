"""量公网页自己的检索准确率 —— 不许含糊的那一条。

## 为什么必须有这个脚本

公网页换成了 bge-small-zh（24MB，512 维），与本机 Flask 版的 Qwen3-Embedding-0.6B
（613MB，1024 维）**不是同一个索引**。所以本机版那份「10 题 10/10」的成绩
**不能挪用到公网页头上** —— 那是另一个模型、另一个索引的成绩。

## 这个脚本跑的是哪条链路

`web/app.js` 里那条，逐段对应，两边必须一致：

    查询 → 加 BGE 指令前缀 → CLS 池化 + L2 归一 → 逐跨度点积、逐块取最大
         ↘ 不加前缀的原问题 → 正向最大匹配 → BM25（tf=1）
      两路各取 top-50 → RRF(K=60) 融合 → 取 k 块
      跨公司题改走 metric：锁指标表 → 按期别过滤 → 每家取「最像那张表」的一块

链路本体在 `web_search.py`（本机版 retrieve.py 的移植，那里有详细对照），
这个脚本只负责：跑题库、检查 must_contain、报数。

**如果这个数字不好看，就照实写** —— 隐藏它比拿到低分更糟。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_web import SmallEmbedder  # noqa: E402
from settings import EVAL_DIR, WEB_DATA_DIR, fix_stdout  # noqa: E402
from web_search import LexIndex, search, vector_scores  # noqa: E402

fix_stdout()
D = WEB_DATA_DIR


def load_artifacts():
    meta = json.loads((D / "meta.json").read_text(encoding="utf-8"))
    n_chunks, n_spans, dim = meta["n_chunks"], meta["n_spans"], meta["dim"]
    vec = np.frombuffer((D / "vec.bin").read_bytes(), np.int8).reshape(n_spans, dim)
    scale = np.frombuffer((D / "vec_scale.bin").read_bytes(), np.float32)
    off = np.frombuffer((D / "vec_offsets.bin").read_bytes(), np.uint32)
    text = (D / "text.bin").read_bytes()
    toff = np.frombuffer((D / "text_offsets.bin").read_bytes(), np.uint32)
    assert off.shape[0] == n_chunks + 1, "跨度偏移表长度与块数不符"
    assert toff.shape[0] == n_chunks + 1, "文本偏移表长度与块数不符"
    assert int(off[-1]) == n_spans, "跨度偏移表末项与跨度数不符"
    money = np.zeros(n_chunks, dtype=np.int32)
    for i, m in zip(meta["metric_chunks"], meta["metric_money"]):
        money[i] = m
    return meta, vec, scale, off, text, toff, money


def main() -> int:
    if not (D / "meta.json").exists():
        print("还没有构建产物，先跑 src/build_web.py 与 src/build_web_lex.py")
        return 1

    meta, vec, scale, off, text, toff, money = load_artifacts()
    n_chunks, dim = meta["n_chunks"], meta["dim"]
    print(f"公网页索引：{n_chunks} 块 / {meta['n_spans']} 跨度 / {dim} 维"
          f" / 建于 {meta['built_at']}")
    lex = LexIndex(D)
    cap = lex.stats["df_cap"]
    print(f"词法倒排：{len(lex.tokens):,} 词条 / {lex.stats['total_postings']:,} postings"
          f"（df≥{lex.stats['df_min']}" + (f"，≤{cap}" if cap else "，无上限") + "）"
          f" / 建于 {lex.stats['built_at']}")
    print(f"metric 池 {len(meta['metric_chunks'])} 块 / "
          f"{len(set(meta['metric_company']))} 家公司")

    emb = SmallEmbedder()
    prefix = meta["query_prefix"]
    questions = json.loads((EVAL_DIR / "questions.json").read_text(encoding="utf-8"))

    # 每题的分数只算一次，两个 K 复用。
    # 注意 BM25 走的是**不带指令前缀的原问题**（本机版 retrieve.py 也是这么调
    # tokenize(query) 的）；指令前缀只加在向量那一路。
    prepared = []
    qvecs = {}
    for q in questions:
        qv = emb.encode_ids([emb.tok.encode(prefix + q["question"]).ids])[0]
        qvecs[q["id"]] = [round(float(x), 7) for x in qv]
        prepared.append({
            "q": q,
            "vec": vector_scores(qv, vec, scale, off),
            "lex": lex.scores(q["question"]),
        })
    # 把查询向量一并存下来。用途只有一个但很关键：`web/verify_retrieve.mjs`
    # 要靠它把 Python 侧的向量喂给浏览器那份 retrieve.js，从而**只**差 embed()
    # 一段没验（其余全是真代码在跑）。存下来之后，审阅的人不用先跑一遍模型
    # 就能复核「两边是不是同一条链路」。
    (EVAL_DIR / "query_vectors.json").write_text(
        json.dumps(qvecs, ensure_ascii=False), encoding="utf-8")

    results = {}
    for k in (8, 16):
        rows = []
        for it in prepared:
            q = it["q"]
            ids, mode = search(q["question"], it["vec"], it["lex"], meta, money, k)
            missing = [kw for kw in q["must_contain"]
                       if not any(kw in text[toff[i]:toff[i + 1]].decode("utf-8", "replace")
                                  for i in ids)]
            rows.append({
                "id": q["id"], "type": q["type"], "mode": mode,
                "n_kw": len(q["must_contain"]),
                "found": len(q["must_contain"]) - len(missing),
                "missing": missing, "n_retrieved": len(ids),
                # 把命中的块 id 也记下来：一是写文档时能说清「命中的是哪一块」，
                # 二是可以跟浏览器里 window.__lastSearch.ids 逐题对账
                # （见 web/verify_browser.mjs）—— 两边链路一偏就能看出来。
                "ids": [int(i) for i in ids],
            })
        results[k] = {
            "rows": rows, "full": sum(1 for r in rows if not r["missing"]),
            "kw_found": sum(r["found"] for r in rows),
            "kw_total": sum(r["n_kw"] for r in rows),
            "cross_full": sum(1 for r in rows
                              if r["mode"] == "metric" and not r["missing"]),
            "cross_n": sum(1 for r in rows if r["mode"] == "metric"),
        }

    for k in (8, 16):
        r = results[k]
        print(f"\n取 {k} 块 " + ("（界面默认，头条数字）" if k == 8 else "（手动把 K 调到 16）"))
        for row in r["rows"]:
            flag = "✓" if not row["missing"] else "✗"
            print(f"  {flag} {row['id']:<4} {row['mode']:<12} "
                  f"关键词 {row['found']}/{row['n_kw']}"
                  + (f"   缺：{row['missing']}" if row["missing"] else ""))

    r8, r16 = results[8], results[16]
    print(f"\n公网页（bge-small-zh-v1.5）成绩："
          f"整题全中 {r8['full']}/{len(questions)}   关键词 {r8['kw_found']}/{r8['kw_total']}"
          f"   跨公司 {r8['cross_full']}/{r8['cross_n']}   （K=8，默认）")
    print(f"                         K=16 时：整题全中 {r16['full']}/{len(questions)}"
          f"   关键词 {r16['kw_found']}/{r16['kw_total']}")
    print("对照：本机 Flask 版（Qwen3-Embedding-0.6B）为 10/10，"
          "那是另一个模型、另一个索引的成绩，不可混用。")

    out = EVAL_DIR / "web_results.json"
    out.write_text(json.dumps({
        "index": "web (bge-small-zh-v1.5 + lex BM25)",
        "n_chunks": n_chunks, "n_spans": meta["n_spans"], "dim": dim,
        "built_at": meta["built_at"], "lex_built_at": lex.stats["built_at"],
        "headline_k": 8,
        "by_k": {str(k): {
            "k": k, "full_pass": v["full"], "n_questions": len(questions),
            "keywords_found": v["kw_found"], "keywords_total": v["kw_total"],
            "cross_full": v["cross_full"], "cross_n": v["cross_n"], "rows": v["rows"],
        } for k, v in results.items()},
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"→ {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
