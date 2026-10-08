"""第 7 步（作业交付的核心）：跑 10 道题，逐题记录召回了哪些块。

作业原文：「出 10 道题（至少 2 道跨公司的全景题），逐题记录召回了哪些块、
答对没有、错在哪。」

这份脚本负责前半句 —— **把召回的块一条一条落盘**，包括：
  · 三种检索模式（向量 / BM25 / 混合）各自的前 8 块，方便对比
  · 每块的出处（公司｜报告期｜页码｜章节）和它的两种排名
  · 混合模式下生成的回答原文

「答对没有、错在哪」由人判 —— 但脚本会把材料摆整齐，让这一步尽量机械：
报告里每题下面直接给「期望答案要点 / 是否出现 / 出现在第几块」。

用法：
    python src/run_eval.py              # 全跑
    python src/run_eval.py --no-answer  # 不调回答模型，只记录召回
    python src/run_eval.py --only q03   # 单题
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from settings import EVAL_DIR, TOP_K, fix_stdout  # noqa: E402
from retrieve import is_cross_company, shared  # noqa: E402

fix_stdout()

QUESTIONS = EVAL_DIR / "questions.json"
RESULTS = EVAL_DIR / "results.json"
REPORT = EVAL_DIR / "评测报告.md"
# 五种都跑，方便对比。跨公司题有三种候选（hybrid / spread / metric），
# 一起跑才能看出「逐步逼近根因」是有效的：覆盖不全 → 覆盖全但节错 → 节也对。
# 也顺便看它们在单公司题上会不会帮倒忙（会 —— 这正是「不能无脑用」的证据）。
MODES = ("hybrid", "vector", "bm25", "spread", "metric")


def primary_mode(q: dict) -> str:
    """这道题该用哪种检索。

    评测时**按题目声明的 type 走**，不靠关键词猜 —— 数据是人工标好的，
    用启发式去猜等于把标注信息扔掉。启发式的判定结果另外记下来，
    用来衡量它在真实提问上准不准（见 heuristic_guess 字段）。
    """
    return "metric" if "跨公司" in q.get("type", "") else "hybrid"


def brief(h: dict) -> dict:
    c = h["chunk"]
    return {"chunk_id": c["chunk_id"], "company": c["company"], "code": c["code"],
            "period": c["period"], "page": c["page_start"], "section": c["section"],
            "type": c["type"], "rank_vec": h["rank_vec"], "rank_bm25": h["rank_bm25"],
            "score_sim": None if h["score_sim"] is None else round(h["score_sim"], 4),
            "score_bm25": None if h["score_bm25"] is None else round(h["score_bm25"], 2),
            "preview": c["text"][:220].replace("\n", " ")}


def check_keywords(q: dict, hits: list[dict]) -> list[dict]:
    """机械核对：期望要点是否在召回的块里出现，出现在第几块。

    这不是判对错 —— 只是把「翻 8 个块找那个数字」变成一眼可见。
    """
    out = []
    for kw in q.get("must_contain", []):
        where = [i + 1 for i, h in enumerate(hits) if kw in h["chunk"]["text"]]
        out.append({"keyword": kw, "found_in": where, "found": bool(where)})
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None)
    ap.add_argument("--no-answer", action="store_true")
    ap.add_argument("--k", type=int, default=TOP_K)
    args = ap.parse_args()

    qs = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    if args.only:
        qs = [q for q in qs if q["id"] == args.only]

    r = shared()
    from app import call_llm

    results = []
    for q in qs:
        print(f"\n{'='*72}\n{q['id']} [{q.get('type','')}] {q['question']}\n{'='*72}")
        per_mode = {}
        for mode in MODES:
            hits = r.search(q["question"], k=args.k, mode=mode)
            per_mode[mode] = [brief(h) for h in hits]
            tag = "  ".join(f"{h['chunk']['company']}p{h['chunk']['page_start']}"
                            for h in hits[:4])
            print(f"  {mode:7s}: {tag}")

        pm = primary_mode(q)
        hy = r.search(q["question"], k=args.k, mode=pm)
        ans = {"ok": False, "text": "（已跳过）", "reason": "skipped"}
        if not args.no_answer:
            ans = call_llm(q["question"], hy)
            print(f"  回答：{ans['text'][:160].replace(chr(10),' ')}")

        rec = {"id": q["id"], "type": q.get("type", ""), "question": q["question"],
               "expect": q.get("expect", ""), "note": q.get("note", ""),
               "primary_mode": pm,
               # 与 app.py 的 auto 保持一致：跨公司 → metric。
               # 这里比的是「启发式会不会选对模式」，不是它选得对不对 ——
               # 模式名换了但判定逻辑没换，两处必须同步，否则一致率会假性下跌。
               "heuristic_guess": "metric" if is_cross_company(q["question"]) else "hybrid",
               "hits": per_mode,
               "keyword_check": check_keywords(q, hy),   # 按 primary_mode 的召回核对
               "answer": {"ok": ans.get("ok"), "reason": ans.get("reason"),
                          "text": ans.get("text", "")},
               "verdict": None, "error_note": ""}
        results.append(rec)

    # 保留人工判定：若旧的 results.json 里已判过，按 id 继承，别覆盖掉人工劳动
    if RESULTS.exists():
        try:
            old = {x["id"]: x for x in json.loads(RESULTS.read_text(encoding="utf-8"))}
            for rec in results:
                if old.get(rec["id"], {}).get("verdict"):
                    rec["verdict"] = old[rec["id"]]["verdict"]
                    rec["error_note"] = old[rec["id"]].get("error_note", "")
        except Exception:                                       # noqa: BLE001
            pass

    RESULTS.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    write_report(results)
    n_ok = sum(1 for x in results if x["verdict"] == "对")
    n_bad = sum(1 for x in results if x["verdict"] == "错")
    print(f"\n已写 {RESULTS} 和 {REPORT}")
    print(f"人工判定进度：对 {n_ok} / 错 {n_bad} / 未判 {len(results)-n_ok-n_bad}")
    return 0


def write_report(results: list[dict]) -> None:
    def cover(x: dict, mode: str) -> int:
        return len({h["company"] for h in x["hits"].get(mode, [])})

    n_cross = sum(1 for x in results if "跨公司" in x.get("type", ""))
    n_kw = sum(1 for x in results if x["keyword_check"])
    n_hit = sum(1 for x in results if all(k["found"] for k in x["keyword_check"]))
    n_agree = sum(1 for x in results
                  if x.get("heuristic_guess") == x.get("primary_mode"))

    L = ["# 评测报告", "",
         f"生成时间：{datetime.now():%Y-%m-%d %H:%M}　共 {len(results)} 题"
         f"（其中跨公司全景题 {n_cross} 道）",
         "单公司题取前 8 块（hybrid）；跨公司题按公司数取（metric，通常 15~16 块）", "",
         "## 总览", "",
         f"- 要点全部命中（在取用模式的召回结果里找到期望数字）：**{n_hit}/{n_kw}**",
         f"- 关键词启发式与人工标注的跨公司判定一致：**{n_agree}/{len(results)}**",
         "- **公司覆盖数**与**要点命中数**（跨公司题最关键的两个指标）：", "",
         "| 题号 | 类型 | 问题 | hybrid 覆盖 | spread 覆盖 | metric 覆盖 | 命中块数(metric) |",
         "|---|---|---|---|---|---|---|"]

    for x in results:
        n_hit_m = sum(1 for k in x["keyword_check"] if k["found_in"])
        L.append(f"| {x['id']} | {x['type']} | {x['question'][:26]} | "
                 f"{cover(x,'hybrid')} 家 | {cover(x,'spread')} 家 | "
                 f"{cover(x,'metric')} 家 | {n_hit_m}/{len(x['keyword_check'])} |")
    L += ["",
          "> 这道表是一次**逐步逼近根因**的记录：",
          "> hybrid 的覆盖数偏低 → 说明「取最像的 8 条」漏掉了公司；",
          "> spread 覆盖率上去了、要点却仍然全漏 → 说明瓶颈其实在「哪一节」；",
          "> metric 把候选锁到指标表这一节、每家公司取一块，两项才同时达标。",
          "> **注意 metric 返回的不是 8 块而是「每家一块」** —— 聚合题的材料量",
          "> 不该由 top-k 决定，应由题目要求覆盖的实体数决定。", "", "---", ""]
    for x in results:
        L += [f"## {x['id']}　[{x['type']}]", "", f"**问题**：{x['question']}", ""]
        if x.get("expect"):
            L += [f"**期望要点**：{x['expect']}", ""]
        if x.get("note"):
            L += [f"**出题意图**：{x['note']}", ""]
        pm = x.get("primary_mode", "hybrid")
        hg = x.get("heuristic_guess", "")
        agree = "一致" if hg == pm else f"**不一致（启发式猜成 {hg}）**"
        L += [f"**取用检索模式**：`{pm}`　（关键词启发式判定：{agree}）", ""]
        if x.get("keyword_check"):
            L += [f"**要点命中核对（{pm}）**", ""]
            for k in x["keyword_check"]:
                mark = "✅" if k["found"] else "❌"
                pos = "、".join(f"第{i}块" for i in k["found_in"]) or "未出现"
                L.append(f"- {mark} `{k['keyword']}` → {pos}")
            L.append("")
        L += [f"**回答**：{x['answer']['text']}", ""]
        for mode in MODES:
            L += [f"**{mode} 召回**", "",
                  "| # | 公司 | 报告期 | 页 | 章节 | 类型 | 向量排名 | BM25排名 | 片段 |",
                  "|---|---|---|---|---|---|---|---|---|"]
            for i, h in enumerate(x["hits"][mode], 1):
                L.append(f"| {i} | {h['company']} | {h['period']} | {h['page']} | "
                         f"{(h['section'] or '')[:18]} | {'表' if h['type']=='B' else '文'} | "
                         f"{h['rank_vec'] or '—'} | {h['rank_bm25'] or '—'} | "
                         f"{h['preview'][:60].replace('|','/')} |")
            L.append("")
        L += [f"**判定**：{x['verdict'] or '（待判）'}　"
              f"**错在哪**：{x['error_note'] or '（待填）'}", "", "---", ""]
    REPORT.write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
