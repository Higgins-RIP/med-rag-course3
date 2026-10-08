"""第 6 步：能提问、答案带出处的页面。

作业原文：「做一个能提问、答案带出处的页面」。「出处」要落到
**哪家公司、哪份报告、第几页、哪一节**——只写「来源：2025 年报」等于没写。

一个刻意的设计：**没有 API key 也能用**。
  拿不到 key 时，页面照常召回、照常把块和出处列出来，只是不生成那段话，
  并明确告诉你「未配置回答模型」。为什么这么做：本作业逐题记录的是
  「召回了哪些块、答对没有、错在哪」——**判对错靠召回，不靠措辞**。
  回答模型是最后一道工序，不该卡住前面所有验证。

启动：python src/app.py    然后开 http://127.0.0.1:8000
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from flask import Flask, jsonify, render_template, request  # noqa: E402

from settings import TOP_K, ROOT, fix_stdout  # noqa: E402
from retrieve import is_cross_company, shared  # noqa: E402

fix_stdout()

app = Flask(__name__, template_folder=str(Path(__file__).parent / "templates"))

DEEPSEEK_URL = "https://api.deepseek.com/chat/completions"
ANSWER_MODEL = os.environ.get("ANSWER_MODEL", "deepseek-chat")

SYSTEM_PROMPT = """你是医药行业研究员。规则：
1. 只依据"材料"回答，不得使用材料之外的知识，不得编造任何数字。
2. 每个论断后面必须标注来源编号，例如 [1] 或 [1][3]。
3. 材料不足以回答时，直接说"材料中没有相关信息"，不要猜。
4. 涉及金额时保留材料中的原始单位和口径（如"万元""元"），不要擅自换算。
5. 中文回答，简洁，先说结论再给依据。"""


def build_prompt(question: str, hits: list[dict]) -> str:
    blocks = []
    for i, h in enumerate(hits, 1):
        c = h["chunk"]
        blocks.append(
            f"[{i}] 公司：{c['company']}｜报告：{c['period']}｜第{c['page_start']}页"
            f"{'（表格）' if c['type'] == 'B' else ''}｜章节：{c['section'] or '未标注'}\n"
            f"{c['text']}"
        )
    return "材料：\n\n" + "\n\n---\n\n".join(blocks) + f"\n\n问题：{question}"


def call_llm(question: str, hits: list[dict]) -> dict:
    """调回答模型。没有 key 不报错，返回一个明确的"未配置"状态。"""
    key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not key:
        return {"ok": False, "reason": "no_key",
                "text": "（未配置回答模型：.env 里没有 DEEPSEEK_API_KEY。"
                        "下方是检索到的原文块，可据此人工判读。）"}
    try:
        import requests
        r = requests.post(
            DEEPSEEK_URL,
            headers={"Authorization": f"Bearer {key}",   # 只进请求头，不进日志、不上屏
                     "Content-Type": "application/json"},
            json={"model": ANSWER_MODEL, "temperature": 0.2,
                  "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                               {"role": "user", "content": build_prompt(question, hits)}]},
            timeout=(10, 120))
        if r.status_code != 200:
            # 注意：不回显响应体里的任何鉴权相关内容
            return {"ok": False, "reason": f"http_{r.status_code}",
                    "text": f"（回答模型返回 HTTP {r.status_code}，请检查 key 与配额。）"}
        data = r.json()
        return {"ok": True, "reason": "ok",
                "text": data["choices"][0]["message"]["content"],
                "usage": data.get("usage", {})}
    except Exception as e:                                    # noqa: BLE001
        return {"ok": False, "reason": type(e).__name__,
                "text": f"（回答模型调用失败：{type(e).__name__}）"}


def public_hit(h: dict) -> dict:
    c = h["chunk"]
    return {
        "chunk_id": c["chunk_id"], "company": c["company"], "code": c["code"],
        "period": c["period"], "page": c["page_start"], "page_end": c["page_end"],
        "section": c["section"], "type": c["type"], "text": c["text"],
        "rank_vec": h["rank_vec"], "rank_bm25": h["rank_bm25"],
        "score_sim": h["score_sim"], "score_bm25": h["score_bm25"], "rrf": h["rrf"],
    }


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/stats")
def api_stats():
    r = shared()
    by_co: dict[str, int] = {}
    for c in r.chunks:
        by_co[c["company"]] = by_co.get(c["company"], 0) + 1
    return jsonify({
        "n_chunks": len(r.chunks),
        "n_tables": sum(1 for c in r.chunks if c["type"] == "B"),
        "companies": sorted(by_co.items(), key=lambda x: -x[1]),
        "has_vectors": r.vecs is not None,
        "has_bm25": r.bm25 is not None,
        "has_answer_model": bool(os.environ.get("DEEPSEEK_API_KEY", "").strip()),
        "answer_model": ANSWER_MODEL,
    })


@app.route("/api/ask", methods=["POST"])
def api_ask():
    body = request.get_json(force=True, silent=True) or {}
    q = (body.get("question") or "").strip()
    if not q:
        return jsonify({"error": "问题为空"}), 400
    k = int(body.get("k") or TOP_K)
    mode = body.get("mode") or "auto"
    if mode not in ("auto", "hybrid", "vector", "bm25", "spread", "metric"):
        mode = "auto"
    # auto：跨公司聚合题走 metric（锁指标表 + 每家一块），其余走 hybrid。
    # 为什么不用 spread：实测它只把公司覆盖率提上去了，给回的还是各家随机页面，
    # 3 道跨公司题的期望数字一块都没召回。metric 才是对症的。
    # 判定错也不会答错 —— 单公司题被打散只是材料里多几条无关的，
    # 少的是「唯一正确那块被稀释」的风险；反过来漏判则退回 hybrid，本来就是对的。
    cross = is_cross_company(q)
    if mode == "auto":
        mode = "metric" if cross else "hybrid"

    hits = shared().search(q, k=k, mode=mode)
    ans = call_llm(q, hits) if body.get("generate", True) else {"ok": False,
                                                                "reason": "skipped",
                                                                "text": "（未生成回答）"}
    return jsonify({"question": q, "mode": mode, "auto_cross": cross, "k": k,
                    "answer": ans, "hits": [public_hit(h) for h in hits]})


@app.route("/api/scatter")
def api_scatter():
    """文本块散点图数据：1024 维压到 2 维。用 numpy 的 SVD 做 PCA，不引 sklearn。"""
    cache = ROOT / "data" / "index" / "scatter.json"
    if cache.exists():
        return jsonify(json.loads(cache.read_text(encoding="utf-8")))
    r = shared()
    if r.vecs is None:
        return jsonify({"error": "没有向量索引"}), 404
    import numpy as np
    idx = np.arange(len(r.chunks))
    if len(idx) > 6000:                       # 太多点了，页面画不动，均匀抽稀
        idx = idx[:: max(1, len(idx) // 6000)]
    X = r.vecs[idx].astype("float64")
    X -= X.mean(axis=0)
    U, S, _ = np.linalg.svd(X, full_matrices=False)
    xy = U[:, :2] * S[:2]
    pts = [{"x": round(float(xy[i, 0]), 4), "y": round(float(xy[i, 1]), 4),
            "co": r.chunks[j]["company"], "pg": r.chunks[j]["page_start"],
            "t": r.chunks[j]["text"][:60]} for i, j in enumerate(idx)]
    var = float((S[:2] ** 2).sum() / (S ** 2).sum())
    out = {"n": len(pts), "n_total": len(r.chunks), "explained": round(var, 4),
           "points": pts}
    cache.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    return jsonify(out)


if __name__ == "__main__":
    print("预热检索器 ...")
    shared()
    app.run(host="127.0.0.1", port=8000, debug=False)
