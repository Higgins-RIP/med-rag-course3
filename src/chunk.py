"""第 3 步：切块 —— 800 字、重合 120（照抄课件的口径），带公司/章节/页码。

两个不显然的设计：

1. **页码靠字符偏移倒推，不靠「这一页够不够 800 字」。**
   如果按页切，页码是准的但块长忽长忽短，长页被截断、短页成碎片；
   如果跨页合并再切，块长对了但**引文指不到具体页**——作业要「答案带出处」，
   出处粗到「某份年报」就废了。做法：把整份文档拼成一条字符流，同时记下
   每个字符属于第几页；滑窗切完，用窗口两端偏移反查起止页。两头都占。

2. **表格不参与滑窗，整张独立成块。**
   财报表被滑窗拦腰截断，表头就丢了，剩下的数字没有列名，等于废数据。
   所以表格原样整块保留；只有当单张表超过 MAX_TABLE 才按行分组，且每组都补表头。

3. **检索用的文本加抬头。**
   `embed_text` = 「公司｜报告期｜章节｜页码」+ 正文，而 `text` 是纯正文。
   为什么要加：跨公司提问（「谁研发投入最高」）时，块里往往只有数字没有公司名，
   向量和 BM25 都召不回它。抬头只用于检索，引用和展示仍用干净的 `text`。

输出：data/index/chunks.jsonl
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from settings import (CHUNK_SIZE, CHUNK_OVERLAP, PARSED_DIR, INDEX_DIR,  # noqa: E402
                      fix_stdout)

fix_stdout()

MAX_TABLE = 3000        # 单张表超过这个长度就按行分组，避免一个块塞几千字
PAGE_SEP = "\n"         # 拼字符流时页与页的分隔

# 页眉页脚：每页都出现，不剥掉的话 BM25 会把「XX公司2026年半年度报告」当成
# 高频词反复计数，真正有区分度的词反而被稀释。实测每份年报重复 200~400 次。
RE_PAGENUM = re.compile(r"^\s*\d{1,4}\s*/\s*\d{1,4}\s*$")          # 42 / 222
RE_BARE_NUM = re.compile(r"^\s*\d{1,3}\s*$")                        # 光是页码
RE_RUNHEAD = re.compile(r"(年度报告|半年度报告)")


def strip_noise(lines: list[str], company: str) -> list[str]:
    """剥掉页眉页脚。只按**模式**剥，不按出现频率剥——

    频率法会把「单位：元」这种真有用的重复行也误杀，
    模式法只针对页码和「公司名+报告期」这种确定是页眉的行。
    """
    out = []
    for ln in lines:
        s = ln.strip()
        if not s:
            out.append(ln)
        elif RE_PAGENUM.match(s) or RE_BARE_NUM.match(s):
            continue
        elif len(s) < 45 and RE_RUNHEAD.search(s) and company in s:
            continue
        else:
            out.append(ln)
    return out


def load_records(path: Path) -> list[dict]:
    recs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                recs.append(json.loads(line))
    recs.sort(key=lambda r: (r["page"], 0 if r["type"] == "text" else 1))
    return recs


def split_table(md: str, head_hint: str) -> list[str]:
    """表格超长时按行分组，**每组都补上表头**，否则第二组开始的数字没有列名。"""
    lines = md.splitlines()
    if len(md) <= MAX_TABLE or len(lines) < 3:
        return [md]
    header, body = lines[:2], lines[2:]          # 前两行是表头 + 分隔线
    groups, cur, size = [], [], 0
    for ln in body:
        if size + len(ln) > MAX_TABLE and cur:
            groups.append("\n".join(header + cur))
            cur, size = [], 0
        cur.append(ln)
        size += len(ln) + 1
    if cur:
        groups.append("\n".join(header + cur))
    return groups


def chunk_document(path: Path) -> list[dict]:
    recs = load_records(path)
    if not recs:
        return []
    head = recs[0]
    base = {k: head[k] for k in ("company", "code", "period", "kind")}

    # ---- 正文拼成字符流，同时记录每段字符属于第几页、属于哪一节 ----
    parts: list[str] = []
    page_of: list[int] = []          # 与字符流等长：下标 -> 页码
    section_of: list[str] = []       # 与字符流等长：下标 -> 章节
    for r in recs:
        if r["type"] != "text":
            continue
        txt = (r["content"] or "").strip()
        if not txt:
            continue
        txt = "\n".join(strip_noise(txt.splitlines(), base["company"])).strip()
        if not txt:
            continue
        if parts:
            parts.append(PAGE_SEP)
            page_of.extend([r["page"]] * len(PAGE_SEP))
            section_of.extend([r["section"]] * len(PAGE_SEP))
        parts.append(txt)
        page_of.extend([r["page"]] * len(txt))
        section_of.extend([r["section"]] * len(txt))

    stream = "".join(parts)
    step = CHUNK_SIZE - CHUNK_OVERLAP
    out: list[dict] = []
    seq = 0

    def add(kind_tag: str, text: str, p_start: int, p_end: int, sec: str) -> None:
        nonlocal seq
        seq += 1
        emb = f"公司：{base['company']} ｜ 报告期：{base['period']} ｜ " \
              f"章节：{sec or '未标注'} ｜ 第{p_start}页\n{text}"
        out.append({
            "chunk_id": f"{base['code']}_{base['period']}_{kind_tag}{seq:05d}",
            **base,
            "type": kind_tag, "page_start": p_start, "page_end": p_end,
            "section": sec, "n_chars": len(text),
            "text": text, "embed_text": emb,
        })

    # ---- 正文滑窗 ----
    pos = 0
    while pos < len(stream):
        seg = stream[pos:pos + CHUNK_SIZE]
        if not seg.strip():
            pos += step
            continue
        p_start = page_of[pos]
        p_end = page_of[min(pos + len(seg) - 1, len(page_of) - 1)]
        sec = section_of[pos] or ""
        add("T", seg.strip(), p_start, p_end, sec)
        if pos + CHUNK_SIZE >= len(stream):
            break
        pos += step

    # ---- 表格整张成块 ----
    for r in recs:
        if r["type"] != "table":
            continue
        body = (r["content"] or "").strip()
        if not body:
            continue
        for piece in split_table(body, body.splitlines()[0]):
            add("B", piece, r["page"], r["page"], r["section"] or "")

    return out


def main(argv: list[str]) -> int:
    files = sorted(PARSED_DIR.glob("*.jsonl"))
    if argv:
        files = [f for f in files if any(a in f.name for a in argv)]
    print(f"切块口径：{CHUNK_SIZE} 字 / 重合 {CHUNK_OVERLAP}\n")

    all_chunks: list[dict] = []
    for f in files:
        ch = chunk_document(f)
        n_t = sum(1 for c in ch if c["type"] == "T")
        n_b = sum(1 for c in ch if c["type"] == "B")
        all_chunks.extend(ch)
        print(f"  ✓ {f.stem:22s} 共{len(ch):5d} 块（正文{n_t:5d} / 表{n_b:4d}）")

    out = INDEX_DIR / "chunks.jsonl"
    with open(out, "w", encoding="utf-8") as fh:
        for c in all_chunks:
            fh.write(json.dumps(c, ensure_ascii=False) + "\n")

    tot = sum(c["n_chars"] for c in all_chunks)
    print(f"\n合计 {len(all_chunks)} 块，{tot/1e4:.1f} 万字，平均 {tot/max(len(all_chunks),1):.0f} 字/块")
    print(f"输出：{out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
