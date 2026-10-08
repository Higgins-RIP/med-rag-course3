"""第 2 步：把 PDF 拆成「带页码、带章节、行列还原」的文本单元。

作业原文要求：「提取文字、**表格按行列还原**，切块带公司、章节、页码」。

三个关键设计：
  1. **表格单独抽**，用 PyMuPDF 的 find_tables()，输出成 markdown 管道表，
     行列关系不丢。财报表最怕的就是被拍平成一行字 —— 拍平之后
     「营业收入 100 亿」和「营业收入 100 亿」中间隔了 8 个数字，全乱套。
  2. **正文排除表格区**。按 bbox 把落在表格里的文本块剔掉，
     否则同一张表会在「正文」和「表格」里各出现一次，检索时挤占名额。
  3. **章节靠状态机跟踪**。PDF 没有章节结构，只能扫正文里的标题行，
     记住「当前在第几节」，往后所有页都继承，直到下一个标题出现。

输出：data/parsed/<code>_<期>.jsonl，一行一个单元。

用法：
    python src/parse_pdf.py            # 全部
    python src/parse_pdf.py 600276     # 指定
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pymupdf as fitz  # PyMuPDF

from settings import PARSED_DIR, DATA, fix_stdout  # noqa: E402

fix_stdout()

MANIFEST = DATA / "manifest.json"

# 章节标题：年报固定用「第X节」，再兜底常见的中文序号标题
RE_CHAPTER = re.compile(r"^\s*第\s*[一二三四五六七八九十百]+\s*节\s*\S.*$")
RE_NUMHEAD = re.compile(r"^\s*(?:[一二三四五六七八九十]+\s*[、.]|（\s*[一二三四五六七八九十]+\s*）)\s*\S.*$")
# 目录行：标题后面跟一串点号再跟页码，是目录不是正文，别当章节
RE_TOC = re.compile(r"[.·…]{4,}\s*\d+\s*$")


def table_to_md(rows: list[list]) -> str:
    """行列还原成 markdown 管道表。空单元格补空串，保持列数对齐。"""
    clean = [[("" if c is None else str(c).replace("\n", " ").strip()) for c in r] for r in rows]
    clean = [r for r in clean if any(r)]
    if not clean:
        return ""
    width = max(len(r) for r in clean)
    clean = [r + [""] * (width - len(r)) for r in clean]
    head, body = clean[0], clean[1:]
    out = ["| " + " | ".join(head) + " |",
           "| " + " | ".join(["---"] * width) + " |"]
    out += ["| " + " | ".join(r) + " |" for r in body]
    return "\n".join(out)


def rects_overlap(a, b) -> bool:
    return not (a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1])


def parse_one(pdf_path: Path, meta: dict) -> tuple[list[dict], dict]:
    doc = fitz.open(pdf_path)
    records: list[dict] = []
    section = ""            # 当前章节，逐页继承
    n_tables = n_text = 0

    for pno in range(doc.page_count):
        page = doc[pno]
        page_label = pno + 1

        # ---- 先抽表格，拿到它们占的矩形 ----
        tables_md: list[tuple[tuple, str]] = []
        try:
            finder = page.find_tables()
            for t in finder.tables:
                md = table_to_md(t.extract())
                if md.strip():
                    tables_md.append((tuple(t.bbox), md))
        except Exception:                       # noqa: BLE001 —— 个别页抽表会炸，跳过即可
            pass

        # ---- 正文：按块取，落进表格里的块剔掉 ----
        pieces: list[str] = []
        for blk in page.get_text("blocks"):
            x0, y0, x1, y1, txt = blk[0], blk[1], blk[2], blk[3], blk[4]
            if not txt.strip():
                continue
            if any(rects_overlap((x0, y0, x1, y1), bb) for bb, _ in tables_md):
                continue
            pieces.append(txt)

        body = "\n".join(pieces).strip()

        # ---- 章节状态机：只看正文前几行，避免把表格里的词当标题 ----
        for line in (body.splitlines()[:40] if body else []):
            s = line.strip()
            if not s or len(s) > 60 or RE_TOC.search(s):
                continue
            if RE_CHAPTER.match(s):
                section = s[:60]
                break
        else:
            # 没有「第X节」时，退而求其次认中文序号小标题
            for line in (body.splitlines()[:15] if body else []):
                s = line.strip()
                if 2 < len(s) <= 40 and RE_NUMHEAD.match(s) and not RE_TOC.search(s):
                    section = s[:60]
                    break

        base = {
            "company": meta["name"], "code": meta["code"],
            "period": meta["period"], "kind": meta["kind"],
            "file": pdf_path.name, "page": page_label,
            "section": section, "pages_total": doc.page_count,
        }

        if body:
            records.append({**base, "type": "text", "content": body})
            n_text += 1
        for i, (_, md) in enumerate(tables_md):
            records.append({**base, "type": "table", "table_index": i, "content": md})
            n_tables += 1

    doc.close()
    stats = {"pages": records[0]["pages_total"] if records else 0,
             "text_units": n_text, "tables": n_tables}
    return records, stats


def load_jobs() -> list[dict]:
    man = json.loads(MANIFEST.read_text(encoding="utf-8"))
    from settings import PDF_DIR
    jobs = []
    for code, rec in man.items():
        for kind, info in (rec.get("files") or {}).items():
            p = PDF_DIR / info["path"]
            if not p.exists():
                continue
            year = info["path"].split("_")[1][:4]
            jobs.append({
                "code": code, "name": rec["name"], "sub": rec.get("sub", ""),
                "kind": kind, "period": f"{year}{'年报' if kind == 'annual' else '半年报'}",
                "path": p,
            })
    return jobs


def main(argv: list[str]) -> int:
    jobs = load_jobs()
    if argv:
        jobs = [j for j in jobs if j["code"] in argv]
    print(f"待解析 {len(jobs)} 份 PDF\n")

    grand = {"pages": 0, "text_units": 0, "tables": 0}
    for j in jobs:
        out = PARSED_DIR / f"{j['code']}_{j['period']}.jsonl"
        t0 = time.time()
        recs, st = parse_one(j["path"], j)
        with open(out, "w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        for k in grand:
            grand[k] += st[k]
        print(f"  ✓ {j['code']} {j['name']:6s} {j['period']:8s} "
              f"{st['pages']:4d}页  正文{st['text_units']:4d}块  表{st['tables']:4d}张  "
              f"({time.time()-t0:.1f}s)")

    print(f"\n合计：{grand['pages']} 页，正文块 {grand['text_units']}，表格 {grand['tables']}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
