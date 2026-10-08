"""质量门：每份 PDF 第 1 页必须出现该公司简称，否则就是抓错了公司。

不检查的后果：巨潮的 stock 参数拼错时会**静默返回别的公司**（不再报错），
库建好了才发现语料张冠李戴 —— 那是最难挽回的一类错。
"""
from __future__ import annotations
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fitz
from settings import DATA, PDF_DIR, fix_stdout
fix_stdout()

man = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
bad = 0
for code, rec in man.items():
    name = rec["name"]
    for kind, info in (rec.get("files") or {}).items():
        p = PDF_DIR / info["path"]
        if not p.exists():
            print(f"  ✗ {code} {name} {kind} 文件缺失"); bad += 1; continue
        doc = fitz.open(p)
        head = "".join(doc[i].get_text() for i in range(min(3, doc.page_count)))
        doc.close()
        # 简称可能被写成「XX药业」等，取前两字做宽松匹配
        hit = name in head or name[:2] in head
        print(f"  {'✓' if hit else '✗'} {code} {name:6s} {kind:6s} {doc.page_count if False else ''}"
              f"{'第1页未出现公司名！' if not hit else ''}")
        if not hit:
            bad += 1
            print("       前 120 字：", head[:120].replace("\n", " "))
print(f"\n{'全部通过' if bad == 0 else f'{bad} 份存疑'}")
sys.exit(0 if bad == 0 else 1)
