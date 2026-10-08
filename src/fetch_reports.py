"""第 1 步：从巨潮资讯网拉取每家公司的定期报告全文 PDF。

数据源说明（写在报告里要用）：
  上交所自建的公告查询接口（query.sse.com.cn）对本机一律返回空集，
  带 cookie 访问首页再查也一样。因此改走**巨潮资讯网**——
  它是证监会指定的信息披露平台，上交所上市公司在此同步披露，
  用 column=sse 锁定上交所栏目。PDF 实体来自 static.cninfo.com.cn，是官方原件。

用法：
    python src/fetch_reports.py              # 全部 16 家
    python src/fetch_reports.py 600276 600436   # 只跑指定几家
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from settings import (TARGET_ANNUAL_YEAR, TARGET_SEMI_YEAR, SEARCH_BEGIN,  # noqa: E402
                      SEARCH_END, PDF_DIR, DATA, fix_stdout)
from net import post, get, GiveUp  # noqa: E402
from companies import COMPANIES, CNINFO_TOPSEARCH  # noqa: E402

fix_stdout()

QUERY_URL = "http://www.cninfo.com.cn/new/hisAnnouncement/query"
STATIC = "http://static.cninfo.com.cn/"
MANIFEST = DATA / "manifest.json"
ORGID_CACHE = DATA / "orgids.json"

SEARCH_H = {
    "Referer": "http://www.cninfo.com.cn/new/index",
    "X-Requested-With": "XMLHttpRequest",
    "Content-Type": "application/x-www-form-urlencoded; charset=UTF-8",
}


def resolve_orgids(codes: list[str]) -> dict[str, str]:
    """查每家公司的巨潮 orgId 并缓存。

    为什么要查：orgId 有三种形态（见 companies.py 注释），拼不出来。
    拼错的后果不是报错，而是**静默返回全站结果或空集** —— 最难查的那种 bug。
    """
    cache = json.loads(ORGID_CACHE.read_text(encoding="utf-8")) if ORGID_CACHE.exists() else {}
    for code in codes:
        if cache.get(code):
            continue
        r = post(CNINFO_TOPSEARCH, data={"keyWord": code, "maxNum": "10"},
                 headers=SEARCH_H, timeout=(8, 25))
        hits = r.json()
        for h in (hits if isinstance(hits, list) else [hits]):
            if isinstance(h, dict) and str(h.get("code")) == code and h.get("orgId"):
                cache[code] = h["orgId"]
                break
        else:
            print(f"  ! {code} 查不到 orgId")
    ORGID_CACHE.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")
    return cache

H = {
    "Referer": "http://www.cninfo.com.cn/new/commonUrl?url=disclosure/list/notice",
    "X-Requested-With": "XMLHttpRequest",
    "Content-Type": "application/x-www-form-urlencoded; charset=UTF-8",
}

TAG_RE = re.compile(r"<[^>]+>")


def clean_title(t: str) -> str:
    """去掉搜索结果里的 <em> 高亮标签和空白。"""
    return TAG_RE.sub("", t or "").replace("　", "").strip()


def query(code: str, orgid: str, key: str) -> list[dict]:
    data = {
        "pageNum": "1", "pageSize": "50", "column": "sse",
        "tabName": "fulltext", "plate": "",
        "stock": f"{code},{orgid}",
        "searchkey": key, "secid": "", "category": "",
        "trade": "", "seDate": f"{SEARCH_BEGIN}~{SEARCH_END}",
        "sortName": "", "sortType": "", "isHLtitle": "true",
    }
    r = post(QUERY_URL, data=data, headers=H, timeout=(8, 40))
    return (r.json().get("announcements") or [])


def pick(code: str, orgid: str, kind: str) -> dict | None:
    """在一堆公告里挑出**全文正本**。

    挑法：规范化标题后必须以目标串结尾，允许尾巴是「（更正后）」。
      - 年报：`2025年年度报告` 结尾，且不含「半年度」（否则会把半年报当年报）
      - 半年报：`2026年半年度报告` 结尾
    用 `$` 锚定，天然排除「摘要」「问询函回复」「确认意见」这些尾巴。

    若同一年度既有原版又有「（更正后）」，**优先取更正版** —— 原版已被公司自己作废，
    拿作废版当语料，建出来的知识库从源头就是错的。
    """
    if kind == "annual":
        year, suffix, key = TARGET_ANNUAL_YEAR, "年度报告", "年度报告"
    else:
        year, suffix, key = TARGET_SEMI_YEAR, "半年度报告", "半年度报告"

    # 尾缀允许三种：空 / 「全文」/「（更正后）」——各家叫法不统一，实测都出现过。
    # 恒瑞：「2025年年度报告」；圣湘：「2025年年度报告全文」；药明康德：「2026年半年度报告（更正后）」
    want = re.compile(rf"{year}年{suffix}(全文|（更正后）|\(更正后\)|全文（更正后）)?$")
    cands = []
    for a in query(code, orgid, key):
        t = clean_title(a.get("announcementTitle", ""))
        if not want.search(t):
            continue
        if kind == "annual" and "半年度报告" in t:
            continue                      # 「2025年半年度报告」不该当年报
        if a.get("adjunctUrl"):
            cands.append({"title": t, "url": a["adjunctUrl"],
                          "time": a.get("announcementTime"),
                          "corrected": "更正" in t})
    if not cands:
        return None
    # 更正版优先；同优先级取标题最短的（正本通常比各种补充文件短）
    return sorted(cands, key=lambda c: (not c["corrected"], len(c["title"])))[0]


def download(url: str, dest: Path) -> int:
    r = get(STATIC + url, timeout=(10, 180), stream=True, tries=4)
    r.raise_for_status()
    tmp = dest.with_suffix(dest.suffix + ".part")
    n = 0
    with open(tmp, "wb") as f:
        for chunk in r.iter_content(1 << 16):
            f.write(chunk)
            n += len(chunk)
    tmp.replace(dest)
    return n


def main(argv: list[str]) -> int:
    codes = [c for c in argv if c in COMPANIES] or list(COMPANIES)
    manifest: dict[str, dict] = {}
    if MANIFEST.exists():
        manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))

    print(f"解析 {len(codes)} 家公司的巨潮 orgId ...")
    orgids = resolve_orgids(codes)

    ok = fail = 0
    for code in codes:
        if not orgids.get(code):
            print(f"  ✗ {code} {COMPANIES[code]['name']:6s} 无 orgId，跳过")
            fail += 2
            continue
        rec = manifest.setdefault(code, {"name": COMPANIES[code]["name"],
                                         "sub": COMPANIES[code]["sub"], "files": {}})
        rec["orgId"] = orgids[code]
        for kind in ("annual", "semi"):
            year = TARGET_ANNUAL_YEAR if kind == "annual" else TARGET_SEMI_YEAR
            fname = f"{code}_{year}{'年报' if kind == 'annual' else '半年报'}.pdf"
            dest = PDF_DIR / fname
            if dest.exists() and dest.stat().st_size > 100_000:
                print(f"  ~ {code} {COMPANIES[code]['name']:6s} {kind:6s} 已在本地，跳过")
                rec["files"].setdefault(kind, {})["path"] = fname
                ok += 1
                continue
            try:
                hit = pick(code, orgids[code], kind)
                if not hit:
                    print(f"  ✗ {code} {COMPANIES[code]['name']:6s} {kind:6s} 巨潮没找到正本")
                    fail += 1
                    continue
                n = download(hit["url"], dest)
                rec["files"][kind] = {"path": fname, "title": hit["title"],
                                      "source": STATIC + hit["url"], "bytes": n,
                                      "corrected": hit["corrected"]}
                print(f"  ✓ {code} {COMPANIES[code]['name']:6s} {kind:6s} "
                      f"{n/1e6:6.2f}MB  {hit['title']}")
                ok += 1
            except GiveUp as e:
                print(f"  ✗ {code} {COMPANIES[code]['name']:6s} {kind:6s} 网络失败：{e}")
                fail += 1
            except Exception as e:                       # noqa: BLE001
                print(f"  ✗ {code} {COMPANIES[code]['name']:6s} {kind:6s} "
                      f"{type(e).__name__}: {str(e)[:100]}")
                fail += 1

    MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    total = sum(f.stat().st_size for f in PDF_DIR.glob("*.pdf"))
    print(f"\n完成：成功 {ok}，失败 {fail}；本地 PDF 共 "
          f"{len(list(PDF_DIR.glob('*.pdf')))} 份、{total/1e6:.1f}MB")
    print(f"清单：{MANIFEST}")
    return 0 if fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
