"""全局配置与路径。所有模块从这里取常量，不各自硬编码。"""
from __future__ import annotations

import os
import sys
from pathlib import Path

# ---- 路径 ----------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent          # med_rag/
SRC = ROOT / "src"
DATA = ROOT / "data"
PDF_DIR = DATA / "pdf"
PARSED_DIR = DATA / "parsed"
INDEX_DIR = DATA / "index"
EVAL_DIR = ROOT / "eval"
DOCS_DIR = ROOT / "docs"
LOGS_DIR = ROOT / "logs"

for _d in (PDF_DIR, PARSED_DIR, INDEX_DIR, EVAL_DIR, DOCS_DIR, LOGS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---- 语料口径 ------------------------------------------------------------
# 只取这两类定期报告，口径统一，方便跨公司对比。
REPORT_KINDS = {
    "年度报告": "annual",
    "半年度报告": "semi",
}

# 抓取年份窗口。今天是 2026-10，2025 年报 与 2026 半年报 均已披露。
SEARCH_BEGIN = "2025-01-01"
SEARCH_END = "2026-12-31"

# 目标报告（全部公司统一取同两期，跨公司对比才有意义）
TARGET_ANNUAL_YEAR = "2025"   # 2026-03~04 披露
TARGET_SEMI_YEAR = "2026"     # 2026-08 披露

# ---- 切块口径（照抄课件：800 字、重合 120） ------------------------------
CHUNK_SIZE = 800
CHUNK_OVERLAP = 120

# ---- 检索口径 ------------------------------------------------------------
TOP_K = 8              # 送进回答模型的块数
VEC_DIM = 1024         # Qwen3-Embedding-0.6B 原生维度
EMBED_MODEL = "Qwen/Qwen3-Embedding-0.6B"
MODEL_DIR = ROOT / "models" / "Qwen3-Embedding-0.6B-ONNX"   # ONNX int8 权重

# ---- 公网页（web/，纯静态，检索在浏览器里跑） ----------------------------
# 与上面那套**是两套独立的东西**，别混：
#   本机 Flask 版 = Qwen3-Embedding-0.6B（613MB / 1024 维 / 32K 上下文），索引在服务端建；
#   公网页       = bge-small-zh-v1.5（24MB / 512 维 / 512 token），索引在浏览器里建。
# 为什么必须两套：Vercel 的 Serverless 函数上限 250MB（解压后），613MB 的 Qwen 装不进去。
# 两套的索引、评测口径、准确率都独立，文档里必须分开陈述。
WEB_DIR = ROOT / "web"
WEB_MODEL_SUBDIR = "Xenova/bge-small-zh-v1.5"    # 必须与 HF 仓库同构，否则前端找不到
WEB_MODEL_DIR = WEB_DIR / "models" / WEB_MODEL_SUBDIR
WEB_VENDOR_DIR = WEB_DIR / "vendor"
WEB_DATA_DIR = WEB_DIR / "data"                  # 构建产物，gitignore
WEB_BUILD_DIR = WEB_DIR / "_build"               # npm 与分片中间态，gitignore

# 512 是 bge-small-zh 的硬上限（config.json 的 max_position_embeddings）。
# 我们 56% 的块超过 512 字，所以块要切成多个「跨度」分别编码，检索时取最大值
# —— 见 build_web.py 的说明。
WEB_SPAN_TOKENS = 512
WEB_SPAN_OVERLAP = 64
# bge-zh-v1.5 官方的查询指令。查询侧加、文档侧不加（非对称检索），
# 与本机 Qwen 版的 QUERY_INSTRUCTION 是同一个道理。
WEB_QUERY_PREFIX = "为这个句子生成表示以用于检索相关文章："

# ---- 运行开关 ------------------------------------------------------------
# HuggingFace 直连被墙，hf-mirror 通 —— 必须在 import transformers 之前设好。
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
# Windows 上避免 tokenizers 的多进程告警
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def load_env() -> None:
    """把 .env 里的键值读进 os.environ。已存在的环境变量优先，不覆盖。

    规矩（照抄课件 p.22）：密钥只从 .env 读，不写进代码、不进日志、不上屏。
    """
    env_path = ROOT / ".env"
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_STDOUT_FIXED = False


def fix_stdout() -> None:
    """Windows 控制台默认 GBK，打中文和 emoji 会炸。统一转 UTF-8。

    **必须幂等**：每个模块 import 时都会调一次。早先的实现是每次
    `sys.stdout = io.TextIOWrapper(sys.stdout.buffer, ...)` 包一层新的，
    结果是灾难性的：旧那层 TextIOWrapper 失去引用被 GC，而它析构时会
    **关掉底层的 buffer**，后面的 print 就炸 "I/O operation on closed file"。
    报错还发生在完全不相关的地方 —— 「单独跑某个脚本没事、一 import 别的模块就崩」，
    极难倒查。

    现在改成 `reconfigure()` **原地改**已有的 wrapper：不新建对象，
    也就没有「谁析构」的问题。这个 bug 换过两个马甲（先是不幂等，
    后是调用方自己包了 wrapper 被我们顶掉），原地改才真正根治。

    **必须行缓冲**：TextIOWrapper 默认块缓冲（8KB）。输出到终端时看不出来
    （TTY 自己会 flush），但一旦把日志重定向到文件（`> logs/xx.txt`），
    所有 print 全卡在缓冲区里 —— 跑几小时的建索引任务日志是空的，只能靠猜进度。
    """
    global _STDOUT_FIXED
    if _STDOUT_FIXED:
        return
    _STDOUT_FIXED = True
    import io
    for name in ("stdout", "stderr"):
        s = getattr(sys, name, None)
        if s is None:
            continue
        try:
            # 首选：原地改。连调用方自己包的 wrapper 也能安全处理。
            s.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
        except Exception:                          # noqa: BLE001
            # 兜底：某些被重定向的对象（如 pytest 的捕获流）没有 reconfigure
            if hasattr(s, "buffer"):
                setattr(sys, name, io.TextIOWrapper(
                    s.buffer, encoding="utf-8", errors="replace",
                    line_buffering=True))


load_env()
