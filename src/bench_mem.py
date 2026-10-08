"""基准之二：内存。**上次就是栽在只测速度上。**

speed 决定了要多久，memory 决定了**能不能开那么多进程** ——
而后者的天花板更低。实测 4 个 worker 就吃掉 17GB，8 个会把 32GB 机器撑爆。

这里量两件事：
  1. 单个进程的常驻内存（开/关 ORT 的 CPU 内存池各多少）
  2. 关掉内存池之后速度掉多少（如果掉得不多，就能多开进程，净赚）

用法：python src/bench_mem.py
"""
from __future__ import annotations

import ctypes
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from settings import INDEX_DIR, fix_stdout  # noqa: E402

fix_stdout()


def rss_mb() -> float:
    """本进程常驻内存。Windows 上 GetProcessMemoryInfo 比读 wmic 快得多。"""

    class PMC(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t)]

    pmc = PMC()
    pmc.cb = ctypes.sizeof(PMC)
    k32 = ctypes.windll.kernel32
    # **必须显式声明 restype**：GetCurrentProcess 返回的是 HANDLE（指针），
    # 不声明的话 ctypes 默认按 c_int 处理，64 位下高位被截断成野句柄，
    # 后面所有调用静默失败、内存读出来是 0。
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    h = k32.GetCurrentProcess()
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p,
                                           ctypes.c_ulong]
    psapi.GetProcessMemoryInfo.restype = ctypes.c_int
    if not psapi.GetProcessMemoryInfo(h, ctypes.byref(pmc), pmc.cb):
        return -1.0
    return pmc.WorkingSetSize / 2**20


def load_texts(n: int = 24) -> list[str]:
    out = []
    with open(INDEX_DIR / "chunks.jsonl", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line)["embed_text"])
                if len(out) >= n:
                    break
    return out


def trial(mem_arena: bool, threads: int, texts: list[str]) -> tuple[float, float, float]:
    import gc

    from embedder import Qwen3Embedder

    base = rss_mb()
    t0 = time.time()
    e = Qwen3Embedder(threads=threads, mem_arena=mem_arena)
    load_s = time.time() - t0
    after_load = rss_mb()

    t0 = time.time()
    e.encode_documents(texts, batch_size=8, max_tokens=3072)
    enc_s = time.time() - t0
    after_enc = rss_mb()
    del e
    gc.collect()
    return after_enc, after_load, enc_s


def main() -> int:
    texts = load_texts()
    chars = sum(len(t) for t in texts)
    print(f"样本 {len(texts)} 块 / {chars/1e3:.0f} k-char\n")
    for arena in (True, False):
        used, loaded, secs = trial(arena, 2, texts)
        tag = "开" if arena else "关"
        rate = len(texts) / secs
        print(f"  内存池{tag}：编码后常驻 {used:6.0f}MB（加载完 {loaded:.0f}MB）"
              f"  用时 {secs:5.1f}s  {rate:5.2f} 块/秒")
        print(f"            → 32GB 机器按留 8GB 给系统算，最多开 "
              f"{int(24*1024/used)} 个进程，合计约 "
              f"{int(24*1024/used)*rate:.1f} 块/秒")
    return 0


if __name__ == "__main__":
    sys.exit(main())
