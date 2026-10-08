"""基准测试：怎么把 14109 块的编码跑得最快。

起因：单进程 20 线程跑出 **1.3 块/秒**，14109 块要 3 小时。
而 embedder 自测里短句有 93.9 块/秒 —— 差 70 倍不是模型慢，
是**序列长度**：自测句 12 字，真实块中位 741 字。
FFN 计算量随 token 数线性涨，注意力随平方涨。

要验证两件事：
  1. 多进程 + 少线程，是否比单进程 + 多线程快？
     经验上 ORT 的线程池在 20 线程时扩展性掉得厉害（同步开销 > 收益），
     而 Python 侧（tokenize、组 batch）是串行的，多进程能绕开。
  2. 按长度分桶组 batch，能省多少？
     batch 内要 pad 到最长，长短混装时短块白算。

用法：python src/bench_embed.py
"""
from __future__ import annotations

import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from settings import INDEX_DIR, fix_stdout  # noqa: E402

fix_stdout()

N_SAMPLE = 32
BATCH = 16

# 这台机器不是我们的 —— 用户还要用。硬性上限：最多占一半逻辑核。
# 而且进程优先级压到 BELOW_NORMAL，让前台交互永远抢得过我们。
CPU_BUDGET = 10


def go_low_priority() -> None:
    """把自己降到低于正常优先级。用户干活时我们自动让路，不用他手动关我们。"""
    try:
        import ctypes
        BELOW_NORMAL_PRIORITY_CLASS = 0x00004000
        ctypes.windll.kernel32.SetPriorityClass(
            ctypes.windll.kernel32.GetCurrentProcess(), BELOW_NORMAL_PRIORITY_CLASS)
    except Exception:                              # noqa: BLE001
        pass


def sample_texts(n: int = N_SAMPLE, seed: int = 7) -> list[str]:
    """均匀采样，保留真实长度分布（不要取前 n 个，前 n 个全是封面目录）。"""
    import random
    texts = []
    with open(INDEX_DIR / "chunks.jsonl", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                texts.append(json.loads(line)["embed_text"])
    random.Random(seed).shuffle(texts)
    return texts[:n]


def padding_waste(texts: list[str]) -> None:
    """算分桶前后的 pad 浪费，纯统计不跑模型。"""
    import numpy as np
    from embedder import Qwen3Embedder  # noqa: F401  仅为确认可 import

    def cost(order):
        # 用「字符数」近似 token 数（中文块里 1 字≈1 token，抬头部分是 ASCII 会高估，
        # 但两边用同一个近似，比值仍然可信）
        tot = 0
        for i in range(0, len(order), BATCH):
            grp = order[i:i + BATCH]
            tot += max(len(t) for t in grp) * len(grp)
        return tot

    raw = [len(t) for t in texts]
    naive = cost(texts)
    bucket = cost(sorted(texts, key=len))
    print(f"  pad 浪费：原顺序 {naive/1e3:.0f} k-char  →  长度分桶 {bucket/1e3:.0f} k-char"
          f"  （省 {100*(1-bucket/naive):.0f}%）")
    print(f"  块长 中位 {sorted(raw)[len(raw)//2]}  max {max(raw)}")


def _worker(args) -> float:
    pid, threads, texts = args
    import os
    go_low_priority()
    # 每个子进程都要限线程，否则 N 个进程 × 20 线程 = 20N 线程在 20 核上打架
    os.environ["OMP_NUM_THREADS"] = str(threads)
    from embedder import Qwen3Embedder
    e = Qwen3Embedder(threads=threads)
    t0 = time.time()
    e.encode_documents(texts, batch_size=BATCH)
    return time.time() - t0


def run_config(nproc: int, threads: int, texts: list[str]) -> float:
    """nproc 个进程并行，每个进程处理 texts 的一段。返回墙钟时间。"""
    import math
    per = math.ceil(len(texts) / nproc)
    payload = [(i, threads, texts[i * per:(i + 1) * per]) for i in range(nproc)]
    payload = [(i, t, tx) for i, t, tx in payload if tx]
    with mp.Pool(len(payload)) as pool:
        t0 = time.time()
        pool.map(_worker, payload)
        return time.time() - t0


def main() -> int:
    import os
    go_low_priority()
    ncpu = os.cpu_count() or 8
    texts = sample_texts()
    total_chars = sum(len(t) for t in texts)
    print(f"CPU {ncpu} 逻辑核，采样 {len(texts)} 块（{total_chars/1e3:.0f} k-char，"
          f"均 {total_chars/len(texts):.0f} 字/块）\n")

    print("【A】batch 内 pad 浪费")
    padding_waste(texts)
    print()

    print(f"【B】进程数 × 线程数（样本按长度分桶，总线程 ≤ {CPU_BUDGET}）")
    texts = sorted(texts, key=len)
    best = None
    # 把总线程数固定成 CPU_BUDGET，只变「分几个进程」——这样比出来的
    # 纯粹是并行结构的好坏，不是线程多少的好坏。
    for nproc, threads in [(1, CPU_BUDGET), (2, CPU_BUDGET // 2),
                           (5, 2), (CPU_BUDGET, 1)]:
        if nproc * threads > CPU_BUDGET or nproc > ncpu:
            continue
        try:
            dt = run_config(nproc, threads, texts)
        except Exception as e:                     # noqa: BLE001
            print(f"  {nproc} 进程 × {threads} 线程：失败 {type(e).__name__}: {e}")
            continue
        rate = len(texts) / dt
        eta = 14109 / rate / 60
        print(f"  {nproc} 进程 × {threads:2d} 线程：{dt:6.2f}s  {rate:6.2f} 块/秒"
              f"   全量预计 {eta:5.1f} 分")
        if best is None or rate > best[0]:
            best = (rate, nproc, threads)

    if best:
        rate, nproc, threads = best
        print(f"\n  最优：{nproc} 进程 × {threads} 线程 = {rate:.2f} 块/秒，"
              f"全量 14109 块约 {14109/rate/60:.0f} 分钟")
    return 0


if __name__ == "__main__":
    sys.exit(main())
