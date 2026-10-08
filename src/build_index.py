"""第 4 步：建索引 —— 向量（Qwen3-Embedding-0.6B）+ BM25（jieba 分词）。

为什么两条都要（作业原文要求「建向量**加** BM25 索引」）：
  向量擅长「意思对上了但字不一样」——问「研发投入」能召回「研究与开发费用」；
  但它对**精确串**不敏感：「600276」「2025」「3.2 亿元」这类，向量会糊。
  BM25 正好相反。两者互补，所以课件说「混合检索」。

模型路线（照抄课件对「半年报库」的原配组合）：
  向量 = Qwen3-Embedding-0.6B，本机 CPU 跑，1024 维，Apache-2.0。
  选它的理由：语料不出本机、免费。
  注意：**它很慢**。14109 个 800 字块的编码量约 9.1M token，
  在这台 i7-12700 上按「最多占一半 CPU」的预算实测要 3~4 小时。
  所以本文件做了两件事，下面各有说明：多进程分片、断点续跑。

-------------------------------- 并行结构 --------------------------------
实测（src/bench_embed.py，32 块真实样本、总线程固定为 10）：

    1 进程 × 10 线程    0.72 块/秒
    2 进程 ×  5 线程    0.68 块/秒
    5 进程 ×  2 线程    1.10 块/秒    ← 最优
   10 进程 ×  1 线程    0.80 块/秒

结论反直觉：**进程越多线程越少反而快**。原因是 ORT 的线程池在 10 线程时
同步开销吃掉了收益，而 Python 侧（tokenize、组 batch、抄 numpy）是串行的，
多进程正好把这段也并行了。

**但基准测试只量了速度，没量内存 —— 而内存先崩。**
真拿 5×2 跑全量，5 个进程各吃 4~5GB，32GB 的机器被打到 98%，
只剩 0.6GB 可用，眼看要进交换区。这不是「慢一点」的问题：
用户明说了这台机器他还要用，内存打满他一开浏览器就卡。
降到 4×2（占 8/20 核，比「留一半」的要求还保守）并把每批 token 预算
从 4096 降到 3072 后，可用内存稳定在 12GB 上下。
**教训：调并发只测吞吐是会翻车的，内存/句柄这些「非速度」指标同样是一等公民。**

------------------------------ 为什么必须能续跑 ------------------------------
3~4 小时的活，任何一次断网/手滑/系统更新都会让它归零。
做法：把块按**长度排序**后切成很多小任务（每任务 ~256 块），
   （按长度排序是为了让同一批里的块长短接近，padding 浪费小）
每个任务算完立刻把向量存成 data/index/vec_shards/task_XXXXX.npy。
重跑时先看哪些分片已经在，跳过去。最后统一拼回**原始顺序**（order 存在
data/index/vec_order.json），这样 chunks.jsonl 的行号始终对得上向量行号。

用法：
    python src/build_index.py                 # 全量（向量 + BM25）
    python src/build_index.py --bm25-only     # 只建 BM25（几秒钟，先让页面能用）
    python src/build_index.py --vectors-only  # 只建向量

    # 用户在用这台机器时（默认）：占一半 CPU，且低于正常优先级
    python src/build_index.py --vectors-only --cpu-budget 10 --priority low

    # 机器空出来了，用满（i7-12700 = 8 个 P 核 + 4 个 E 核）
    python src/build_index.py --vectors-only --workers 8 --threads 3 \
        --cpu-budget 99 --priority high

注意 `--cpu-budget` 是硬闸门：进程×线程超过它就会被自动砍进程数。
空跑全量时把它调大，否则会一直按一半的预算跑。

**中断了直接重跑同一条命令即可**：已算完的分片会跳过，只补没算的。
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import pickle
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from settings import INDEX_DIR, fix_stdout  # noqa: E402

fix_stdout()

CHUNKS = INDEX_DIR / "chunks.jsonl"
EMB_NPY = INDEX_DIR / "embeddings.npy"
BM25_PKL = INDEX_DIR / "bm25.pkl"
SHARD_DIR = INDEX_DIR / "vec_shards"
ORDER_JSON = INDEX_DIR / "vec_order.json"

TASK_SIZE = 256         # 每个分片多少块：太大则断点粒度粗，太小则调度开销大
DEFAULT_WORKERS = 4     # 见下面「为什么不是 5」——内存先崩，不是 CPU
DEFAULT_THREADS = 2
MAX_TOKENS = 3072       # 每批的 token 预算上界，卡住激活内存（见 embedder.encode_documents）

_PUNCT = re.compile(r"^[\s\W_]+$", re.UNICODE)


PRIORITY_CLASSES = {
    "low": 0x00004000,          # BELOW_NORMAL：用户在用机器时默认
    "normal": 0x00000020,
    "high": 0x00008000,         # ABOVE_NORMAL：机器空出来了再上
}
_PRIORITY = "low"


def set_priority(level: str | None = None) -> None:
    """设进程优先级。

    这台机器不是我们的，是用户的。所以默认 `low`：
    线程数限制是硬上限，优先级是软保证 —— 他开个软件、看个视频，
    系统先满足他，我们自动往后排。

    但要注意**低优先级在机器有负载时会掉得非常多**（实测吞吐能差好几倍），
    所以机器空出来时应该显式调高，别白等。
    """
    try:
        import ctypes
        k32 = ctypes.windll.kernel32
        k32.SetPriorityClass(k32.GetCurrentProcess(),
                             PRIORITY_CLASSES.get(level or _PRIORITY, 0x00004000))
    except Exception:                              # noqa: BLE001
        pass


def load_chunks(limit: int | None = None) -> list[dict]:
    out = []
    with open(CHUNKS, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line))
                if limit and len(out) >= limit:
                    break
    return out


# ====================================================================== 向量
def _encode_task(job: tuple) -> tuple:
    """子进程入口：算一个分片并存盘。返回 (任务号, 块数, 耗时)。

    优先级要**跟着任务传进来**：子进程是 spawn 出来的，会重新 import 本模块，
    模块级的 `_PRIORITY` 会退回默认值。只靠全局变量的话，
    父进程调高了优先级，子进程还是低的。
    """
    tid, idxs, texts, threads, priority = job
    set_priority(priority)
    os.environ["OMP_NUM_THREADS"] = str(threads)

    import numpy as np
    from embedder import Qwen3Embedder

    shard = SHARD_DIR / f"task_{tid:05d}.npy"
    if shard.exists():                      # 并发下可能已被别的进程写了
        return (tid, len(idxs), 0.0)

    t0 = time.time()
    # mem_arena=False：多进程场景必须关。
    # 开着的话每个进程的内存池会随工作量一直涨（实测涨到 5GB），
    # 8 个进程就是 40GB，直接把机器压进交换区 —— 反过来把自己拖慢。
    # 关掉后恒定在约 700MB，代价只是单进程慢 14%（见 bench_mem.py）。
    model = Qwen3Embedder(threads=threads, mem_arena=False)
    vecs = model.encode_documents(texts, batch_size=8, max_tokens=MAX_TOKENS)
    np.save(shard, vecs.astype("float32"))
    return (tid, len(idxs), time.time() - t0)


def build_vectors(chunks: list[dict], workers: int, threads: int) -> None:
    import numpy as np

    SHARD_DIR.mkdir(parents=True, exist_ok=True)

    # 按长度排序 —— 让同一任务内的块长短接近，batch 里 padding 少。
    # 存下这个排列，最后要按它反推回原始行号。
    order = sorted(range(len(chunks)), key=lambda i: len(chunks[i]["embed_text"]))
    ORDER_JSON.write_text(json.dumps(order), encoding="utf-8")

    # 分片方式：**按长度排序后轮流发牌**（round-robin），不是切连续的段。
    #
    # 为什么不能切连续段：块按长度排好序后，前几片全是短块、最后几片全是超长块
    # （表格块最长 3152 字，是短块的 5 倍）。5 个进程抢任务时，
    # 最后剩下的恰好是最长的几片，会出现「4 个进程闲着、1 个在啃长表」的尾巴。
    # 冒烟测试里 300 块分成 2 片：短的那片 1.02 块/秒，长的那片只有 0.37 块/秒。
    # 轮流发牌让每片都覆盖完整长度区间，各片总计算量接近，才谈得上负载均衡。
    # 代价是片内长短混装，batch 的 padding 浪费 —— 实测只有 5%，换均衡很划算。
    n_tasks = max(1, math.ceil(len(order) / TASK_SIZE))
    buckets: list[list[int]] = [[] for _ in range(n_tasks)]
    for pos, ci in enumerate(order):
        buckets[pos % n_tasks].append(ci)

    jobs = []
    for tid, idxs in enumerate(buckets):
        idxs.sort()                          # 片内按原始行号排，拼装时写入连续
        jobs.append((tid, idxs, [chunks[i]["embed_text"] for i in idxs],
                     threads, _PRIORITY))

    todo = [j for j in jobs if not (SHARD_DIR / f"task_{j[0]:05d}.npy").exists()]
    print(f"向量：{len(chunks)} 块 → {len(jobs)} 个分片，"
          f"已完成 {len(jobs)-len(todo)}，待算 {len(todo)}")
    if not todo:
        print("  全部已算过，直接拼装")
    else:
        est = sum(len(j[1]) for j in todo) / (1.10 if workers == 5 else 1.0) / 60
        print(f"  用 {workers} 进程 × {threads} 线程，预计 {est:.0f} 分钟"
              f"（实测基准 1.10 块/秒 @ 5×2）")

    t0 = time.time()
    done = 0
    total = sum(len(j[1]) for j in todo)

    def prog(tid_long, n, dt):              # noqa: ARG001
        nonlocal done
        done += n
        el = time.time() - t0
        rate = done / max(el, 1e-9)
        print(f"    {done:6d}/{total} 分片{tid_long:5d}  {rate:5.2f} 块/秒  "
              f"已用 {el/60:5.1f} 分  剩余 {(total-done)/max(rate,1e-9)/60:5.1f} 分",
              flush=True)

    if todo:
        # chunksize=1：让 pool 自己抢任务，谁先算完谁拿下一个。
        # 静态均分的话，5 个进程里总有一个拖后腿，最后 20% 时间只有一个进程在跑。
        ctx = mp.get_context("spawn")
        with ctx.Pool(workers) as pool:
            for r in pool.imap_unordered(_encode_task, todo, chunksize=1):
                prog(*r)

    # ---- 拼装：把分片按 order 散回原始行号 ----
    print("拼装向量 ...")
    dim = np.load(SHARD_DIR / "task_00000.npy").shape[1]
    out = np.zeros((len(chunks), dim), dtype="float32")
    for tid, idxs, _texts, _threads, _prio in jobs:
        shard = SHARD_DIR / f"task_{tid:05d}.npy"
        if not shard.exists():
            raise RuntimeError(f"缺分片 {shard} —— 重跑本脚本可续")
        v = np.load(shard)
        if len(v) != len(idxs):
            raise RuntimeError(f"分片 {shard} 行数 {len(v)} ≠ 应有 {len(idxs)}")
        out[idxs] = v
    np.save(EMB_NPY, out)
    print(f"  向量已存 {EMB_NPY}（{out.shape}，{EMB_NPY.stat().st_size/1e6:.1f}MB）")
    # 拼装成功后分片就没用了，但**不自动删** —— 万一 embeddings.npy 被误删，
    # 分片还能省掉 3 小时的重新编码。要清理请手动删 data/index/vec_shards/。


# ====================================================================== BM25
def tokenize(text: str) -> list[str]:
    import jieba
    return [t for t in jieba.lcut_for_search(text) if t.strip() and not _PUNCT.match(t)]


def build_bm25(texts: list[str]) -> None:
    from rank_bm25 import BM25Okapi
    print(f"BM25：jieba 分词 + 建倒排（{len(texts)} 块）...")
    t0 = time.time()
    corpus = [tokenize(t) for t in texts]
    bm25 = BM25Okapi(corpus)
    vocab = len({w for doc in corpus for w in doc})
    with open(BM25_PKL, "wb") as f:
        pickle.dump({"bm25": bm25, "corpus": corpus, "vocab": vocab,
                     "n_chunks": len(texts)}, f)
    print(f"  完成 {time.time()-t0:.1f}s，词表 {vocab} 词，"
          f"{BM25_PKL.stat().st_size/1e6:.1f}MB")


def main() -> int:
    global _PRIORITY
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="只处理前 N 块，验证管线用")
    ap.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    ap.add_argument("--threads", type=int, default=DEFAULT_THREADS)
    ap.add_argument("--cpu-budget", type=int, default=10,
                    help="总线程上限。默认 10 = 这台 20 逻辑核机器的一半，用户要用另一边")
    ap.add_argument("--priority", choices=sorted(PRIORITY_CLASSES), default="low",
                    help="low=用户在用机器（默认）；high=机器空出来了，用满")
    ap.add_argument("--vectors-only", action="store_true")
    ap.add_argument("--bm25-only", action="store_true")
    args = ap.parse_args()

    _PRIORITY = args.priority
    set_priority()
    if args.workers * args.threads > args.cpu_budget:
        print(f"进程×线程 = {args.workers*args.threads} 超过预算 {args.cpu_budget}，"
              f"已自动降到 {args.cpu_budget//args.threads} 进程")
        args.workers = max(1, args.cpu_budget // args.threads)

    chunks = load_chunks(args.limit)
    if not chunks:
        print("没有块可索引 —— 先跑 chunk.py")
        return 1
    texts = [c["embed_text"] for c in chunks]
    print(f"待索引 {len(texts)} 块，共 {sum(len(t) for t in texts)/1e6:.2f}M 字符")
    print(f"CPU 预算 {args.cpu_budget} 线程 = {args.workers} 进程 × {args.threads} 线程，"
          f"优先级 {args.priority}\n")

    if not args.bm25_only:
        build_vectors(chunks, args.workers, args.threads)
        print()
    if not args.vectors_only:
        build_bm25(texts)
    return 0


if __name__ == "__main__":
    sys.exit(main())
