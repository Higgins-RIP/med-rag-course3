"""建索引期间不让系统睡眠 —— 已经被睡掉 7 小时了，不能再睡第二次。

背景（值得记进踩坑记录）：`nohup` 起的长任务在**睡眠时不会死**，
它只是被冻住。所以症状极具迷惑性：
    · 进程还在、内存还占着 → 看着"在跑"
    · CPU 时间几乎不涨    → 其实没在算
    · 分片不落盘          → 以为卡死/换页/死锁
真相是机器进 S3 了，醒来后一切正常，只是白白损失了几个小时。
血泪教训：**长任务的"没进度"优先怀疑机器睡了，而不是代码死了。**

做法：SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)。
这是视频播放器同款机制 —— **只对本进程存活期间有效，进程一退就自动失效**，
不改用户的电源计划，所以比 `powercfg /change` 干净得多。
只挡系统睡眠，不挡关屏（ES_DISPLAY_REQUIRED 才管屏幕，用户不需要我们点亮它）。
"""
from __future__ import annotations

import ctypes
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from settings import INDEX_DIR, fix_stdout  # noqa: E402

fix_stdout()

SHARD_DIR = INDEX_DIR / "vec_shards"
N_TOTAL = 56                     # ceil(14109 / TASK_SIZE=256)

ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001


def n_shards() -> int:
    return len(list(SHARD_DIR.glob("*.npy"))) if SHARD_DIR.exists() else 0


def main() -> int:
    k32 = ctypes.windll.kernel32
    k32.SetThreadExecutionState.restype = ctypes.c_ulong
    r = k32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
    if not r:
        print("设防睡失败（不影响主任务）")
    else:
        print(f"已挂防睡锁，将守到 {N_TOTAL} 个分片齐（进程退出即自动解除）")
    last = 0
    while n_shards() < N_TOTAL:
        time.sleep(60)
        n = n_shards()
        if n != last:
            print(f"  {time.strftime('%H:%M')} 分片 {n}/{N_TOTAL}", flush=True)
            last = n
    k32.SetThreadExecutionState(ES_CONTINUOUS)      # 主动解除
    print(f"{time.strftime('%H:%M')} 分片已齐，解除防睡锁")
    return 0


if __name__ == "__main__":
    sys.exit(main())
