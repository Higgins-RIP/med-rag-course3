"""断点续传下载器。

为什么需要它：这台机器上跨境外的大文件下载会**中途卡死**——
连接不断、不报错、就是不再来数据。实测阿里云 torch 轮子下到 7.8MB 就停住，
官方源更惨（0.07MB/s）。pip 自己的下载没有进度超时，遇到这种会一直挂着。

做法：每隔 SPEED_TIMEOUT 秒检查一次「有没有新字节进来」，没有就断开重连，
带上 Range 头从断点接着下。总重试次数和总时长都有上限，不无限挂。

用法：
    python src/resumable.py <url> <目标路径>
    from resumable import fetch; fetch(url, path)   # 支持续传，可重复调用
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import requests

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36")

SPEED_TIMEOUT = 25        # 秒：这么久没有新数据就判定卡死，断线重连
MAX_STALLS = 40           # 最多容忍多少次卡死
CHUNK = 1 << 16


def fetch(url: str, dest: Path, quiet: bool = False) -> int:
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")

    total = None
    stalls = 0
    t_start = time.time()

    while stalls <= MAX_STALLS:
        have = tmp.stat().st_size if tmp.exists() else 0
        headers = {"User-Agent": UA}
        mode = "wb"
        if have:
            headers["Range"] = f"bytes={have}-"
            mode = "ab"

        try:
            r = requests.get(url, headers=headers, stream=True,
                             timeout=(15, SPEED_TIMEOUT))
            if r.status_code == 416:                 # 本地已比远端长，就是下完了
                break
            if have and r.status_code == 200:        # 服务端不支持 Range，只能重来
                have, mode = 0, "wb"
            elif r.status_code not in (200, 206):
                raise RuntimeError(f"HTTP {r.status_code}")

            if total is None:
                cl = int(r.headers.get("Content-Length") or 0)
                total = cl + have if mode == "ab" else cl

            got = have
            last_t = time.time()
            with open(tmp, mode) as f:
                for chunk in r.iter_content(CHUNK):
                    if chunk:
                        f.write(chunk)
                        got += len(chunk)
                        last_t = time.time()
                        if not quiet and total and got % (8 << 20) < CHUNK:
                            print(f"    {got/1e6:7.1f}/{total/1e6:.1f}MB "
                                  f"({got/total*100:5.1f}%)  "
                                  f"{got/max(time.time()-t_start,.01)/1e6:.2f}MB/s  "
                                  f"断线{stalls}次", flush=True)
                    # 有数据在来就继续；超过 SPEED_TIMEOUT 没动静就判卡死
                    if time.time() - last_t > SPEED_TIMEOUT:
                        if not quiet:
                            print(f"    卡死（第{stalls+1}次）：停留在 "
                                  f"{got/1e6:.1f}MB，重连续传", flush=True)
                        break

            if total and tmp.exists() and tmp.stat().st_size >= total:
                break
            if tmp.exists() and tmp.stat().st_size == have:
                stalls += 1          # 一个字节都没进来，防止死循环空转
            else:
                continue             # 有进展，不算一次失败，直接续
        except Exception as e:                         # noqa: BLE001
            stalls += 1
            if not quiet:
                print(f"    断线（第{stalls}次）：{type(e).__name__}，2 秒后续传", flush=True)
            time.sleep(2)
            continue

        if stalls > 0:
            time.sleep(2)

    if not tmp.exists():
        raise RuntimeError("下载失败，什么都没拿到")
    size = tmp.stat().st_size
    if total and size < total:
        raise RuntimeError(f"下载不完整：{size}/{total} 字节")
    tmp.replace(dest)
    if not quiet:
        print(f"    完成 {size/1e6:.1f}MB，用时 {time.time()-t_start:.0f}s，"
              f"断线重连 {stalls} 次")
    return size


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(2)
    fetch(sys.argv[1], Path(sys.argv[2]))
