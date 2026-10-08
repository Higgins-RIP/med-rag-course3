"""带重试的 HTTP 客户端。

为什么必须有重试：这台机器上外连会被**间歇性掐断**，
表现为 `RemoteDisconnected: Remote end closed connection without response`，
不是 4xx/5xx，requests 不会自动重试。实测东财接口第一次连成 6 次、
第二次连败 5 次 —— 没有重试的抓取代码会随机崩在半路。
"""
from __future__ import annotations

import random
import time

import requests

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36")

DEFAULT_HEADERS = {"User-Agent": UA}


class GiveUp(RuntimeError):
    """重试次数用尽。调用方据此决定「跳过这家」还是「整体中止」。"""


def _sleep(i: int) -> None:
    # 指数退避 + 抖动，避免和别的请求撞在一起
    time.sleep(min(1.5 * (2 ** i), 20) + random.uniform(0, 0.8))


def _request(method: str, url: str, tries: int = 5, timeout=(8, 40), **kw) -> requests.Response:
    headers = {**DEFAULT_HEADERS, **(kw.pop("headers", None) or {})}
    last: Exception | None = None
    for i in range(tries):
        try:
            r = requests.request(method, url, headers=headers, timeout=timeout, **kw)
            # 5xx / 429 也重试；4xx 是明确的「你不该这么问」，不重试
            if r.status_code in (429, 500, 502, 503, 504):
                last = GiveUp(f"HTTP {r.status_code}")
                _sleep(i)
                continue
            return r
        except Exception as e:                      # noqa: BLE001 —— 网络异常种类多，一律重试
            last = e
            _sleep(i)
    raise GiveUp(f"{method} {url} 重试 {tries} 次仍失败：{last}")


def get(url: str, **kw) -> requests.Response:
    return _request("GET", url, **kw)


def post(url: str, **kw) -> requests.Response:
    return _request("POST", url, **kw)
