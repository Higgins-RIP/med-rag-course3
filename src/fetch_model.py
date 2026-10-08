"""下载 Qwen3-Embedding-0.6B 的 ONNX 权重。

为什么走 ONNX 而不是 sentence-transformers：
  本机到 PyTorch 官方源只有 0.07MB/s、阿里云镜像实测 ~1MB/分钟，
  124MB 的 torch 轮子要下两小时。而 onnxruntime 从清华源秒装（15MB），
  模型权重走 hf-mirror 约 1MB/s，且我这边有断点续传兜底。

选 int8 而不是 fp16/fp32：
  fp32 = 307MB 图 + 2093MB 权重 = 2.4GB；fp16 = 1.2GB；
  int8 = **613MB 单文件**。q4f16 虽然只有 567MB，但 4bit 量化对向量质量有损，
  为省 46MB 不值得。

选 Qwen3-Embedding-0.6B 的理由（与课件一致）：
  32K 上下文（800 字的块不会被截断，bge-small 的 512 token 会）、
  1024 维、Apache-2.0 可商用、语料不出本机。
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from resumable import fetch  # noqa: E402
from settings import fix_stdout  # noqa: E402

fix_stdout()

REPO = "onnx-community/Qwen3-Embedding-0.6B-ONNX"
MODEL_DIR = Path(__file__).resolve().parent.parent / "models" / "Qwen3-Embedding-0.6B-ONNX"

# 两个源，同一份仓库。魔搭是阿里自己的（Qwen 也是阿里的），国内实测 4.8MB/s，
# hf-mirror 只有 0.14MB/s —— 差 34 倍。默认走魔搭，失败再退回 hf-mirror。
MIRRORS = [
    ("魔搭 ModelScope", "https://modelscope.cn/api/v1/models/{repo}/repo"
                        "?Revision=master&FilePath={path}"),
    ("hf-mirror", f"https://hf-mirror.com/{REPO}/resolve/main/{{path}}"),
]

# 大文件用断点续传；小文件走同一条路也无所谓，反正很小
FILES = [
    ("onnx/model_int8.onnx", "onnx/model_int8.onnx"),   # 613MB，唯一的大件
    ("tokenizer.json", "tokenizer.json"),
    ("tokenizer_config.json", "tokenizer_config.json"),
    ("config.json", "config.json"),
    ("vocab.json", "vocab.json"),
    ("merges.txt", "merges.txt"),
    ("added_tokens.json", "added_tokens.json"),
    ("special_tokens_map.json", "special_tokens_map.json"),
    ("generation_config.json", "generation_config.json"),
]


def main() -> int:
    print(f"模型目录：{MODEL_DIR}")
    for remote, local in FILES:
        dest = MODEL_DIR / local
        if dest.exists() and dest.stat().st_size > 1000:
            print(f"  ~ {local} 已存在（{dest.stat().st_size/1e6:.1f}MB），跳过")
            continue
        ok = False
        for name, tpl in MIRRORS:
            url = tpl.format(repo=REPO, path=remote) if "{repo}" in tpl else tpl.format(path=remote)
            print(f"  ↓ {local}  ← {name}")
            try:
                fetch(url, dest, quiet=(local != "onnx/model_int8.onnx"))
                ok = True
                break
            except Exception as e:                   # noqa: BLE001
                print(f"    ✗ {name} 失败：{type(e).__name__}: {str(e)[:90]}")
        if not ok:
            print(f"  ✗ {local} 两个源都没拿到")
            return 1
    print("\n模型就绪")
    return 0


if __name__ == "__main__":
    sys.exit(main())
