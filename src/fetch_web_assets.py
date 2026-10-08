"""下载公网页要用的静态资源：小嵌入模型 + transformers.js 运行时。

和 `fetch_model.py` 是两回事，别混：
  `fetch_model.py`   拉的是**本机检索**用的 Qwen3-Embedding-0.6B（613MB，1024 维），
                     给 Flask 版用，索引在服务端建。
  `fetch_web_assets.py`（本文件）拉的是**浏览器里跑**的 bge-small-zh-v1.5
                     （24MB，512 维），给公网页用，索引在浏览器里建。

为什么要两个模型：Vercel 的 Serverless 函数上限 250MB（解压后），613MB 的 Qwen
装不进去，这是物理上限不是配置问题。公网页因此改成纯静态 + 浏览器内检索。

为什么选 bge-small-zh-v1.5（而不是继续用 Qwen 或其他长上下文模型）：
  - `config.json` 实测 `hidden_size=512`、`max_position_embeddings=512`、
    `BertModel` 4 层、`vocab_size=21128`。中文按字切，**约 1 字 = 1 token**。
  - 量化 ONNX 仅 23.9MB，是能塞进浏览器又中文可用的最小档。
  - 长上下文的替代品（gte-multilingual-base 8192 上下文的 ~140MB、
    bge-m3、Qwen3 ONNX 613MB）在浏览器里都不现实。
  代价是 512 token 上限 vs 我们 800 字的块 —— 这个缺口由
  `build_web.py` 的「多跨度 + 取最大值」补掉，不在这里处理。

为什么两个模型都要从镜像下载：实测本机 `huggingface.co` **不通**
（http=000，21 秒超时），`hf-mirror.com` 通（200，<2 秒）。`settings.py` 里
已经 `setdefault("HF_ENDPOINT", "https://hf-mirror.com")`。

为什么 JS 运行时也要自己托管：npm 官方源在国内不通，且 transformers.js 运行
时依赖 onnxruntime-web 的 wasm（十几 MB），从 CDN 拉同样会被墙。全部自托管后，
前端设 `env.allowRemoteModels=false`，**保证国内网络下永远不会去碰 huggingface.co**。

下载到 `web/` 下，全部由 `.gitignore` 排除 —— 这些是大件，不进仓库，
部署时由本机 `vercel` CLI 上传。
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from resumable import fetch  # noqa: E402
from settings import ROOT, fix_stdout  # noqa: E402

fix_stdout()

WEB_DIR = ROOT / "web"
# 目录结构必须与 HF 仓库一致：前端 `env.localModelPath='/models/'` 加上
# 模型 id `Xenova/bge-small-zh-v1.5` 会拼成 `/models/Xenova/bge-small-zh-v1.5/`。
# 改名或拍平都会让 transformers.js 找不到文件。
MODEL_SUBDIR = "Xenova/bge-small-zh-v1.5"
MODEL_DIR = WEB_DIR / "models" / MODEL_SUBDIR
VENDOR_DIR = WEB_DIR / "vendor"
NPM_DIR = WEB_DIR / "_build" / "npm"

REPO = "Xenova/bge-small-zh-v1.5"
BASE = f"https://hf-mirror.com/{REPO}/resolve/main"

# 只下 transformers.js 真正会读的文件。BERT 系需要 vocab.txt（不是 vocab.json
# + merges.txt，那对是 Qwen/GPT 系的 BPE 词表）。
FILES = [
    ("config.json", 716),
    ("tokenizer.json", 439_125),
    ("tokenizer_config.json", 367),
    ("special_tokens_map.json", 125),
    ("vocab.txt", 109_540),
    ("onnx/model_int8.onnx", 23_903_394),   # 唯一的大件
]

# 预期体积（字节）写死在这里当校验：镜像上如果被换成别的量化档，
# 或者下载被截断，这里立刻能发现，而不是等浏览器里模型加载失败才查。
EXPECTED = {name: size for name, size in FILES}


def download_model() -> int:
    print(f"[1/2] 小模型 → {MODEL_DIR}")
    for name, size in FILES:
        dest = MODEL_DIR / name
        if dest.exists() and dest.stat().st_size == size:
            print(f"  ~ {name} 已就绪（{size/1e6:.1f}MB）")
            continue
        url = f"{BASE}/{name}"
        print(f"  ↓ {name}  ← hf-mirror")
        try:
            fetch(url, dest, quiet=(size < 1_000_000))
        except Exception as e:                       # noqa: BLE001
            print(f"    ✗ {type(e).__name__}: {str(e)[:120]}")
            return 1
        got = dest.stat().st_size
        if got != size:
            print(f"    ✗ 体积不符：期望 {size}，实得 {got}")
            return 1
    print("  模型就绪")
    return 0


def vendor_runtime() -> int:
    """把 transformers.js 与 onnxruntime-web 的 wasm 拷进 web/vendor/。

    走 npmmirror（npm 官方源国内不通）。装在 web/_build/npm 这个一次性目录里，
    只把浏览器真正要的几个文件拷出来 —— node_modules 有几十 MB，不能整个进 vendor。
    """
    print(f"[2/2] JS 运行时 → {VENDOR_DIR}")
    VENDOR_DIR.mkdir(parents=True, exist_ok=True)
    NPM_DIR.mkdir(parents=True, exist_ok=True)

    if not (NPM_DIR / "node_modules" / "@huggingface" / "transformers").exists():
        cmd = ["npm", "install", "--no-audit", "--no-fund",
               "--registry=https://registry.npmmirror.com",
               "@huggingface/transformers", "onnxruntime-web"]
        print("  $ " + " ".join(cmd))
        r = subprocess.run(cmd, cwd=str(NPM_DIR), capture_output=True, text=True,
                           encoding="utf-8", errors="replace", shell=True)
        if r.returncode != 0:
            print("  ✗ npm 安装失败：")
            print((r.stderr or r.stdout or "")[-1500:])
            return 1

    tf_dist = NPM_DIR / "node_modules" / "@huggingface" / "transformers" / "dist"
    ort_dist = NPM_DIR / "node_modules" / "onnxruntime-web" / "dist"
    common_esm = NPM_DIR / "node_modules" / "onnxruntime-common" / "dist" / "esm"

    copied: list[tuple[str, int]] = []

    def take(src: Path, dst: Path) -> None:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        copied.append((str(dst.relative_to(VENDOR_DIR)), dst.stat().st_size))

    # 1) transformers.js 的浏览器 ESM 构建。
    #    package.json 的 exports.default（浏览器入口）是 ./dist/transformers.web.js，
    #    min 版是它的压缩产物（454KB vs 1.16MB）。
    #    ⚠ 它不是自包含的：里面写着 `from "onnxruntime-common"` 与
    #    `from "onnxruntime-web/webgpu"` 两个裸包名，浏览器解析不了，
    #    必须靠页面里的 import map 兜住（见 web/index.html）。
    take(tf_dist / "transformers.web.min.js", VENDOR_DIR / "transformers.web.min.js")

    # 2) ORT 后端。这里的选择直接决定 wasm 体积，差一倍多，必须挑：
    #    ort.wasm.min.mjs      → 只引 ort-wasm-simd-threaded.wasm    14.3MB  ← 选它
    #    ort.min.mjs           → 引 jsep.wasm                        28.4MB（WebGPU 版）
    #    ort.webgpu.min.mjs    → 引 asyncify.wasm                    26.9MB
    #    intrinsics 版是给 Node 同步调用用的，浏览器不需要。
    #    我们只用 wasm EP（pipeline 调用时显式传 device:'wasm'），
    #    所以把 transformers 请求的 `onnxruntime-web/webgpu` 用 import map
    #    改指到这个 wasm-only 构建，省下 14MB。
    take(ort_dist / "ort.wasm.min.mjs", VENDOR_DIR / "ort.wasm.min.mjs")
    take(ort_dist / "ort-wasm-simd-threaded.mjs", VENDOR_DIR / "ort-wasm-simd-threaded.mjs")
    take(ort_dist / "ort-wasm-simd-threaded.wasm", VENDOR_DIR / "ort-wasm-simd-threaded.wasm")

    # 3) onnxruntime-common 的 ESM 目录（transformers 直接 import 它）。
    #    只拷 .js，跳过 .d.ts 和 .map —— 那是给 TypeScript 和调试用的。
    n_common = 0
    for src in sorted(common_esm.rglob("*.js")):
        take(src, VENDOR_DIR / "ort-common" / src.relative_to(common_esm))
        n_common += 1

    for n, s in copied:
        print(f"  ✓ vendor/{n}  {s/1e6:.2f}MB")
    print(f"  （ort-common 共 {n_common} 个 .js）")
    return 0


def main() -> int:
    rc = download_model()
    if rc:
        return rc
    rc = vendor_runtime()
    if rc:
        # 模型下好了但运行时没到位：这不算致命，前端有降级路径
        # （地图与原文浏览不依赖模型），所以只警告不中止。
        print("\n⚠ JS 运行时未就位。公网页的检索功能会不可用，"
              "但地图与「点开看原文」仍可工作。重跑本脚本可续传。")
    print("\n公网页资源就绪：", WEB_DIR)
    return 0


if __name__ == "__main__":
    sys.exit(main())
