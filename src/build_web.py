"""构建公网页（web/）的静态索引 —— 检索全部在浏览器里跑，不需要服务端。

## 与 build_index.py 的关系

**两套索引，互不影响，别改串了：**

    build_index.py   →  data/index/     给本机 Flask 版；Qwen3-Embedding-0.6B，
                                          1024 维，索引在服务端建，10 题 10/10。
    build_web.py     →  web/data/       给 Vercel 公网页；bge-small-zh-v1.5，
                                          512 维，索引在浏览器里建。

`chunks.jsonl` 是**共同输入，只读**，两边都不改它。所以公网页点开看到的
原文与本机版逐字一致，差别只在"用什么模型算相似度"。

## 为什么这个脚本比 build_index.py 绕

bge-small-zh 的硬上限是 512 token（`config.json` 的 `max_position_embeddings`），
而我们 56% 的块超过 512 字（中位数 695、最长 3108），**中文约 1 字 = 1 token**
（vocab_size=21128，按字切），所以直接截断会丢掉一半以上块的尾部 ——
而财报表格的尾行恰恰是数字所在，这不是理论风险。

解法：**多跨度 + 取最大值**。
  把每块切成若干个 ≤512 token 的**重叠跨度**（span），每个跨度都带上
  「公司｜报告期｜章节｜页码」表头（这样表格中段的跨度也知道自己属于谁），
  各自编码成一个向量。
  检索时，一个块的得分 = 它所有跨度得分的 **max**。

  为什么不取平均：平均会把"某一行有目标数字"这个信号稀释掉，
  而 max 保留它 —— 这正是表格检索需要的。
  为什么不改 CHUNK_SIZE 重切：那会改动语料本身，让公网页和本机版看到
  不一样的块，两边没法再互相印证。

代价是向量数量从 14,109 涨到约 2.6 万（int8 后约 13MB），换来"不丢尾部"。

## 产出的文件（全部在 web/data/，gitignore）

    vec.bin           int8[总跨度数][512]  行优先
    vec_scale.bin     f32[总跨度数]        每行的反量化系数
    vec_offsets.bin   u32[块数+1]         块 c 的跨度区间 [off[c], off[c+1])
    map.json          每块的 PCA 2D 坐标 + 公司/章节/页码字典
    pca.bin           f32[512] 均值 + f32[2][512] 主成分（前端据此把查询投到同一张图）
    meta.json         计数、模型信息、解释方差、metric 池
    text.bin          全部块正文按行号顺序拼接的 UTF-8
    text_offsets.bin  u32[块数+1]，配合 HTTP Range 只取点开那一块（约 1KB）

行序 = `chunks.jsonl` 行序，全脚本不重排，所以**行号就是块 id**，
各处对得上。
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from settings import (  # noqa: E402
    INDEX_DIR, WEB_BUILD_DIR, WEB_DATA_DIR, WEB_MODEL_DIR, WEB_MODEL_SUBDIR,
    WEB_QUERY_PREFIX, WEB_SPAN_OVERLAP, WEB_SPAN_TOKENS, fix_stdout,
)
from web_search import money_count  # noqa: E402  金额个数判据，与检索时同一个函数

fix_stdout()

ONNX_PATH = WEB_MODEL_DIR / "onnx" / "model_int8.onnx"
TOKENIZER_PATH = WEB_MODEL_DIR / "tokenizer.json"
CHUNKS = INDEX_DIR / "chunks.jsonl"
SHARD_DIR = WEB_BUILD_DIR / "spans"
OUT = WEB_DATA_DIR

SHARD_SPANS = 2000          # 每 2000 个跨度落一次盘，中断可续
BATCH = 32


# --------------------------------------------------------------------------
# 模型
# --------------------------------------------------------------------------
class SmallEmbedder:
    """bge-small-zh-v1.5 的 ONNX 推理。**CLS 池化**。

    三个与本机 Qwen 版不同的地方，都是这个模型自己的脾气，写错都不报错、
    只是检索悄悄变差：

    1. **池化取第 0 位（[CLS]），不是 last-token，也不是 mean。**
       BGE 系列是对比学习训出来的，句子表示压在 [CLS] 上。取错位置不会抛异常。
       （本机 Qwen 版相反，取的是最后一个真实 token —— 见 embedder.py 顶部的说明。
        两个模型脾气正好相反，最容易在这里串。）
    2. **必须喂 token_type_ids。** 导出的图把它列为必需输入，不喂直接报错。
    3. **不需要 KV cache。** 那是 Qwen 的 decoder 结构才要的，BERT 没有。

    右填充对 CLS 池化无害（第 0 位永远是真的 [CLS]），所以这里比 Qwen 那套
    「必须左填充否则取到 pad」的坑简单 —— 但仍然显式算 attention_mask。
    """

    def __init__(self, threads: int | None = None) -> None:
        import onnxruntime as ort
        from tokenizers import Tokenizer

        so = ort.SessionOptions()
        so.intra_op_num_threads = threads or 0
        self.sess = ort.InferenceSession(str(ONNX_PATH), so,
                                         providers=["CPUExecutionProvider"])
        self.tok = Tokenizer.from_file(str(TOKENIZER_PATH))
        self.out_name = self.sess.get_outputs()[0].name
        self.in_names = {i.name for i in self.sess.get_inputs()}

    def encode_ids(self, batch: list[list[int]]) -> np.ndarray:
        """一批 token id → (n, 512) 的 L2 归一化向量。"""
        maxlen = max(len(x) for x in batch)
        n = len(batch)
        ids = np.zeros((n, maxlen), dtype=np.int64)
        mask = np.zeros((n, maxlen), dtype=np.int64)
        for i, x in enumerate(batch):
            ids[i, :len(x)] = x
            mask[i, :len(x)] = 1
        feed = {"input_ids": ids, "attention_mask": mask}
        if "token_type_ids" in self.in_names:
            feed["token_type_ids"] = np.zeros_like(ids)
        out = self.sess.run([self.out_name], feed)[0]
        cls = out[:, 0]                                  # ← CLS 池化，见类说明
        norm = np.linalg.norm(cls, axis=1, keepdims=True)
        return cls / np.maximum(norm, 1e-9)


def split_spans(emb: SmallEmbedder, header: str, body: str,
                max_tokens: int = WEB_SPAN_TOKENS,
                overlap: int = WEB_SPAN_OVERLAP) -> list[list[int]]:
    """把「表头 + 正文」切成若干 ≤max_tokens 的 token id 跨度。

    全程在 **token id 空间**里切，不经过「解码成字符串再重新编码」——
    因为 decode→encode 不是幂等的，切完再编有可能又超长，且字数对不上。
    这里每个跨度都是拼好的 id 列表，长度由构造保证。
    """
    h = emb.tok.encode(header).ids                      # [CLS] ... [SEP]
    cls_id, sep_id = h[0], h[-1]
    h_core = h[1:-1]
    b = emb.tok.encode(body).ids[1:-1] if body.strip() else []

    # 1 个 CLS + 表头 + 窗口 + 1 个 SEP ≤ max_tokens
    budget = max_tokens - 2 - len(h_core)
    if budget < 32:
        # 表头异常长（实测约 35 token，不该发生）。保底：截表头，别让窗口没了。
        h_core = h_core[: max(0, max_tokens - 34)]
        budget = max_tokens - 2 - len(h_core)

    if not b:
        spans = [[cls_id] + h_core + [sep_id]]
    else:
        step = max(1, budget - overlap)
        spans = []
        start = 0
        while True:
            window = b[start:start + budget]
            spans.append([cls_id] + h_core + window + [sep_id])
            if start + budget >= len(b):
                break
            start += step

    # 契约：任何跨度都不得超过模型上限。这是本脚本最重要的断言 ——
    # 表格的 token 密度无法从字数推算（`41,661,612,748.15` 这种串特别吃 token），
    # 所以必须逐个实测，不能靠估算。
    for s in spans:
        if len(s) > max_tokens:
            raise AssertionError(f"跨度超长：{len(s)} > {max_tokens}")
    return spans


# --------------------------------------------------------------------------
# 构建
# --------------------------------------------------------------------------
def load_chunks(limit: int | None = None) -> list[dict]:
    out = []
    with CHUNKS.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out[:limit] if limit else out


def encode_all_spans(emb: SmallEmbedder, chunks: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """返回 (所有跨度的向量, 每块的跨度数)。带分片续跑。"""
    per_chunk: list[list[list[int]]] = []
    for c in chunks:
        header, _, body = c["embed_text"].partition("\n")
        per_chunk.append(split_spans(emb, header + "\n", body))

    counts = np.array([len(s) for s in per_chunk], dtype=np.int64)
    total = int(counts.sum())
    print(f"  跨度总数：{total}（{len(chunks)} 块，平均 {total/len(chunks):.2f} 个/块）")

    SHARD_DIR.mkdir(parents=True, exist_ok=True)
    n_shards = (total + SHARD_SPANS - 1) // SHARD_SPANS

    def want_rows(sh: int) -> int:
        return min((sh + 1) * SHARD_SPANS, total) - sh * SHARD_SPANS

    # 续跑前**逐个核对行数**，不能只看文件名在不在。
    # 踩过的坑：冒烟模式（--limit）虽然不写最终产物，却会走这条落盘路径，
    # 于是留下一个只有 362 行的 span_00000.npy。若只看文件存在就跳过，
    # 它会被当成覆盖 0~1999 区间的完整分片，最后拼出来的矩阵行数对不上
    # （末尾的断言会拦住，但白等好几分钟才报错）。
    done: set[int] = set()
    stale = 0
    for p in SHARD_DIR.glob("span_*.npy"):
        sh = int(p.stem.split("_")[1])
        if sh >= n_shards or np.load(p, mmap_mode="r").shape[0] != want_rows(sh):
            p.unlink()
            stale += 1
            continue
        done.add(sh)
    if stale:
        print(f"  丢弃 {stale} 个区间不符的旧分片（多半是冒烟跑留下的）")
    if done:
        print(f"  续跑：已有 {len(done)}/{n_shards} 个完整分片")

    flat = [s for spans in per_chunk for s in spans]
    t0 = time.time()
    for sh in range(n_shards):
        path = SHARD_DIR / f"span_{sh:05d}.npy"
        if sh in done:
            continue
        lo, hi = sh * SHARD_SPANS, min((sh + 1) * SHARD_SPANS, total)
        vecs = []
        for i in range(lo, hi, BATCH):
            vecs.append(emb.encode_ids(flat[i:min(i + BATCH, hi)]))
        arr = np.vstack(vecs)
        np.save(path, arr)
        el = time.time() - t0
        done_n = hi
        print(f"    分片 {sh+1}/{n_shards}  跨度 {done_n}/{total}"
              f"  {el:.0f}s  约 {done_n/max(el,1e-9):.0f} 跨度/s")

    mats = [np.load(SHARD_DIR / f"span_{sh:05d}.npy") for sh in range(n_shards)]
    allv = np.vstack(mats).astype(np.float32)
    if allv.shape[0] != total:
        raise AssertionError(f"跨度数不符：{allv.shape[0]} vs {total}")
    return allv, counts


def quantize_int8(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """逐行对称量化到 int8。向量已 L2 归一化，行内最大值约 0.1~0.3。"""
    scale = np.abs(mat).max(axis=1) / 127.0
    scale = np.maximum(scale, 1e-9)
    q = np.clip(np.round(mat / scale[:, None]), -127, 127).astype(np.int8)
    return q, scale.astype(np.float32)


def fit_pca(mean_vecs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """对「每块的均值向量」做 PCA，返回 (均值, 2 个主成分, 坐标, 解释方差比)。

    为什么用 PCA 而不是 UMAP（课件 slide 26 用的是 UMAP）：**PCA 能把新样本
    精确投影到同一张图上** —— `(q − mean) @ comp.T` 即可。UMAP 没有解析变换，
    要投影一个新点得把拟合好的图跟 transform 一起搬到浏览器里，不现实。
    而"提问 → 变成向量 → 落到地图上"正是作业要的交互，所以这里必须选 PCA。

    代价：2 维解释方差比 UMAP 低，图上会挤成一团。这没关系 ——
    地图是给人看的，真正的检索用的是 512 维向量，不是这张图。
    """
    X = mean_vecs.astype(np.float64)
    mu = X.mean(axis=0)
    Xc = X - mu
    # 只取前若干主成分就够（14109×512，全 SVD 也就几秒）
    _, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    comp = Vt[:2]
    coords = Xc @ comp.T
    explained = float((S[:2] ** 2).sum() / (S ** 2).sum())
    return mu.astype(np.float32), comp.astype(np.float32), coords.astype(np.float32), explained


def metric_pool(chunks: list[dict]) -> list[list[int]]:
    """复刻 retrieve.py 的 metric 池：同时含「营业收入」与「归属于上市公司股东的净利润」的块。

    为什么公网页也要这一路：跨公司聚合题靠向量召回是 0/3，本机版是靠 metric 模式
    才做到 3/3 的 —— 那跟嵌入模型无关，是「锁指标表」这个策略本身在起作用。
    不搬过来的话，公网页在最能体现水平的跨公司题上会明显掉链子。
    """
    out = []
    for i, c in enumerate(chunks):
        t = "".join(c["text"].split())
        if "营业收入" in t and "归属于上市公司股东的净利润" in t:
            out.append(i)
    return out


def main() -> int:
    limit = None
    for a in sys.argv[1:]:
        if a.startswith("--limit="):
            limit = int(a.split("=", 1)[1])
    smoke = limit is not None

    t_start = time.time()
    print(f"公网页索引构建{'（冒烟模式）' if smoke else ''}")
    chunks = load_chunks(limit)
    print(f"  读到 {len(chunks)} 块")

    missing = [p for p in (ONNX_PATH, TOKENIZER_PATH) if not p.exists()]
    if missing:
        print("  ✗ 缺文件，先跑 python src/fetch_web_assets.py：")
        for m in missing:
            print("     ", m)
        return 1

    emb = SmallEmbedder()
    spans_vec, counts = encode_all_spans(emb, chunks)

    print("  量化到 int8 …")
    q, scale = quantize_int8(spans_vec)
    offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.uint32)

    # 每块的均值向量（用未量化的，算完只用于画图）
    mean_vecs = np.zeros((len(chunks), spans_vec.shape[1]), dtype=np.float32)
    for i, n in enumerate(counts):
        lo, hi = offsets[i], offsets[i + 1]
        v = spans_vec[lo:hi].mean(axis=0)
        mean_vecs[i] = v / max(float(np.linalg.norm(v)), 1e-9)

    print("  拟合 PCA …")
    mu, comp, coords, explained = fit_pca(mean_vecs)
    print(f"    前两主成分解释方差：{explained*100:.1f}%")

    if smoke:
        print(f"\n冒烟完成（{len(chunks)} 块），不写盘。用时 {time.time()-t_start:.0f}s")
        print(f"  跨度矩阵 {spans_vec.shape}，int8 后 {q.nbytes/1e6:.2f}MB")
        return 0

    OUT.mkdir(parents=True, exist_ok=True)
    print(f"  写盘 → {OUT}")

    (OUT / "vec.bin").write_bytes(q.tobytes())
    (OUT / "vec_scale.bin").write_bytes(scale.tobytes())
    (OUT / "vec_offsets.bin").write_bytes(offsets.tobytes())
    (OUT / "pca.bin").write_bytes(mu.tobytes() + comp.tobytes())

    # 文本：按行号顺序拼接，配一张偏移表，前端用 HTTP Range 只取点开的那一块
    buf = bytearray()
    txt_off = [0]
    for c in chunks:
        buf += c["text"].encode("utf-8")
        txt_off.append(len(buf))
    (OUT / "text.bin").write_bytes(bytes(buf))
    (OUT / "text_offsets.bin").write_bytes(
        np.array(txt_off, dtype=np.uint32).tobytes())

    # 地图：字典化公司/章节/期次，点用数组存（对象形式会大 3 倍）
    companies: list[str] = []
    sections: list[str] = []
    periods: list[str] = []
    cidx: dict[str, int] = {}
    sidx: dict[str, int] = {}
    pidx: dict[str, int] = {}

    def intern(d: dict, lst: list, v: str) -> int:
        if v not in d:
            d[v] = len(lst)
            lst.append(v)
        return d[v]

    points = []
    for i, c in enumerate(chunks):
        points.append([
            round(float(coords[i, 0]), 3), round(float(coords[i, 1]), 3),
            intern(cidx, companies, c["company"]),
            int(c["page_start"]), int(c["page_end"]),
            intern(sidx, sections, c.get("section") or ""),
            intern(pidx, periods, c["period"]),
            1 if c["type"] == "B" else 0,
        ])
    (OUT / "map.json").write_text(json.dumps({
        "companies": companies, "sections": sections, "periods": periods,
        "n": len(chunks), "points": points,
    }, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")

    mp = metric_pool(chunks)
    meta = {
        "n_chunks": len(chunks),
        "n_spans": int(spans_vec.shape[0]),
        "dim": int(spans_vec.shape[1]),
        "n_tables": sum(1 for c in chunks if c["type"] == "B"),
        "companies": companies,
        "periods": periods,
        "web_model": WEB_MODEL_SUBDIR,
        "query_prefix": WEB_QUERY_PREFIX,
        "span_tokens": WEB_SPAN_TOKENS,
        "span_overlap": WEB_SPAN_OVERLAP,
        "pca_explained": explained,
        "metric_chunks": mp,
        "metric_period": [chunks[i]["period"] for i in mp],
        "metric_company": [chunks[i]["company"] for i in mp],
        # 每块的「千分位金额个数」= 本机版 _table_score 的第一项（retrieve.py:226）。
        # 必须在这里预计算：公网页的正文是 HTTP Range 懒加载的，检索时拿不到
        # 90 个池内块的全文本，现算就等于发 90 个请求。只算这 90 块，几十字节。
        "metric_money": [money_count(chunks[i]["text"]) for i in mp],
        "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        # 本机版索引的口径，写进 meta 便于文档对照，公网页自己不用
        "local_model": "Qwen/Qwen3-Embedding-0.6B",
    }
    (OUT / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1),
                                   encoding="utf-8")

    total_mb = sum(p.stat().st_size for p in OUT.iterdir() if p.is_file()) / 1e6
    print("\n产出：")
    for p in sorted(OUT.iterdir()):
        if p.is_file():
            print(f"  {p.name:<20} {p.stat().st_size/1e6:>8.2f}MB")
    print(f"  合计 {total_mb:.1f}MB   用时 {time.time()-t_start:.0f}s")
    print(f"  metric 池 {len(mp)} 块")
    return 0


if __name__ == "__main__":
    sys.exit(main())
