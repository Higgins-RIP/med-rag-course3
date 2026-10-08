"""Qwen3-Embedding-0.6B 的 ONNX 推理封装。

不用 sentence-transformers 的原因见 fetch_model.py 顶部的注释（torch 下不动）。

三个容易做错的点，这里都显式处理：

1. **池化方式是 last-token，不是 mean。**
   Qwen3-Embedding 是 decoder 结构（`Qwen3ForCausalLM`），
   句子的语义压在**最后一个 token** 的隐状态上，不是所有 token 的平均。
   按 BERT 的习惯做 mean pooling，向量会是错的 —— 而且不会报错，
   只是检索质量莫名其妙地差。这个坑很难从结果倒查。

2. **取的是「最后一个真实 token」，不是「最后一个位置」。**
   batch 内要 padding 到等长，pad 位也占一个位置。
   若直接取 `hidden[:, -1]`，短句拿到的是 pad 的隐状态。
   正解：`last_idx = attention_mask.sum(axis=1) - 1`（右填充时成立）。

3. **查询侧要加指令前缀，文档侧不加。**
   Qwen3-Embedding 是非对称检索模型，官方口径：查询前加任务指令，
   实测能再涨一点。两边用同一个函数就白加了。
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

MODEL_DIR = Path(__file__).resolve().parent.parent / "models" / "Qwen3-Embedding-0.6B-ONNX"

# 官方建议的查询指令模板（英文，模型训练时用的就是这个格式）
QUERY_INSTRUCTION = ("Instruct: 检索中国医药生物行业上市公司年报与半年报中的相关段落，"
                     "回答需要跨公司比较的问题\nQuery: ")


class Qwen3Embedder:
    def __init__(self, model_dir: Path = MODEL_DIR, threads: int | None = None,
                 mem_arena: bool = True) -> None:
        import onnxruntime as ort
        from tokenizers import Tokenizer

        onnx_path = model_dir / "onnx" / "model_int8.onnx"
        if not onnx_path.exists():
            raise FileNotFoundError(f"没有模型文件：{onnx_path}（先跑 src/fetch_model.py）")

        self.tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        # Qwen3 的 tokenizer 配置里带 template，但我们只要编码
        self.tok.no_padding()
        self.tok.no_truncation()

        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.intra_op_num_threads = threads or max(1, (os.cpu_count() or 4))
        # ORT 默认给每个 session 开一块 CPU 内存池（arena），用完不还给系统。
        # 在单进程里这是净赚（省 malloc），但我们要开好几个进程跑，
        # 每个进程都攥着几 GB 不撒手，8 个进程就能把 32GB 机器撑爆。
        # 多进程批处理场景下关掉更划算 —— 用一点分配开销换内存可控。
        so.enable_cpu_mem_arena = mem_arena
        self.sess = ort.InferenceSession(str(onnx_path), so,
                                         providers=["CPUExecutionProvider"])
        self.in_names = {i.name for i in self.sess.get_inputs()}
        self.out_names = [o.name for o in self.sess.get_outputs()]
        self.dim = 1024

        cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        self.n_layers = cfg["num_hidden_layers"]
        self.n_kv_heads = cfg["num_key_value_heads"]
        self.head_dim = cfg["head_dim"]
        # tokenizer_config 里写的是 left —— 左填充下「最后一个 token」永远在 -1，
        # 不用算 attention_mask.sum()。但它是个约定，不是保证，所以下面还是会验。
        tcfg = json.loads((model_dir / "tokenizer_config.json").read_text(encoding="utf-8"))
        self.pad_side = tcfg.get("padding_side", "left")
        self.eos_id = self.tok.token_to_id(tcfg.get("eos_token") or "<|im_end|>")

    # ------------------------------------------------------------------
    def _empty_kv(self, batch: int) -> dict[str, np.ndarray]:
        """喂空的历史 KV 缓存。

        为什么必须喂：这个 ONNX 是从 `Qwen3ForCausalLM` 导出的**带 KV 缓存的解码器**，
        图里 `past_key_values.*` 是必需输入（不是可选的），不喂直接报
        "Required inputs are missing"。
        长度给 0 就是「没有历史」，等价于一次完整的前向。
        """
        z = np.zeros((batch, self.n_kv_heads, 0, self.head_dim), dtype=np.float32)
        return {f"past_key_values.{i}.{k}": z
                for i in range(self.n_layers) for k in ("key", "value")}

    def _encode_batch(self, texts: list[str]) -> np.ndarray:
        encs = [self.tok.encode(t) for t in texts]

        # 补 EOS：Qwen3-Embedding 的语义压在第 32 个 token 上，
        # 官方用法是要在末尾放一个结束符，否则最后一个字的隐状态未必代表整句。
        for e in encs:
            if self.eos_id is not None and (not e.ids or e.ids[-1] != self.eos_id):
                e.ids.append(self.eos_id)

        maxlen = max(len(e.ids) for e in encs)
        input_ids = np.zeros((len(texts), maxlen), dtype=np.int64)
        mask = np.zeros((len(texts), maxlen), dtype=np.int64)
        for i, e in enumerate(encs):
            n = len(e.ids)
            if self.pad_side == "left":
                input_ids[i, maxlen - n:] = e.ids       # 左边补 pad，真 token 靠右
                mask[i, maxlen - n:] = 1
            else:
                input_ids[i, :n] = e.ids
                mask[i, :n] = 1

        # position_ids：左填充下 pad 位不能占位次，否则真实 token 的位置全错。
        # cumsum 后减一，pad 位压到 0。
        position_ids = np.maximum(np.cumsum(mask, axis=1) - 1, 0).astype(np.int64)

        feed = {"input_ids": input_ids, "attention_mask": mask,
                "position_ids": position_ids, **self._empty_kv(len(texts))}
        feed = {k: v for k, v in feed.items() if k in self.in_names}

        # 只要 last_hidden_state —— 图里还有 56 个 present.* 输出（每层的 KV），
        # 全都算一遍要多花一大截时间，而我们一个都不用。
        outs = self.sess.run(["last_hidden_state"], feed)
        hidden = outs[0]

        if self.pad_side == "left":
            last = np.full(len(texts), maxlen - 1)      # 左填充：末尾必是真实 token
        else:
            last = mask.sum(axis=1) - 1
        pooled = hidden[np.arange(len(texts)), last].astype("float32")
        # L2 归一化 —— 之后余弦相似度就退化成点积
        norms = np.linalg.norm(pooled, axis=1, keepdims=True)
        return pooled / np.clip(norms, 1e-9, None)

    # ------------------------------------------------------------------
    def encode_documents(self, texts: list[str], batch_size: int = 8,
                         max_tokens: int = 4096, progress=None) -> np.ndarray:
        """按 **token 总量**装箱，不是按固定条数。

        为什么不能固定条数：显存/内存开销 ≈ batch_size × 最长序列长度 × 层数 × 维数。
        我第一版用 batch_size=8，语料里最长的表格块有 3152 字，
        于是每批实际要算 8 × 3152 = 2.5 万 token，激活内存约
        28 层 × 25216 × 1024 × 4B ≈ 2.9GB —— 再乘 5 个进程，把 32GB 内存
        打到 98%、只剩 0.6GB，眼看要进交换区。
        改成按 token 预算装箱后，无论块多长，每批的计算量都有上界。
        顺带还省了 padding：长短混装时短块不再白补到最长。
        """
        if not texts:
            return np.zeros((0, self.dim), "float32")

        # 估 token 数。中文块里 1 字 ≈ 1 token（抬头里的英文/数字会低估一点），
        # 这里只要一个能用来装箱的相对指标，不求精确。
        est = [max(1, len(t)) for t in texts]
        batches: list[list[int]] = []
        cur: list[int] = []
        toks = 0
        for i, e in enumerate(est):
            if cur and (len(cur) >= batch_size or toks + e > max_tokens):
                batches.append(cur)
                cur, toks = [], 0
            cur.append(i)
            toks += e
        if cur:
            batches.append(cur)

        out = np.zeros((len(texts), self.dim), dtype="float32")
        done = 0
        for b in batches:
            out[b] = self._encode_batch([texts[i] for i in b])
            done += len(b)
            if progress:
                progress(done, len(texts))
        return out

    def encode_query(self, query: str) -> np.ndarray:
        return self._encode_batch([QUERY_INSTRUCTION + query])[0]


if __name__ == "__main__":
    import sys
    import time
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from settings import fix_stdout
    fix_stdout()

    e = Qwen3Embedder()
    print(f"输入：{sorted(e.in_names)}")
    print(f"输出：{e.out_names}")
    sents = ["恒瑞医药2025年营业收入", "复星医药2025年营业收入", "今天天气不错"]
    t0 = time.time()
    v = e.encode_documents(sents, batch_size=3)
    print(f"编码 3 句用时 {time.time()-t0:.2f}s，形状 {v.shape}")

    def cos(a, b):
        return float(np.dot(a, b))

    print(f"  恒瑞·恒瑞 = {cos(v[0], v[0]):.4f}")
    print(f"  恒瑞·复星 = {cos(v[0], v[1]):.4f}   ← 同行业相近，应明显高于天气")
    print(f"  恒瑞·天气 = {cos(v[0], v[2]):.4f}")

    t0 = time.time()
    big = [f"测试句子第{i}号，用于测吞吐" for i in range(16)]
    e.encode_documents(big, batch_size=8)
    dt = time.time() - t0
    print(f"吞吐：{16/dt:.1f} 块/秒")
