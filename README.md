# 医药生物年报知识库

《学会使用大模型》第三课 · 作业 A ——「下载财报做问答知识库」。

**语料**：上交所「医药生物」行业 **16 家**上市公司，各取 **2025 年年度报告** +
**2026 年半年度报告**，共 **32 份** PDF、约 **4500 页**、**81MB**。

**检索**：向量（Qwen3-Embedding-0.6B，本机 CPU）+ BM25（jieba），RRF 融合。

**交付**：一条提问就能给出**带公司、报告期、页码、章节**的答案的页面。

---

## 交付清单（逐条对课件 p.163「作业 · A 方向」的原文要求）

| 作业原文要求 | 本仓库对应 |
|---|---|
| 选一个行业或一组公司（10 家以上） | 申万「医药生物」**16 家**上交所公司 → `src/companies.py`、下表§三 |
| 从交易所网站下载年报 / 半年报全文 | 巨潮资讯网（证监会指定披露平台，`column=sse` 锁上交所栏目）→ `src/fetch_reports.py`，32 份 PDF 原件落 `data/pdf/` |
| 提取文字、表格按行列还原 | `src/parse_pdf.py` → 9,062 个表格块按行列还原成真 Markdown 表（占全部块 64%） |
| 切块带公司、章节、页码 | `src/chunk.py` → 14,109 块，每块带「公司｜报告期｜页码｜章节」 |
| 建向量加 BM25 索引 | `src/build_index.py` → Qwen3-Embedding-0.6B（ONNX int8，本机 CPU，1024 维）+ jieba BM25，RRF(K=60) 融合 |
| 做一个能提问、**答案带出处**的页面 | `src/app.py` → http://127.0.0.1:8000 ；截图见 `docs/shots/` |
| 出 10 道题（至少 2 道跨公司的全景题） | `eval/questions.json` —— 10 题，其中**跨公司全景 3 道** |
| 逐题记录召回了哪些块、答对没有、错在哪 | `eval/results.json`（逐块出处+双排名）、`eval/评测报告.md`（逐题人工判定与病因） |
| **交付：代码仓库** | 本仓库（`src/` 全流水线 + `requirements.txt`） |
| **交付：页面截图** | `docs/shots/q01_cross_metric.png`、`docs/shots/q06_single_hybrid.png` |
| **交付：一页结论** | `docs/一页结论.md` |

**评测结果**：10 题 **10/10** —— 但 3 道跨公司题**默认 hybrid 是 0/3**，靠新增的 `metric` 模式才做到 3/3。
这条演进（hybrid → spread → metric）写在 `docs/一页结论.md` §三，是本次最主要的发现。

**复现验证**：2026-10-08 15:51 在本机重跑 `python src/run_eval.py`，
`eval/results.json` 与首次**逐字节一致**（`评测报告.md` 只有生成时间戳变），仍 10/10。
日志留在 `logs/eval_verify.txt`。

> **关于「答案带出处」**：`DEEPSEEK_API_KEY` 配进 `med_rag/.env` 后，10 道题**全部生成了成段回答**，
> 每条论断带 `[n]` 出处编号指回召回块（公司｜报告期｜页码）。见 `eval/results.json` 的 `answer` 字段、
> `logs/eval_with_key.txt`。**密钥不入库**（`.env` 在 `.gitignore` 里，git 全历史已扫描过）。
> 页面在无 key 时也能用 —— 照常召回、照常列出处，只是不生成那段话；逐题判分靠**召回**而非措辞，
> 所以生成环节配不配 key 都不影响 10/10 的判定，它是解耦到最后的一道工序。

---

## 一、跑起来

```bash
# 0. 依赖
pip install -i https://pypi.tuna.tsinghua.edu.cn/simple jieba pymupdf flask rank_bm25
pip install -f https://mirrors.aliyun.com/pytorch-wheels/cpu/ \
            -i https://pypi.tuna.tsinghua.edu.cn/simple torch
pip install -i https://pypi.tuna.tsinghua.edu.cn/simple sentence-transformers

# 1~4. 采数 → 解析 → 切块 → 建索引
python src/fetch_reports.py      # 32 份 PDF 落到 data/pdf/
python src/verify_pdfs.py        # 质量门：确认每份 PDF 确实是那家公司
python src/parse_pdf.py          # 抽正文+表格（按行列还原），落到 data/parsed/
python src/chunk.py              # 800 字 / 重合 120，落到 data/index/chunks.jsonl
python src/build_index.py        # 向量 + BM25，落到 data/index/

# 5. 起页面
python src/app.py                # http://127.0.0.1:8000

# 6. 跑 10 道题
python src/run_eval.py           # 结果 → eval/results.json + eval/评测报告.md
```

**没有 API key 也能跑全流程。** 页面照常召回、照常标出处，只是不生成那段话。
回答模型是最后一道工序，不该卡住前面所有验证。

要接回答模型，在 `med_rag/.env` 写一行（**这个文件不要提交**）：

```
DEEPSEEK_API_KEY=sk-xxxxxxxx
```

---

## 二、目录对应流水线的哪一环

```
med_rag/
├─ src/
│   ├─ settings.py         口径总入口：路径、年份、切块参数、模型名
│   ├─ net.py              带重试的 HTTP —— 这台机器外连会被间歇性掐断
│   ├─ companies.py        16 家名单 + 子行业标注
│   ├─ fetch_reports.py    ① 采集：巨潮 → data/pdf/
│   ├─ verify_pdfs.py      质量门：PDF 与公司名对不上就拦下
│   ├─ parse_pdf.py        ② 解析：正文 / 表格分行列 / 页码 / 章节
│   ├─ chunk.py            ③ 切块：800 字、重合 120
│   ├─ build_index.py      ④ 索引：向量 + BM25
│   ├─ retrieve.py         ⑤ 检索：混合 + RRF
│   ├─ app.py              ⑥ 页面：提问、答案、出处、散点图
│   └─ run_eval.py         ⑦ 评测：10 题逐题记录召回
├─ data/                   pdf / parsed / index（可重跑重建，不进版本库）
├─ eval/                   questions.json · results.json · 评测报告.md
└─ docs/                   数据源说明 · 踩坑记录 · 结论
```

---

## 三、语料范围

16 家，覆盖申万「医药生物」一级行业下的 9 个三级子行业：

| 子行业 | 公司 |
|---|---|
| 化学制剂 | 恒瑞医药 600276　复星医药 600196　健康元 600380 |
| 医疗研发外包 | 药明康德 603259　昭衍新药 603127 |
| 原料药 | 华海药业 600521 |
| 中药 | 片仔癀 600436　同仁堂 600085 |
| 血液制品 | 天坛生物 600161 |
| 疫苗 | 万泰生物 603392 |
| 生物制品 | 君实生物 688180　通化东宝 600867 |
| 医疗设备 | 联影医疗 688271 |
| 体外诊断 | 安图生物 603658　圣湘生物 688289 |
| 诊断服务 | 金域医学 603882 |

**为什么是硬编码的名单**：上交所自建公告接口对本机一律返回空集；
东方财富的行业板块接口在第一轮抓取后就把本机限流，四台镜像域名全部拒连。
课程原文允许「选一个行业**或一组公司**（10 家以上）」，
把名单固化进仓库反而更可复现 —— 谁拿到代码，跑出来的语料都一样。
真实性不靠声明：`verify_pdfs.py` 逐份检查 PDF 第 1 页是否真出现该公司名。

---

## 四、几个刻意的设计决定

**1. 数据源走巨潮，不走上交所自建接口。**
巨潮资讯网是证监会指定的信息披露平台，上交所上市公司在此同步披露，
`column=sse` 锁定上交所栏目，PDF 实体来自 `static.cninfo.com.cn`，是官方原件。
详见 `docs/数据源说明.md`。

**2. 页码靠字符偏移倒推，不靠「这一页够不够 800 字」。**
按页切 → 页码准但块长乱；跨页合并再切 → 块长对但引文指不到具体页。
做法是把整份文档拼成一条字符流、记下每个字符属于第几页，滑窗切完再反查起止页。

**3. 表格不参与滑窗，整张独立成块。**
财报表被拦腰截断，表头就丢了，剩下的数字没有列名等于废数据。

**4. 检索文本加抬头，展示文本不加。**
`embed_text` = 「公司｜报告期｜章节｜页码」+ 正文，`text` 是纯正文。
跨公司提问时块里往往只有数字没有公司名，加抬头才召得回；但引用要干净。

**5. 融合用 RRF 而不是加权求和。**
向量余弦相似度在 0~1，BM25 分数无上界（能到几十），量纲根本不同，
直接相加等于让 BM25 一家说了算。RRF 只看名次，免疫量纲。

**6. 回答模型可以缺席。**
作业逐题记录的是「召回了哪些块、答对没有、错在哪」——
**判对错靠召回，不靠措辞**，所以生成环节解耦到最后。

---

## 五、规矩

- **密钥只从 `.env` 读**，不进代码、不进日志、不上屏。页面和日志只回报「已配置/未配置」。
- **质量门不通过就不往下走**：`verify_pdfs.py` 报错就别建索引，宁可不做，不做错的。
- **口径写在 `settings.py`**，不在各脚本里各写一套。
