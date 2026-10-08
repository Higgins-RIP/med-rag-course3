# 医药生物年报知识库

《学会使用大模型》第三课 · 作业 A ——「下载财报做问答知识库」。

**语料**：上交所「医药生物」行业 **16 家**上市公司，各取 **2025 年年度报告** +
**2026 年半年度报告**，共 **32 份** PDF、约 **4500 页**、**81MB**。

**检索**：向量 + BM25，RRF 融合。**两种形态，两个索引，成绩分开报**：

| 形态 | 嵌入模型 | 跑在哪 | 10 题 |
|---|---|---|---|
| **公网页**（点开就能用） | bge-small-zh-v1.5 · 512 维 · 24 MB | 浏览器内（wasm） | 9/10（K=8）· 10/10（K=16） |
| 本机 Flask 全保真版 | Qwen3-Embedding-0.6B · 1024 维 · 613 MB | 本机 CPU | **10/10** |

**交付**：一个能提问、能搜到相关文本、能把命中块可视化出来的页面，
每块都带**公司、报告期、页码、章节**——公网页在公网上打开，另有本机全保真版可复现。

---

## 交付清单（逐条对课件 p.163「作业 · A 方向」的原文要求）

| 作业原文要求 | 本仓库对应 |
|---|---|
| 选一个行业或一组公司（10 家以上） | 申万「医药生物」**16 家**上交所公司 → `src/companies.py`、下表§四 |
| 从交易所网站下载年报 / 半年报全文 | 巨潮资讯网（证监会指定披露平台，`column=sse` 锁上交所栏目）→ `src/fetch_reports.py`，32 份 PDF 原件落 `data/pdf/` |
| 提取文字、表格按行列还原 | `src/parse_pdf.py` → 9,062 个表格块按行列还原成真 Markdown 表（占全部块 64%） |
| 切块带公司、章节、页码 | `src/chunk.py` → 14,109 块，每块带「公司｜报告期｜页码｜章节」 |
| 建向量加 BM25 索引 | `src/build_index.py` → Qwen3-Embedding-0.6B（ONNX int8，本机 CPU，1024 维）+ jieba BM25，RRF(K=60) 融合 |
| 做一个能提问、**答案带出处**的页面 | 两种形态：**公网页**（纯静态，浏览器里有检索、点开就能用，见 §一）＋ 本机 Flask 全保真版 `src/app.py` → http://127.0.0.1:8000 |
| 出 10 道题（至少 2 道跨公司的全景题） | `eval/questions.json` —— 10 题，其中**跨公司全景 3 道** |
| 逐题记录召回了哪些块、答对没有、错在哪 | `eval/results.json`（逐块出处+双排名）、`eval/评测报告.md`（逐题人工判定与病因） |
| **交付：代码仓库** | 本仓库（`src/` 全流水线 + `web/` 公网页 + `requirements.txt`） |
| **交付：页面截图** | 本机版：`docs/shots/q01_cross_metric.png`、`q06_single_hybrid.png`；公网页：`docs/shots/public-1-search.png`、`public-2-fulltext.png`、`public-3-mapclick.png` |
| **交付：一页结论** | `docs/一页结论.md` |

**评测结果**：10 题 **10/10** —— 但 3 道跨公司题**默认 hybrid 是 0/3**，靠新增的 `metric` 模式才做到 3/3。
这条演进（hybrid → spread → metric）写在 `docs/一页结论.md` §四，是本次最主要的发现。

**复现验证**：2026-10-08 15:51 在本机重跑 `python src/run_eval.py`，
`eval/results.json` 与首次**逐字节一致**（`评测报告.md` 只有生成时间戳变），仍 10/10。
这个结论不依赖日志：`eval/results.json` 本身就在仓库里，你重跑一遍就能拿它对比是否逐字节一致。

> **关于「答案带出处」**：`DEEPSEEK_API_KEY` 配进 `med_rag/.env` 后，10 道题**全部生成了成段回答**，
> 每条论断带 `[n]` 出处编号指回召回块（公司｜报告期｜页码）—— 见 `eval/results.json` 的 `answer` 字段。
> 仓库只留生成结果，不留运行日志。**密钥不入库**（`.env` 在 `.gitignore` 里，git 全历史已扫描过）。
> 页面在无 key 时也能用 —— 照常召回、照常列出处，只是不生成那段话；逐题判分靠**召回**而非措辞，
> 所以生成环节配不配 key 都不影响 10/10 的判定，它是解耦到最后的一道工序。

---

## 一、公网页（能在公网点开的那个）

作业要的是「一个能搜、能返回相关文本、能把命中的文本块可视化出来的页面」。
本机 Flask 版的 `127.0.0.1:8000` 只有自己电脑打得开，交上去等于交不了，
所以另做了一份**纯静态**的：**没有服务端、没有 API key、没有任何请求带上密钥**，
模型和检索全在浏览器里跑（ONNX wasm）。

| | 公网页 | 本机 Flask 版 |
|---|---|---|
| 是什么 | 静态页，Vercel 托管，打开就能用 | 全保真版，本机 CPU，用于复现与评测 |
| 嵌入模型 | bge-small-zh-v1.5（512 维 / 24 MB） | Qwen3-Embedding-0.6B（1024 维 / 613 MB） |
| 词法通道 | 倒排 BM25 | rank_bm25 + jieba |
| 10 题成绩 | **9/10**（K=8）/ 10/10（K=16） | **10/10** |
| 代码 | `web/`（说明见 `web/README.md`） | `src/` |

**为什么公网页不能也用 Qwen**：Vercel 的无服务器函数上限是**解压后 250 MB**，
而 Qwen 的 int8 ONNX 是 **613 MB** —— 放不下，也没有常驻进程。
所以要么不做页面，要么换能进浏览器的小模型；选了后者，并**如实报它自己的成绩**。

> **两个索引，两套数字，不能混用。** 公网页的 9/10 是 bge-small-zh 在它自己的索引上
> 跑出来的，本机版的 10/10 是 Qwen3-Embedding-0.6B 跑出来的。公网页唯一没中的那题
> （q09，期望命中「集采」）也不是召不回：正确答案块在向量里排第 33、词法里排第 12，
> **都在候选池里**，只是 RRF 融合后落在第 14 位，而界面默认只取 8 块 ——
> 把 K 调到 16 就中了。同一题本机 Qwen 版在 K=8 下排第 7。
> 逐题明细见 `eval/web_results.json`，怎么自己跑出来见 `web/README.md` §五。

页面对齐了课件 slide 22/26 的四件事，都验过（`web/verify_page.mjs` 用真浏览器点出来的）：

1. 提问 → 返回相关文本块 2. 命中的块在地图上高亮放大 3. 点任意点读该块**完整原文**
（表格渲染成真 HTML 表）4. 问题的向量落到同一张语义地图上（金色菱形）

首屏约 59 MB（模型 24.5 + 运行时 14.9 + 向量 11.2 + 词法 8.3 + 地图 0.5），
之后浏览器缓存；块正文 17.4 MB **不首屏取**，点开某块时按 HTTP Range 只取那约 1 KB。
用 PCA 不用 UMAP，是因为 PCA 能把新问题精确投影到图上；代价是它只解释 18.8% 的方差，
所以地图上的远近**不能当相似度读**。

---

## 二、跑起来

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

# 7.（可选）公网页 —— 换了模型和索引，得单独建、单独量
python src/fetch_web_assets.py   # bge-small-zh（24MB）+ transformers.js/ORT → web/
python src/build_web.py          # 分窗嵌入 → web/data/（可断点续跑）
python src/build_web_lex.py      # 词法倒排
python src/eval_web.py           # 公网页自己的成绩 → eval/web_results.json
cd web && python -m http.server 8791   # 本地预览；部署见 web/README.md §六
```

**没有 API key 也能跑全流程。** 页面照常召回、照常标出处，只是不生成那段话。
回答模型是最后一道工序，不该卡住前面所有验证。

要接回答模型，在 `med_rag/.env` 写一行（**这个文件不要提交**）：

```
DEEPSEEK_API_KEY=sk-xxxxxxxx
```

---

## 三、目录对应流水线的哪一环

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
│   ├─ run_eval.py         ⑦ 评测：10 题逐题记录召回
│   ├─ web_search.py       公网页的检索核心（retrieve.py 的移植，简化版）
│   ├─ build_web.py        公网页索引：分窗嵌入 512 维 int8 + PCA 地图
│   ├─ build_web_lex.py    公网页词法倒排（BM25，不设 df 上限）
│   ├─ fetch_web_assets.py 公网页资源：bge-small-zh + transformers.js + ORT
│   └─ eval_web.py         公网页成绩（**与 eval/ 那套是两码事**）
├─ data/                   pdf / parsed / index（可重跑重建，不进版本库）
├─ web/                    公网页：index.html + app.js + retrieve.js + 对账脚本
├─ eval/                   questions.json · results.json · 评测报告.md
│                          web_results.json · query_vectors.json（公网页那套）
└─ docs/                   数据源说明 · 踩坑记录 · 结论 · shots/ 截图
```

**`retrieve.py` 和 `web/retrieve.js` 是同一套逻辑的两份实现**（一份 Python、一份 JS），
改一边就得改另一边。它们不会悄悄走偏，因为 `web/verify_retrieve.mjs` 会拿 10 道题
把两边逐位对一遍 —— 这也是为什么公网页的成绩可以当真：跑的是真代码，不是"看着一样"。

---

## 四、语料范围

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

## 五、几个刻意的设计决定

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

## 六、规矩

- **密钥只从 `.env` 读**，不进代码、不进日志、不上屏。页面和日志只回报「已配置/未配置」。
- **质量门不通过就不往下走**：`verify_pdfs.py` 报错就别建索引，宁可不做，不做错的。
- **口径写在 `settings.py`**，不在各脚本里各写一套。
