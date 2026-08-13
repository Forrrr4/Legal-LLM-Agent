# 数据集说明文档(Data Card)

> 本文档说明本项目 SFT 训练数据的来源、下载方式、规模、清洗规则与已知局限性。
> 当前处于 **Phase 0 验证阶段**:两个数据源各下载 500 条样本跑通
> `clean.py` → `build_sft_dataset.py` 全流程,尚未扩大到最终训练用的 1万~2万条规模。

---

## 一、数据来源

### 1. DISC-Law-SFT(主数据源,指令问答)

- HuggingFace 仓库:[`ShengbinYue/DISC-Law-SFT`](https://huggingface.co/datasets/ShengbinYue/DISC-Law-SFT)
- 使用其中的 `DISC-Law-SFT-Pair-QA-released.jsonl` 子集(Pair-QA,已发布的问答对子集,
  覆盖法律信息抽取、判决预测、案例摘要、法律咨询问答等场景,原始字段已经是
  `{id, input, output}` 形式的问答对,天然适合直接映射为 instruction-tuning 格式)
- 原始字段:`id`(样本编号)、`input`(法律问题/指令)、`output`(参考回答)
- 下载方式:国内网络建议设置镜像环境变量后用 `huggingface_hub` 下载

  ```bash
  export HF_ENDPOINT=https://hf-mirror.com
  huggingface-cli download ShengbinYue/DISC-Law-SFT \
      DISC-Law-SFT-Pair-QA-released.jsonl \
      --repo-type dataset --local-dir data/raw/
  ```

  Phase 0 验证阶段为了避免拉取完整 ~94MB 文件,采用 HTTP Range 流式下载,
  只取文件最前面的 500 条有效 JSON 行,保存为
  `data/raw/disc_law_sft_pair_qa_sample.jsonl`。正式扩大规模时改用上面的
  `huggingface-cli download` 拉取完整文件,再由 `build_sft_dataset.py` 做采样。

### 2. CAIL2018-Small(补充数据源,判决预测)

- 下载地址:<https://cail.oss-cn-qingdao.aliyuncs.com/CAIL2018_ALL_DATA.zip>
  (阿里云 OSS 直链,`CAIL2018_ALL_DATA.zip` 是 CAIL2018 全量数据的打包,总大小约 940MB,
  其中 `final_all_data/exercise_contest/` 目录对应通常所说的 "CAIL2018-Small" 子集)
- 使用的文件:`final_all_data/exercise_contest/data_valid.json`
  (按行 JSON,每行一个案例;之所以选 `data_valid.json` 而不是更大的
  `data_train.json`/`data_test.json`,是因为它体积最小(约 24MB),抽样验证阶段更省流量)
- 原始字段:`fact`(案件事实描述,判决相关表述已用 `××` 打码以避免标签泄露)、
  `meta`(标签):
  - `accusation`:罪名列表
  - `relevant_articles`:相关法条号列表(《中华人民共和国刑法》条文编号)
  - `term_of_imprisonment`:`{death_penalty, life_imprisonment, imprisonment(月)}`
  - `punish_of_money`:罚金金额(元)
  - `criminals`:被告人姓名(已用"某"打码)
- 下载方式:该数据是一个 zip 包,直接整体下载会拉取近 1GB 数据。Phase 0 验证阶段
  用 [`remotezip`](https://pypi.org/project/remotezip/) 库通过 HTTP Range 请求,
  只解压 `data_valid.json` 这一个 zip 内条目、并且只读取其中前 500 行,
  全程无需下载完整 zip 文件,保存为 `data/raw/cail2018_small_sample.jsonl`。
  正式扩大规模时如需更多样本,可加大读取行数,或改用 `data_train.json`
  (若走全量下载,建议先 `curl -o CAIL2018_ALL_DATA.zip <url>` 落盘后本地解压,
  避免重复触发远程 zip 索引请求)。

---

## 二、当前规模

### Phase 0 验证样本(保留在 `*_sample.jsonl` / `sft_train_demo20.jsonl` / `sft_train_local.jsonl`)

| 阶段 | DISC-Law-SFT | CAIL2018-Small | 说明 |
|---|---|---|---|
| 原始下载 | 500 条 | 500 条 | 各数据源前 500 条有效 JSON 行 |
| `clean.py` 清洗后 | 499 条 | 499 条 | 各丢弃 1 条(近似去重 / 长度过滤命中) |
| `build_sft_dataset.py` 转换后(全量) | 499 条 | 499 条 | 合计 998 条可用三元组,即 Phase 1 本地训练用的 `sft_train_local.jsonl` |
| 最终 demo 采样(`--sample-size 20`) | — | — | 20 条,用于跑通全流程验收 |

### 正式训练规模(2026-08-13 扩容,`data/processed/sft_train.jsonl`)

| 阶段 | DISC-Law-SFT | CAIL2018-Small | 说明 |
|---|---|---|---|
| 原始下载(`*_full.jsonl`) | 12000 条 | 12000 条 | 分别流式读取前 12000 条有效 JSON 行 |
| `clean.py` 清洗后 | 11683 条 | 11912 条 | 覆盖写入 `*.clean.jsonl`(取代 Phase 0 的 499 条版本) |
| `build_sft_dataset.py` 转换后(全量) | 11683 条 | 11912 条 | 合并池 23595 条 |
| 最终采样(`--sample-size 15000`) | 7464 条 | 7536 条 | 即 `sft_train.jsonl`,用于云端 7B QLoRA 正式训练 |

规模扩大的具体做法(已执行,详见 `docs/agent_progress_log.md`):
1. DISC-Law-SFT:用 HTTP 流式请求对 hf-mirror resolve 链接边收边解析,取前 12000
   条有效 JSON 行(未下载完整 ~94MB 文件)
2. CAIL2018:沿用 Phase 0 的 `remotezip` Range 请求方式,把读取行数从 500 提到
   12000(仍是 `data_valid.json`,未改用 `data_train.json`,未下载完整 zip)
3. `clean.py` 分别清洗(结果见上表)
4. `build_sft_dataset.py --sample-size 15000` 合并采样,得到最终训练集

---

## 三、字段映射与转换规则

最终统一格式(见 `build_sft_dataset.py`):

```json
{"instruction": "...", "input": "...", "output": "...", "meta": {"source": "...", "id": "..."}}
```

### DISC-Law-SFT → 统一格式

- `instruction` ← 原始 `input`(问题本身即指令,无需额外拼接模板)
- `input` ← `""`(该子集不含独立的额外上下文)
- `output` ← 原始 `output`

### CAIL2018-Small → 统一格式

CAIL2018 是分类标签数据,不是天然问答对,因此在 `build_sft_dataset.py` 里人工设计了
固定指令模板,把 `(fact, meta)` 转成"事实描述 → 罪名/法条/量刑"的问答形式:

- `instruction` ← 固定模板:"请根据以下案件事实描述，预测该案涉嫌的罪名、依据的法律条文以及量刑情况。"
- `input` ← 原始 `fact`
- `output` ← 由 `meta` 结构化拼接生成,例如:

  > 罪名：盗窃。依据的法律条文：《中华人民共和国刑法》第264条。量刑情况：有期徒刑4个月。

  拼接规则:
  - 罪名/法条列表去重后用顿号连接
  - 量刑按优先级判断:死刑 > 无期徒刑 > 有期徒刑(月数换算成"X年Y个月")>
    0 个月记为"免予刑事处罚或适用非监禁刑"
  - 若 `punish_of_money > 0`,追加"并处罚金人民币 N 元"

---

## 四、清洗规则(`clean.py`)

按顺序执行四步,每步都会记录清洗前后条数对比日志:

1. **格式校验**:必需字段是否存在、非空(DISC-Law-SFT 要求 `input`/`output`;
   CAIL2018 要求 `fact`/`meta.accusation`/`meta.relevant_articles`)
2. **长度过滤**:默认按字符数过滤 `[10, 4000]` 区间外的样本
   (过短信息量不足,过长可能是拼接错误或异常长文本)
3. **敏感词过滤**:命中 `src/data_processing/sensitive_words.txt` 词表的样本整条丢弃。
   **注意**:该词表当前是 Phase 0 阶段的占位示例,只拦截明显与法律领域无关的广告/导流类
   噪声词汇,**不会**过滤"盗窃""诈骗"等属于法律领域正常内容的罪名词汇。生产环境需要
   替换为经过合规评审、持续维护的敏感词库。
4. **近似去重**:基于 `datasketch` 的 MinHash + LSH,对 jieba 分词后的词级 4-gram
   shingle 计算签名,Jaccard 相似度阈值默认 0.8,判定为近重复的样本只保留第一条。

---

## 五、已知局限性

- 当前样本规模(各 500 条)仅用于验证 pipeline 逻辑正确性,不代表最终训练集的
  分布/质量,**不要**直接拿 Phase 0 的 20 条 demo 数据或 999 条清洗后数据做正式训练。
- CAIL2018 原始 `fact` 字段中大量出现 `××` 打码(官方为了防止判决结果泄露到输入里
  刻意做的处理),这是数据集设计的一部分,不是清洗遗漏,训练时模型需要学习在这种
  半打码事实描述下做判决预测,预期上限会低于无打码场景。
- 敏感词表覆盖范围有限,只做了占位示例,不构成生产可用的内容安全方案。
- CAIL2018 的 `relevant_articles`/`accusation` 原始数据里存在同一案例重复列出同一
  罪名/法条的情况(多起同罪行为分别定罪导致标签重复),`build_sft_dataset.py` 已在
  拼接输出文本时做去重,但原始标签字段本身未做修改。
- MinHash 近似去重的阈值(0.8)、shingle 粒度(词级 4-gram)是经验值,未做大规模网格
  搜索调优,仅保证在验证样本上能正确识别出人工构造的完全重复/相近重复用例。
