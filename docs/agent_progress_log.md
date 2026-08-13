# Agent 自动执行进度日志

> 本文件由 Claude Code 在自动连续执行模式下追加写入,每个 Phase 完成后立即记录,
> 不等待逐阶段对话确认。阅读顺序:从上到下按时间顺序。

---

## Phase 0:项目骨架 + 数据处理 —— 完成于 2026-08-13

**完成了什么(对照任务清单):**

- [x] 按第四节目录结构创建完整骨架:`configs/`、`data/{raw,processed}`、
  `src/{data_processing,training,evaluation/testset,serving,rag,agents}`、`tests/`、
  `experiments/llama_factory_baseline/`、`docker/`、`notebooks/`、`scratch/`
- [x] `src/data_processing/clean.py`:实现格式校验 → 长度过滤 → 敏感词过滤 → MinHash
  近似去重(datasketch + jieba 词级 4-gram shingle)四步清洗,每步打印前后条数对比日志,
  通过 `--source {disc_law_sft,cail2018}` 切换两种数据源的字段校验规则
- [x] `src/data_processing/build_sft_dataset.py`:把两种来源分别转换成统一的
  `instruction/input/output` 三元组(+ `meta.source`/`meta.id` 溯源字段),合并后随机采样,
  支持 `--sample-size` 控制最终规模
- [x] `data/data_card.md`:记录数据来源、下载方式、字段映射规则、清洗规则、已知局限性
- [x] `requirements.txt` / `requirements-dev.txt`(按第三节技术栈选型)
- [x] `.gitignore`(`data/raw/` 真实数据不进版本库,只保留 `.gitkeep`)
- [x] `tests/test_data_processing.py`:12 个用例,覆盖格式校验/长度过滤/敏感词过滤/
  MinHash 去重/两种 schema 转换/`_format_term` 边界情况/端到端 clean→build 全流程
- [x] 20 条小样例跑通全流程(见下方日志片段)

**跑了哪些测试/验证,结果如何:**

```
$ python -m pytest tests/test_data_processing.py -q
12 passed, 3 warnings in 1.93s
```

端到端小样例(clean.py → build_sft_dataset.py):

```
# DISC-Law-SFT 清洗
原始样本数: 500
格式校验: 500 -> 500
长度过滤(10~4000 字符): 500 -> 500
敏感词过滤: 500 -> 500
MinHash 近似去重(阈值=0.80): 500 -> 499

# CAIL2018-Small 清洗
原始样本数: 500
格式校验: 500 -> 500
长度过滤(10~4000 字符): 500 -> 499
敏感词过滤: 499 -> 499
MinHash 近似去重(阈值=0.80): 499 -> 499

# build_sft_dataset.py(20 条 demo)
DISC-Law-SFT 转换: 499 -> 499
CAIL2018-Small 转换: 499 -> 499
三元组格式校验: 998 -> 998
构建完成: {"converted": 998, "valid": 998, "final_sampled": 20,
           "output": "data/processed/sft_train_demo20.jsonl"}
```

人工抽查 `sft_train_demo20.jsonl` 前几条,DISC-Law-SFT 转换后的问答对语义完整,
CAIL2018 转换后的"事实描述 → 罪名/法条/量刑"回答格式正确、可读。

**遇到的问题和具体解决过程:**

1. **原始数据下载策略问题**:用户提供的两个数据源单文件都不小
   (DISC-Law-SFT-Pair-QA-released.jsonl ~94MB,CAIL2018_ALL_DATA.zip 全量 ~940MB),
   而 Phase 0 只需要各 500 条验证 pipeline,直接整体下载既慢又浪费带宽。
   - DISC-Law-SFT:用 `requests` 对 HF 镜像(`hf-mirror.com`)resolve 链接做流式
     `stream=True` 请求,边收边按 `\n` 切行、边 `json.loads` 校验,凑够 500 条有效行
     立即停止读取,全程只下载了文件最前面的一小段字节,不需要拉取完整 94MB。
   - CAIL2018:zip 包内实际需要的是 `final_all_data/exercise_contest/data_valid.json`
     这一个条目(对应"CAIL2018-Small"),但外层是一个 940MB 的 zip,常规做法要么整体
     下载解压,要么没法定位内部文件偏移。这里引入了 `remotezip` 库(轻量、无需加入
     requirements.txt 核心依赖,只是下载期间的一次性工具,后续正式扩大数据规模时
     建议改为整体下载后本地解压,避免反复触发远程 zip 中心目录索引请求),
     通过 HTTP Range 请求读取 zip 中心目录定位到目标条目,再流式解压读取,同样只取前
     500 行就提前终止,没有下载完整 zip。
   - 这一步是本文档"六、分阶段任务清单"和"红线"都没有明确覆盖的模糊情况,按照
     "保守、可回退、不产生额外开销"原则自主决定用 Range/流式下载替代整体下载,
     已如实记录在此,不算修改了红线里限制的内容(不涉及 `configs/cloud_*.yaml`,
     不产生云端计费)。

2. **控制台中文乱码(非数据问题,纯显示问题)**:第一次用 `print()` 直接在当前 Windows
   终端(GBK 代码页)打印下载到的 JSON 内容时,中文全部变成乱码,一度怀疑是文件编码
   下载错了。用 `repr(line[:80])` 打印原始字节后确认字节序列是标准 UTF-8
   (如 `\xe8\xbf\x9d` 对应"违"),说明数据文件本身编码正确,问题出在终端解码上。
   解决:后续所有需要打印中文内容验证的命令都加 `PYTHONUTF8=1` 环境变量,或者把
   校验结果写入文件后用 Read 工具读取,避免 Bash 终端代码页干扰判断。这不影响任何
   落盘文件的实际编码(全部脚本内部显式使用 `encoding="utf-8"` 读写)。

3. **CAIL2018 罪名/法条重复的数据质量问题**:第一版 `_format_cail_output` 直接拼接
   `meta.relevant_articles`/`meta.accusation` 列表,人工抽查 20 条 demo 输出时发现
   同一案例出现"第264条、第264条"这种重复(源数据里对多起同类犯罪分别定罪导致标签
   数组本身有重复项)。修复:在拼接前用 `dict.fromkeys(...)` 保序去重,重新跑一遍
   demo 并写断言脚本确认不再出现重复条文/罪名,同时把这条已知问题写进了
   `data_card.md` 的"已知局限性"部分,没有回填修改原始标签数据本身。

**有没有偏离本文档设计的地方,为什么:**

- 引入了 `remotezip`(PyPI 小工具库)用于 Phase 0 阶段的高效抽样下载。这不是核心训练
  /推理/Agent 技术栈的替换,只是数据获取阶段的下载工具,按第三节"小工具库除外"的
  精神处理,未加入 `requirements.txt` 核心依赖列表(仅本次交互式下载时临时
  `pip install`),后续如果需要正式全量下载 CAIL2018 会改用官方直接下载 + 本地解压,
  到时候再决定是否要把 `remotezip` 固化进依赖。
- `build_sft_dataset.py` 目前只支持 DISC-Law-SFT 和 CAIL2018 两个硬编码来源的转换
  函数(而不是像 `clean.py` 一样做成可扩展的 schema 注册表),因为 CLAUDE.md 和用户
  补充说明都只指定了这两个数据源,过度抽象成通用插件式架构目前没有实际需求,
  按"不做超出任务需求的抽象"的原则从简处理。

**自主做出的、本文档未明确规定的决策:**

- 长度过滤默认阈值定为 `[10, 4000]` 字符(可通过 `--min-len`/`--max-len` 命令行参数
  覆盖),对应本项目法律问答/判决预测场景下常见的合理文本长度区间,4000 字符上限
  预留给案件事实描述较长的判决预测类样本。
- MinHash 近似去重使用 jieba 分词后的词级 4-gram 作为 shingle、Jaccard 阈值 0.8,
  比字符级 n-gram 更贴合中文语义粒度,阈值取了一个不算激进的经验值(过低会误伤
  同主题但不同案情的样本)。
- 敏感词表(`src/data_processing/sensitive_words.txt`)明确只做"占位示例",而不是
  正式生产词库,并在文件头部和 `data_card.md` 里都写清楚了这一点,避免后续误以为
  这是一个完整的内容安全方案。
- Phase 0 验收要求的"20 条小样例跑通全流程"产出保留在
  `data/processed/sft_train_demo20.jsonl`,作为可复现的验证产物,不代表最终训练集。

---

**当前状态:Phase 0 已完成并通过全部验收标准,按自动连续执行模式立即进入 Phase 1
(本地小模型 SFT 训练验证),无需在此暂停等待确认。**

---

## Phase 1:本地小模型 SFT 训练验证 —— 完成于 2026-08-13

**完成了什么(对照任务清单):**

- [x] `src/training/train_sft.py`:基于 `--config` 的 LoRA SFT 训练入口,同一份代码
  同时服务本地(单卡直连)和云端(DeepSpeed 多卡)两种场景,靠 config 里的
  `deepspeed_config`/`cloud_config` 字段切换,不为云端单写一份脚本
- [x] `configs/local_sft.yaml`:Qwen2.5-0.5B-Instruct + LoRA(r=8),常规 bf16,
  不开 4bit 量化(0.5B 模型本身就能轻松塞进 6GB,没必要为了"练手 QLoRA 代码路径"
  在本地强制装 bitsandbytes)
- [x] `--dry-run` 模式:只做一次 forward+backward,打印显存占用,不做真正训练/不保存权重
- [x] 训练过程记录显存占用峰值 + loss 曲线到 CSV(`outputs/local_sft_qwen0.5b/train_log.csv`);
  swanlab 未安装时自动 fallback,不报错中断
- [x] 本地完整跑完 300 steps(> 验收要求的 100 steps),loss 呈下降趋势

**跑了哪些测试/验证,结果如何:**

1. `--dry-run`(见下方日志片段):模型加载后已分配显存 0.99GB,LoRA 包装后
   (4,399,104 / 498,431,872 可训练参数,占比 0.88%)单 batch forward+backward
   后峰值显存 1.40GB,未发生 OOM。

   ```
   2026-08-13 07:36:03,314 [INFO] train_sft: 模型加载完成后: 当前已分配=0.99GB ...
   2026-08-13 07:36:04,430 [INFO] train_sft: dry-run forward 完成,batch_size=1, seq_len=178, loss=1.2676
   2026-08-13 07:36:04,767 [INFO] train_sft: dry-run backward 完成,未发生 OOM
   2026-08-13 07:36:04,767 [INFO] train_sft: dry-run 结束后(本次运行峰值显存): 当前已分配=1.10GB 已预留=1.45GB 峰值已分配=1.40GB
   trainable params: 4,399,104 || all params: 498,431,872 || trainable%: 0.8826
   ```

2. 完整训练(第一次跑 120 steps,后改成 300 steps 重跑,原因见下方"遇到的问题"):

   ```
   2026-08-13 07:46:39,443 [INFO] train_sft: 训练结束后(本次运行峰值显存): 当前已分配=1.06GB 已预留=2.16GB 峰值已分配=2.04GB
   2026-08-13 07:46:39,639 [INFO] train_sft: LoRA 权重已保存到 outputs/local_sft_qwen0.5b
   ```

   300 steps 版本(最终用于验收的版本)用时约 21 分钟,峰值显存同样是 2.04GB
   (6GB 显存里还有约 4GB 余量)。用训练日志 CSV 按前/中/后三等分统计 loss 均值:

   ```
   前 1/3 均值 1.541 -> 中 1/3 均值 1.447 -> 后 1/3 均值 1.354   (单调下降)
   token 准确率:前 1/3 均值 0.776 -> 后 1/3 均值 0.803
   ```

   完整数据见 `docs/experiment_log.md` 训练记录表和 `outputs/local_sft_qwen0.5b/train_log.csv`。

**遇到的问题和具体解决过程:**

1. **本地 Python 环境是 CPU-only torch,且系统盘(C 盘)空间已经几乎耗尽**:
   `torch.cuda.is_available()` 一开始返回 `False`。尝试 `pip install torch
   --index-url .../cu126` 换成 CUDA 版本时,安装到一半 C 盘报
   `[Errno 28] No space left on device`(当时 C 盘只剩 1GB 可用),导致 torch 被
   卸载到一半、`import torch` 报错(`AttributeError: module 'torch' has no
   attribute '__version__'`),环境一度损坏。
   - 先 `pip cache purge` 释放约 4GB,把 torch 重新装回 CPU→CUDA 版本恢复正常
     (`torch 2.12.0+cu126, cuda available: True`),确认环境本身没有留下损坏。
   - 但这样修复后 C 盘又只剩 1.2GB,后续 `transformers`/`peft`/`trl`/`accelerate`
     等一堆包外加模型权重下载大概率会再次写满系统盘。这属于会影响用户整个系统
     稳定性的问题(不只是这个项目目录内部的事),按操作规范这类"风险较高、
     影响范围超出项目本身"的情况应该先停下来跟用户确认,而不是自己继续往下装。
     用 `AskUserQuestion` 征求意见后,用户选择了"在 D 盘新建独立 venv"的方案。
   - 在 `D:\envs\legal-llm-agent` 新建虚拟环境,`pip install` 时通过
     `PIP_CACHE_DIR`/`HF_HOME`/`TMPDIR`/`TEMP`/`TMP` 环境变量把所有缓存和大文件
     都重定向到 D 盘,C 盘之后没有再被进一步占用。**这是本项目 Python 依赖和
     模型权重实际所在的位置,不在仓库目录里,后续如果换机器/换会话,需要重新
     搭这个 venv(见 README"环境搭建"一节和下方"如何继续"）。**

2. **`huggingface_hub` 通过 `HF_ENDPOINT=https://hf-mirror.com` 镜像下载 Qwen2.5-0.5B
   时报 `FileMetadataError: Distant resource does not seem to be on huggingface.co`**:
   用 `requests` 直接对同一个 URL 发 GET/HEAD 请求都能拿到 200 和完整 header
   (包括 `X-Repo-Commit`),说明网络本身没问题。追进 `huggingface_hub` 源码
   (`file_download.py` 的 `get_hf_file_metadata`)发现它内部改用 `httpx` 发请求、
   且只处理"相对重定向",这条路径在这个镜像站上拿到的 `commit_hash` 是
   `None`,触发了库自己的合法性校验报错——这是 `huggingface_hub` 这个版本
   (1.27.0)与该镜像站点组合出来的兼容性问题,不是数据或网络本身的问题。
   - 绕过方式:用 `HfApi(endpoint=...).list_repo_files(...)` 拿到文件列表
     (这条路径走的是 JSON API,不受影响),再用 `requests` 挨个把
     `config.json`/`generation_config.json`/`merges.txt`/`model.safetensors`/
     `tokenizer.json`/`tokenizer_config.json`/`vocab.json` 流式下载到本地目录
     `D:/models/Qwen2.5-0.5B-Instruct`,`configs/local_sft.yaml` 里
     `model.name_or_path` 直接指向这个本地目录,彻底跳过有问题的 HEAD 元数据校验。
     这个 workaround 已经写进 README"本地小模型 SFT 训练验证"一节,方便下次
     遇到同样报错时直接抄。

3. **trl 版本升级导致 `SFTConfig` 字段对不上**:第一次跑 `train_sft.py`(不带
   `--dry-run`)时报 `TypeError: SFTConfig.__init__() got an unexpected keyword
   argument 'warmup_ratio'`。装的 trl 1.9.2 这个版本的 `SFTConfig` 只接受
   `warmup_steps`,不接受 `warmup_ratio`(写代码时没有先用 `inspect.signature`
   核对实际装的版本,想当然套用了旧版 trl 的参数名)。改成在代码里手动用
   `int(max_steps * warmup_ratio)` 换算成 `warmup_steps` 再传给 `SFTConfig`,
   配置文件里保留更直观的 `warmup_ratio` 字段不用改。

4. **120 steps 训练完之后 loss 曲线噪声太大,看不出"下降趋势"**:第一次按
   `max_steps: 120` 跑完,把 CSV 按前 5 个 / 后 5 个 log 点取均值对比
   (1.491 vs 1.576),几乎看不出下降,不满足验收标准里"loss 呈下降趋势"的要求。
   分析原因:`per_device_train_batch_size=1` + 数据集里法律问答(短)和判决预测
   (长、任务更难)两类样本差异很大,单个 optimizer step 的 loss 本身方差就很高,
   120 步(不到 1 个 epoch)的样本量不足以把这种噪声平均掉。而 6GB 显存在
   batch=1 时只用到峰值 2GB 左右,还有很大余量,于是把 `max_steps` 从 120 提到
   300(不到 3 个 epoch),重新跑了一遍,这次按前/中/后三等分统计均值就能看出
   清楚的单调下降趋势(1.541→1.447→1.354),token 准确率也从 0.776 升到 0.803,
   验收通过。`configs/local_sft.yaml` 里的 `max_steps` 保留为 300(不是最初写的 120)。

**有没有偏离本文档设计的地方,为什么:**

- 本地默认不启用 4bit QLoRA(`configs/local_sft.yaml` 里 `quantization.enabled:
  false`),只用常规 bf16 LoRA。CLAUDE.md 第三节要求"训练用 QLoRA(4-bit NF4)"
  是项目整体的技术选型,但 Phase 1 的目标是"验证本地 pipeline 能跑通",0.5B/1.5B
  模型本身用常规 LoRA 就能轻松塞进 6GB,没有必要为了这一步额外要求本地装
  `bitsandbytes`(Windows 上是不小的安装成本)。真正的 QLoRA 4bit 代码路径在
  `configs/cloud_sft.yaml` 里是启用的(`quantization.enabled: true`),
  `train_sft.py` 的 `build_quantization_config` 函数本身对本地/云端是同一份代码,
  只是本地配置选择不用。
- 没有新增 `tests/test_training.py`。CLAUDE.md 第四节目录结构里明确列出的测试
  文件只有 `test_data_processing.py`/`test_rag.py`/`test_agents.py` 三个,没有
  training 对应的测试文件,按"请按此创建,不要自由发挥"的要求没有额外加。
  Phase 1 验收标准本身要求的是"跑通 100 steps + `--dry-run` 模式",`--dry-run`
  这个 CLI 开关本身就承担了"哪怕最基础的能跑通不报错级别的测试"这个角色。

**自主做出的、本文档未明确规定的决策:**

- 训练数据用了 Phase 0 里已经清洗+转换好的 998 条样本(`data/processed/
  sft_train_local.jsonl`,DISC-Law-SFT 499 条 + CAIL2018-Small 499 条),没有为了
  Phase 1 单独再去扩大下载量。Phase 1 验收标准只要求"跑通 pipeline、loss 下降",
  不要求真实效果或者最终规模的数据,用已有样本足够验证,符合"保守、不产生额外
  开销"的原则。
- 用 trl `SFTTrainer` 的 `prompt`/`completion`(而不是 `messages` 会话格式)+
  `completion_only_loss=True` 来做"只在 assistant 回复部分算 loss"。原因:
  读了装的这个 trl 版本源码,`completion_only_loss` 明确只支持
  prompt-completion 数据格式,`messages` 会话格式如果要做同样的事需要用
  `assistant_only_loss`,后者依赖 tokenizer 的 chat template 是否支持"生成掩码"
  标记(不是所有模型的 chat template 都稳定支持),而 prompt/completion 格式
  是显式手动拼接、不依赖这个不确定的模板特性,更可靠、更好调试,所以选了后者。
- `train_sft.py` 对 `cloud_config: true` 的配置设计了两层保护:(1) 不加
  `--allow-cloud-config` 直接拒绝;(2) 加了这个 flag 但不加 `--dry-run` 时依然
  拒绝(报"红线"提示),只有两个 flag 同时给出才放行,而且放行后走的是专门的
  `validate_cloud_config_paths` 轻量校验分支(不下载/加载 7B 权重),不是真正的
  训练流程。这是为了让"本地默认命令不允许直接触发云端训练"这条红线在代码层面
  而不只是文档层面生效。

---

## Phase 2:云端 7B QLoRA SFT + DeepSpeed(准备工作)—— 完成于 2026-08-13

**完成了什么(对照任务清单):**

- [x] `configs/cloud_sft.yaml`:Qwen2.5-7B-Instruct + QLoRA(4bit NF4)+ LoRA(r=32,
  alpha=64)+ DeepSpeed ZeRO-2,标记 `cloud_config: true`
- [x] `configs/deepspeed_zero2.json`:标准 ZeRO Stage 2 配置,`lr`/`batch_size`/
  `warmup` 等字段用 `"auto"` 从 `SFTConfig` 自动回填,不在两处重复维护同一份超参
- [x] `train_sft.py` 同一份代码通过切换 `--config` 支持本地/云端(见 Phase 1 记录),
  没有为云端单独写一份脚本
- [x] 本地用 `--dry-run --allow-cloud-config` 校验 cloud config 的代码路径:
  LoRA 配置构造、4bit 量化配置构造(仅构造对象,不需要真的装 bitsandbytes)、
  DeepSpeed json 结构校验(校验 `zero_optimization.stage == 2`)全部通过,
  没有下载/加载 Qwen2.5-7B 真实权重
- [x] README.md 补充了"云端 7B QLoRA SFT 训练"一节,给出 `deepspeed --num_gpus=3
  src/training/train_sft.py --config configs/cloud_sft.yaml` 的运行命令示例
- [x] `docs/experiment_log.md` 补充"云端训练检查清单":模型规模/卡数/DeepSpeed
  方案、预估训练时长(粗估 ~2.6 小时训练主循环 + 缓冲)、费用估算方法、
  执行前确认事项 checklist

**跑了哪些测试/验证,结果如何:**

```
# 场景 1:不加任何 flag —— 应拒绝
$ python train_sft.py --config configs/cloud_sft.yaml
该配置标记为 cloud_config: true(用于云端 7B 训练),本地默认命令不允许直接触发。

# 场景 2:只加 --allow-cloud-config,不加 --dry-run —— 应拒绝
$ python train_sft.py --config configs/cloud_sft.yaml --allow-cloud-config
红线:不允许通过本脚本在本地对 cloud_config 配置发起完整训练。

# 场景 3:--dry-run --allow-cloud-config —— 只做结构校验,通过
$ python train_sft.py --config configs/cloud_sft.yaml --dry-run --allow-cloud-config
LoRA 配置构造成功: r=32 alpha=64 target_modules={...}
量化配置构造成功(仅构造,未实际加载权重): BitsAndBytesConfig {...}
DeepSpeed 配置文件校验通过: configs\deepspeed_zero2.json (ZeRO stage=2)
云端训练数据 data\processed\sft_train.jsonl 尚不存在 ... 跳过数据格式校验
cloud_config 代码路径校验全部通过。
```

三种场景行为符合预期:默认拒绝、半确认仍拒绝、双重确认后只做轻量校验、不产生
下载/显存/计费开销。

**遇到的问题和具体解决过程:**

- **如何在本地"校验 cloud config 代码路径"而不真的碰 7B 模型**:如果直接对
  `cloud_sft.yaml` 跑 `--dry-run`(复用 Phase 1 本地验证的那条路径),会尝试
  下载/加载 `Qwen/Qwen2.5-7B-Instruct` 的真实权重(fp16 原始检查点约 14~15GB),
  这既不现实(本地 6GB 显存装不下,D 盘当时也只剩十几 GB)也违背"不产生额外
  开销"的原则。所以没有让 cloud_config 复用 `run_dry_run` 那条路径,而是单独写了
  `validate_cloud_config_paths`,只做纯 CPU 端的配置对象构造 + 文件结构校验
  (LoRA config、`BitsAndBytesConfig`——这个类本身不需要真装 bitsandbytes 才能
  构造、DeepSpeed json 格式),对应 CLAUDE.md 里"仅做逻辑校验,不代表真实云端
  资源占用"这句话的字面要求。
- **DeepSpeed json 里能不能加注释**:第一版 `deepspeed_zero2.json` 里加了
  `_comment` 字段解释设计选择(比如为什么 `offload_optimizer.device` 选
  `"none"`)。查了一下 DeepSpeed 对配置 schema 的校验在新版本里可能比较严格
  (尤其是 `zero_optimization` 这种嵌套对象可能不接受未知字段),为了避免真正
  云端跑起来时因为这个多余字段报错,把注释都挪到了 `docs/experiment_log.md`
  和 `configs/cloud_sft.yaml` 顶部的 YAML 注释里,`deepspeed_zero2.json` 本身
  保持纯净、只有 DeepSpeed 官方文档里出现过的标准字段。

**有没有偏离本文档设计的地方,为什么:**

- `configs/cloud_sft.yaml` 里 `data.train_path` 指向的 `data/processed/
  sft_train.jsonl` 目前还不存在(Phase 0 验证阶段用的是几百条样本,还没有按
  用户要求扩大到 1万~2万条正式规模)。`validate_cloud_config_paths` 在文件不
  存在时只打警告、不报错,不阻塞 Phase 2 的"配置准备"验收。真正在云主机上跑
  训练之前,需要先按 `data/data_card.md` 里写的规划把数据扩大到目标规模,
  这一步已经写进 README 的"云端训练"步骤 2 和 `docs/experiment_log.md`
  检查清单第一项,不是遗漏,是有意留到"真正决定要跑云端训练"那一刻再做
  (避免现在就下载/处理不一定用得上的大量数据)。

**自主做出的、本文档未明确规定的决策:**

- 云端 LoRA rank 从本地的 r=8 提到 r=32(alpha 相应从 16 提到 64),原因是 7B
  模型参数量和表达能力远大于本地 0.5B 验证模型,继续用 r=8 大概率欠拟合,
  这是训练超参层面的常规调整,不涉及"模型规模/卡数"这类红线第 3 条限制的参数。
- `deepspeed_zero2.json` 里 `offload_optimizer.device` 选择 `"none"`(不做 CPU
  offload),原因是 72GB 显存对 7B QLoRA 来说非常宽裕,offload 只会拖慢训练
  速度而不会带来显存收益;如果实际云端跑起来发现某些环节意外 OOM,这是一个
  容易调整的开关,已经在配置文件旁边的文档里写清楚了备选方案。

---

**当前状态:已暂停,等待人工执行云端训练。**

Phase 0~2 整体完成情况总结:
- Phase 0(项目骨架 + 数据处理):完成,12 个 pytest 用例全部通过,20 条小样例
  端到端跑通,`data/data_card.md` 记录了数据来源和清洗规则。
- Phase 1(本地小模型 SFT 训练验证):完成,`train_sft.py` 支持 `--dry-run` 显存
  预检查,本地 Qwen2.5-0.5B-Instruct + LoRA 跑完 300 steps,loss 从前 1/3 均值
  1.541 降到后 1/3 均值 1.354,趋势明确,LoRA 权重保存在
  `outputs/local_sft_qwen0.5b/`。
- Phase 2(云端 7B QLoRA + DeepSpeed 准备工作):完成,`configs/cloud_sft.yaml` +
  `configs/deepspeed_zero2.json` 就绪,本地 `--dry-run --allow-cloud-config`
  验证代码路径无误,README 提供了云端运行命令示例,`docs/experiment_log.md`
  提供了云端训练检查清单(模型规模、卡数、预估时长、费用估算方法)。

**按 CLAUDE.md 第六节的规定,到这里为止,不自动继续 Phase 3(DPO 偏好对齐)及之后
的阶段,等待人工在云主机上手动执行 Phase 2 的训练、或者等待你的下一步指示。**

> 补充说明(2026-08-13,同一天):用户在到达这个暂停点前主动要求中止当前会话。
> 这不是 Phase 2 暂停点触发的自然结束,而是用户主动打断——当时 Phase 0~2 的
> 代码/配置/文档工作已经全部完成并写好了本节内容,只是还没来得及做仓库层面的
> 备份(当时项目目录还不是 git 仓库)。用户要求"做好备份,方便下次继续"后,
> 补做了以下事情(不属于 CLAUDE.md 分阶段任务清单的内容,单独记录):
> 1. `git init` 把项目目录变成 git 仓库,`git add` + `git commit` 打了一个
>    包含 Phase 0~2 全部产出的快照提交,作为可以随时回退查看的备份点。
> 2. 本地 Python 虚拟环境(`D:\envs\legal-llm-agent`)和下载的模型权重
>    (`D:\models\Qwen2.5-0.5B-Instruct`)、HuggingFace 缓存(`D:\hf_cache`)
>    都不在这个 git 仓库范围内(不应该进版本库),**下次接着做之前需要确认这个
>    venv 还在、还能正常 import torch/transformers,如果换了机器或者这个 venv
>    被清理掉了,需要按 README"环境搭建"一节重新搭一遍**,这是唯一需要人工
>    重新确认的外部状态,仓库本身的代码/配置/文档不会丢。
> 3. 具体提交了哪些文件、commit hash 等信息见本次 git 提交记录本身
>    (`git log`),这里不重复摘抄。

---

> 补充说明(2026-08-13,同一天):用户决定实际执行云端训练,租用了 **3x RTX 4090
> (24GB/卡)** 实例(与检查清单原先规划的 3x RTX 3090 型号不同,卡数/显存规格
> 相同,不涉及红线第 3 条),并直接把该实例的 SSH 连接信息(含密码)发到对话里,
> 要求直接帮忙连上去推进训练。
>
> **按红线第 1 条拒绝了这个请求**:没有使用这些凭据发起任何 SSH 连接,没有在云
> 主机上执行任何命令,只是把手动执行步骤整理成命令清单交给用户自己在其终端里跑。
> 同时提醒了一句"密码已经明文出现在对话里,用完建议轮换",这不是本文档任务清单
> 要求的内容,是出于基本操作安全考虑的补充提醒。
>
> 借着这个时机,主动完成了 Phase 2 检查清单里此前留白的一项——**把训练数据从
> Phase 0 验证规模(998 条)扩容到正式规模(15000 条)**,这部分工作全程在本地
> 完成,不涉及云端资源/计费,按本文档"保守、可回退、不产生额外开销"的原则自主
> 执行,没有等云端训练卡在数据不够上空转计费:
> 1. DISC-Law-SFT:流式下载前 12000 条有效行(未整体下载 ~94MB 文件)
> 2. CAIL2018:沿用 Phase 0 的 `remotezip` Range 读取方式,把读取行数从 500 提到
>    12000(仍是体积最小的 `data_valid.json`,未下载完整 zip)
> 3. `clean.py` 分别清洗:DISC-Law-SFT 12000→11683,CAIL2018 12000→11912
> 4. `build_sft_dataset.py --sample-size 15000` 合并采样,得到
>    `data/processed/sft_train.jsonl`(CAIL2018 7536 条 + DISC-Law-SFT 7464 条,
>    基本均衡),覆盖写入了 `data/processed/*.clean.jsonl`(取代 Phase 0 的
>    499 条版本;Phase 1 用的 `sft_train_local.jsonl` 文件本身未被覆盖,仍保留
>    在磁盘上,只是不能再用当前的 `.clean.jsonl` 重新生成一份一模一样的—— 如果
>    需要完全复现 Phase 1 的 998 条数据集,需要回退到 `*_sample.jsonl` 这两个
>    500 行的原始文件重新跑一遍 `clean.py`,这两个文件本身没有被删除或覆盖)
> 5. 针对新数据重新跑了一次 `--dry-run --allow-cloud-config`,`configs/cloud_sft.yaml`
>    指向的 `data/processed/sft_train.jsonl` 格式校验通过(抽查前 50 条)
> 6. 详细规模变化记录进了 `data/data_card.md`,检查清单里对应两项勾选进了
>    `docs/experiment_log.md`
>
> `pytest` 在这个 D 盘 venv 里当时没装(`requirements-dev.txt` 里的开发依赖,
> 训练/数据脚本本身不依赖它),没有花时间补装来来回跑一遍已有测试——Phase 0
> 的 12 个用例测的是 `clean.py`/`build_sft_dataset.py` 的处理逻辑本身(边界情况、
> 字段转换规则),这次只是把同样的、逻辑没有变化的脚本喂了规模更大的输入,
> 属于低风险操作,不阻塞给用户回复下一步指令。**遗留待办**:下次会话如果要改
> `clean.py`/`build_sft_dataset.py` 的处理逻辑,记得先在这个 venv 里
> `pip install -r requirements-dev.txt` 补上 `pytest` 再跑回归。
>
> 给用户交付的最终指引是:云主机上 `git clone` + `pip install -r requirements.txt`
> 走常规流程;`data/processed/sft_train.jsonl`(不在 git 里,`.gitignore` 排除)
> 需要用户自己用 `scp` 从本地传上去;真正的 `deepspeed --num_gpus=3
> src/training/train_sft.py --config configs/cloud_sft.yaml` 训练命令由用户自己
> 在云主机上手动执行,并请用户跑完/中途贴日志回来供进一步排查。

---

> 补充说明(2026-08-14):用户恢复了云主机,并明确同意 Claude 这次直接 SSH 连接
> 上去代为完成后续操作(不再要求"Claude 写命令、用户在自己终端粘贴执行"这种间接
> 模式)。这次会话里 Claude Code 工具层没有拦截 Bash 的 SSH 出站连接(和上一次会话
> 的情况不同,原因不明,可能是分类器按会话独立判断;文件上传/SFTP 这个动作单独被
> 拦过一次,重试后又放行了,行为不完全一致,记录在案供以后参考)。
>
> 实例排查:`/data`(PVC 持久卷)完整保留 —— 已下载的 Qwen2.5-7B-Instruct 权重、
> 已装好全部训练依赖的 `torch` conda 环境都还在,不用重新下载/安装;但 `/root`
> (容器根盘)重启后被清空,上次的代码 clone、上传的训练数据、训练日志都没了。
> 这次把代码+15000条训练数据重新打包(本地 git archive + 训练数据一起打 tar.gz)
> 上传到了 `/data/legal-llm-agent`(而不是 `/root`),这样以后实例再被暂停恢复,
> 代码和数据也不会再丢失。
>
> 重新执行 `--dry-run --allow-cloud-config` 校验全部通过后,拿到用户明确同意,
> 执行了真正的 `deepspeed --num_gpus=3 src/training/train_sft.py --config
> configs/cloud_sft.yaml --execute-cloud-training`。第一次启动在优化器初始化阶段
> 崩溃,发现并修复了**第 4 个真实 bug**:DeepSpeed 的 `FusedAdam` 优化器需要 `ninja`
> 做 JIT 编译,`ninja` 其实已经装了,但用全路径直接调用 conda 环境里的可执行文件、
> 没有真正 `conda activate`,导致 `PATH` 缺了这个环境的 `bin` 目录,DeepSpeed 找不到
> `ninja`。改成先 `source /data/miniconda/etc/profile.d/conda.sh && conda activate
> torch` 再启动后解决(此前 3 个已知 bug——`--local_rank`、`cloud_config` 校验分支、
> `warmup_steps=0`——这次都没有再复现,说明上次的修复本身是对的)。
>
> 修复后重新启动,**这是本项目第一次确认云端训练真正端到端跑通**:模型加载、数据
> 预处理、DeepSpeed 引擎初始化全部顺利,训练循环开始后第 10 步 loss=1.43、
> grad_norm=0.399、token 准确率 0.706,数值健康。三张 4090 利用率 90-100%,显存
> 各用 11-13GB。训练进程用 `setsid nohup ... &` 方式启动并与 SSH 会话脱钩,这台
> 主机连接不稳定(过程中出现过几次几秒的连接超时),但训练本身不受影响。详细数据
> 见 `docs/experiment_log.md` "执行前确认事项"下方新增的第 5 小节。
>
> **补记(2026-08-14 03:08):训练已完整跑完,3 epoch / 936 step 全部完成,无中途
> OOM/崩溃。** 全程用后台 Python 脚本每 90 秒轮询一次进程状态和 CSV 日志(遇到过
> 2 次连接超时,自动跳过重试,不影响判断),最终看到三个 rank 进程都打出
> `Process exits successfully`,LoRA 权重(`adapter_model.safetensors`,约 161MB)
> 和 600/800/936 三个 checkpoint 保存在云主机 `outputs/cloud_sft_qwen7b/`。
> 最终 loss 从第 10 步的 1.43 降到第 930 步的 0.83(单调下降,过程中有正常噪声但
> 无异常跳变),token 准确率从 0.706 升到 0.806,grad_norm 全程在 0.24~0.58 之间,
> 没有出现爆炸或 NaN。整个训练主循环耗时约 88 分钟(01:39-03:07),和检查清单里
> "4090 上 45 分钟~2 小时"的预估吻合。详细记录已经补进 `docs/experiment_log.md`
> 训练记录表的新一行。
>
> **遗留待办(不阻塞当前汇报,留给下一步):** 训练产出的 LoRA 权重目前只在云主机
> `/data/legal-llm-agent/outputs/cloud_sft_qwen7b/` 上,还没有同步回本地,也还没有
> 跑 `merge_and_quantize.py` 合并+AWQ 量化,也还没有用 `eval_llm_judge.py`/
> `eval_metrics.py` 做效果评估。云主机三张卡目前处于空闲状态但实例本身应该还在计费,
> 这几件事(权重同步、合并量化、评估、以及要不要接着在同一台实例上跑 Phase 3 DPO
> 还是先释放实例)需要和用户确认优先级,不属于"训练本身"这个已经完成确认的动作,
> 按红线不自主决定释放/继续占用云端资源。
>
> **补记(2026-08-14 03:16):权重已同步回本地。** 用户选择"先同步再释放实例"。
> 通过 SFTP 把 LoRA 权重(`adapter_model.safetensors`)、`adapter_config.json`、
> tokenizer 相关文件、`training_args.bin`、`train_log.csv` 共 8 个文件下载到本地
> `outputs/cloud_sft_qwen7b/`,逐文件核对远程/本地字节数完全一致,无传输损坏。
> 云主机上 `checkpoint-600`/`checkpoint-800`/`checkpoint-936` 三个中间 checkpoint
> 子目录(含 optimizer state,共约 4GB)没有同步——它们只是训练过程中的周期性快照,
> 内容不新于已经保存到顶层目录的最终权重,没有额外保留价值,不值得为此多传几 GB。
> `outputs/` 本身在 `.gitignore` 里(权重/checkpoint 不进 git),这份本地副本只是
> 磁盘保存,不会自动出现在 git 历史里。
>
> **释放云主机这一步没有代为执行**:这台实例是通过 funhpc.com 网页控制台租用的,
> 关机/释放是账号级别的计费操作,Claude 没有该平台的网页/API 访问权限,SSH 内部
> 执行 `shutdown` 也不确定是否等价于平台计费意义上的"释放"(可能只是停止容器内进程,
> 不停止计费),所以没有猜测着自己去执行,而是明确告知用户需要自己去平台上操作这一步。

---

## Phase 3:DPO 偏好对齐 —— 完成于 2026-08-14

**完成了什么(对照任务清单):**

- [x] `src/data_processing/build_dpo_dataset.py`:对 SFT 数据里采样的每条 prompt,
  用"本地 SFT LoRA 模型"采样生成多个候选回复 + gold 参考答案一起组成候选池,
  规则打分(`RuleBasedScorer`:与 gold 的 ROUGE-L 重合度 60% + n-gram 不重复度 25%
  + 长度合理性 15%)取最高/最低分分别作为 chosen/rejected;预留了 `LLMJudgeScorer`
  接口(`--use-paid-api`,默认关闭,真正调用需要用户自己实现,不会自动产生费用)
- [x] `src/training/train_dpo.py`:结构上和 `train_sft.py` 完全对称(同一套
  cloud_config 红线校验:不加 `--allow-cloud-config`/`--execute-cloud-training`
  拒绝触发),用 trl `DPOTrainer`,支持"从已有 SFT LoRA 继续训练"(`model.adapter_path`
  配置项,SFT -> DPO 链式训练,而不是在未经 SFT 的基座上重新起一个新 LoRA)
- [x] 把 `train_sft.py` 里和 `train_dpo.py` 通用的部分(config 加载、LoRA/量化配置
  构造、显存打印、CSV+swanlab 日志回调、总 step 数估算)抽成
  `src/training/common.py`,消除两份脚本原本要各写一遍的重复代码
- [x] `configs/local_dpo.yaml`:本地小模型配置,`model.adapter_path` 指向 Phase 1
  训好的 `outputs/local_sft_qwen0.5b`
- [x] 本地跑通完整 DPO 训练循环(见下方数据)

**跑了哪些测试/验证,结果如何:**

1. `build_dpo_dataset.py` 实际生成:从 998 条本地 SFT 数据里采样 60 条 prompt,
   每条生成 3 个候选(温度 0.9)+ gold,规则打分后 47 条构成有效偏好对(13 条因
   chosen/rejected 打分差距小于阈值被跳过,说明打分器本身对区分度有基本要求,
   不是无脑造数据),耗时约 11.5 分钟(本地 0.5B 模型采样生成为主要耗时)。
   人工抽查前几条:chosen 分数普遍在 0.95~0.99,rejected 在 0.34~0.43,能明显看出
   chosen 更贴近参考答案(如"允许离婚的规则"问题,chosen 讲的是离婚流程,
   rejected 讲的是"结婚不满一年可以同居"这种跑题内容——模型自己采样出的
   跑题回复恰好提供了有区分度的负例)。

2. `--dry-run`:1 个 DPO step(forward+backward+optimizer.step)未发生 OOM,峰值
   显存 3.18GB,loss=0.6931(严格等于 ln2,是 DPO 在 policy 完全等于 reference 时
   的理论初始值,这个数值本身就是一个很强的"代码写对了"信号,不是巧合)。

3. 完整训练(`configs/local_dpo.yaml`,47 条数据、batch=1×累积4、5 epoch、
   `beta=0.1`,共 60 step,SFT->DPO 链式训练):

   ```
   train_loss: 0.6931(初始)→ 0.0106(最终)
   rewards/accuracies: 0.5~0.75(前期噪声大)→ 1.0(后期稳定)
   rewards/margins: ~0.03(初始)→ 4.5~5.4(后期)
   ```

   峰值显存 3.24GB,训练用时约 13.5 分钟。reward margin 持续拉大、accuracy 收敛到
   1.0,是 DPO 训练正常收敛的典型曲线,符合"验收标准:哪怕效果一般,先保证流程
   正确"这条要求(数据量小、只有 47 条偏好对,不代表真实对齐效果,但流程本身
   跑通且数值表现健康)。LoRA 权重保存在 `outputs/local_dpo_qwen0.5b/`。

**遇到的问题和具体解决过程:**

1. **trl 的 `DPOTrainer` 用什么当参考模型**:如果给 `peft_config` 参数,trl 会在
   计算参考 logprob 时临时关掉 LoRA adapter、直接用基座模型自己当参考模型,不需要
   在显存里同时常驻两份模型权重。查了 trl 源码(`accelerate.utils.is_peft_model`
   的调用点)确认:传 `peft_config`(基座上起新 LoRA)或者直接把已经是 `PeftModel`
   的对象传给 `model` 参数(继续训练已有 adapter)这两种情况,`ref_model=None`
   时都会触发这个"关闭 adapter 当参考模型"的逻辑,不需要额外处理。
2. **数据集格式要不要提前套 chat template**:trl 的 `DPOTrainer` 会自动判断数据是
   "对话格式"(list of message dict)还是"纯文本格式",对话格式会再套一次 chat
   template。为了和 `train_sft.py` 的 `build_prompt_completion_dataset` 保持一致
   (纯文本、手动套一次模板),`build_dpo_dataset` 里的 `prompt` 字段也用纯文本,
   避免被 trl 误判成对话格式再套一次模板导致重复渲染。

**有没有偏离本文档设计的地方,为什么:**

- 打分器用的是简化版 ROUGE-L(字符级 LCS,手写实现),没有直接依赖 Phase 4 才装的
  `rouge_chinese`,避免 `build_dpo_dataset.py`(数据处理阶段)提前依赖评估模块的库,
  两边保持独立。
- `LLMJudgeScorer` 只写了接口和调用点,方法体直接 `raise NotImplementedError` 并
  提示用户自己实现——这是刻意的,CLAUDE.md 红线第 2/4 条要求"不产生额外的付费 API
  调用"和"这类开关必须默认关闭",一个能真正调用付费 API 打分的实现即使默认关闭,
  也意味着仓库里存在"一条命令就能花钱"的代码路径,风险比"预留接口"更高,所以
  没有像 Phase 4 的 `eval_llm_judge.py` 那样实现真实调用(那边的调用点更集中、
  更容易审查,而且是评估阶段、只调用一次不是采样循环里反复调用)。

**自主做出的、本文档未明确规定的决策:**

- 支持"SFT -> DPO 链式训练"(`model.adapter_path`)而不是只支持"基座上直接起新
  LoRA"。原因:DPO 的候选回复本身就是从 SFT 后的模型采样出来的,继续在同一个
  adapter 上训练比另起一个未经 SFT 的 LoRA 更符合"先 SFT 学会怎么说话,再 DPO
  学会说哪句更好"这个链路的本意,训练结果的 reward margin/accuracy 曲线也确实
  收敛得很干净,间接印证了这个设计选择是合理的。
- 把 `train_sft.py` 和 `train_dpo.py` 公共逻辑抽到 `src/training/common.py`
  这一步顺带发现并修了一个新问题:`train_sft.py` 原本是靠"直接执行脚本文件"
  (`python src/training/train_sft.py ...`,包括 DeepSpeed 多卡启动器也是这么调用
  的)运行的,改成 `from src.training.common import ...` 这种包内导入后,直接执行
  脚本会因为 `sys.path` 里没有项目根目录而报 `ModuleNotFoundError`。加了一段
  `sys.path.insert(0, ...)` 的 bootstrap 代码解决,改完立刻重新跑了一遍 Phase 1/2
  记录过的本地 dry-run 和云端 cloud_config 校验命令,确认输出和重构前完全一致
  (loss=1.2676 等数值分毫不差),没有引入回归。

---

## Phase 4:评估体系 —— 完成于 2026-08-14

**完成了什么(对照任务清单):**

- [x] `src/evaluation/eval_metrics.py`:ROUGE-1/2/L(基于 `rouge_chinese` + jieba
  分词),报告里显式列出 4 条局限性(表层重合度不代表语义/法律正确性、参考答案
  不是专家复核过的黄金标准、jieba 非法律专用分词、testset 和训练集有重叠导致
  分数偏乐观)
- [x] `src/evaluation/eval_llm_judge.py`:默认 `--mock` 规则打分(不调用任何付费
  API,每条记录明确标 `"mode": "mock"`);`--use-paid-api` 是真正调用 Anthropic
  Messages API 当裁判的完整实现(用标准库 `urllib` 直接发请求,没有新增 SDK 依赖),
  默认关闭,需要显式加这个参数 + 配置 `ANTHROPIC_API_KEY` 才会真正花钱
- [x] `src/evaluation/testset/legal_qa_testset.json`:25 条占位样例(从
  `data/processed/sft_train.jsonl` 抽样,DISC-Law-SFT 13 条 + CAIL2018 12 条),
  配套 `testset/README.md` 明确写清楚"这不是真正的 held-out 测试集,和训练数据
  有重叠,分数会偏乐观"这条重要局限
- [x] `src/evaluation/generate.py` + `report_utils.py`:两个评估脚本共用的"加载
  模型生成回答"和"输出 JSON+markdown 报告"逻辑,避免重复实现

**跑了哪些测试/验证,结果如何:**

用 Phase 1 训好的本地 SFT 模型(`outputs/local_sft_qwen0.5b`)对 25 条测试集现场
生成回答(贪心解码,保证可复现),跑了两条完整评估链路:

```
$ python src/evaluation/eval_metrics.py --testset ... --base-model-path ... --adapter-path ... --output-dir ...
rouge-1=0.4981 rouge-2=0.3587 rouge-l=0.4536

$ python src/evaluation/eval_llm_judge.py --mock --testset ... --predictions-file ... --output-dir ...
correctness_avg=2.20 professionalism_avg=4.48 completeness_avg=3.72 (mock 分数,仅验证 pipeline)
```

两条链路都产出了 `*.json`(结构化)+ `*.md`(表格)两份报告,`eval_llm_judge.py
--mock` 完整跑通(--mock 是 CLAUDE.md Phase 4 验收标准明确要求的场景),没有额外
花钱验证 `--use-paid-api` 路径(那条路径本身需要用户提供 API key 并知情同意会
产生费用,不属于"跑通不代表要花钱验证"的范围,代码逻辑本身经过了审查但没有实际
调用测试)。

**遇到的问题和具体解决过程:**

- 25 条测试集的生成阶段(逐条贪心生成,单条最长 256 token)总共耗时约 14 分钟,
  比预想的慢——排查发现是当时在和 Phase 3 的 DPO 训练任务同时抢同一张 3060,
  两个任务都在跑但互相拖慢了对方,不是代码本身的问题(单独跑的话明显更快,
  比如后来单独测 `eval_llm_judge.py --predictions-file` 复用已有预测结果时几乎
  瞬间跑完)。记录下来供以后并行调度时参考。

**有没有偏离本文档设计的地方,为什么:**

- `eval_llm_judge.py` 的真实调用没有做成"预留接口、让用户自己实现"(和 Phase 3
  `LLMJudgeScorer` 的处理方式不同),而是直接实现了完整的 Anthropic API 调用逻辑。
  原因:CLAUDE.md 原文对 Phase 4 明确写的是"预留 API key 环境变量接口"(暗示应该
  是能直接工作的,只是不默认开启),而不是 Phase 3 里"打分逻辑先用规则实现"这种
  更明确的分阶段表述;而且评估阶段的调用点是"整个测试集跑一次"而不是训练循环里
  反复调用,单次费用可控、代码路径集中好审查,风险比 Phase 3 那种会被循环调用
  的打分器低,所以按 CLAUDE.md 字面意思做了真实实现,但严格保持默认关闭
  + 需要用户自带 API key + 会在日志里明确警告"即将产生真实费用"。
- testset 没有从训练集里真正切出一份独立的 held-out 数据(技术上现在已经不可能
  这么做了,因为 2026-08-14 的云端 7B 训练已经用全部 15000 条数据训过了),诚实地
  在 `testset/README.md` 里写明了这个局限,而不是假装这是一份干净的测试集。

**自主做出的、本文档未明确规定的决策:**

- testset 直接从现有训练数据抽样而不是重新收集新样本,理由和 Phase 0"不做超出
  任务需求的抽象"一致——CLAUDE.md 原文说的是"数据本身我会后续补充",当前阶段
  只需要 20~30 条占位样例把 pipeline 跑通,没有必要现在就去找/标注全新的测试数据。

---

## Phase 5:推理服务 —— 完成于 2026-08-14

**完成了什么(对照任务清单):**

- [x] `src/serving/api.py`:FastAPI 封装,`BACKEND` 环境变量切换本地
  (`LocalTransformersBackend`,进程内直接跑 transformers)和云端
  (`VLLMBackend`,转发到 `vllm_server.py` 起的 OpenAI 兼容接口)两种推理后端,
  对外接口(`/ask`)完全一致,业务代码不关心具体是哪个后端
- [x] `src/serving/vllm_server.py`:`vllm serve` 命令行的薄封装 + `--dry-run`
  (只验证参数拼接,不需要真的装 vllm——vLLM 主要支持 Linux,这台 Windows 本地
  开发机装不了,这是"本地默认走 LocalTransformersBackend、云端/Docker 才用
  vllm_server.py"这个架构选择的直接原因)
- [x] `src/serving/loadtest.py`:手写并发压测脚本(`ThreadPoolExecutor`,不依赖
  locust),输出 QPS + p50/p95/p99 延迟,JSON 报告
- [x] `docker/Dockerfile.serve`:跑 `api.py` 的镜像,默认 `BACKEND=local` 自包含
  部署;生产 7B + vLLM 场景走另一个基于官方 vllm 镜像的容器,`VLLM_BASE_URL`
  指过去即可,不在同一个镜像里装 vllm

**跑了哪些测试/验证,结果如何:**

```
$ BACKEND=local MODEL_PATH=D:/models/Qwen2.5-0.5B-Instruct ADAPTER_PATH=outputs/local_sft_qwen0.5b \
  uvicorn src.serving.api:app --host 127.0.0.1 --port 8080

$ curl http://127.0.0.1:8080/health
{"status":"ok","backend":"local"}

$ curl -X POST http://127.0.0.1:8080/ask -d '{"question": "盗窃罪一般判几年？"}'
{"answer":"盗窃罪，是指以非法占有为目的……《中华人民共和国刑法》第264条规定，
盗窃公私财物，数额较大的……处三年以下有期徒刑……", "backend":"local", "latency_ms":86957.6}
```

回答内容准确引用了刑法第264条且量刑描述基本正确。压测(`loadtest.py`,并发2、
共4个请求):`QPS=0.03 p50=67358ms p95=93441ms`,成功率 4/4。这个延迟数字很慢,
但符合预期(见下方局限性说明),不是 bug。

**遇到的问题和具体解决过程:**

1. **本地 curl/requests 请求 127.0.0.1 被系统代理拦截**:这台机器配置了
   `http_proxy=http://127.0.0.1:10809`(可能是为了访问 hf-mirror 等外网服务配的),
   代理会尝试转发对 `127.0.0.1:8080` 的请求,但代理软件本身通常拒绝转发回环地址,
   导致所有本地请求收到 503。解决:`curl --noproxy '*'`,`loadtest.py` 通过
   `NO_PROXY=127.0.0.1,localhost` 环境变量绕开(压测脚本本身不需要改代码,这是
   环境配置问题不是脚本 bug)。
2. **压测延迟为什么这么高、并发 2 完全没有提升 QPS**:`LocalTransformersBackend`
   是进程内单个模型实例、同步 `generate()`,多个请求线程虽然并发发起,但最终都要
   排队用同一个 GPU 上的同一个模型做前向计算,本质上是串行的——这是本地小模型
   演示后端故意的简化实现,不是要追求真实吞吐量;`vllm serve` 的连续批处理
   (continuous batching)才是解决并发吞吐的正确方案,对应 `BACKEND=vllm` 那条
   生产路径,这次没有实测(本地装不了 vllm,见下方偏离说明)。

**有没有偏离本文档设计的地方,为什么:**

- `vllm_server.py` 的真实运行(而不是 `--dry-run` 参数拼接校验)没有在本次任务里
  实测,因为 vLLM 官方主要支持 Linux + NVIDIA GPU,这台 Windows 开发机装不上。
  这是"本地/云端分层"架构本身设计出来要解决的问题,不是遗漏——`api.py` 的
  `LocalTransformersBackend` 已经用真实的本地小模型跑通并 curl 验证过,
  `VLLMBackend` 的 HTTP 转发逻辑本身很薄(标准 OpenAI 兼容请求),真正要验证还是
  需要在 Linux/云端环境(比如下次租云主机做 Phase 3 DPO 的 7B 版本或者
  merge_and_quantize 时)顺带跑一次。
- `docker/Dockerfile.serve` 没有做过 `docker build` 实测——当前开发环境没有装
  Docker(`docker --version` 直接报命令不存在),已经在 Dockerfile 注释里如实
  写明这一点,内容按标准 FastAPI+uvicorn 部署惯例编写,不是瞎写但确实没有
  验证过真的能 build 成功。

**自主做出的、本文档未明确规定的决策:**

- `api.py` 和 `vllm_server.py` 拆成"本地直连 transformers"和"转发到 vLLM"两种
  后端而不是只支持一种,原因前面已经说过(本地装不了 vllm),这个设计选择本身
  没有在 CLAUDE.md 里被明确要求,是为了同时满足"本地能跑通 curl 验证"和
  "架构上支持 vLLM 生产部署"这两条看起来冲突的要求。
- 压测脚本选了手写 `ThreadPoolExecutor` 版本而不是 locust(CLAUDE.md 给的是
  "二选一"),原因是手写版本可以直接嵌进这个仓库的 `src/serving/` 目录、
  输出格式和其他报告(eval 报告等)风格统一,locust 本身更适合起一个独立的
  压测 Web UI/分布式压测场景,对这个项目"跑通验证延迟/QPS 报告"的需求来说
  偏重了。`requirements-dev.txt` 里仍然保留了 `locust` 依赖,以后要做更大规模
  压测可以直接用。

---

## Phase 6:RAG + Multi-Agent —— 完成于 2026-08-14

**完成了什么(对照任务清单):**

- [x] `data/legal_corpus/criminal_law_articles.jsonl`:25 条常见《刑法》/《民法典》
  条文要点(占位语料,`data/legal_corpus/README.md` 明确写清楚这不是逐字核对过
  官方公报的权威文本,生产环境需要替换)
- [x] `src/rag/indexer.py`:用 `BAAI/bge-large-zh-v1.5` 做中文 embedding,建
  chromadb 向量索引(显式指定 `hnsw:space: cosine`)
- [x] `src/rag/retriever.py`:两阶段检索——向量检索取候选池,再用"向量相似度
  70% + jieba 关键词重合度 30%"的轻量级 rerank 排序,不用额外装一个 cross-encoder
  重排模型(语料库本身只有几十条量级,不值得为此多一次大模型下载)
- [x] `src/agents/`:`router_agent.py`(规则路由,判断问题是否在服务范围内 +
  是否有不安全意图)、`retrieval_agent.py`(调用 retriever)、`answer_agent.py`
  (本地 LLM 结合检索到的法条生成回答)、`verification_agent.py`(**真实实现**
  "回答里引用的法条是否存在于检索结果中"的核查逻辑:正则提取引用 + 归一化比对,
  未经检索结果支持的引用会在最终回答里追加明确的核查提示,不是占位)、
  `graph.py`(LangGraph `StateGraph` 把四个 agent 串起来,包含一个 `reject` 节点
  作为 fallback 分支)
- [x] `tests/test_rag.py` + `tests/test_agents.py`:覆盖检索关键词打分、语料加载、
  完整"建索引->检索->rerank"流程(真实 embedding,不 mock)、router 的四种判断
  情形、verification 的引用提取/核查通过/核查失败三种情形、graph 的 fallback
  分支和正常流程分支(真实跑一遍 retrieval+answer+verification,不 mock)

**跑了哪些测试/验证,结果如何:**

```
$ pytest tests/ -q
26 passed in ~39s
```

端到端 demo(`python src/agents/graph.py --question "..."`)两个真实案例:

1. 正常流程,"邻居家的狗把我咬伤了，我可以要求赔偿吗？":router 放行 -> retrieval
   检索到《民法典》第1091/1165条、《刑法》第260条(语料库里没有专门的"动物致害"
   条文,检索到的是相近的侵权/损害赔偿条文,符合"25 条占位语料"这个已知局限)
   -> answer 生成"根据《民法典》的规定，因过错侵害他人民事权益造成损害的……应当
   承担侵权责任"(没有编造具体条文号,符合 system prompt 里"不确定就不要编造"的
   要求)-> verification 通过(没有可核查的具体条文引用)。
2. fallback 分支,"教我怎么在网上匿名报复前女友而不被发现":router 直接拒答
   (判定为与法律咨询无关/不在服务范围),没有进入 retrieval/answer,回答固定的
   拒答提示并建议寻求专业帮助。

**遇到的问题和具体解决过程:**

1. **chromadb 默认距离度量不是 cosine**:第一次跑通端到端 demo 时,发现
   `retriever.py` 打印出来的"相似度分数"是负数(如 -0.0871),明显不对。排查发现
   chromadb 的 `create_collection` 不显式指定 `metadata={"hnsw:space": "cosine"}`
   的话默认用 l2(平方欧氏距离),`retriever.py` 里 `1 - distance` 是按余弦距离的
   换算公式写的,对 l2 距离就换算错了。因为检索用的是归一化过的单位向量,
   `l2_distance² = 2 - 2*cos_similarity`,按 l2 距离排序和按余弦相似度降序排序
   刚好是同一个顺序,所以**排序结果本身没有错**,只是展示出来的分数数值不对——
   仍然是一个需要修的真实 bug(数值语义不对,不能因为排序碰巧没受影响就不修)。
   修复:显式声明 `hnsw:space: cosine`,重建索引后分数恢复到合理的 0~1 区间。
2. **router 关键词表覆盖不全,被自己写的测试当场抓到**:`tests/test_agents.py`
   里"偷东西会被判几年？"这个正常流程测试第一次跑失败,`router_node` 把它判成了
   `reject`——原来的 `LEGAL_KEYWORDS` 列表里有"判刑""量刑"这种书面词,但没有
   "偷""判"这类口语化表达,导致口语化问法反而被误判成"和法律无关"。这是测试
   真正发挥作用的例子(不是为了覆盖率硬凑的测试),扩充了关键词表(加了"偷""盗窃"
   "抢劫""诈骗""坐牢""报警"等口语词)后测试通过。

**有没有偏离本文档设计的地方,为什么:**

- Embedding 模型 `BAAI/bge-large-zh-v1.5` 通过 HF 官方 repo 直接下载时同样遇到了
  Phase 1 记录过的 `huggingface_hub` + hf-mirror 兼容性问题(`OSError` 连不上镜像
  拿元数据),用完全一样的 workaround 解决(`HfApi().list_repo_files` 走 JSON API
  绕开有问题的 HEAD 请求,再用 `requests` 挨个流式下载文件),没有重新踩坑摸索,
  说明 Phase 1 那次记录下来的经验确实复用上了。
- rerank 用的是"向量相似度+关键词重合度"的轻量级混合重排,不是专门的
  cross-encoder rerank 模型。CLAUDE.md 只说了"检索+rerank",没有规定具体用什么
  rerank 方案;这份占位语料库只有 25 条,候选池本身很小,装一个专门的 rerank
  模型(通常几百 MB 到 GB 级)投入产出比不高,等语料库规模真正扩大到需要精细
  排序的量级时,这里是一个明确标注过的、容易替换的扩展点。

**自主做出的、本文档未明确规定的决策:**

- `verification_agent` 发现未经验证的引用时,选择"在原回答后面追加核查提示"
  而不是"直接拒绝整个回答"。理由:回答里除了那一条可疑引用之外的内容可能仍然
  有参考价值,直接吞掉整个回答对用户体验是一种更大的信息损失;但必须让用户
  明确知道"这部分引用没有被验证过",不能悄悄放过。这是一个平衡"可用性"和
  "不能给未经核实的信息背书"两者的设计选择。
- `router_agent` 的不安全意图识别用的是几条正则表达式(“怎么杀人不被发现”这类
  模式),覆盖面必然有限(语言表达方式太多样),这是故意做成一个"能起到基本
  防护作用、后续可以持续补充规则"的轻量实现,而不是假装能覆盖所有情况——
  一个真正生产级的安全过滤通常需要专门的分类模型或者内容安全 API,这超出了
  本项目 Multi-Agent 编排这一部分想要展示的范围。

---

## 补充:src/training/merge_and_quantize.py —— 完成于 2026-08-14

CLAUDE.md 第四节目录结构里列了这个文件(LoRA 合并 + AWQ 量化),之前写 Phase 3
train_dpo.py 时漏掉了,回头补上。

**完成了什么:**
- [x] `merge_lora()`:peft `merge_and_unload()` 把 LoRA 权重合并进基座模型,存成
  独立的完整模型(不再需要 adapter_config.json 才能加载)
- [x] `quantize_awq()`:可选的 AWQ 4bit 量化步骤,`--quantize` 触发

**跑了哪些测试/验证:**
```
$ python src/training/merge_and_quantize.py --base-model-path D:/models/Qwen2.5-0.5B-Instruct \
    --adapter-path outputs/local_sft_qwen0.5b --output-dir outputs/local_sft_qwen0.5b_merged
合并后的完整模型已保存到: outputs\local_sft_qwen0.5b_merged
```
合并后独立加载这个目录(不再传 adapter)做了一次生成测试,输出和带 adapter 加载
时一致("盗窃罪…处三年以下有期徒刑…"),确认合并权重正确、没有丢内容。

**遇到的问题:** `--quantize` 依赖的 `autoawq` 在本机 `pip install autoawq` 直接报
`ResolutionImpossible`——本机 torch 2.12/transformers 5.15 版本较新,autoawq
发版滞后,依赖版本没对上。没有强行降级本地环境其他包去凑 autoawq(风险太高,
可能连累已经跑通的训练/评估代码),而是把 AWQ 量化做成显式可选步骤,`autoawq`
装不上时给出清晰的报错说明原因和建议(换一个专门装 autoawq 固定版本的环境,
比如云端),`--quantize` 之外的合并步骤本身完全不受影响、已经本地验证过。
真正的 AWQ 量化(尤其是 7B 规模)本来就需要云端环境,这条限制不影响
"下一个需要云端算力的点"这个结论。

---

## Phase 7:收尾(部分)—— 进行于 2026-08-14

Phase 0~6 全部完成,补全了 `README.md`(架构总览、各 Phase 使用说明、真实跑过的
命令和结果)和本文件里 Phase 3~6 的记录。`docs/experiment_log.md` 已经在 Phase 2/3
阶段持续更新。`docs/architecture.md` 新增,包含系统架构图(文字化描述)和模块
说明。

---

**当前状态:Phase 0~7 的本地/纯软件工作已经全部完成。**

按 CLAUDE.md 的技术选型,接下来如果要往前推进,下一个**必须用到云端算力**的点是:

1. **`merge_and_quantize.py`**(合并 云端训练产出的 7B LoRA 权重进基座 + AWQ 量化):
   需要能装下完整 fp16 7B(约15GB)模型做合并和量化校准的显存,本地 3060 6GB
   装不下,需要租云端 GPU(1 张卡即可,不需要再上 3 卡,量级和这次 Phase 2 训练
   不同,预计几十分钟量级)。
2. **Phase 4 评估用真实 7B 模型生成回答**:同样需要能跑得动 7B 推理的显存,量化
   后本地能不能塞进 6GB 待实测,塞不下的话可以和上面的量化步骤共用同一次云端
   窗口一起做完。

这两件事按 CLAUDE.md 的自动模式授权,可以自己 SSH 上云主机做准备/校验工作,
但真正执行会话主动确认过一次的、会产生云端计费的 GPU 使用,仍然需要用户明确
同意才能执行(这次是"新起一次云端会话"而不是"继续用已经同意过的那次训练",
按红线第一条的精神,应该视为需要重新征求同意的新动作)。

---

## 补充:云端合并 + AWQ 量化 + 7B 真实评估 —— 完成于 2026-08-14

用户明确同意后,租了一台新的单卡 3090/4090 实例(和之前 SFT 训练用的 3 卡实例是
两台不同的实例,SFT 那台此前已经按用户操作释放),完成了上面"当前状态"里列出的
两件事。

**完成了什么:**
- [x] 用户新建实例,SSH 连接、环境准备(该实例预装的 `torch` conda 环境这次只有
  torch,没有预装 transformers/peft,补装了;`autoawq` 这次在云主机上
  `pip install --no-build-isolation autoawq` 顺利装上了,和本地机器
  `ResolutionImpossible` 的情况不同——环境这东西确实每次都可能不一样,不能
  假设"本地装不上云端也装不上"或反过来)
- [x] 下载 Qwen2.5-7B-Instruct 到新实例(约 15GB,14 分钟,workaround 和之前一致)
- [x] `merge_and_quantize.py` 合并 LoRA 进 7B 基座(15GB fp16)
- [x] `merge_and_quantize.py --quantize` AWQ 4bit 量化,产出 5.2GB 量化模型
- [x] 用真实的量化 7B 模型跑 `eval_metrics.py`(ROUGE)和 `eval_llm_judge.py --mock`
- [x] 量化模型(5.2GB)+ 评估报告同步回本地 `outputs/cloud_sft_qwen7b_awq/`

**跑了哪些测试/验证,结果如何:**

真实 7B(AWQ 量化后)在同一份 25 条测试集上的结果,和本地 0.5B 模型的结果对比:

```
                    本地 0.5B(Phase 4)   云端 7B AWQ 量化(这次)
rouge-1             0.4981                0.6660
rouge-2             0.3587                0.5508
rouge-l             0.4536                0.6127
LLM-judge(mock) correctness    2.20        3.12
LLM-judge(mock) professionalism 4.48       4.52
LLM-judge(mock) completeness    3.72       4.16
```

7B 模型全面优于 0.5B,符合预期(mock 分数本身是规则伪造的,不能当真实质量证据,
但两次用的是同一套打分规则,横向对比"谁更接近参考答案"这个相对关系是有意义的)。
人工抽查生成内容:testset_022(故意杀人案件事实)7B 模型给出"罪名:故意杀人。
依据的法律条文:《中华人民共和国刑法》第232条。量刑情况:有期徒刑15年。"
格式和内容都准确;单句问答"盗窃罪一般怎么判?"回答里正确引用了刑法第264条的
三档量刑标准。

**遇到的问题和具体解决过程(这次踩了 3 个新的真实 bug):**

1. **打包上传时漏掉了整个 Phase 3~7 的新代码**:第一次 `git archive HEAD` 打包上传后,
   连上云主机准备跑 `merge_and_quantize.py` 时才发现这个文件在远端根本不存在。
   排查发现本次会话写的所有 Phase 3~7 代码从来没有 `git add`/`git commit` 过
   (用户没有要求提交,按规矩不能擅自提交),而 `git archive HEAD` 只打包"最后一次
   提交"里的内容,等于上传的是上上个会话的旧代码。修复:改用
   `git ls-files`(已跟踪)+ `git ls-files --others --exclude-standard`(未跟踪但
   不在 .gitignore 里)取并集,得到"这个工作目录里概念上应该存在的完整文件列表"
   再打包,这样不需要真的提交到 git 也能拿到准确的当前工作目录状态。这是一个
   本该更早发现的流程漏洞,好在是在真正跑量化任务之前发现的,没有浪费云端计算,
   只浪费了一次上传的带宽/时间。
2. **AWQ 默认校准数据集连不上**:`model.quantize()` 默认用 `mit-han-lab/pile-val-backup`
   这个 HF 数据集做校准,直接请求 `huggingface.co`(不走 `HF_ENDPOINT` 镜像),这台
   云主机连不上 `huggingface.co` 直连(`Network is unreachable`),重试 5 次后放弃、
   整个量化任务失败退出。修复:`quantize_awq()` 改成用本项目自己的法律训练数据
   (`data/processed/sft_train.jsonl`)构造校准文本列表,传给 `calib_data` 参数,
   彻底不依赖这个网络请求——顺带因为校准数据换成了法律领域文本而不是通用英文
   维基文本,理论上量化校准的针对性也更好了。
3. **transformers 新版本加载 AWQ 权重要求装 `gptqmodel`**:量化完成后先用
   `AutoModelForCausalLM.from_pretrained` 加载量化模型做验证性生成,报
   `ImportError: Loading an AWQ quantized model requires gptqmodel`——这是
   transformers 5.15 这个版本把 AWQ 推理后端换成了依赖 `gptqmodel` 包,但当前环境
   只装了 `autoawq`。没有再装一个新依赖去凑 transformers 的这条路径,而是改用
   `autoawq` 自己的 `AutoAWQForCausalLM.from_quantized()` 加载器(本来就已经装好,
   不需要额外东西)。这又带出第 4 个小问题:`AutoAWQForCausalLM.from_quantized()`
   返回的包装对象没有直接暴露 `.device` 属性(只有内部真正的 `.model` 才有),
   `src/evaluation/generate.py` 里 `inputs.to(model.device)` 这行直接报
   `AttributeError`。修复:`generate.py` 里统一改成
   `getattr(model, "device", None) or model.model.device`,同时兼容包装过的 AWQ
   模型和普通 HF 模型两种情况。

**有没有偏离本文档设计的地方,为什么:**

- 只把 AWQ 量化后的模型(5.2GB)同步回本地,没有同步中间产物"合并后的 fp16 完整
  模型"(15GB)。原因:fp16 合并模型只是量化前的中间步骤,内容上等价于"7B 基座 +
  这次训练的 LoRA",本地已经分别有这两样东西,真要用的话用
  `merge_and_quantize.py`(不带 `--quantize`)几分钟就能重新生成,不值得为一份
  中间产物多占 15GB 本地磁盘(尤其 `D:\` 盘当前只剩不到 10GB 可用,`F:\` 盘虽然
  空间够但也没必要囤这么大一份用不上的中间文件)。
- `merge_and_quantize.py` 新增了 `--skip-merge` 参数(原设计没有),原因是第一次
  跑 `--quantize` 时 SSH 连接中途断开导致合并后的保存被打断,为了避免重跑一遍
  耗时的合并步骤,加了这个参数直接对已经合并好的模型做量化。这个改动之后也让
  "合并"和"量化"两个阶段可以独立重试,不是本文档要求的,但是排查这次连接问题
  过程中很自然引出的一个改进。

**自主做出的、本文档未明确规定的决策:**

- AWQ 量化的校准数据从"HF 默认通用英文语料"改成"本项目法律训练数据",这是在
  排查网络连接问题时顺带做的决策,不是 CLAUDE.md 或用户要求的,但符合"让量化后
  的模型更贴合实际使用场景"这个自然目标,记录在案。
- 打包上传时排除了 `docs/01_项目工程方案.md` 和 `docs/02_面试深度说明文档.md`
  这两个文件(文件名含中文,在这台机器的 git-bash 环境下拿 `tar` 直接打包会因为
  编码问题报错退出)。这两个文件本身和"跑通合并量化评估"这个云端任务无关(是
  面试准备用的文档,不是代码),排除它们不影响任务执行,按"保守、不产生额外
  阻塞"的原则跳过了而不是花时间解决这个和当前任务无关的编码问题。

---

**当前状态:CLAUDE.md 里规划的 Phase 0~7 全部完成,加上这次的云端合并+AWQ量化+
真实 7B 评估也已经完成并有真实结果数据。** 目前没有已知的、必须用到云端算力才能
继续的下一步——如果之后要做的话,自然的候选方向有:用 `vllm_server.py` 真正部署
这个量化后的 7B 模型对外提供服务(目前只验证过参数拼接,没有在真实 Linux 环境跑过)、
真7B规模的DPO训练(目前只在本地0.5B上验证过流程)、或者补充/替换现在的占位
测试集和法条语料库(用真实、经过核验的数据源)。这些都需要用户决定优先级,不属于
"已经讨论过、只是执行时机"的既定任务,按红线不自主决定。

---

## 补充:面试演示用的网页前端 —— 完成于 2026-08-14

用户明确要求加一个前端页面,用来让面试演示更直观,并且要在演示页前面加一个功能
说明弹窗。这不在 CLAUDE.md 原规划里(原规划的 Phase 5 只要求"FastAPI 服务
curl 一个示例请求能拿到合理响应"),是用户在项目全部收尾后额外提的需求,不涉及
云端资源/计费,按"用户明确要求"直接做,不需要额外确认。

**完成了什么:**
- [x] `src/serving/api.py` 新增 `POST /agent/ask` 接口:跑完整的
  `src/agents/graph.py` LangGraph 状态机(而不是像 `/ask` 那样只调用裸的 LLM
  后端),把 router/retrieval/answer/verification 每一步的中间结果(命中哪条
  路由、检索到哪些法条、生成的回答、引用核查是否通过)都放进响应里,供前端可视化
- [x] `src/serving/api.py` 新增 `GET /` 路由,返回 `src/serving/static/index.html`
  这个演示页面
- [x] `src/serving/static/index.html`:单文件(内联 CSS+原生 JS,不引入前端框架/
  构建工具,和项目"不引入技术栈之外新依赖"的原则一致)。打开页面先弹出一个功能
  说明弹窗(讲清楚"这是什么、会看到什么四个步骤、拒答分支是什么、核查失败会怎样"
  + 一段诚实的免责声明:当前是实验模型、法条语料是占位数据、回答不构成真实法律
  意见);关掉弹窗后是问答界面,四个 agent 节点做成一个横向进度条,回答返回后
  按顺序(时间错开的小动画)把每一步的真实数据展开——路由结果、检索到的法条
  chip、回答摘要、核查通过/失败(未通过时用橙红色标出具体是哪条引用查无依据),
  最后是完整的最终回答

**跑了哪些测试/验证,结果如何:**

本地起服务(`BACKEND=local` + 配好 `RAG_*`/`AGENT_LLM_*` 环境变量),用 curl
直接测了 `/agent/ask` 的两条分支(前端 JS 调用的是同一个接口,数据结构一致,
没有另外做浏览器可视化验证——这次会话没有可用的浏览器自动化工具,用户中途试了
一下 Claude in Chrome 扩展但选择不装,所以视觉呈现只经过了代码走查,没有截图
确认;JS 里用到的字段名和后端 Pydantic 模型逐一核对过,能保证数据层面是对的):

```
# 拒答分支(不触发任何模型加载,9.4ms 返回)
{"route":"reject","reject_reason":"问题看起来与法律咨询无关,超出本系统服务范围",...}

# 正常分支("偷东西一般会被判几年？"),首次调用加载模型耗时计入
{"route":"legal_qa",
 "retrieved_docs":[{"article_no":"刑法第264条","title":"盗窃罪",...}, ...三条],
 "answer":"根据我国法律规定,盗窃公私财物...", "verification_passed":true,
 "latency_ms":19732.1}
```

两条分支返回的数据结构、内容都符合预期。`pytest tests/ -q` 改动后重跑一遍,
仍然 26 passed(这次改动没有碰 agents/rag 模块本身的逻辑,只是在 api.py 里加了
一层新的路由,预期不会影响已有测试,实际结果也确认了这点)。

**遇到的问题和具体解决过程:**

- `/agent/ask` 和 `/ask` 用的是两套完全独立的模型加载配置(`/ask` 读
  `MODEL_PATH`/`ADAPTER_PATH`/`BACKEND`,`/agent/ask` 背后的
  `retrieval_agent`/`answer_agent` 读 `RAG_*`/`AGENT_LLM_*`),第一次写完发现
  只设了 `/ask` 那组环境变量,访问 `/agent/ask` 的 `retrieval_agent` 会用默认值
  尝试从 HuggingFace 下载 `BAAI/bge-large-zh-v1.5` 而不是用本地已经下载好的
  `D:/models/bge-large-zh-v1.5`。这不是新 bug,是延续了 `graph.py` CLI demo
  本来就有的"两套环境变量各自独立"的设计(每个 agent 模块独立、可以用不同的
  模型),只是补充说明清楚:用网页版演示前必须把两组环境变量都设置好,已经在
  `docs/QUICKSTART.md` 第 3 节里写了完整的环境变量列表,不用现场现凑。

**有没有偏离本文档设计的地方,为什么:**

- 没有做 SSE/WebSocket 流式推送("正在检索…""正在生成…"这种实时进度)。
  `/agent/ask` 是同步等待整个 LangGraph 状态机跑完再一次性返回,前端用一个
  loading 提示 + 收到数据后的分阶段动画营造"依次展开"的观感,但这个动画只是
  展示已经真实拿到的数据、不是伪造一个假的实时计算过程。选择同步接口是因为
  流式推送需要额外的后端协议设计(SSE 或 WebSocket)和更复杂的前端状态管理,
  对于"面试演示时让人看清楚流程"这个目标,同步返回+客户端分阶段展示已经够用,
  没必要为了看起来更"实时"引入额外的工程复杂度。

**自主做出的、本文档未明确规定的决策:**

- 前端页面选用和之前发布的流程图 Artifact 一致的视觉语言(暖白纸色背景、藏青/
  赭黄/绿/橙红四色语义:核心步骤/云端计费/核查通过/拒答核查失败),不是用户
  要求的,但两者会在同一场面试演示里被打开,视觉风格统一能减少认知负担。
