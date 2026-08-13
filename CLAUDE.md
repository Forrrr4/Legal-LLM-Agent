# CLAUDE.md —— 法律领域大模型微调与 Multi-Agent 问答系统 项目规格说明书

> 本文档是给 Claude Code 的项目上下文文件。请在开始任何编码前完整阅读本文档。
>
> **执行模式:自动连续模式。** 你被授权按照"六、分阶段任务清单"中 Phase 0 → Phase 7 的顺序**连续自主完成所有可以在本地环境完成的工作,不需要在每个 Phase 结束后停下来等待我确认**,自己验证通过验收标准后直接进入下一 Phase。
>
> **唯一的硬性暂停点:凡是需要实际触发/执行"云端 GPU 训练运行"本身的操作(即真正跑 Phase 2 的云端训练任务,或任何等价的、会启动云端计算资源或产生云端计费的动作),必须停止并向我报告,不得自行执行。** 除此之外的所有编码、配置文件编写、本地测试、本地小模型训练验证、评估、部署、文档撰写等工作,都应在不等待我逐阶段确认的情况下自动完成。
>
> **【2026-08-13 授权变更】** 用户已在对话中明确授权、并主动提供了云主机(3x RTX 4090)的
> SSH 连接信息与密码,要求 Claude 直接连接云主机代为执行环境安装/调试/校验(此前这些
> 步骤因 PowerShell 嵌套引号问题反复失败,人工手动逐条粘贴命令的方式效率太低)。
> 用户在 `AskUserQuestion` 中明确选择了授权范围:**Claude 可以直接 SSH 连接云主机,
> 完成环境安装、依赖调试、`--dry-run --allow-cloud-config` 校验等所有准备工作,
> 不需要每一步都等待确认;但真正执行会产生数小时级计费的正式训练命令
> (`deepspeed --num_gpus=3 src/training/train_sft.py --config configs/cloud_sft.yaml`
> 或等价命令)之前,仍必须停下来向用户确认,拿到明确同意后才能执行。**
> 下方"红线"第 1 条与 Phase 2 末尾的暂停说明,按此授权范围理解:SSH 连接云主机本身
> 不再是禁止项,但"发起真正会产生数小时计费的训练运行"这一个动作仍然需要人工确认。
>
> 遇到本文档未覆盖的模糊情况,优先按"保守、可回退、不产生额外开销"的原则自行决策并记录在案(见第八节的持续进度日志),而不是中断等待我回复;只有涉及第七节"红线"里列出的事项才必须停下来问我。

---

## 一、项目目标

构建一个法律领域垂直大模型问答系统,包含:数据处理、QLoRA 监督微调(SFT)、DPO 偏好对齐、自动化评估体系、vLLM 推理服务、RAG 检索增强、基于 LangGraph 的 Multi-Agent 编排。

**这是一个求职作品集项目,代码质量、可复现性、文档完整性的优先级不低于"效果好不好"。** 每个模块都要有对应的说明和可运行的测试/示例,方便我在面试中展示。

---

## 二、硬件与环境约束(必须遵守)

| 环境 | 硬件 | 用途 |
|---|---|---|
| 本地(默认开发环境) | 笔记本 RTX 3060, 6GB 显存 | 数据处理、脚本调试、用 0.5B/1.5B 小模型验证 pipeline、RAG/Agent 开发 |
| 云端(手动触发,非默认) | 3× RTX 3090, 共 72GB 显存 | 7B 模型的正式 QLoRA/DPO 训练 |

**硬性规则:**
1. 所有默认配置文件(config)必须以本地 6GB 显存可运行为基准,使用小模型(如 `Qwen2.5-0.5B-Instruct` 或 `Qwen2.5-1.5B-Instruct`)、小 batch size、gradient checkpointing 打开。
2. 任何涉及 7B 及以上模型训练的脚本,必须在配置文件里单独标注为 `cloud_config`,且不能被本地默认命令直接触发。
3. 写训练脚本时,必须在启动前打印预估显存占用(或提供 `--dry-run` 参数只做一次 forward+backward 检查是否 OOM),不要让我盲跑后才发现炸显存。
4. **不要自作主张调用任何云端 API 或产生计费行为**(包括调用付费的 GPT-4/Claude API 生成数据)。凡是会产生费用的步骤,在代码里做成显式开关(如 `--use-paid-api`,默认 False),并在 PR/完成说明里提醒我。

---

## 三、技术栈(请严格使用以下选型,不要替换)

- Python 3.10+
- 训练:`transformers` + `peft` + `trl` + `bitsandbytes`(核心训练脚本手写,不直接依赖 LLaMA-Factory 作为唯一实现;可另外集成 LLaMA-Factory 做对比实验,放在 `experiments/llama_factory_baseline/`)
- 分布式:`deepspeed`(ZeRO-2 配置文件需提供,云端训练用)
- 基座模型:`Qwen/Qwen2.5-7B-Instruct`(云端)、`Qwen/Qwen2.5-0.5B-Instruct` 或 `1.5B`(本地调试)
- 推理:`vllm`
- 量化:训练用 QLoRA(4-bit NF4),推理量化用 AWQ
- 向量库:`chromadb`(默认)
- Embedding:`BAAI/bge-large-zh-v1.5`
- Agent 编排:`langgraph`
- 实验跟踪:`swanlab`(如不可用则 fallback 到本地写 CSV/JSON log,不要因为 swanlab 未安装而报错中断)
- 服务化:`fastapi` + `uvicorn`,`Dockerfile` 必须提供
- 测试:`pytest`
- 依赖管理:`uv` 或 `pip` + `requirements.txt`(附 `requirements-dev.txt`),每个子模块的依赖尽量隔离清楚

---

## 四、目录结构(请按此创建,不要自由发挥)

```
legal-llm-agent/
├── CLAUDE.md                      # 本文件
├── README.md                      # 项目总览,面向阅读者
├── requirements.txt
├── requirements-dev.txt
├── configs/
│   ├── local_sft.yaml             # 本地小模型 SFT 配置
│   ├── cloud_sft.yaml             # 云端 7B SFT 配置
│   ├── cloud_dpo.yaml             # 云端 DPO 配置
│   └── deepspeed_zero2.json
├── data/
│   ├── raw/                       # 原始数据(不进 git,.gitignore)
│   ├── processed/                 # 清洗后数据
│   └── data_card.md               # 数据集说明文档(来源/规模/清洗规则)
├── src/
│   ├── data_processing/
│   │   ├── clean.py               # 去重/长度过滤/敏感词过滤/格式校验
│   │   ├── build_sft_dataset.py   # 构造 instruction-input-output 三元组
│   │   └── build_dpo_dataset.py   # 构造 chosen/rejected 偏好对
│   ├── training/
│   │   ├── train_sft.py           # LoRA/QLoRA SFT 训练入口
│   │   ├── train_dpo.py           # DPO 训练入口
│   │   └── merge_and_quantize.py  # LoRA 权重合并 + AWQ 量化
│   ├── evaluation/
│   │   ├── eval_llm_judge.py      # LLM-as-Judge 评估
│   │   ├── eval_metrics.py        # 自动指标(ROUGE等,标注局限性)
│   │   └── testset/               # 自建领域测试集(json)
│   ├── serving/
│   │   ├── vllm_server.py         # vLLM 推理服务启动脚本
│   │   └── api.py                 # FastAPI 封装
│   ├── rag/
│   │   ├── indexer.py             # 建立向量索引
│   │   └── retriever.py           # 检索 + rerank
│   └── agents/
│       ├── graph.py                # LangGraph 状态机定义
│       ├── router_agent.py
│       ├── retrieval_agent.py
│       ├── answer_agent.py
│       └── verification_agent.py   # 法条引用核查
├── tests/
│   ├── test_data_processing.py
│   ├── test_rag.py
│   └── test_agents.py
├── experiments/
│   └── llama_factory_baseline/    # 对比实验,非核心路径
├── docker/
│   ├── Dockerfile.train
│   └── Dockerfile.serve
└── docs/
    ├── architecture.md            # 架构图 + 文字说明
    └── experiment_log.md          # 每次训练的超参和结果记录(表格)
```

---

## 五、编码规范

- 所有函数/类写 docstring,说明输入输出、shape(涉及 tensor 的必须写清楚 shape)
- 所有脚本用 `argparse` 或 `hydra` 提供命令行参数,不要硬编码路径
- 关键训练脚本(`train_sft.py`, `train_dpo.py`)必须支持从 config 文件读取全部超参,命令行只传 `--config path/to.yaml`
- 每完成一个模块,补充对应的 `pytest` 测试,哪怕是最基础的"能跑通不报错"级别的测试
- 日志用 `logging` 模块,不要用裸 `print` 做正式日志(临时调试 print 可以,但提交前清理或改成 debug 级别日志)
- 不写"能跑就行"的一次性脚本混进 `src/`,一次性/探索性代码放 `notebooks/` 或 `scratch/`(需加入 `.gitignore` 或明确标注)

---

## 六、分阶段任务清单(自动连续执行:Phase 0→7 依次自主完成,无需逐阶段等待确认;每阶段完成后把汇报追加写入 `docs/agent_progress_log.md` 后立即继续下一阶段,不要在对话里等我回复才继续)

### Phase 0:项目骨架 + 数据处理
**任务:**
- 按第四节创建完整目录结构
- 实现 `src/data_processing/clean.py`:去重(MinHash)、长度过滤、敏感词过滤、格式校验
- 实现 `build_sft_dataset.py`:输出标准的 instruction-tuning 格式(明确字段名,如 `instruction`/`input`/`output`)
- 编写 `data/data_card.md`
**验收标准:**
- `pytest tests/test_data_processing.py` 全部通过
- 提供一个小样例(20 条)跑通全流程,输出清洗前后的数量对比日志

### Phase 1:本地小模型 SFT 训练验证
**任务:**
- 实现 `train_sft.py`,基于 `configs/local_sft.yaml`,用 Qwen2.5-0.5B/1.5B + LoRA 在本地 6GB 显存跑通
- 打印/记录训练过程中的显存占用峰值、loss 曲线(存 CSV,若 swanlab 可用则同时上报)
**验收标准:**
- 在本地环境完整跑完至少 100 steps,loss 呈下降趋势
- 提供 `--dry-run` 模式,只做 1 个 batch 的 forward+backward,用于显存预检查

### Phase 2:云端 7B QLoRA SFT + DeepSpeed(准备工作可自动完成,实际执行是暂停点)
**任务:**
- 补充 `configs/cloud_sft.yaml` 与 `configs/deepspeed_zero2.json`
- 确保 `train_sft.py` 同一份代码通过切换 config 即可在云端多卡跑 7B 模型(不要为云端单独写一份脚本)
- 在本地用极小 batch/极短 step 数、`--dry-run` 模式验证 cloud config 的代码路径不报错(仅做逻辑校验,不代表真实云端资源占用)
**验收标准:**
- 提供云端运行命令示例(写进 README)
- 提供云端运行前的检查清单(check list):模型规模、卡数、预估训练时长/费用估算,写入 `docs/experiment_log.md`

**重要:完成以上准备工作后即视为 Phase 2 结束。不要在未经确认的情况下真正发起会产生数小时计费的正式训练命令——这是本文档规定的唯一暂停点。** 完成 Phase 2 的准备工作并把云端执行清单写入进度日志后,请停止,在 `docs/agent_progress_log.md` 中明确写出"已准备就绪,等待确认后执行训练",然后**暂停,不要自动继续 Phase 3 及之后的阶段**,等待我确认或回传云端训练结果后再继续。

> 【2026-08-13 授权变更后的执行方式】按上方"授权变更"说明,Claude 可以在用户提供
> SSH 连接信息后直接连接云主机完成环境安装、依赖调试、`--dry-run --allow-cloud-config`
> 校验;但发起真正的 `deepspeed --num_gpus=3 ...` 训练命令本身仍必须先向用户报告、
> 拿到明确同意后才能执行,不能在没有这一步确认的情况下自行启动。

### Phase 3:DPO 偏好对齐
**任务:**
- 实现 `build_dpo_dataset.py`(采样多候选 + 打分选 chosen/rejected,打分逻辑先用规则实现,预留 LLM 打分接口)
- 实现 `train_dpo.py`
**验收标准:**
- 本地小模型上能跑通完整 DPO 训练循环(哪怕效果一般,先保证流程正确)

### Phase 4:评估体系
**任务:**
- 实现 `eval_metrics.py`(ROUGE等,注明局限性)
- 实现 `eval_llm_judge.py`(预留 API key 环境变量接口,默认 mock 模式不实际调用付费 API)
- 构造 `testset/`(先用 20~30 条占位样例,数据本身我会后续补充)
**验收标准:**
- `eval_llm_judge.py --mock` 能跑通完整评估流程并输出结构化报告(JSON + 简单 markdown 表格)

### Phase 5:推理服务
**任务:**
- 实现 `vllm_server.py` 和 `api.py`
- 编写 `docker/Dockerfile.serve`
**验收标准:**
- 本地能用小模型跑通 FastAPI 服务,`curl` 一个示例请求能拿到合理响应
- 提供简单压测脚本(用 `locust` 或手写并发请求脚本),输出延迟/QPS 报告

### Phase 6:RAG + Multi-Agent
**任务:**
- 实现 `rag/indexer.py`、`retriever.py`
- 实现 `agents/` 下四个 agent 及 `graph.py` 的 LangGraph 状态机
- Verification Agent 需要具体实现"检索结果中是否存在被引用的法条"这一核查逻辑,不能只是占位
**验收标准:**
- 提供一个端到端示例:输入一个法律问题 → 打印每个 agent 的中间输出 → 最终回答
- `tests/test_agents.py` 覆盖正常流程和至少一个 fallback(拒答/转人工)分支

### Phase 7:收尾
**任务:**
- 补全 `README.md`(架构图、快速开始、各模块说明)
- 补全 `docs/architecture.md` 和 `docs/experiment_log.md`
**验收标准:**
- 一个从未接触过项目的人,跟着 README 能在本地跑起来最小 demo

---

## 七、红线(以下情况必须停止并等我回复,不得自行执行或绕过)

1. **真正发起会产生数小时计费的正式云端训练命令**(如 `deepspeed --num_gpus=3 src/training/train_sft.py --config configs/cloud_sft.yaml` 或等价命令):必须先向我报告、拿到明确同意后才能执行,不能自行启动。
   （原本这条也禁止 SSH/API 连接云主机本身；按 2026-08-13 的授权变更,用户已明确同意 Claude 在拿到 SSH 连接信息后直接连接云主机做环境安装/调试/dry-run 校验,这部分不再需要逐条确认,只有"真正启动计费训练"这一步仍需确认，详见前文"授权变更"说明。）
2. 调用任何会产生费用的外部 API(OpenAI/Anthropic 等付费接口、云厂商计费接口)
3. 修改 `configs/cloud_*.yaml` 里的模型规模、卡数等会显著影响云端计费的参数
4. 删除 `data/raw/` 下的任何文件
5. 引入第三节技术栈之外的新框架/新的核心依赖(小工具库如 `tqdm` 除外)

**除以上五条外,不需要为其他任何决策中断等待我确认——在自动模式下请保持连续工作,把疑问和自主决策记录进度日志即可,不要频繁打断执行流程来问我。**

---

## 八、进度日志机制(自动模式下代替逐阶段对话汇报)

不要在对话里逐阶段停下来等我回复。每完成一个 Phase,请把汇报**追加写入** `docs/agent_progress_log.md`(而不是只在对话里说),格式如下,写完立即自动开始下一 Phase:

```markdown
## Phase X:<名称> —— 完成于 <时间戳/commit>
- 完成了什么(对照该 Phase 任务清单逐项打勾)
- 跑了哪些测试/验证,结果如何(贴关键日志片段,不要贴全部)
- 遇到的问题和具体解决过程(这部分我会直接用于面试话术准备,请写得具体,不要写"运行正常"这种空话)
- 有没有偏离本文档设计的地方,为什么
- 自主做出的、本文档未明确规定的决策(如有)
```

当你到达第六节规定的暂停点(Phase 2 准备工作完成)时,在进度日志末尾额外写一段"**当前状态:已暂停,等待人工执行云端训练**",总结到目前为止 Phase 0~2 的整体完成情况,然后结束当前对话轮次,不要继续。

我会读取 `docs/agent_progress_log.md` 来了解整个自动执行过程中发生了什么,而不是依赖对话历史。
