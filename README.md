# ⚖️ legal-llm-agent

**法律领域大模型微调与 Multi-Agent 问答系统** —— 从两份公开数据集，到一个会核查自己法条引用的法律问答系统。

QLoRA SFT + DPO 偏好对齐 → 自动化评估（ROUGE + LLM-as-Judge） → AWQ 量化部署 → RAG 检索增强 + 基于 LangGraph 的 Multi-Agent 编排，全部代码、配置、训练日志、真实踩坑记录都在这个仓库里。

> 求职作品集项目，独立完成。本地 RTX 3060(6GB) 做全部 pipeline 验证，7B 正式训练/量化在云端按需租用 GPU 完成——每一步都有真实跑出来的数字，不是纸面设计。

---

## 这个项目做了什么

| | |
|---|---|
| **基座模型** | Qwen2.5-7B-Instruct（云端正式）/ Qwen2.5-0.5B-Instruct（本地验证） |
| **训练** | QLoRA SFT（3×RTX4090 + DeepSpeed ZeRO-2）→ DPO 偏好对齐 |
| **部署** | LoRA 合并 + AWQ 4bit 量化（15GB → 5.2GB） |
| **评估** | ROUGE-1/2/L + LLM-as-Judge，7B 量化模型 ROUGE-L **0.61**，较本地 0.5B 基线 **0.45** 提升 35.7% |
| **应用层** | chromadb + bge-large-zh-v1.5 检索，LangGraph 四阶段 Multi-Agent（路由/检索/生成/**引用核查**） |
| **服务** | FastAPI + 可视化演示前端，本地/vLLM 双推理后端 |
| **测试** | 26 项 pytest，覆盖数据处理 / RAG / Agent 全流程（含 fallback 拒答分支） |

## 架构总览

```mermaid
flowchart TD
    subgraph DATA["① 数据处理"]
        direction TB
        A1[DISC-Law-SFT] --> B["clean.py<br/>MinHash 去重 · 长度过滤 · 敏感词 · 格式校验"]
        A2[CAIL2018-Small] --> B
        B --> C["build_sft_dataset.py<br/>合并 · 采样 15000 条"]
    end

    C --> LOCAL_BASE
    C --> CLOUD_BASE

    subgraph LOCAL["② 本地验证 · RTX 3060 6GB"]
        direction TB
        LOCAL_BASE[Qwen2.5-0.5B-Instruct] --> LOCAL_SFT["LoRA SFT<br/>r=8 · 300 step<br/>loss 1.54 → 1.35"]
        LOCAL_SFT --> DPO_DATA["build_dpo_dataset.py<br/>采样候选 + 规则打分<br/>47 条偏好对"]
        DPO_DATA --> LOCAL_DPO["DPO 训练（SFT→DPO 链式）<br/>reward 准确率 50~75% → 100%"]
    end

    subgraph CLOUD["③ 云端正式训练 · 3×RTX4090 + DeepSpeed ZeRO-2"]
        direction TB
        CLOUD_BASE[Qwen2.5-7B-Instruct] --> CLOUD_SFT["QLoRA SFT · r=32 · 4bit NF4<br/>3 epoch / 936 step<br/>loss 1.43 → 0.83"]
        CLOUD_SFT --> MERGE["merge_and_quantize.py<br/>合并 LoRA → 15GB fp16"]
        MERGE --> AWQ["AWQ 4bit 量化<br/>→ 5.2GB"]
    end

    LOCAL_DPO --> EVAL
    AWQ --> EVAL

    subgraph EVAL["④ 评估"]
        direction TB
        TESTSET["测试集 25 条<br/>⚠️ 非 held-out"] --> METRICS["eval_metrics.py（ROUGE）<br/>eval_llm_judge.py（LLM-judge）"]
        METRICS --> RESULT["7B AWQ：rouge-L 0.61<br/>本地 0.5B：rouge-L 0.45"]
    end

    AWQ -.部署.-> SERVE

    subgraph SERVE["⑤ 服务与应用"]
        direction TB
        API["FastAPI api.py<br/>本地 transformers / vLLM 双后端"] --> AGENT
        AGENT["Multi-Agent 状态机<br/>见下方详细流程图"]
    end

    classDef cloud fill:#f9ecd8,stroke:#a6721f,color:#5b4a26
    classDef local fill:#e4e7ee,stroke:#2b3a5c,color:#1c2438
    classDef warn fill:#f3e2da,stroke:#a3492e,color:#5c2c1c
    class CLOUD_BASE,CLOUD_SFT,MERGE,AWQ cloud
    class LOCAL_BASE,LOCAL_SFT,DPO_DATA,LOCAL_DPO local
    class TESTSET warn
```

**Multi-Agent 运行时流程**（一次用户提问的完整旅程，`src/agents/graph.py`）：

```mermaid
flowchart LR
    Q[用户问题] --> R{"router_agent<br/>关键词匹配 + 不安全意图正则"}
    R -->|"route = reject"| X["reject 节点<br/>固定拒答提示 · 建议咨询律师"]
    R -->|"route = legal_qa"| RT["retrieval_agent<br/>chromadb 向量检索 + 关键词 rerank<br/>(bge-large-zh-v1.5)"]
    RT -->|"相关法条"| AN["answer_agent<br/>LLM 结合法条生成回答"]
    AN -->|"回答草稿"| V{"verification_agent<br/>正则提取引用 + 归一化比对检索结果"}
    V -->|"引用有依据"| F1["最终回答"]
    V -->|"引用无依据"| F2["最终回答 + 核查警告"]

    style X fill:#f3e2da,stroke:#a3492e
    style F2 fill:#f3e2da,stroke:#a3492e
    style F1 fill:#e1ede9,stroke:#2f6b5e
```

`reject` 分支不会加载任何模型（`tests/test_agents.py` 专门断言过这一点）；`verification_agent` 是真实实现的核查逻辑，不是占位——查不到依据的引用会在最终回答里明确标出来，不会被悄悄放过。

## 分阶段完成情况

| Phase | 内容 | 状态 |
|---|---|---|
| 0 | 数据清洗（MinHash 去重）+ SFT 数据集构造 | ✅ 15000 条 |
| 1 | 本地小模型 SFT 验证 | ✅ loss 1.54→1.35 |
| 2 | 云端 7B QLoRA SFT | ✅ loss 1.43→0.83，3×RTX4090 |
| 3 | DPO 偏好对齐 | ✅ 本地验证，reward 准确率→100% |
| 4 | 评估体系（ROUGE + LLM-as-Judge） | ✅ 7B vs 0.5B 全面对比 |
| 5 | 推理服务（FastAPI + vLLM）+ 可视化前端 | ✅ 本地后端；vLLM 仅参数校验，未在真实环境跑通 |
| 6 | RAG + Multi-Agent | ✅ 四 agent + fallback 分支 |
| 附加 | LoRA 合并 + AWQ 量化 + 7B 真实评估 | ✅ 15GB→5.2GB |

哪些**没做**（诚实说明，不夸大）：LoRA rank 消融实验、C-Eval/CMMLU 通用能力评测、Docker 实际构建验证、7B 规模 DPO。详见 [`docs/02_面试深度说明文档.md`](docs/02_面试深度说明文档.md) 的完成度对照表。

## 快速开始

```powershell
# 环境（venv + 依赖）
pip install -r requirements-dev.txt

# 跑测试
pytest tests/ -q   # 26 passed

# 启动可视化演示（浏览器打开 http://127.0.0.1:8080/）
$env:BACKEND = "local"
$env:MODEL_PATH = "<本地小模型路径>"
$env:ADAPTER_PATH = "outputs/local_sft_qwen0.5b"
$env:RAG_INDEX_DIR = "outputs/rag_index/chroma"
$env:RAG_EMBEDDING_MODEL = "<bge-large-zh-v1.5 路径>"
$env:AGENT_LLM_MODEL_PATH = "<本地小模型路径>"
$env:AGENT_LLM_ADAPTER_PATH = "outputs/local_sft_qwen0.5b"
uvicorn src.serving.api:app --host 127.0.0.1 --port 8080
```

完整环境搭建、各 Phase 命令、云端训练触发方式见 [`docs/QUICKSTART.md`](docs/QUICKSTART.md)。

## 目录结构

```
src/
├── data_processing/   # 清洗、SFT/DPO 数据集构造
├── training/           # train_sft.py / train_dpo.py / merge_and_quantize.py
├── evaluation/          # ROUGE + LLM-as-Judge
├── serving/             # FastAPI api.py + 可视化演示前端 + vLLM 封装
├── rag/                 # chromadb 索引 + 检索/rerank
└── agents/              # LangGraph 四 agent + 状态机
configs/                 # 本地/云端训练配置
docs/                    # 架构说明、进度日志、实验记录、面试深度文档
tests/                   # pytest
```

## 技术栈

`transformers` `peft` `trl` `bitsandbytes` `deepspeed` · `autoawq` · `chromadb` `sentence-transformers` · `langgraph` `langchain-core` · `fastapi` `uvicorn` · `pytest`

## 文档索引

- [`docs/architecture.md`](docs/architecture.md) —— 模块职责、本地/云端分层设计
- [`docs/experiment_log.md`](docs/experiment_log.md) —— 每次训练的超参和结果记录表
- [`docs/agent_progress_log.md`](docs/agent_progress_log.md) —— 完整开发过程，含所有真实踩过的坑
- [`docs/02_面试深度说明文档.md`](docs/02_面试深度说明文档.md) —— 项目实际完成度、技术选型 Q&A、8 个真实 bug 复盘
- [`docs/QUICKSTART.md`](docs/QUICKSTART.md) —— 本地复现步骤
- [`data/data_card.md`](data/data_card.md) —— 训练数据来源、下载方式（原始数据不进仓库，按这份文档的链接自行下载）
