# 架构说明

## 整体流程

```
                    ┌─────────────────────────────────────────────────────┐
                    │                     数据处理 (Phase 0)                │
                    │  raw jsonl -> clean.py(去重/长度/敏感词/格式)         │
                    │            -> build_sft_dataset.py(instruction 三元组)│
                    │            -> build_dpo_dataset.py(chosen/rejected)   │
                    └───────────────────────┬─────────────────────────────┘
                                             │
                    ┌────────────────────────▼────────────────────────────┐
                    │                    训练 (Phase 1~3)                  │
                    │  train_sft.py  (本地小模型 / 云端 7B QLoRA,同一份代码)│
                    │       │  cloud_config: true 时默认拒绝本地直接触发    │
                    │       ▼                                              │
                    │  train_dpo.py  (SFT -> DPO 链式训练,同样的红线设计)  │
                    └───────────────────────┬─────────────────────────────┘
                                             │ LoRA 权重
                    ┌────────────────────────▼────────────────────────────┐
                    │                   评估 (Phase 4)                     │
                    │  eval_metrics.py (ROUGE)  /  eval_llm_judge.py       │
                    │  (--mock 默认;--use-paid-api 真实调用 Anthropic API) │
                    └───────────────────────┬─────────────────────────────┘
                                             │
                    ┌────────────────────────▼────────────────────────────┐
                    │                   推理服务 (Phase 5)                 │
                    │  api.py (FastAPI) ── BACKEND=local ──> transformers  │
                    │                    └─ BACKEND=vllm ──> vllm_server.py│
                    └───────────────────────┬─────────────────────────────┘
                                             │
        ┌────────────────────────────────────▼───────────────────────────────────┐
        │                      RAG + Multi-Agent (Phase 6)                        │
        │                                                                          │
        │   用户问题                                                              │
        │      │                                                                  │
        │      ▼                                                                  │
        │  ┌─────────┐  reject   ┌─────────┐                                     │
        │  │ router  ├──────────>│ reject  ├──> 最终回答(拒答/转人工提示)         │
        │  │ agent   │           └─────────┘                                     │
        │  └────┬────┘                                                            │
        │       │ legal_qa                                                        │
        │       ▼                                                                  │
        │  ┌───────────┐    ┌─────────────────────┐                              │
        │  │ retrieval ├───>│ chromadb 向量索引     │                              │
        │  │ agent     │    │ (BAAI/bge-large-zh)  │                              │
        │  └─────┬─────┘    │ 向量检索 + 关键词rerank│                              │
        │        │          └─────────────────────┘                              │
        │        ▼ 相关法条                                                       │
        │  ┌───────────┐                                                          │
        │  │ answer    ├──> 本地/云端 LLM 结合法条生成回答                          │
        │  │ agent     │                                                          │
        │  └─────┬─────┘                                                          │
        │        ▼ 回答(含引用)                                                   │
        │  ┌───────────────┐                                                      │
        │  │ verification  ├──> 正则提取引用 + 与检索结果比对                       │
        │  │ agent         │    未验证的引用 -> 追加核查提示                        │
        │  └───────┬───────┘                                                      │
        │          ▼                                                              │
        │      最终回答                                                            │
        └──────────────────────────────────────────────────────────────────────────┘
```

## 模块职责

| 目录/文件 | 职责 | 关键设计约束 |
|---|---|---|
| `src/data_processing/` | 数据清洗、SFT/DPO 数据集构造 | MinHash 去重、规则打分,不调用付费 API |
| `src/training/train_sft.py`<br>`src/training/train_dpo.py` | SFT/DPO 训练,本地/云端同一份代码 | `cloud_config: true` 时默认拒绝本地触发;`--execute-cloud-training` 才真正跑云端训练,且需要用户明确同意 |
| `src/training/common.py` | 两个训练脚本共用的 config/LoRA/量化/日志逻辑 | 避免重复代码 |
| `src/evaluation/` | ROUGE 自动指标、LLM-as-Judge | `--mock` 默认;付费 API 调用需要显式开关 + 环境变量 API key |
| `src/serving/api.py` + `src/serving/static/index.html` | FastAPI 对外接口 + 可视化演示前端 | `BACKEND=local\|vllm` 切换裸推理后端;`/agent/ask` 跑完整 Multi-Agent 状态机并把中间结果返回给前端可视化,`/` 是演示页面(含功能说明弹窗) |
| `src/serving/vllm_server.py` | vLLM OpenAI 兼容服务启动器 | 只支持 Linux/GPU,本地 Windows 用 `--dry-run` |
| `src/rag/` | 向量索引构建 + 检索/rerank | chromadb + bge embedding,cosine 距离 |
| `src/agents/` | LangGraph 四 agent 编排 | verification agent 做真实的法条引用核查,不是占位;router 提供 fallback 分支 |

## 本地 / 云端分层

| 组件 | 本地(RTX 3060 6GB) | 云端(3x RTX 4090,手动触发) |
|---|---|---|
| SFT/DPO 训练 | Qwen2.5-0.5B-Instruct,单卡直连 | Qwen2.5-7B-Instruct,QLoRA 4bit + DeepSpeed ZeRO-2 |
| 推理服务 | `BACKEND=local`(transformers 直连) | `BACKEND=vllm`(vLLM 连续批处理) |
| Embedding | BAAI/bge-large-zh-v1.5(CPU/GPU 均可,模型本身不大) | 同左,不需要单独的云端方案 |
| 评估/RAG/Agent 开发调试 | 全部用小模型跑通 | 只有需要真实 7B 效果时才用云端模型 |

云端训练/推理涉及计费,红线要求见仓库根目录 `CLAUDE.md` 第七节;当前云端 7B SFT
训练已经完成一次真实的端到端运行,详见 `docs/experiment_log.md`。
