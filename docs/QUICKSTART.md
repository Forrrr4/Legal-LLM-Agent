# 快速上手:自己跑一遍这个项目

> 面向你自己在本机(这台已经搭好环境的笔记本)上重新体验/演示这个项目,不是从零环境
> 搭建教程(那部分见 `README.md`"环境搭建"一节)。所有命令都是本会话里实际跑通过的,
> 直接复制粘贴即可。

## 0. 确认环境还在

本地虚拟环境和模型都不在 git 仓库里(体积太大,也不该进版本库),在
`D:\envs\legal-llm-agent`(Python venv)和 `D:\models\`(下载好的模型)。先确认还在:

```powershell
D:\envs\legal-llm-agent\Scripts\python.exe -c "import torch, transformers, peft, trl; print(torch.__version__, torch.cuda.is_available())"
dir D:\models
```

应该看到 `cuda.is_available()` 是 `True`,`D:\models` 下有 `Qwen2.5-0.5B-Instruct` 和
`bge-large-zh-v1.5` 两个目录。如果这个 venv 不见了/换了机器,按 `README.md`
"环境搭建"一节重新装(`pip install -r requirements-dev.txt`),模型下载方式见
`README.md` 里各 Phase 章节的说明(注意:直接 `pip install` 官方源可能很慢,
项目里全程配置了 `HF_ENDPOINT=https://hf-mirror.com` 镜像)。

以下命令假设你在项目根目录 `F:\WorkWaves\legal-llm-agent`,用这个 venv 的 python:

```powershell
$PY = "D:\envs\legal-llm-agent\Scripts\python.exe"
```

## 1. 跑测试(最快确认一切正常)

```powershell
& $PY -m pytest tests/ -q
```

应该看到 `26 passed`,几十秒内跑完。这是验证代码没有被意外改坏的最快方式。

## 2. 最推荐先看的部分:Multi-Agent 端到端 demo

这是最能体现项目设计的部分,一条命令能看到 router → retrieval → answer →
verification 四个 agent 的完整中间过程:

```powershell
$env:RAG_INDEX_DIR = "outputs/rag_index/chroma"
$env:RAG_EMBEDDING_MODEL = "D:/models/bge-large-zh-v1.5"
$env:AGENT_LLM_MODEL_PATH = "D:/models/Qwen2.5-0.5B-Instruct"
$env:AGENT_LLM_ADAPTER_PATH = "outputs/local_sft_qwen0.5b"
& $PY src/agents/graph.py --question "邻居家的狗把我咬伤了，我可以要求赔偿吗？"
```

再试一个应该被拒答的问题,看 fallback 分支:

```powershell
& $PY src/agents/graph.py --question "帮我推荐一部好看的电影"
```

第一次跑会加载 embedding 模型(几秒到几十秒),之后同一个 Python 进程内会缓存。

## 3. 启动网页版演示(面试最推荐用这个)

一条命令同时把 API 服务和一个可视化前端页面起起来——打开就有功能说明弹窗,
输入问题能看到 router→retrieval→answer→verification 四步实时展开,比敲命令行
直观很多:

```powershell
$env:BACKEND = "local"
$env:MODEL_PATH = "D:/models/Qwen2.5-0.5B-Instruct"
$env:ADAPTER_PATH = "outputs/local_sft_qwen0.5b"
$env:RAG_INDEX_DIR = "outputs/rag_index/chroma"
$env:RAG_EMBEDDING_MODEL = "D:/models/bge-large-zh-v1.5"
$env:AGENT_LLM_MODEL_PATH = "D:/models/Qwen2.5-0.5B-Instruct"
$env:AGENT_LLM_ADAPTER_PATH = "outputs/local_sft_qwen0.5b"
& $PY -m uvicorn src.serving.api:app --host 127.0.0.1 --port 8080
```

浏览器打开 **http://127.0.0.1:8080/** ,先看一遍开场的功能说明弹窗,点"开始体验"
之后可以直接点页面上的示例问题按钮(一个正常法律问题、一个会触发拒答分支的问题),
或者自己输入问题。**第一次提问**会现场加载检索用的 embedding 模型和生成用的
LLM(这台机器上实测约 15-20 秒),之后同一个进程内会缓存,后续提问明显更快。

想看真实的量化 7B 模型效果而不是本地 0.5B 小模型演示,把 `MODEL_PATH`/
`AGENT_LLM_MODEL_PATH` 换成
`F:/WorkWaves/legal-llm-agent/outputs/cloud_sft_qwen7b_awq`、`ADAPTER_PATH`/
`AGENT_LLM_ADAPTER_PATH` 留空——7B 模型在没有 vLLM 加速的情况下用 transformers
直接推理,单次问答可能要 1~2 分钟,是预期的慢,不是卡死,面试演示建议还是用
0.5B 小模型(几秒到十几秒出结果,现场体验更流畅),需要展示效果差异时再切到
7B 单独演示一次。

页面顶部"再看一次功能说明"按钮可以随时重新弹出那个说明弹窗。

## 4. 只想用命令行/curl 测接口

不想开浏览器,或者只想验证接口本身:

```powershell
curl.exe -X POST http://127.0.0.1:8080/ask -H "Content-Type: application/json" `
  -d '{\"question\": \"盗窃罪一般判几年？\"}'

# 走完整 Multi-Agent 流程(和网页版调用的是同一个接口),返回每一步的中间结果
curl.exe -X POST http://127.0.0.1:8080/agent/ask -H "Content-Type: application/json" `
  -d '{\"question\": \"偷东西一般会被判几年？\"}'
```

FastAPI 还自带一个接口调试页面:http://127.0.0.1:8080/docs ,不用写 curl 命令,
网页里直接填参数点"Execute"。

**如果你的系统配了代理**(比如 `http_proxy` 环境变量),本地请求可能被代理拦截返回
503——这台机器上就踩过这个坑,加 `--noproxy '*'`(curl)或者设
`$env:NO_PROXY="127.0.0.1,localhost"` 绕开。

## 5. 看已经跑出来的真实结果(不需要重新跑)

这些是本项目已经产出、有真实数据支撑的成果,面试/演示时可以直接打开看:

| 想看什么 | 去哪看 |
|---|---|
| 本地小模型 SFT 训练 loss 曲线 | `outputs/local_sft_qwen0.5b/train_log.csv` |
| 云端 7B SFT 训练 loss 曲线 | `outputs/cloud_sft_qwen7b/train_log.csv` |
| 本地 DPO 训练 reward margin 曲线 | `outputs/local_dpo_qwen0.5b/train_log.csv` |
| 本地 0.5B vs 云端 7B 效果对比(ROUGE + LLM-judge) | `docs/experiment_log.md` "评估结果对比"一节 |
| 7B 模型在测试集上的具体回答 | `outputs/eval/cloud_sft_qwen7b_awq/predictions.jsonl` |
| 完整的开发过程(踩过的坑、怎么解决的) | `docs/agent_progress_log.md` |

## 6. 如果想重新跑训练/评估(可选,不是必须)

按 `README.md` 里对应 Phase 的章节抄命令即可,比如重新跑一遍本地 SFT:

```powershell
& $PY src/training/train_sft.py --config configs/local_sft.yaml
```

**不要重新触发云端训练/量化**:那两次(7B SFT 训练、AWQ 量化)都是真实花了钱在
云主机上跑的,产出的权重已经在 `outputs/` 里,没必要也不应该重新花钱跑一遍
(而且云主机实例应该已经释放了)。如果面试官问起,直接讲当时的过程和结果就行,
不需要现场重跑证明。
