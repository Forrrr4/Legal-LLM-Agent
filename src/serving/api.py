"""FastAPI 封装的法律问答推理服务 + 一个演示用的前端页面。

后端可切换(环境变量 `BACKEND`):
  - `local`(默认):用 transformers 直接在本进程里加载模型生成回答。本地
    Windows 6GB 显存开发机用这个模式跑通/curl 验证(vLLM 在 Windows 上装不了,
    见 vllm_server.py 的说明)。
  - `vllm`:通过 HTTP 转发到 vllm_server.py 起的 OpenAI 兼容服务
    (`VLLM_BASE_URL`),这是 Docker/云端的生产部署形态。

两种后端返回结果的接口(`/ask`)完全一样,业务代码不需要关心真正是哪个后端在跑。

`/ask` 只是"问题进、回答出"的裸推理接口;`/agent/ask` 跑的是
`src/agents/graph.py` 完整的 Multi-Agent 状态机(router→retrieval→answer→
verification,或 router→reject),返回每一步的中间结果,是 `static/index.html`
这个演示页面实际调用的接口——面试演示时想让人看到"系统内部发生了什么",
不能只有一个黑箱问答框。

用法:
    # 本地小模型(默认),同时把 Multi-Agent 用到的检索/生成模型也指到本地
    set BACKEND=local
    set MODEL_PATH=D:/models/Qwen2.5-0.5B-Instruct
    set ADAPTER_PATH=outputs/local_sft_qwen0.5b
    set RAG_INDEX_DIR=outputs/rag_index/chroma
    set RAG_EMBEDDING_MODEL=D:/models/bge-large-zh-v1.5
    set AGENT_LLM_MODEL_PATH=D:/models/Qwen2.5-0.5B-Instruct
    set AGENT_LLM_ADAPTER_PATH=outputs/local_sft_qwen0.5b
    uvicorn src.serving.api:app --host 0.0.0.0 --port 8080

    # 转发到 vllm_server.py 起的服务(/ask 用,/agent/ask 的检索+生成仍然是
    # 上面那一套 RAG_*/AGENT_LLM_* 环境变量,和 BACKEND=vllm/local 无关)
    set BACKEND=vllm
    set VLLM_BASE_URL=http://localhost:8000/v1
    uvicorn src.serving.api:app --host 0.0.0.0 --port 8080

浏览器打开 http://127.0.0.1:8080/ 就是演示页面;http://127.0.0.1:8080/docs
是 FastAPI 自带的接口调试页面。
"""
from __future__ import annotations

import logging
import os
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

logger = logging.getLogger("serving.api")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

SYSTEM_PROMPT = (
    "你是一个专业、谨慎的中国法律助手。请基于中国现行法律法规回答用户的法律问题,"
    "回答要准确引用相关法律条文(如适用),避免编造不存在的法条或案例。"
    "如果问题超出你的把握范围或涉及具体案件的重大利益,请提醒用户咨询执业律师,"
    "不要给出绝对化的法律结论。"
)

BACKEND = os.environ.get("BACKEND", "local")
MODEL_PATH = os.environ.get("MODEL_PATH", "D:/models/Qwen2.5-0.5B-Instruct")
ADAPTER_PATH = os.environ.get("ADAPTER_PATH") or None
VLLM_BASE_URL = os.environ.get("VLLM_BASE_URL", "http://localhost:8000/v1")
VLLM_MODEL_NAME = os.environ.get("VLLM_MODEL_NAME", MODEL_PATH)
MAX_NEW_TOKENS = int(os.environ.get("MAX_NEW_TOKENS", "512"))
REQUEST_TIMEOUT_SECONDS = float(os.environ.get("REQUEST_TIMEOUT_SECONDS", "60"))


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, description="用户的法律问题")
    context: str = Field("", description="可选的额外背景信息,如案情事实")


class AskResponse(BaseModel):
    answer: str
    backend: str
    latency_ms: float


class AgentAskResponse(BaseModel):
    """`src/agents/graph.py` 状态机跑完之后的完整中间状态,字段是否有值取决于
    走的是 reject 分支还是 legal_qa 分支(reject 分支不会有 retrieved_docs/answer)。
    """

    route: str
    reject_reason: str | None = None
    retrieved_docs: list[dict] | None = None
    answer: str | None = None
    cited_articles: list[str] | None = None
    unverified_citations: list[str] | None = None
    verification_passed: bool | None = None
    final_answer: str
    latency_ms: float


class LocalTransformersBackend:
    """在本进程内直接用 transformers 生成,适合本地小模型开发/演示。"""

    def __init__(self, model_path: str, adapter_path: str | None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        logger.info("加载本地推理模型: %s (adapter=%s)", model_path, adapter_path)
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        model = AutoModelForCausalLM.from_pretrained(model_path, dtype=dtype)
        if adapter_path:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, adapter_path)
        if torch.cuda.is_available():
            model = model.to("cuda")
        model.eval()
        self.model = model
        self.torch = torch

    def generate(self, question: str, context: str) -> str:
        user_content = question if not context else f"{question}\n{context}"
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(self.model.device)
        with self.torch.no_grad():
            output = self.model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
            )
        prompt_len = inputs["input_ids"].shape[1]
        return self.tokenizer.decode(output[0][prompt_len:], skip_special_tokens=True).strip()


class VLLMBackend:
    """把请求转发给 vllm_server.py 起的 OpenAI 兼容 `/chat/completions` 接口。"""

    def __init__(self, base_url: str, model_name: str):
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name

    def generate(self, question: str, context: str) -> str:
        import requests

        user_content = question if not context else f"{question}\n{context}"
        payload = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
            ],
            "max_tokens": MAX_NEW_TOKENS,
            "temperature": 0.0,
        }
        resp = requests.post(f"{self.base_url}/chat/completions", json=payload, timeout=REQUEST_TIMEOUT_SECONDS)
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"].strip()


_backend = None
_agent_app = None


def get_backend():
    global _backend
    if _backend is None:
        if BACKEND == "local":
            _backend = LocalTransformersBackend(MODEL_PATH, ADAPTER_PATH)
        elif BACKEND == "vllm":
            _backend = VLLMBackend(VLLM_BASE_URL, VLLM_MODEL_NAME)
        else:
            raise RuntimeError(f"未知 BACKEND={BACKEND!r},只支持 local/vllm")
    return _backend


def get_agent_app():
    """懒加载 LangGraph 状态机(第一次调用 /agent/ask 时才加载检索/生成模型,
    不占用没用到这个接口时的显存),之后复用同一个编译好的图。
    """
    global _agent_app
    if _agent_app is None:
        from src.agents.graph import build_graph

        logger.info("初始化 Multi-Agent 状态机(首次调用,会加载检索+生成模型,请稍候)")
        _agent_app = build_graph()
    return _agent_app


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("启动推理后端: BACKEND=%s", BACKEND)
    get_backend()  # 启动时就把模型加载好,避免第一个请求单独承担几秒到几十秒的冷启动延迟
    yield


app = FastAPI(title="Legal LLM Agent API", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok", "backend": BACKEND}


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    backend = get_backend()
    start = time.perf_counter()
    try:
        answer = backend.generate(req.question, req.context)
    except Exception as e:  # noqa: BLE001 - 对外统一转成 500,细节记日志
        logger.exception("生成回答失败")
        raise HTTPException(status_code=500, detail=f"生成失败: {e}") from e
    latency_ms = (time.perf_counter() - start) * 1000
    return AskResponse(answer=answer, backend=BACKEND, latency_ms=round(latency_ms, 1))


@app.post("/agent/ask", response_model=AgentAskResponse)
def agent_ask(req: AskRequest):
    """跑完整的 Multi-Agent 状态机,返回 router/retrieval/answer/verification
    每一步的中间结果,供演示页面(static/index.html)可视化整个流程。
    """
    app_graph = get_agent_app()
    start = time.perf_counter()
    try:
        final_state = app_graph.invoke({"question": req.question})
    except Exception as e:  # noqa: BLE001 - 对外统一转成 500,细节记日志
        logger.exception("Multi-Agent 流程执行失败")
        raise HTTPException(status_code=500, detail=f"执行失败: {e}") from e
    latency_ms = (time.perf_counter() - start) * 1000
    return AgentAskResponse(
        route=final_state.get("route", "unknown"),
        reject_reason=final_state.get("reject_reason"),
        retrieved_docs=final_state.get("retrieved_docs"),
        answer=final_state.get("answer"),
        cited_articles=final_state.get("cited_articles"),
        unverified_citations=final_state.get("unverified_citations"),
        verification_passed=final_state.get("verification_passed"),
        final_answer=final_state.get("final_answer", ""),
        latency_ms=round(latency_ms, 1),
    )


_STATIC_DIR = Path(__file__).resolve().parent / "static"


@app.get("/", response_class=HTMLResponse)
def demo_page():
    index_path = _STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="演示页面文件不存在: src/serving/static/index.html")
    return index_path.read_text(encoding="utf-8")
