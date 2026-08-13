"""Answer Agent:结合 retrieval_agent 检索到的法条,生成回答。

用本地 transformers 模型(基座 + 可选 LoRA 适配器,环境变量配置,默认指向
Phase 1/Phase 3 训好的本地小模型),把检索到的法条作为上下文塞进 system prompt,
要求模型引用条文时用"《XXX》第X条"的格式,方便 verification_agent 用正则提取。
"""
from __future__ import annotations

import logging
import os

from src.agents.state import AgentState

logger = logging.getLogger("agents.answer")

SYSTEM_PROMPT_TEMPLATE = """你是一个专业、谨慎的中国法律助手。请结合下面提供的相关法条,回答用户的法律问题。

【相关法条】
{context}

要求:
1. 如果上面的法条和问题相关,回答中明确引用,格式统一写成"《刑法》第232条"这样的形式;
2. 不要引用上面没有提供的法条,不确定就不要编造具体条文号;
3. 如果提供的法条都不足以支撑一个明确结论,如实说明,不要编造。
"""

_model = None
_tokenizer = None


def _get_model():
    global _model, _tokenizer
    if _model is None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        model_path = os.environ.get("AGENT_LLM_MODEL_PATH", "D:/models/Qwen2.5-0.5B-Instruct")
        adapter_path = os.environ.get("AGENT_LLM_ADAPTER_PATH") or None
        logger.info("加载 answer agent 用的 LLM: %s (adapter=%s)", model_path, adapter_path)

        _tokenizer = AutoTokenizer.from_pretrained(model_path)
        if _tokenizer.pad_token is None:
            _tokenizer.pad_token = _tokenizer.eos_token

        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        model = AutoModelForCausalLM.from_pretrained(model_path, dtype=dtype)
        if adapter_path:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, adapter_path)
        if torch.cuda.is_available():
            model = model.to("cuda")
        model.eval()
        _model = model
    return _model, _tokenizer


def _format_context(retrieved_docs: list[dict]) -> str:
    if not retrieved_docs:
        return "(未检索到相关法条)"
    return "\n".join(f"- {d['article_no']}({d['title']}):{d['text']}" for d in retrieved_docs)


def answer_node(state: AgentState) -> dict:
    import torch

    model, tokenizer = _get_model()
    context = _format_context(state.get("retrieved_docs", []))
    system_prompt = SYSTEM_PROMPT_TEMPLATE.format(context=context)
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": state["question"]},
    ]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    max_new_tokens = int(os.environ.get("AGENT_MAX_NEW_TOKENS", "256"))
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )
    prompt_len = inputs["input_ids"].shape[1]
    answer = tokenizer.decode(output[0][prompt_len:], skip_special_tokens=True).strip()
    logger.info("[answer] 生成回答(前60字): %s", answer[:60])
    return {"answer": answer}
