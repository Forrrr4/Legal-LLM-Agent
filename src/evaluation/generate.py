"""用一个 HuggingFace 因果语言模型对测试集里的问题生成回答。

eval_metrics.py 和 eval_llm_judge.py 都需要"先生成回答、再打分"这一步,抽成
共用模块避免两份评估脚本各写一遍几乎一样的模型加载/生成代码。
"""
from __future__ import annotations

import logging
from pathlib import Path

logger = logging.getLogger("evaluation.generate")


def _is_awq_quantized(model_path: str) -> bool:
    import json
    import os

    config_path = os.path.join(model_path, "config.json")
    if not os.path.exists(config_path):
        return False
    with open(config_path, encoding="utf-8") as f:
        cfg = json.load(f)
    return cfg.get("quantization_config", {}).get("quant_method") == "awq"


def load_model_for_generation(base_model_path: str, adapter_path: str | None = None):
    """加载基座模型(可选叠加 LoRA 适配器),用于贪心生成评估回答。

    AWQ 量化过的模型单独走 `AutoAWQForCausalLM.from_quantized`:transformers 新版本
    (5.15)加载 AWQ 权重要求装 `gptqmodel` 才能走 `AutoModelForCausalLM.from_pretrained`
    这条路径(2026-08-14 云端实测踩到过 `ImportError: ... requires gptqmodel`),
    但 `autoawq` 自己的加载器不需要这个额外依赖,直接能跑,所以按量化方式分支。
    """
    import torch
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(base_model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if _is_awq_quantized(base_model_path):
        from awq import AutoAWQForCausalLM

        logger.info("检测到 AWQ 量化模型,使用 AutoAWQForCausalLM 加载: %s", base_model_path)
        model = AutoAWQForCausalLM.from_quantized(base_model_path, fuse_layers=False)
        return model, tokenizer

    from transformers import AutoModelForCausalLM

    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(base_model_path, dtype=dtype)
    if adapter_path:
        from peft import PeftModel

        logger.info("加载 LoRA 适配器: %s", adapter_path)
        model = PeftModel.from_pretrained(model, adapter_path)
    if torch.cuda.is_available():
        model = model.to("cuda")
    model.eval()
    return model, tokenizer


def generate_answers(
    model,
    tokenizer,
    testset: list[dict],
    max_new_tokens: int = 256,
) -> list[str]:
    """对 testset 里每条 {instruction,input} 贪心生成一条回答,返回与 testset
    等长、顺序对应的回答列表。贪心(do_sample=False)是为了评估结果可复现。
    """
    import torch

    # AutoAWQForCausalLM.from_quantized() 返回的是一层包装(如 Qwen2AWQForCausalLM),
    # 没有直接暴露 .device(只有内部真正的 .model 才有),但 .generate 是委托过去的,
    # 用得了;这里统一取一个能用的 device,兼容包装过的 AWQ 模型和普通 HF 模型两种情况。
    device = getattr(model, "device", None) or model.model.device

    predictions = []
    for item in testset:
        instruction = item["instruction"].strip()
        extra_input = (item.get("input") or "").strip()
        user_content = instruction if not extra_input else f"{instruction}\n{extra_input}"
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": user_content}],
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(device)
        with torch.no_grad():
            output = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            )
        prompt_len = inputs["input_ids"].shape[1]
        text = tokenizer.decode(output[0][prompt_len:], skip_special_tokens=True).strip()
        predictions.append(text)
        logger.debug("生成完成 id=%s: %s", item.get("id"), text[:60])
    return predictions


def load_testset(path: Path) -> list[dict]:
    import json

    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_or_generate_predictions(
    testset: list[dict],
    predictions_file: Path | None,
    base_model_path: str | None,
    adapter_path: str | None,
    max_new_tokens: int,
) -> list[str]:
    """--predictions-file 给了就直接读(每行一个字符串的 jsonl,或纯文本按行),
    否则现场加载模型对 testset 生成。两个评估脚本共用这一套选择逻辑。
    """
    import json

    if predictions_file is not None:
        logger.info("从已有预测文件读取回答: %s", predictions_file)
        predictions = []
        with open(predictions_file, encoding="utf-8") as f:
            for line in f:
                line = line.rstrip("\n")
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    predictions.append(obj["prediction"] if isinstance(obj, dict) else obj)
                except json.JSONDecodeError:
                    predictions.append(line)
        if len(predictions) != len(testset):
            raise ValueError(
                f"预测文件行数({len(predictions)})与测试集条数({len(testset)})不一致,请检查是否对应同一份 testset"
            )
        return predictions

    if not base_model_path:
        raise ValueError("未提供 --predictions-file,必须提供 --base-model-path 现场生成回答")
    model, tokenizer = load_model_for_generation(base_model_path, adapter_path)
    return generate_answers(model, tokenizer, testset, max_new_tokens)


def save_predictions(predictions: list[str], path: Path) -> None:
    import json

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for p in predictions:
            f.write(json.dumps({"prediction": p}, ensure_ascii=False) + "\n")
