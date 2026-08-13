"""构造 DPO 偏好对(chosen/rejected)数据集。

流程:
1. 从 build_sft_dataset.py 产出的 instruction/input/output 数据里采样 N 条,
   把原始 output 当作参考答案(gold)。
2. 用一个 HuggingFace 因果语言模型(默认:本地 SFT 训练产出的 LoRA 模型,配合其
   基座模型)对每条 prompt 采样生成 K 个候选回复(do_sample=True, temperature>0),
   连同 gold 参考本身一起组成候选池(共 K+1 个候选)。
3. 对候选池打分,取分数最高的作为 chosen、最低的作为 rejected;如果最高分和最低分
   差距小于 --min-score-gap(无法分出优劣),跳过该样本,不构成有效偏好对。
   打分逻辑分两种:
     - 规则打分(默认,--use-paid-api 不给时启用):结合与 gold 的 ROUGE-L 重合度、
       n-gram 重复度(惩罚复读)、长度合理性三项加权,详见 RuleBasedScorer。
       这是一个粗糙的启发式代理指标,不代表真实回答质量,仅用于让 Phase 3 的
       "跑通 DPO 训练流程"这一验收目标有偏好对可用,不是生产级偏好标注方案。
     - LLM 打分(--use-paid-api,默认关闭):预留接口,真正调用需要用户自己实现
       LLMJudgeScorer.score 并配置好对应的付费 API key,本仓库不会自动产生费用
       (CLAUDE.md 第二节红线第 2/4 条)。

输出格式(字段命名与 build_sft_dataset.py 保持一致,方便复用同一套 chat-template
拼接逻辑):
    {"instruction": str, "input": str, "chosen": str, "rejected": str,
     "meta": {"source": str, "id": str, "chosen_score": float, "rejected_score": float}}

用法示例:
    python src/data_processing/build_dpo_dataset.py \\
        --sft-data data/processed/sft_train_local.jsonl \\
        --base-model-path D:/models/Qwen2.5-0.5B-Instruct \\
        --adapter-path outputs/local_sft_qwen0.5b \\
        --output data/processed/dpo_train_local.jsonl \\
        --num-samples 150 --num-candidates 4
"""
from __future__ import annotations

import argparse
import json
import logging
import random
from pathlib import Path
from typing import Any, Protocol

logger = logging.getLogger("build_dpo_dataset")


def load_jsonl(path: Path) -> list[dict]:
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def write_jsonl(records: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


class Scorer(Protocol):
    def score(self, candidate: str, gold: str, meta: dict) -> float: ...


def _char_ngrams(text: str, n: int) -> set[str]:
    return {text[i : i + n] for i in range(max(0, len(text) - n + 1))}


def _rouge_l_f1(candidate: str, reference: str) -> float:
    """简化版 ROUGE-L(基于字符级最长公共子序列),不依赖外部库,避免和
    Phase 4 的 rouge_chinese 依赖产生耦合。仅用作粗糙的相似度信号。
    """
    a, b = candidate.strip(), reference.strip()
    if not a or not b:
        return 0.0
    la, lb = len(a), len(b)
    # 经典 LCS 长度 DP,对短法律问答文本(通常几十到几百字)开销可接受。
    dp = [0] * (lb + 1)
    for i in range(1, la + 1):
        prev = 0
        for j in range(1, lb + 1):
            tmp = dp[j]
            if a[i - 1] == b[j - 1]:
                dp[j] = prev + 1
            else:
                dp[j] = max(dp[j], dp[j - 1])
            prev = tmp
    lcs = dp[lb]
    precision = lcs / la
    recall = lcs / lb
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def _repetition_penalty(text: str, n: int = 4) -> float:
    """n-gram 重复度惩罚:重复(复读)越严重,返回值越接近 0;完全不重复接近 1。"""
    grams = [text[i : i + n] for i in range(max(0, len(text) - n + 1))]
    if not grams:
        return 0.0
    return len(set(grams)) / len(grams)


def _length_score(text: str, gold_len: int) -> float:
    """长度合理性:长度越接近 gold 越高分,过短(可能是空话/截断)重罚。"""
    n = len(text.strip())
    if n < 5:
        return 0.0
    ratio = min(n, gold_len) / max(n, gold_len, 1)
    return ratio


class RuleBasedScorer:
    """默认打分器:与 gold 的重合度(60%) + 不重复程度(25%) + 长度合理性(15%)。"""

    def __init__(self, w_overlap: float = 0.6, w_repetition: float = 0.25, w_length: float = 0.15):
        self.w_overlap = w_overlap
        self.w_repetition = w_repetition
        self.w_length = w_length

    def score(self, candidate: str, gold: str, meta: dict) -> float:
        candidate = candidate.strip()
        if not candidate:
            return -1.0
        overlap = _rouge_l_f1(candidate, gold)
        repetition = _repetition_penalty(candidate)
        length = _length_score(candidate, len(gold.strip()))
        return self.w_overlap * overlap + self.w_repetition * repetition + self.w_length * length


class LLMJudgeScorer:
    """预留的 LLM 打分接口,默认不启用、不产生任何费用。

    真正要用的话需要:1) 显式传 --use-paid-api;2) 自己在 `score` 里实现对某个
    付费 LLM API 的调用并处理好对应的 API key 环境变量。本仓库不代为实现真实
    调用逻辑,避免未经确认就产生云端计费(CLAUDE.md 红线第 2/4 条)。
    """

    def score(self, candidate: str, gold: str, meta: dict) -> float:
        raise NotImplementedError(
            "LLMJudgeScorer 只是预留接口,请自行实现对某个付费 LLM API 的调用逻辑"
            "(并通过环境变量配置 API key)后再启用 --use-paid-api。"
        )


def sample_candidates(
    model,
    tokenizer,
    prompt_text: str,
    num_candidates: int,
    max_new_tokens: int,
    temperature: float,
) -> list[str]:
    import torch

    inputs = tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False).to(model.device)
    outputs = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=temperature,
        top_p=0.9,
        num_return_sequences=num_candidates,
        pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
    )
    prompt_len = inputs["input_ids"].shape[1]
    candidates = []
    for seq in outputs:
        text = tokenizer.decode(seq[prompt_len:], skip_special_tokens=True)
        candidates.append(text.strip())
    return candidates


def load_generation_model(base_model_path: str, adapter_path: str | None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(base_model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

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


def build_dpo_pairs(
    records: list[dict],
    model,
    tokenizer,
    scorer: Scorer,
    num_candidates: int,
    max_new_tokens: int,
    temperature: float,
    min_score_gap: float,
) -> tuple[list[dict], dict[str, int]]:
    pairs = []
    stats = {"total": len(records), "skipped_no_gap": 0, "produced": 0}

    for r in records:
        instruction = r["instruction"].strip()
        extra_input = (r.get("input") or "").strip()
        user_content = instruction if not extra_input else f"{instruction}\n{extra_input}"
        prompt_text = tokenizer.apply_chat_template(
            [{"role": "user", "content": user_content}],
            tokenize=False,
            add_generation_prompt=True,
        )
        gold = r["output"].strip()

        sampled = sample_candidates(model, tokenizer, prompt_text, num_candidates, max_new_tokens, temperature)
        pool = sampled + [gold]  # gold 参考本身也作为候选池的一员参与打分

        scored = [(c, scorer.score(c, gold, r.get("meta", {}))) for c in pool]
        scored.sort(key=lambda x: x[1], reverse=True)
        best_text, best_score = scored[0]
        worst_text, worst_score = scored[-1]

        if best_score - worst_score < min_score_gap or best_text == worst_text:
            stats["skipped_no_gap"] += 1
            continue

        pairs.append(
            {
                "instruction": instruction,
                "input": extra_input,
                "chosen": best_text,
                "rejected": worst_text,
                "meta": {
                    **r.get("meta", {}),
                    "chosen_score": round(best_score, 4),
                    "rejected_score": round(worst_score, 4),
                },
            }
        )
        stats["produced"] += 1

    return pairs, stats


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="构造 DPO 偏好对(chosen/rejected)数据集")
    parser.add_argument("--sft-data", type=Path, required=True, help="build_sft_dataset.py 产出的 jsonl")
    parser.add_argument("--base-model-path", required=True, help="用于生成候选回复的基座模型路径/repo id")
    parser.add_argument("--adapter-path", default=None, help="可选:在基座模型上加载的 LoRA 适配器路径")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--num-samples", type=int, default=150, help="从 sft-data 里采样多少条 prompt")
    parser.add_argument("--num-candidates", type=int, default=4, help="每条 prompt 采样生成的候选数(不含 gold)")
    parser.add_argument("--max-new-tokens", type=int, default=192)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--min-score-gap", type=float, default=0.05, help="chosen/rejected 打分差距过小则跳过该样本")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--use-paid-api",
        action="store_true",
        help="启用 LLM 打分(预留接口,默认关闭)。真正调用需要自行实现,"
        "本仓库不会因为这个开关自动产生任何付费 API 调用(CLAUDE.md 红线第 2/4 条)。",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    random.seed(args.seed)

    records = load_jsonl(args.sft_data)
    logger.info("读取 %s: %d 条", args.sft_data, len(records))
    sample_n = min(args.num_samples, len(records))
    sampled_records = random.sample(records, sample_n)
    logger.info("随机采样 %d 条用于构造 DPO 偏好对", sample_n)

    scorer: Scorer = LLMJudgeScorer() if args.use_paid_api else RuleBasedScorer()
    logger.info("打分器: %s", type(scorer).__name__)

    model, tokenizer = load_generation_model(args.base_model_path, args.adapter_path)

    pairs, stats = build_dpo_pairs(
        sampled_records,
        model,
        tokenizer,
        scorer,
        args.num_candidates,
        args.max_new_tokens,
        args.temperature,
        args.min_score_gap,
    )
    write_jsonl(pairs, args.output)
    logger.info(
        "构建完成: 采样=%d 有效偏好对=%d 因分差过小跳过=%d 输出=%s",
        stats["total"],
        stats["produced"],
        stats["skipped_no_gap"],
        args.output,
    )


if __name__ == "__main__":
    main()
