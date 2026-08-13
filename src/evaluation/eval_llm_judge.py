"""LLM-as-Judge 评估。

对每条(问题、模型回答、参考答案)三元组,让一个"裁判模型"从正确性/专业性/完整性
三个维度打 1-5 分并给出简短理由,汇总输出结构化 JSON 报告 + markdown 表格。

默认 **--mock** 模式:不调用任何付费 API,用规则打分(与参考答案的文本重合度、
是否包含法条/罪名等法律要素关键词、长度合理性)伪造一个"看起来像评分"的结果,
每条记录都明确标 `"mode": "mock"`,不能当作真实的 LLM 判断依据,只用来验证
"评估 pipeline 本身能跑通"(这也是 CLAUDE.md Phase 4 验收标准的字面要求)。

**--use-paid-api**:真正调用 Anthropic Messages API 当裁判(默认关闭,显式加这个
参数才会调用,会产生真实费用 —— CLAUDE.md 红线第 2/4 条要求这类开关必须默认关闭
并在使用说明里提醒)。需要设置环境变量 ANTHROPIC_API_KEY,用标准库 urllib 直接
发 HTTPS 请求,不引入新的 SDK 依赖。

用法:
    # mock 模式(默认,不花钱)
    python src/evaluation/eval_llm_judge.py --mock \\
        --testset src/evaluation/testset/legal_qa_testset.json \\
        --base-model-path D:/models/Qwen2.5-0.5B-Instruct \\
        --adapter-path outputs/local_sft_qwen0.5b \\
        --output-dir outputs/eval/local_sft_qwen0.5b

    # 真实 LLM-judge(会产生费用,需要 ANTHROPIC_API_KEY)
    python src/evaluation/eval_llm_judge.py --use-paid-api --judge-model claude-haiku-4-5-20251001 ...
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.evaluation.generate import load_or_generate_predictions, load_testset, save_predictions
from src.evaluation.report_utils import write_json_report, write_markdown_report

logger = logging.getLogger("eval_llm_judge")

DIMENSIONS = ["correctness", "professionalism", "completeness"]

JUDGE_PROMPT_TEMPLATE = """你是一名严格的中国法律专家评审员。请评估下面这条 AI 回答的质量。

【用户问题】
{instruction}

【AI 回答】
{prediction}

【参考答案(供参考,不代表唯一正确表述)】
{reference}

请从以下三个维度分别打 1-5 分的整数分:
- correctness(正确性): 法律结论/罪名/法条引用是否准确
- professionalism(专业性): 表达是否符合法律文书/法律咨询的专业规范
- completeness(完整性): 是否完整回应了问题,有无遗漏关键要点

只输出一个 JSON 对象,不要输出任何其他文字,格式:
{{"correctness": <1-5整数>, "professionalism": <1-5整数>, "completeness": <1-5整数>, "reason": "<不超过50字的简短理由>"}}
"""


def _rule_based_mock_score(prediction: str, reference: str) -> dict[str, Any]:
    """mock 模式的打分逻辑:和 build_dpo_dataset.py 的 RuleBasedScorer 思路一致
    (文本重合度 + 长度合理性),换算成 1-5 分,附带说明这是伪造的分数。
    """
    pred = prediction.strip()
    ref = reference.strip()
    if not pred:
        return {"correctness": 1, "professionalism": 1, "completeness": 1, "reason": "mock: 回答为空", "mode": "mock"}

    # 简单字符级重合度(复用 build_dpo_dataset 里同样的思路,不重复实现 LCS,这里
    # 用更轻量的字符 2-gram Jaccard,mock 场景不需要和训练用的打分器完全一致)。
    def bigrams(s: str) -> set[str]:
        return {s[i : i + 2] for i in range(max(0, len(s) - 1))}

    bp, br = bigrams(pred), bigrams(ref)
    overlap = len(bp & br) / max(1, len(bp | br))
    length_ratio = min(len(pred), len(ref)) / max(len(pred), len(ref), 1)

    def to_score(x: float) -> int:
        return max(1, min(5, round(1 + x * 4)))

    return {
        "correctness": to_score(overlap),
        "professionalism": to_score(0.5 + 0.5 * length_ratio),  # mock 场景没有真正的专业性判断依据,给个中性偏保守的估计
        "completeness": to_score(length_ratio),
        "reason": f"mock: 与参考答案字符2-gram重合度={overlap:.2f}(非真实LLM判断)",
        "mode": "mock",
    }


def _call_anthropic_judge(instruction: str, prediction: str, reference: str, judge_model: str) -> dict[str, Any]:
    import urllib.error
    import urllib.request

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError("--use-paid-api 需要设置环境变量 ANTHROPIC_API_KEY")

    prompt = JUDGE_PROMPT_TEMPLATE.format(instruction=instruction, prediction=prediction, reference=reference)
    payload = {
        "model": judge_model,
        "max_tokens": 300,
        "messages": [{"role": "user", "content": prompt}],
    }
    req = urllib.request.Request(
        "https://api.anthropic.com/v1/messages",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "content-type": "application/json",
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.URLError as e:
        raise RuntimeError(f"调用 Anthropic API 失败: {e}") from e

    text = body["content"][0]["text"].strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        logger.warning("裁判模型输出不是合法 JSON,原样保留在 reason 字段: %s", text[:200])
        parsed = {"correctness": 0, "professionalism": 0, "completeness": 0, "reason": f"解析失败,原始输出: {text[:200]}"}
    parsed["mode"] = "llm_judge"
    parsed["judge_model"] = judge_model
    return parsed


def judge_all(
    testset: list[dict],
    predictions: list[str],
    use_paid_api: bool,
    judge_model: str,
) -> list[dict[str, Any]]:
    results = []
    for item, pred in zip(testset, predictions):
        if use_paid_api:
            score = _call_anthropic_judge(item["instruction"], pred, item["reference_answer"], judge_model)
        else:
            score = _rule_based_mock_score(pred, item["reference_answer"])
        results.append(score)
    return results


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="LLM-as-Judge 评估")
    parser.add_argument("--testset", type=Path, default=Path("src/evaluation/testset/legal_qa_testset.json"))
    parser.add_argument("--predictions-file", type=Path, default=None)
    parser.add_argument("--base-model-path", default=None)
    parser.add_argument("--adapter-path", default=None)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--mock", action="store_true", help="默认行为的显式开关,不调用任何付费 API")
    parser.add_argument(
        "--use-paid-api",
        action="store_true",
        help="真正调用 Anthropic API 当裁判,默认关闭。会产生真实费用,需要设置 ANTHROPIC_API_KEY。",
    )
    parser.add_argument("--judge-model", default="claude-haiku-4-5-20251001")
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    if args.use_paid_api:
        logger.warning("已启用 --use-paid-api:接下来会真实调用 Anthropic API(%s),产生真实费用。", args.judge_model)
    else:
        logger.info("mock 模式(默认):不调用任何付费 API,打分是规则伪造的,仅用于验证评估 pipeline 本身。")

    testset = load_testset(args.testset)
    logger.info("测试集: %s (%d 条)", args.testset, len(testset))

    predictions = load_or_generate_predictions(
        testset, args.predictions_file, args.base_model_path, args.adapter_path, args.max_new_tokens
    )
    save_predictions(predictions, args.output_dir / "predictions.jsonl")

    judged = judge_all(testset, predictions, args.use_paid_api, args.judge_model)

    n = len(judged)
    summary = {"num_samples": n, "mode": "llm_judge" if args.use_paid_api else "mock"}
    for dim in DIMENSIONS:
        summary[f"{dim}_avg"] = sum(j.get(dim, 0) for j in judged) / n

    per_item = [
        {
            "id": item["id"],
            "category": item["category"],
            "instruction": item["instruction"],
            "prediction": pred,
            **{dim: j.get(dim, 0) for dim in DIMENSIONS},
            "reason": j.get("reason", ""),
            "mode": j.get("mode"),
        }
        for item, pred, j in zip(testset, predictions, judged)
    ]

    report = {
        "summary": summary,
        "notice": (
            "mock 模式的分数是规则伪造的,不代表真实模型质量,只验证 pipeline 跑通"
            if not args.use_paid_api
            else f"使用 {args.judge_model} 作为裁判模型的真实评分,已产生 API 调用费用"
        ),
        "per_item": per_item,
    }
    write_json_report(report, args.output_dir / "llm_judge_report.json")
    write_markdown_report(
        title="LLM-as-Judge 评估报告" + ("(mock)" if not args.use_paid_api else f"({args.judge_model})"),
        summary=summary,
        per_item=per_item,
        detail_columns=["id", "category"] + DIMENSIONS + ["reason"],
        path=args.output_dir / "llm_judge_report.md",
    )
    logger.info("评估完成: %s", {k: v for k, v in summary.items() if k != "num_samples"})


if __name__ == "__main__":
    main()
