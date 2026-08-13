"""自动指标评估(ROUGE-1/2/L)。

对测试集(src/evaluation/testset/legal_qa_testset.json)里每条 reference_answer
和模型生成的回答算 ROUGE-1/2/L F1(基于 jieba 中文分词),汇总均值,
输出结构化 JSON 报告 + markdown 表格。

**局限性(必须明确,不能只看分数下结论)**:
1. ROUGE 只衡量生成文本和参考答案之间的表层 n-gram/最长公共子序列重合度,
   不理解语义,更不检验法律推理是否正确、引用的法条是否真实存在/适用
   (这部分交给 verification agent 和 LLM-judge 做,不是 ROUGE 能做的事)。
2. 参考答案本身来自数据集原始标注,不是法律专家复核过的黄金标准,ROUGE 分数
   实际是"和某一种可能的标注答案的相似度",换一种同样正确的表达方式分数可能
   很低(比如"判处有期徒刑六个月"vs"有期徒刑6个月"分词后重合度会受标点/数字
   写法影响)。
3. jieba 是通用中文分词,不是法律领域专用分词器,专业术语(如罪名全称、法条
   编号)有被切错的可能,可能影响 ROUGE 计算的准确性。
4. 本项目的 testset 目前是占位样例且和训练集有重叠(见
   src/evaluation/testset/README.md),分数会偏乐观,不能当作泛化能力的证据。

用法:
    python src/evaluation/eval_metrics.py \\
        --testset src/evaluation/testset/legal_qa_testset.json \\
        --base-model-path D:/models/Qwen2.5-0.5B-Instruct \\
        --adapter-path outputs/local_sft_qwen0.5b \\
        --output-dir outputs/eval/local_sft_qwen0.5b
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.evaluation.generate import load_or_generate_predictions, load_testset, save_predictions
from src.evaluation.report_utils import write_json_report, write_markdown_report

logger = logging.getLogger("eval_metrics")


def compute_rouge(predictions: list[str], references: list[str]) -> list[dict[str, float]]:
    import jieba
    from rouge_chinese import Rouge

    rouge = Rouge()
    scores = []
    for pred, ref in zip(predictions, references):
        pred_tok = " ".join(jieba.cut(pred.strip())) or " "
        ref_tok = " ".join(jieba.cut(ref.strip())) or " "
        try:
            result = rouge.get_scores(pred_tok, ref_tok)[0]
        except (ValueError, ZeroDivisionError):
            # 生成为空/异常短时 rouge_chinese 可能除零报错,按 0 分处理而不是让评估流程中断。
            result = {"rouge-1": {"f": 0.0}, "rouge-2": {"f": 0.0}, "rouge-l": {"f": 0.0}}
        scores.append(
            {
                "rouge-1": result["rouge-1"]["f"],
                "rouge-2": result["rouge-2"]["f"],
                "rouge-l": result["rouge-l"]["f"],
            }
        )
    return scores


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="ROUGE 自动指标评估")
    parser.add_argument("--testset", type=Path, default=Path("src/evaluation/testset/legal_qa_testset.json"))
    parser.add_argument("--predictions-file", type=Path, default=None, help="已有的预测结果(jsonl,每行 {prediction});给了就跳过现场生成")
    parser.add_argument("--base-model-path", default=None, help="现场生成回答用的基座模型路径")
    parser.add_argument("--adapter-path", default=None, help="可选:叠加的 LoRA 适配器路径")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    testset = load_testset(args.testset)
    logger.info("测试集: %s (%d 条)", args.testset, len(testset))

    predictions = load_or_generate_predictions(
        testset, args.predictions_file, args.base_model_path, args.adapter_path, args.max_new_tokens
    )
    save_predictions(predictions, args.output_dir / "predictions.jsonl")

    references = [item["reference_answer"] for item in testset]
    scores = compute_rouge(predictions, references)

    n = len(scores)
    summary = {
        "num_samples": n,
        "rouge-1_avg": sum(s["rouge-1"] for s in scores) / n,
        "rouge-2_avg": sum(s["rouge-2"] for s in scores) / n,
        "rouge-l_avg": sum(s["rouge-l"] for s in scores) / n,
    }
    per_item = [
        {
            "id": item["id"],
            "category": item["category"],
            "instruction": item["instruction"],
            "prediction": pred,
            "reference_answer": item["reference_answer"],
            **score,
        }
        for item, pred, score in zip(testset, predictions, scores)
    ]

    report = {
        "summary": summary,
        "limitations": [
            "ROUGE 只衡量表层文本重合度,不理解语义、不检验法律推理/法条引用是否正确",
            "参考答案不是法律专家复核过的黄金标准,同义改写可能被算作低分",
            "jieba 是通用分词,不是法律领域专用分词器,可能影响 ROUGE 计算准确性",
            "当前 testset 是占位样例且与训练集有重叠,分数偏乐观,不代表泛化能力",
        ],
        "per_item": per_item,
    }
    write_json_report(report, args.output_dir / "metrics_report.json")
    write_markdown_report(
        title="ROUGE 自动指标评估报告",
        summary=summary,
        per_item=per_item,
        detail_columns=["id", "category", "rouge-1", "rouge-2", "rouge-l"],
        path=args.output_dir / "metrics_report.md",
    )
    logger.info("评估完成: rouge-1=%.4f rouge-2=%.4f rouge-l=%.4f", summary["rouge-1_avg"], summary["rouge-2_avg"], summary["rouge-l_avg"])


if __name__ == "__main__":
    main()
