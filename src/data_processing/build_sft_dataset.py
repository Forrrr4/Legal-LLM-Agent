"""构造标准 instruction-tuning 三元组(instruction/input/output)数据集。

读取 clean.py 清洗后的 jsonl 文件(每个数据源一份),把各自的原始 schema
转换成统一格式:

    {"instruction": str, "input": str, "output": str, "meta": {"source": str, "id": str}}

- DISC-Law-SFT(Pair-QA):本身就是问答对,直接映射
  instruction <- 原始 input(法律问题),input <- ""(无额外上下文),output <- 原始 output
- CAIL2018-Small:是"事实描述 + 罪名/法条/刑期"标签的分类数据,需要人工设计指令模板,
  把 (fact, meta) 转成"根据案情事实预测罪名/法条/刑期"的问答形式

两个来源转换后合并、去掉转换后仍不合法的样本(空 instruction/output)、按 --sample-size
做随机采样(不放回),得到最终 SFT 训练集。

用法示例:
    python src/data_processing/build_sft_dataset.py \\
        --disc-law-input data/processed/disc_law_sft_pair_qa.clean.jsonl \\
        --cail2018-input data/processed/cail2018_small.clean.jsonl \\
        --output data/processed/sft_train.jsonl \\
        --sample-size 20 --seed 42
"""
from __future__ import annotations

import argparse
import json
import logging
import random
from pathlib import Path
from typing import Any

logger = logging.getLogger("build_sft_dataset")

CAIL_INSTRUCTION = "请根据以下案件事实描述，预测该案涉嫌的罪名、依据的法律条文以及量刑情况。"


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


def convert_disc_law_sft(records: list[dict]) -> list[dict]:
    """DISC-Law-SFT Pair-QA 格式: {id, input, output} -> instruction/input/output。"""
    converted = []
    for r in records:
        instruction = (r.get("input") or "").strip()
        output = (r.get("output") or "").strip()
        if not instruction or not output:
            continue
        converted.append(
            {
                "instruction": instruction,
                "input": "",
                "output": output,
                "meta": {"source": "disc_law_sft", "id": str(r.get("id", ""))},
            }
        )
    logger.info("DISC-Law-SFT 转换: %d -> %d", len(records), len(converted))
    return converted


def _format_term(term: dict[str, Any]) -> str:
    if term.get("death_penalty"):
        return "死刑"
    if term.get("life_imprisonment"):
        return "无期徒刑"
    months = term.get("imprisonment")
    if months is None:
        return "量刑情况未知"
    if months <= 0:
        return "免予刑事处罚或适用非监禁刑"
    years, rem_months = divmod(int(months), 12)
    parts = []
    if years:
        parts.append(f"{years}年")
    if rem_months:
        parts.append(f"{rem_months}个月")
    return "有期徒刑" + "".join(parts)


def _format_cail_output(meta: dict[str, Any]) -> str:
    accusation = meta.get("accusation") or []
    articles = meta.get("relevant_articles") or []
    term = meta.get("term_of_imprisonment") or {}
    punish_of_money = meta.get("punish_of_money") or 0

    accusation_str = "、".join(dict.fromkeys(str(a) for a in accusation)) or "未知"
    unique_articles = list(dict.fromkeys(articles))
    articles_str = (
        "、".join(f"第{a}条" for a in unique_articles) if unique_articles else "未提及具体条文"
    )
    term_str = _format_term(term)

    lines = [
        f"罪名：{accusation_str}。",
        f"依据的法律条文：《中华人民共和国刑法》{articles_str}。",
        f"量刑情况：{term_str}。",
    ]
    if punish_of_money:
        lines.append(f"并处罚金人民币{punish_of_money}元。")
    return "".join(lines)


def convert_cail2018(records: list[dict]) -> list[dict]:
    """CAIL2018-Small 格式: {fact, meta} -> instruction/input/output(指令问答形式)。"""
    converted = []
    for idx, r in enumerate(records):
        fact = (r.get("fact") or "").strip()
        meta = r.get("meta") or {}
        if not fact or not meta.get("accusation"):
            continue
        output = _format_cail_output(meta)
        converted.append(
            {
                "instruction": CAIL_INSTRUCTION,
                "input": fact,
                "output": output,
                "meta": {"source": "cail2018", "id": f"cail2018_{idx}"},
            }
        )
    logger.info("CAIL2018-Small 转换: %d -> %d", len(records), len(converted))
    return converted


def validate_triplet(r: dict) -> bool:
    return bool(r.get("instruction", "").strip()) and bool(r.get("output", "").strip())


def build(
    disc_law_input: Path | None,
    cail2018_input: Path | None,
    output: Path,
    sample_size: int | None,
    seed: int,
) -> dict:
    all_records: list[dict] = []

    if disc_law_input is not None:
        raw = load_jsonl(disc_law_input)
        all_records.extend(convert_disc_law_sft(raw))

    if cail2018_input is not None:
        raw = load_jsonl(cail2018_input)
        all_records.extend(convert_cail2018(raw))

    n_converted = len(all_records)
    all_records = [r for r in all_records if validate_triplet(r)]
    n_valid = len(all_records)
    logger.info("三元组格式校验: %d -> %d", n_converted, n_valid)

    rng = random.Random(seed)
    rng.shuffle(all_records)

    if sample_size is not None and sample_size < len(all_records):
        all_records = all_records[:sample_size]

    write_jsonl(all_records, output)

    stats = {
        "converted": n_converted,
        "valid": n_valid,
        "final_sampled": len(all_records),
        "output": str(output),
    }
    logger.info("构建完成: %s", json.dumps(stats, ensure_ascii=False))
    return stats


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="把清洗后的多来源数据转换并合并为 instruction/input/output SFT 数据集"
    )
    parser.add_argument("--disc-law-input", type=Path, default=None, help="clean.py 输出的 DISC-Law-SFT 清洗文件")
    parser.add_argument("--cail2018-input", type=Path, default=None, help="clean.py 输出的 CAIL2018-Small 清洗文件")
    parser.add_argument("--output", type=Path, required=True, help="最终 SFT 数据集输出路径(jsonl)")
    parser.add_argument(
        "--sample-size",
        type=int,
        default=None,
        help="从合并后的数据里随机采样的目标条数,默认不采样(全部保留)",
    )
    parser.add_argument("--seed", type=int, default=42, help="随机种子,保证采样可复现")
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    if args.disc_law_input is None and args.cail2018_input is None:
        raise SystemExit("至少需要指定 --disc-law-input 或 --cail2018-input 之一")
    build(
        disc_law_input=args.disc_law_input,
        cail2018_input=args.cail2018_input,
        output=args.output,
        sample_size=args.sample_size,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
