"""通用原始数据清洗脚本。

对 data/raw/ 下的 jsonl 原始数据做四件事,顺序执行且各步都记录清洗前后的样本数:
  1. 格式校验:必需字段是否存在、类型是否正确、文本是否非空
  2. 长度过滤:按字符数过滤过短(信息量不足)或过长(异常/拼接错误)的样本
  3. 敏感词过滤:命中敏感词表的样本整条丢弃(词表见 --sensitive-words-file)
  4. 近似去重:基于 MinHash + LSH 的近重复检测(字符 n-gram shingle),
     阈值以上视为重复,只保留第一条

用法示例:
    python src/data_processing/clean.py \\
        --input data/raw/disc_law_sft_pair_qa_sample.jsonl \\
        --output data/processed/disc_law_sft_pair_qa.clean.jsonl \\
        --source disc_law_sft

    python src/data_processing/clean.py \\
        --input data/raw/cail2018_small_sample.jsonl \\
        --output data/processed/cail2018_small.clean.jsonl \\
        --source cail2018
"""
from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

import jieba
from datasketch import MinHash, MinHashLSH

logger = logging.getLogger("clean")

DEFAULT_SENSITIVE_WORDS_FILE = Path(__file__).parent / "sensitive_words.txt"


@dataclass
class SourceSchema:
    """描述一种原始数据格式:必需字段 + 如何抽取一段用于长度/敏感词/去重判断的纯文本。"""

    name: str
    required_fields: tuple[str, ...]
    text_fn: Callable[[dict], str]

    def validate(self, record: dict) -> bool:
        if not isinstance(record, dict):
            return False
        for field in self.required_fields:
            # 支持 "meta.accusation" 这种点号路径
            node = record
            for part in field.split("."):
                if not isinstance(node, dict) or part not in node:
                    return False
                node = node[part]
            if node is None:
                return False
            if isinstance(node, str) and not node.strip():
                return False
        return True


def _disc_law_text(record: dict) -> str:
    return f"{record.get('input', '')}\n{record.get('output', '')}"


def _cail2018_text(record: dict) -> str:
    return record.get("fact", "")


SOURCE_SCHEMAS: dict[str, SourceSchema] = {
    "disc_law_sft": SourceSchema(
        name="disc_law_sft",
        required_fields=("input", "output"),
        text_fn=_disc_law_text,
    ),
    "cail2018": SourceSchema(
        name="cail2018",
        required_fields=("fact", "meta.accusation", "meta.relevant_articles"),
        text_fn=_cail2018_text,
    ),
}


def load_jsonl(path: Path) -> list[dict]:
    records = []
    with open(path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                logger.warning("跳过第 %d 行:JSON 解析失败", line_no)
    return records


def write_jsonl(records: Iterable[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def filter_by_format(records: list[dict], schema: SourceSchema) -> list[dict]:
    kept = [r for r in records if schema.validate(r)]
    logger.info("格式校验: %d -> %d", len(records), len(kept))
    return kept


def filter_by_length(
    records: list[dict], schema: SourceSchema, min_len: int, max_len: int
) -> list[dict]:
    kept = []
    for r in records:
        text = schema.text_fn(r)
        n = len(text)
        if min_len <= n <= max_len:
            kept.append(r)
    logger.info(
        "长度过滤(%d~%d 字符): %d -> %d", min_len, max_len, len(records), len(kept)
    )
    return kept


def load_sensitive_words(path: Path) -> list[str]:
    if not path.exists():
        logger.warning("敏感词表 %s 不存在,跳过敏感词过滤", path)
        return []
    words = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                words.append(line)
    return words


def filter_by_sensitive_words(
    records: list[dict], schema: SourceSchema, sensitive_words: list[str]
) -> list[dict]:
    if not sensitive_words:
        return records
    kept = []
    for r in records:
        text = schema.text_fn(r)
        if any(w in text for w in sensitive_words):
            continue
        kept.append(r)
    logger.info("敏感词过滤: %d -> %d", len(records), len(kept))
    return kept


def _shingles(text: str, k: int = 4) -> set[str]:
    """用 jieba 分词后取词级 k-gram 作为 shingle;文本过短则退化为整体分词结果。"""
    tokens = [t for t in jieba.cut(text) if t.strip()]
    if len(tokens) < k:
        return {"".join(tokens)} if tokens else set()
    return {"".join(tokens[i : i + k]) for i in range(len(tokens) - k + 1)}


def dedup_by_minhash(
    records: list[dict],
    schema: SourceSchema,
    threshold: float = 0.8,
    num_perm: int = 128,
) -> list[dict]:
    lsh = MinHashLSH(threshold=threshold, num_perm=num_perm)
    kept = []
    for idx, r in enumerate(records):
        text = schema.text_fn(r)
        shingles = _shingles(text)
        mh = MinHash(num_perm=num_perm)
        for s in shingles:
            mh.update(s.encode("utf-8"))
        key = f"doc_{idx}"
        if lsh.query(mh):
            continue  # 已存在近重复文档,丢弃当前这条
        lsh.insert(key, mh)
        kept.append(r)
    logger.info(
        "MinHash 近似去重(阈值=%.2f): %d -> %d", threshold, len(records), len(kept)
    )
    return kept


def clean(
    input_path: Path,
    output_path: Path,
    source: str,
    min_len: int,
    max_len: int,
    sensitive_words_file: Path,
    dedup_threshold: float,
) -> dict:
    schema = SOURCE_SCHEMAS[source]
    records = load_jsonl(input_path)
    n_raw = len(records)
    logger.info("原始样本数: %d", n_raw)

    records = filter_by_format(records, schema)
    n_after_format = len(records)

    records = filter_by_length(records, schema, min_len, max_len)
    n_after_length = len(records)

    sensitive_words = load_sensitive_words(sensitive_words_file)
    records = filter_by_sensitive_words(records, schema, sensitive_words)
    n_after_sensitive = len(records)

    records = dedup_by_minhash(records, schema, threshold=dedup_threshold)
    n_final = len(records)

    write_jsonl(records, output_path)

    stats = {
        "source": source,
        "raw": n_raw,
        "after_format_check": n_after_format,
        "after_length_filter": n_after_length,
        "after_sensitive_filter": n_after_sensitive,
        "after_dedup": n_final,
    }
    logger.info("清洗完成: %s", json.dumps(stats, ensure_ascii=False))
    return stats


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="原始法律数据清洗:去重/长度过滤/敏感词过滤/格式校验")
    parser.add_argument("--input", type=Path, required=True, help="原始 jsonl 文件路径")
    parser.add_argument("--output", type=Path, required=True, help="清洗后 jsonl 输出路径")
    parser.add_argument(
        "--source",
        choices=sorted(SOURCE_SCHEMAS.keys()),
        required=True,
        help="数据来源,决定字段校验规则与文本抽取方式",
    )
    parser.add_argument("--min-len", type=int, default=10, help="最小字符数(含)")
    parser.add_argument("--max-len", type=int, default=4000, help="最大字符数(含)")
    parser.add_argument(
        "--sensitive-words-file",
        type=Path,
        default=DEFAULT_SENSITIVE_WORDS_FILE,
        help="敏感词表文件路径,每行一个词,# 开头为注释",
    )
    parser.add_argument(
        "--dedup-threshold",
        type=float,
        default=0.8,
        help="MinHash 近似去重 Jaccard 相似度阈值,越大越宽松",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    clean(
        input_path=args.input,
        output_path=args.output,
        source=args.source,
        min_len=args.min_len,
        max_len=args.max_len,
        sensitive_words_file=args.sensitive_words_file,
        dedup_threshold=args.dedup_threshold,
    )


if __name__ == "__main__":
    main()
