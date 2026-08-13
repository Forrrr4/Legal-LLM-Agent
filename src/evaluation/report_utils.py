"""评估报告的公共输出格式:结构化 JSON + 简单 markdown 表格。

eval_metrics.py(自动指标)和 eval_llm_judge.py(LLM-as-Judge)都要产出
"整体统计 + 逐条明细"的报告,字段结构不同但输出形式一致,抽成公共函数。
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger("evaluation.report_utils")


def write_json_report(report: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    logger.info("JSON 报告已写入: %s", path)


def write_markdown_report(
    title: str,
    summary: dict[str, float],
    per_item: list[dict[str, Any]],
    detail_columns: list[str],
    path: Path,
) -> None:
    """summary: {指标名: 数值} 汇总表;per_item: 逐条明细,只取 detail_columns 里
    列出的字段拼成表格(避免整段生成/参考文本把表格撑爆)。
    """
    lines = [f"# {title}", ""]
    lines.append("## 整体统计")
    lines.append("")
    lines.append("| 指标 | 数值 |")
    lines.append("|---|---|")
    for k, v in summary.items():
        lines.append(f"| {k} | {v:.4f} |" if isinstance(v, float) else f"| {k} | {v} |")
    lines.append("")
    lines.append("## 逐条明细")
    lines.append("")
    lines.append("| " + " | ".join(detail_columns) + " |")
    lines.append("|" + "---|" * len(detail_columns))
    for item in per_item:
        row = []
        for col in detail_columns:
            val = item.get(col, "")
            text = f"{val:.4f}" if isinstance(val, float) else str(val)
            if len(text) > 40:
                text = text[:40] + "…"
            text = text.replace("|", "\\|").replace("\n", " ")
            row.append(text)
        lines.append("| " + " | ".join(row) + " |")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    logger.info("Markdown 报告已写入: %s", path)
