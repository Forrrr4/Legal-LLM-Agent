"""Verification Agent:核查 answer_agent 的回答里引用的法条,是否真的存在于
retrieval_agent 检索到的结果里。

这是 CLAUDE.md 明确要求"要具体实现,不能只是占位"的核查逻辑:
1. 用正则从 answer 文本里提取形如"《刑法》第232条""刑法第264条""第236条"的引用;
2. 和 retrieved_docs 里的 article_no 做归一化后比对(去掉书名号、统一"之一"这类
   后缀写法),不在检索结果里的引用记为 unverified_citations;
3. 有未经检索结果支持的引用 -> verification_passed=False,在展示给用户的
   final_answer 里追加一段明确的核查提示(不是直接吞掉回答,信息本身可能还有
   参考价值,但必须让用户知道这部分引用没有被验证过);
4. 引用要么为空、要么全部有依据 -> verification_passed=True,直接透传 answer。
"""
from __future__ import annotations

import logging
import re

from src.agents.state import AgentState

logger = logging.getLogger("agents.verification")

# 匹配"《刑法》第232条""刑法第264条""民法典第1042条""第236条"这几种常见写法。
CITATION_PATTERN = re.compile(r"(?:《([^》]{1,20})》)?([一-龥]{0,10}?第[0-9零一二三四五六七八九十百千]+条(?:之[一二三四五六七八九十]+)?)")


def _normalize(article_no: str) -> str:
    """去掉书名号、法典名称前缀里的空白,统一成"XX第N条[之M]"的形式方便比对。"""
    return article_no.replace("《", "").replace("》", "").replace(" ", "").strip()


def extract_citations(answer: str) -> list[str]:
    citations = []
    for book, article in CITATION_PATTERN.findall(answer):
        text = (book + article) if book and not article.startswith(book) else article
        norm = _normalize(text)
        if norm and norm not in citations:
            citations.append(norm)
    return citations


def verification_node(state: AgentState) -> dict:
    answer = state.get("answer", "")
    retrieved_docs = state.get("retrieved_docs", [])

    cited = extract_citations(answer)
    available = {_normalize(d["article_no"]) for d in retrieved_docs}

    # 引用文本可能带书名号/法典全名前缀,检索结果里的 article_no 格式相对固定
    # (如"刑法第264条"),用"引用文本是否以某个可用条文号结尾"做宽松匹配,
    # 避免"《中华人民共和国刑法》第264条" vs "刑法第264条"这种前缀差异误判为未验证。
    unverified = [c for c in cited if not any(c.endswith(a) or a.endswith(c) for a in available)]

    verification_passed = len(unverified) == 0
    if verification_passed:
        final_answer = answer
        logger.info("[verification] 引用核查通过(引用数=%d)", len(cited))
    else:
        warning = (
            f"\n\n⚠️ 核查提示:回答中引用的以下条文未在检索到的法条库中找到依据,"
            f"可能不准确,请自行核实或咨询专业律师:{', '.join(unverified)}"
        )
        final_answer = answer + warning
        logger.warning("[verification] 发现未经检索结果支持的引用: %s", unverified)

    return {
        "cited_articles": cited,
        "unverified_citations": unverified,
        "verification_passed": verification_passed,
        "final_answer": final_answer,
    }
