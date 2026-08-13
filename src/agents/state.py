"""LangGraph 状态机共用的状态定义。"""
from __future__ import annotations

from typing import TypedDict


class RetrievedDocDict(TypedDict):
    article_no: str
    title: str
    text: str
    final_score: float


class AgentState(TypedDict, total=False):
    question: str
    route: str  # "legal_qa" | "reject" ,router_agent 写入
    reject_reason: str  # route=="reject" 时写入,说明为什么拒答

    retrieved_docs: list[RetrievedDocDict]  # retrieval_agent 写入

    answer: str  # answer_agent 写入(未经核查的原始回答)

    cited_articles: list[str]  # verification_agent 从 answer 里提取出的法条引用
    unverified_citations: list[str]  # 在 retrieved_docs 里找不到依据的引用
    verification_passed: bool  # verification_agent 写入
    final_answer: str  # 最终展示给用户的回答(可能在 answer 基础上附加核查提示)
