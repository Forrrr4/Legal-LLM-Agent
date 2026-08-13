"""Retrieval Agent:调用 src/rag/retriever.py 的检索+rerank,把相关法条塞进 state。

模型/索引加载放在模块级单例(_get_retriever),避免 LangGraph 每次跑一个新问题
都重新加载一遍 embedding 模型和索引,demo/测试里连续问多个问题时会明显更快。
"""
from __future__ import annotations

import logging
import os
from pathlib import Path

from src.agents.state import AgentState

logger = logging.getLogger("agents.retrieval")

_retriever = None


def _get_retriever():
    global _retriever
    if _retriever is None:
        from src.rag.retriever import LegalRetriever

        index_dir = Path(os.environ.get("RAG_INDEX_DIR", "outputs/rag_index/chroma"))
        collection = os.environ.get("RAG_COLLECTION", "legal_statutes")
        embedding_model = os.environ.get("RAG_EMBEDDING_MODEL", "BAAI/bge-large-zh-v1.5")
        logger.info("初始化检索器: index_dir=%s collection=%s", index_dir, collection)
        _retriever = LegalRetriever(index_dir, collection, embedding_model)
    return _retriever


def retrieval_node(state: AgentState) -> dict:
    top_k = int(os.environ.get("RAG_TOP_K", "3"))
    docs = _get_retriever().retrieve(state["question"], top_k=top_k)
    retrieved = [
        {"article_no": d.article_no, "title": d.title, "text": d.text, "final_score": round(d.final_score, 4)}
        for d in docs
    ]
    logger.info("[retrieval] 检索到 %d 条相关法条: %s", len(retrieved), [d["article_no"] for d in retrieved])
    return {"retrieved_docs": retrieved}
