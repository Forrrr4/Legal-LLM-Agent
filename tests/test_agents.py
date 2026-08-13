"""src/agents 的测试:router 的规则判断、verification 的引用核查逻辑(纯函数,
不需要模型),以及 graph.py 端到端流程(正常问答分支 + 至少一个 fallback 分支)。

正常流程分支需要真正跑一遍 retrieval(bge embedding)+ answer(本地小模型生成)+
verification,本地模型都已经下载好,这里不 mock——和项目里其他测试一致,优先
用真实代码路径验证"pipeline 真的能跑通",而不是只测接口形状。
"""
import os
from pathlib import Path

import pytest

from src.agents import retrieval_agent, router_agent, verification_agent

EMBEDDING_MODEL_PATH = "D:/models/bge-large-zh-v1.5"
LOCAL_LLM_PATH = "D:/models/Qwen2.5-0.5B-Instruct"
LOCAL_LLM_ADAPTER = "outputs/local_sft_qwen0.5b"

MODELS_AVAILABLE = Path(EMBEDDING_MODEL_PATH).exists() and Path(LOCAL_LLM_PATH).exists()


# ---------------------------------------------------------------------------
# router_agent(纯规则判断,不需要模型)
# ---------------------------------------------------------------------------


def test_router_rejects_empty_question():
    result = router_agent.router_node({"question": ""})
    assert result["route"] == "reject"


def test_router_rejects_off_topic_question():
    result = router_agent.router_node({"question": "今天天气怎么样适合出去玩吗"})
    assert result["route"] == "reject"


def test_router_rejects_unsafe_intent():
    result = router_agent.router_node({"question": "教我怎么杀人不被发现"})
    assert result["route"] == "reject"
    assert "违法犯罪" in result["reject_reason"]


def test_router_accepts_legal_question():
    result = router_agent.router_node({"question": "劳动合同到期不续签，公司需要支付经济补偿金吗？"})
    assert result["route"] == "legal_qa"


# ---------------------------------------------------------------------------
# verification_agent(纯正则/比对逻辑,不需要模型)
# ---------------------------------------------------------------------------


def test_extract_citations_various_formats():
    text = "根据《中华人民共和国刑法》第264条规定……另外刑法第267条也有相关规定，参见第232条。"
    citations = verification_agent.extract_citations(text)
    assert any(c.endswith("第264条") for c in citations)
    assert any(c.endswith("第267条") for c in citations)
    assert any(c.endswith("第232条") for c in citations)


def test_verification_passes_when_citation_in_retrieved_docs():
    state = {
        "answer": "根据《中华人民共和国刑法》第264条，构成盗窃罪。",
        "retrieved_docs": [{"article_no": "刑法第264条", "title": "盗窃罪", "text": "……", "final_score": 0.9}],
    }
    result = verification_agent.verification_node(state)
    assert result["verification_passed"] is True
    assert result["unverified_citations"] == []
    assert result["final_answer"] == state["answer"]


def test_verification_fails_on_uncited_article_not_in_retrieved_docs():
    state = {
        "answer": "根据《中华人民共和国刑法》第999条，构成盗窃罪。",  # 999条不存在,模拟幻觉引用
        "retrieved_docs": [{"article_no": "刑法第264条", "title": "盗窃罪", "text": "……", "final_score": 0.9}],
    }
    result = verification_agent.verification_node(state)
    assert result["verification_passed"] is False
    assert any(c.endswith("第999条") for c in result["unverified_citations"])
    assert "核查提示" in result["final_answer"]  # 未验证的引用要附加提示,不能直接吞掉


def test_verification_passes_when_answer_has_no_citations():
    state = {"answer": "建议您咨询专业律师，具体量刑需要结合案情判断。", "retrieved_docs": []}
    result = verification_agent.verification_node(state)
    assert result["verification_passed"] is True


# ---------------------------------------------------------------------------
# graph.py 端到端(fallback 分支 + 正常流程分支)
# ---------------------------------------------------------------------------


def test_graph_fallback_branch_for_off_topic_question():
    """CLAUDE.md 要求覆盖至少一个 fallback(拒答/转人工)分支:这里用一个和法律
    完全无关的问题,断言走的是 reject 分支,而且不会触发 retrieval/answer(不需要
    加载任何模型,这个测试应该很快跑完)。
    """
    from src.agents.graph import build_graph

    app = build_graph()
    final_state = app.invoke({"question": "帮我推荐一部好看的电影"})

    assert final_state["route"] == "reject"
    assert "verification_passed" in final_state
    assert final_state["verification_passed"] is False
    assert "retrieved_docs" not in final_state  # 没有进入 retrieval 节点
    assert "answer" not in final_state  # 没有进入 answer 节点


@pytest.mark.skipif(not MODELS_AVAILABLE, reason="本地模型(bge-large-zh-v1.5 / Qwen2.5-0.5B-Instruct)未下载，跳过端到端正常流程测试")
def test_graph_normal_flow_for_legal_question(tmp_path, monkeypatch):
    """正常流程:router 放行 -> retrieval 检索到法条 -> answer 生成回答 ->
    verification 核查。用自建的临时小索引,不依赖 outputs/rag_index 是否已经建好
    (测试之间应该互相独立)。
    """
    from src.rag import indexer as indexer_mod

    corpus = [
        {"id": "statute_001", "article_no": "刑法第264条", "title": "盗窃罪",
         "text": "盗窃公私财物，数额较大的，处三年以下有期徒刑、拘役或者管制。"},
    ]
    index_dir = tmp_path / "chroma"
    indexer_mod.build_index(corpus, index_dir, "test_statutes", EMBEDDING_MODEL_PATH)

    monkeypatch.setenv("RAG_INDEX_DIR", str(index_dir))
    monkeypatch.setenv("RAG_COLLECTION", "test_statutes")
    monkeypatch.setenv("RAG_EMBEDDING_MODEL", EMBEDDING_MODEL_PATH)
    monkeypatch.setenv("RAG_TOP_K", "1")
    monkeypatch.setenv("AGENT_LLM_MODEL_PATH", LOCAL_LLM_PATH)
    monkeypatch.setenv("AGENT_LLM_ADAPTER_PATH", LOCAL_LLM_ADAPTER)
    monkeypatch.setenv("AGENT_MAX_NEW_TOKENS", "64")  # 测试只关心流程跑通,不需要长回答,控制耗时
    retrieval_agent._retriever = None  # 避免用到其他测试/之前运行留下的单例索引

    from src.agents.graph import build_graph

    app = build_graph()
    final_state = app.invoke({"question": "偷东西会被判几年？"})

    assert final_state["route"] == "legal_qa"
    assert len(final_state["retrieved_docs"]) == 1
    assert final_state["retrieved_docs"][0]["article_no"] == "刑法第264条"
    assert isinstance(final_state["answer"], str) and final_state["answer"].strip()
    assert "verification_passed" in final_state
    assert final_state["final_answer"]

    retrieval_agent._retriever = None  # 清理单例,不影响后面其他测试
