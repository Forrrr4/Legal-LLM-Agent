"""src/rag 的测试:indexer.py 的语料加载、retriever.py 的关键词打分与
"建索引 -> 检索 -> rerank"端到端流程(用真实的 bge-large-zh-v1.5,已经在本地
下载好,不 mock,和 Phase 1/2 训练脚本的测试哲学一致——优先跑真实代码路径)。
"""
import json

import pytest

from src.rag import indexer as indexer_mod
from src.rag.retriever import LegalRetriever, _keyword_overlap_score

EMBEDDING_MODEL_PATH = "D:/models/bge-large-zh-v1.5"


def test_load_corpus(tmp_path):
    corpus_file = tmp_path / "corpus.jsonl"
    records = [
        {"id": "statute_001", "article_no": "刑法第264条", "title": "盗窃罪", "text": "盗窃公私财物数额较大的……"},
        {"id": "statute_002", "article_no": "刑法第232条", "title": "故意杀人罪", "text": "故意杀人的……"},
    ]
    with open(corpus_file, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    loaded = indexer_mod.load_corpus(corpus_file)
    assert len(loaded) == 2
    assert loaded[0]["article_no"] == "刑法第264条"


def test_keyword_overlap_score_basic():
    score_related = _keyword_overlap_score("偷东西怎么判刑", "盗窃公私财物数额较大的判刑标准")
    score_unrelated = _keyword_overlap_score("偷东西怎么判刑", "婚姻登记机关办理离婚手续")
    assert score_related > score_unrelated


def test_keyword_overlap_score_empty_inputs():
    assert _keyword_overlap_score("", "任意文本") == 0.0
    assert _keyword_overlap_score("任意文本", "") == 0.0


@pytest.mark.skipif(
    not __import__("pathlib").Path(EMBEDDING_MODEL_PATH).exists(),
    reason="本地 bge-large-zh-v1.5 模型未下载,跳过需要真实 embedding 的端到端测试",
)
def test_indexer_and_retriever_end_to_end(tmp_path):
    corpus = [
        {"id": "statute_001", "article_no": "刑法第264条", "title": "盗窃罪",
         "text": "盗窃公私财物，数额较大的，处三年以下有期徒刑、拘役或者管制。"},
        {"id": "statute_002", "article_no": "刑法第232条", "title": "故意杀人罪",
         "text": "故意杀人的，处死刑、无期徒刑或者十年以上有期徒刑。"},
        {"id": "statute_003", "article_no": "民法典第1076条", "title": "协议离婚",
         "text": "夫妻双方自愿离婚的，应当签订书面离婚协议，并到婚姻登记机关申请离婚登记。"},
    ]
    index_dir = tmp_path / "chroma"
    indexer_mod.build_index(corpus, index_dir, "test_statutes", EMBEDDING_MODEL_PATH)

    retriever = LegalRetriever(index_dir, "test_statutes", EMBEDDING_MODEL_PATH)
    results = retriever.retrieve("偷东西会怎么判刑", top_k=1)

    assert len(results) == 1
    assert results[0].article_no == "刑法第264条"  # 语义最相关的应该是盗窃罪条文,不是杀人或离婚
