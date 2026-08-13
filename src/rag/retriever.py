"""检索 + rerank:给一个法律问题,从 indexer.py 建好的 chromadb 索引里找相关法条。

两阶段:
1. 向量检索:BGE embedding 编码 query(按 BGE 的官方建议,查询侧加检索指令前缀,
   文档侧不加,这样查询和文档的向量分布更匹配),取 chromadb 里余弦相似度最高的
   top_k * rerank_pool_multiplier 条候选。
2. rerank:候选数量小(法条库本身只有几十条量级),不值得为此再装一个专门的
   cross-encoder rerank 模型(会员外增加一次不小的模型下载/显存开销)。这里用
   一个轻量级的混合重排:向量相似度(权重 0.7) + jieba 分词后的关键词重合度
   (权重 0.3,类似简化版 BM25 思路),取重排后 top_k 条返回。这样即使 embedding
   检索把某条关键词完全匹配的法条排到比较靠后的位置,rerank 也有机会把它捞回来。

用法(命令行调试):
    python src/rag/retriever.py --query "偷东西会判几年" --top-k 3
"""
from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger("rag.retriever")

DEFAULT_EMBEDDING_MODEL = "BAAI/bge-large-zh-v1.5"
# BGE 系列官方建议的中文检索查询前缀,能明显提升检索质量(文档侧不需要加)。
BGE_QUERY_INSTRUCTION = "为这个句子生成表示以用于检索相关文章："


@dataclass
class RetrievedDoc:
    id: str
    article_no: str
    title: str
    text: str
    vector_score: float
    keyword_score: float
    final_score: float = field(default=0.0)


def _keyword_overlap_score(query: str, doc_text: str) -> float:
    import jieba

    q_tokens = set(jieba.cut(query)) - {"", " ", "，", "。", "？", "！", "的", "了", "吗"}
    d_tokens = set(jieba.cut(doc_text)) - {"", " ", "，", "。", "？", "！", "的", "了", "吗"}
    if not q_tokens or not d_tokens:
        return 0.0
    return len(q_tokens & d_tokens) / len(q_tokens)


class LegalRetriever:
    def __init__(
        self,
        index_dir: Path,
        collection_name: str = "legal_statutes",
        embedding_model_name: str = DEFAULT_EMBEDDING_MODEL,
        rerank_pool_multiplier: int = 4,
        vector_weight: float = 0.7,
        keyword_weight: float = 0.3,
    ):
        import chromadb
        from sentence_transformers import SentenceTransformer

        self.embedder = SentenceTransformer(embedding_model_name)
        client = chromadb.PersistentClient(path=str(index_dir))
        self.collection = client.get_collection(collection_name)
        self.rerank_pool_multiplier = rerank_pool_multiplier
        self.vector_weight = vector_weight
        self.keyword_weight = keyword_weight

    def retrieve(self, query: str, top_k: int = 3) -> list[RetrievedDoc]:
        query_vec = self.embedder.encode(
            BGE_QUERY_INSTRUCTION + query, normalize_embeddings=True
        ).tolist()
        pool_size = min(top_k * self.rerank_pool_multiplier, self.collection.count())
        if pool_size == 0:
            return []
        result = self.collection.query(query_embeddings=[query_vec], n_results=pool_size)

        candidates = []
        # chromadb 返回的是"距离"(cosine distance = 1 - cosine similarity),转换成相似度分数。
        for doc_id, doc_text, meta, distance in zip(
            result["ids"][0], result["documents"][0], result["metadatas"][0], result["distances"][0]
        ):
            vector_score = 1 - distance
            keyword_score = _keyword_overlap_score(query, meta["title"] + doc_text)
            candidates.append(
                RetrievedDoc(
                    id=doc_id,
                    article_no=meta["article_no"],
                    title=meta["title"],
                    text=doc_text,
                    vector_score=vector_score,
                    keyword_score=keyword_score,
                )
            )

        for c in candidates:
            c.final_score = self.vector_weight * c.vector_score + self.keyword_weight * c.keyword_score
        candidates.sort(key=lambda c: c.final_score, reverse=True)
        return candidates[:top_k]


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="法条检索 + rerank 命令行调试工具")
    parser.add_argument("--query", required=True)
    parser.add_argument("--index-dir", type=Path, default=Path("outputs/rag_index/chroma"))
    parser.add_argument("--collection", default="legal_statutes")
    parser.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    retriever = LegalRetriever(args.index_dir, args.collection, args.embedding_model)
    docs = retriever.retrieve(args.query, args.top_k)
    for d in docs:
        print(f"[{d.final_score:.3f}] {d.article_no} {d.title}: {d.text}")
        print(f"    (vector={d.vector_score:.3f} keyword={d.keyword_score:.3f})")


if __name__ == "__main__":
    main()
