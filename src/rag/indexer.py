"""把法条语料(data/legal_corpus/*.jsonl)建成 chromadb 向量索引。

用 BAAI/bge-large-zh-v1.5 做中文 embedding(项目默认选型,见 CLAUDE.md 第三节)。
BGE 系列模型建议:文档(被检索的一侧)直接编码,查询(检索的一侧)前面加一句
指令前缀效果更好——加前缀这一步放在 retriever.py 里做,indexer.py 只管建库。

用法:
    python src/rag/indexer.py \\
        --corpus data/legal_corpus/criminal_law_articles.jsonl \\
        --index-dir outputs/rag_index/chroma \\
        --collection legal_statutes
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

logger = logging.getLogger("rag.indexer")

DEFAULT_EMBEDDING_MODEL = "BAAI/bge-large-zh-v1.5"


def load_corpus(path: Path) -> list[dict]:
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def build_index(
    corpus: list[dict],
    index_dir: Path,
    collection_name: str,
    embedding_model_name: str,
) -> None:
    import chromadb
    from sentence_transformers import SentenceTransformer

    logger.info("加载 embedding 模型: %s", embedding_model_name)
    embedder = SentenceTransformer(embedding_model_name)

    texts = [f"{r['title']}。{r['text']}" for r in corpus]  # 标题+条文一起编码,检索时标题里的罪名关键词也能命中
    logger.info("对 %d 条法条计算 embedding", len(texts))
    embeddings = embedder.encode(texts, normalize_embeddings=True, show_progress_bar=False).tolist()

    index_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(index_dir))
    # 重建索引:同名 collection 已存在就先删掉,避免重复跑 indexer.py 后旧条文残留。
    try:
        client.delete_collection(collection_name)
    except Exception:  # noqa: BLE001 - collection 不存在时 chromadb 会抛错,忽略即可
        pass
    # 显式指定 cosine 距离:chromadb 默认用 l2(平方欧氏距离),retriever.py 里
    # `1 - distance` 是按余弦距离换算相似度的写法,不显式指定的话会拿到 l2 距离,
    # 排序结果碰巧一致(单位向量下两者单调对应)但换算出来的"相似度"数值是错的
    # (可能是负数),这里显式声明避免语义不一致。
    collection = client.create_collection(
        collection_name,
        metadata={"embedding_model": embedding_model_name, "hnsw:space": "cosine"},
    )

    collection.add(
        ids=[r["id"] for r in corpus],
        embeddings=embeddings,
        documents=[r["text"] for r in corpus],
        metadatas=[{"article_no": r["article_no"], "title": r["title"]} for r in corpus],
    )
    logger.info("索引构建完成: %d 条文档写入 %s (collection=%s)", len(corpus), index_dir, collection_name)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="构建法条向量索引(chromadb)")
    parser.add_argument("--corpus", type=Path, default=Path("data/legal_corpus/criminal_law_articles.jsonl"))
    parser.add_argument("--index-dir", type=Path, default=Path("outputs/rag_index/chroma"))
    parser.add_argument("--collection", default="legal_statutes")
    parser.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    corpus = load_corpus(args.corpus)
    logger.info("读取语料: %s (%d 条)", args.corpus, len(corpus))
    build_index(corpus, args.index_dir, args.collection, args.embedding_model)


if __name__ == "__main__":
    main()
