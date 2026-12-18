import chromadb
from pathlib import Path
from sentence_transformers import SentenceTransformer

import re
import jieba
from rank_bm25 import BM25Okapi

from sentence_transformers import CrossEncoder

BASE = Path(__file__).resolve().parent
EMB_PATH = r"E:\xuexi\llm-learn\embeddinggemma-2"
RERANK_PATH = r"E:\xuexi\llm-learn\bge-reranker-v2-m3"
DATA_DIR = BASE / "data"
DB_PATH = BASE / "chroma_db"
COLLECTION_NAME = "kb_lidx"

_reranker = None

emb_model = SentenceTransformer(EMB_PATH)
client = chromadb.PersistentClient(path=str(DB_PATH))
collection = client.get_or_create_collection(
    name="kb_v2",
    embedding_function=None,
    metadata={"hnsw:space": "cosine"}
)

def vector_search(query, k=10):
    """向量检索。返回统一格式的字典列表，后面所有检索函数都用这个格式。"""
    q = emb_model.encode_query(query).tolist()
    res = collection.query(query_embeddings=[q], n_results=k)
    return [
        {"id": i, "text": d, "source": m["source"], "page": m["page"], "dist": dist}
        for i, d, m, dist in zip(
            res["ids"][0], res["documents"][0],
            res["metadatas"][0], res["distances"][0])
    ]

def tokenize(text):
    # 分词，并丢掉纯标点
    return [w for w in jieba.lcut(text.lower()) if re.match(r"\w", w)]

_bm25 = None
_corpus = None

def _build_bm25():
    """从 Chroma 读出全部块，建 BM25 索引（懒加载：第一次用到才建）"""
    global _bm25, _corpus
    _corpus = collection.get()          # 包含 ids / documents / metadatas
    _bm25 = BM25Okapi([tokenize(d) for d in _corpus["documents"]])

def bm25_search(query, k=10):
    if _bm25 is None:
        _build_bm25()
    scores = _bm25.get_scores(tokenize(query))
    top = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
    return [
        {"id": _corpus["ids"][i],
         "text": _corpus["documents"][i],
         "source": _corpus["metadatas"][i]["source"],
         "page": _corpus["metadatas"][i]["page"],
         "bm25": float(scores[i])}
        for i in top if scores[i] > 0       # 一个词都没匹配上的不要
    ]

def rrf(result_lists, k=60, top_n=10):
    """倒数排名融合：只看名次，不看分数"""
    scores, items = {}, {}
    for results in result_lists:
        for rank, r in enumerate(results, 1):
            scores[r["id"]] = scores.get(r["id"], 0) + 1 / (k + rank)
            items[r["id"]] = {**items.get(r["id"], {}), **r}   # 合并字段：向量路的 dist/page 保留，bm25 分数附加
    ranked = sorted(scores, key=scores.get, reverse=True)[:top_n]
    return [items[i] for i in ranked]

def hybrid_search(query, k=10):
    return rrf([vector_search(query, 20), bm25_search(query, 20)], top_n=k)

def rerank(query, candidates, top_n=3):
    if not candidates:
        return []
    global _reranker
    if _reranker is None:
        _reranker = CrossEncoder(RERANK_PATH, max_length=512)
    scores = _reranker.predict([(query, c["text"]) for c in candidates])
    for c, s in zip(candidates, scores):
        c["rerank"] = float(s)
    return sorted(candidates, key=lambda c: c["rerank"], reverse=True)[:top_n]

def search_pipeline(query, k=3, recall_k=10):
    """完整流程：混合召回 recall_k 条 → 重排 → 取前 k 条"""
    return rerank(query, hybrid_search(query, recall_k), top_n=k)