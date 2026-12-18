"""基于 llama_index 的检索实现（学习用平行版本）

复刻 rag.py 的手写链路，并逐环节对应框架组件：
  手写 ingest.py   →  SimpleDirectoryReader + IngestionPipeline(自定义清洗 + SentenceSplitter)
  手写 vector_search →  ChromaVectorStore + VectorStoreIndex.as_retriever()
  手写 bm25_search  →  BM25Retriever（bm25s 内核，同 rank_bm25）
  手写 rrf()        →  QueryFusionRetriever(mode="reciprocal_rerank")
  手写 rerank()     →  SentenceTransformerRerank（复用本地 bge-reranker-v2-m3）

对外暴露与 rag.py 兼容的 search_pipeline / collection，返回格式一致：
  {"id", "text", "source", "page", "dist"}（纯 BM25 命中没有 dist，与手写版行为相同）
"""
import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import re
from collections import Counter
from pathlib import Path

import chromadb
import jieba
from sentence_transformers import SentenceTransformer

from llama_index.core import (
    SimpleDirectoryReader, VectorStoreIndex, StorageContext, Settings,
)
from llama_index.core.embeddings import BaseEmbedding
from llama_index.core.ingestion import IngestionPipeline
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.retrievers import QueryFusionRetriever
from llama_index.core.postprocessor import SentenceTransformerRerank
from llama_index.core.schema import TextNode, TransformComponent
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.retrievers.bm25 import BM25Retriever

BASE = Path(__file__).resolve().parent
EMB_PATH = r"E:\xuexi\llm-learn\embeddinggemma-2"
RERANK_PATH = r"E:\xuexi\llm-learn\bge-reranker-v2-m3"
DATA_DIR = BASE / "data"
DB_PATH = BASE / "chroma_db"
COLLECTION_NAME = "kb_lidx"   # 新 collection，不碰 kb_v2

# ---------- 1. 把 sentence-transformers 包成框架的 Embedding ----------
# 目的：让入库和查询继续走 encode_document / encode_query（与 rag.py 完全同一套向量）
class STEmbedding(BaseEmbedding):
    def __init__(self, st_model, **kwargs):
        super().__init__(**kwargs)
        self._st = st_model

    @classmethod
    def class_name(cls):
        return "STEmbedding"

    def _get_query_embedding(self, query):
        return self._st.encode_query(query).tolist()

    def _aget_query_embedding(self, query):
        return self._get_query_embedding(query)

    def _get_text_embedding(self, text):
        return self._st.encode_document(text).tolist()


emb_model = SentenceTransformer(EMB_PATH)
st_embed = STEmbedding(emb_model, model_name="embeddinggemma")

# 框架默认会尝试连 OpenAI（用于查询改写等），本链路不需要 LLM，显式关闭
Settings.llm = None
Settings.embed_model = st_embed

# ---------- 2. 自定义清洗组件：去页眉页脚（逻辑移植自 ingest.py） ----------
# 这是框架的扩展点：IngestionPipeline 的 transformations 列表里可以插任意自定义转换
def _lines(text):
    return [ln.strip() for ln in text.splitlines() if ln.strip()]

class HeaderFooterCleaner(TransformComponent):
    """删除在多数页面开头/结尾 edge 行内重复出现的行（页眉、页脚、页码）。
    前提：PDFReader 已按页切好，每个 Document 的 metadata 里有 file_name 可分组。"""

    def __call__(self, nodes, **kwargs):
        edge = 3
        groups = {}
        for n in nodes:
            groups.setdefault(n.metadata.get("file_name", ""), []).append(n)

        for ns in groups.values():
            if len(ns) < 3:      # 页数太少无法统计重复，跳过
                continue
            counter = Counter()
            for n in ns:
                lines = _lines(n.get_content())
                for ln in set(lines[:edge] + lines[-edge:]):
                    counter[ln] += 1
            junk = {ln for ln, c in counter.items()
                    if c >= max(2, int(len(ns) * 0.8 + 0.5))}

            for n in ns:
                lines = _lines(n.get_content())
                kept = [ln for i, ln in enumerate(lines)
                        if not (ln in junk and (i < edge or i >= len(lines) - edge))]
                n.set_content("\n".join(kept))
        return nodes

# ---------- 3. Chroma collection ----------
client = chromadb.PersistentClient(path=str(DB_PATH))
collection = client.get_or_create_collection(
    name=COLLECTION_NAME,
    embedding_function=None,
    metadata={"hnsw:space": "cosine"},
)

def build_index():
    """从 PDF 全流程重建索引：读取 → 清洗 → 分块 → 向量化入库。
    重复运行会先清空本 collection 再重建。"""
    if collection.count() > 0:     # 清空本 collection，重建幂等
        collection.delete(ids=collection.get()["ids"])
    docs = SimpleDirectoryReader(str(DATA_DIR)).load_data()   # 每页一个 Document

    pipeline = IngestionPipeline(transformations=[
        HeaderFooterCleaner(),
        SentenceSplitter(chunk_size=300, chunk_overlap=50),
    ])
    nodes = pipeline.run(documents=docs, show_progress=True)

    vector_store = ChromaVectorStore(chroma_collection=collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    index = VectorStoreIndex(
        nodes=nodes, storage_context=storage_context,
        embed_model=st_embed, show_progress=True,
    )
    print(f"✅ 入库完成：{collection.count()} 个块")
    return index

# ---------- 4. 检索链路（懒加载：索引建好之前不初始化） ----------
_fusion = None
_vector_retriever = None
_reranker = None
_orig = {}          # node_id → 原始干净节点（输出用）

def _tokenize_for_bm25(text):
    return " ".join(w for w in jieba.lcut(text.lower()) if re.match(r"\w", w))

def _ensure_retrievers():
    """第一次检索时初始化。BM25 中文分词问题：bm25s 只支持正则/词干化，
    中文整句会变成一个词。解法：把文本按 jieba 分词后用空格拼接，做成
    "替身节点"只喂给 BM25 索引；命中后按 node_id 找回原始节点，输出不受影响。"""
    global _fusion, _reranker, _orig, _vector_retriever
    if _fusion is not None:
        return

    data = collection.get()
    _orig = {i: TextNode(id_=i, text=d, metadata=m)
             for i, d, m in zip(data["ids"], data["documents"], data["metadatas"])}

    bm25_nodes = [
        TextNode(id_=n.id_, text=_tokenize_for_bm25(n.get_content()), metadata=n.metadata)
        for n in _orig.values()
    ]
    bm25_retriever = BM25Retriever(nodes=bm25_nodes, similarity_top_k=20, skip_stemming=True)

    index = VectorStoreIndex.from_vector_store(
        ChromaVectorStore(chroma_collection=collection), embed_model=st_embed)
    _vector_retriever = index.as_retriever(similarity_top_k=20)

    # RRF 融合：num_queries=1 表示不做查询改写（无 LLM 参与），纯粹融合两路结果
    _fusion = QueryFusionRetriever(
        [_vector_retriever, bm25_retriever],
        num_queries=1,
        mode="reciprocal_rerank",       # 等价于手写 rrf()
        similarity_top_k=10,
        use_async=False,
    )

def _get_reranker():
    """懒加载重排器，逻辑同 rag.py"""
    global _reranker
    if _reranker is None:
        _reranker = SentenceTransformerRerank(model=RERANK_PATH, top_n=3, device="cpu")
    return _reranker

def search_pipeline(query, k=3, recall_k=10):
    """完整流程：双路召回 → RRF 融合 → 重排取前 k 条。接口与 rag.py 一致。"""
    if collection.count() == 0:
        raise RuntimeError("kb_lidx 索引为空，请先运行: python rag_lidx.py 建索引")
    _ensure_retrievers()

    # 单独跑一次向量检索，建立 id→余弦距离 映射，用来给结果补 dist 字段
    # （RRF 融合后只剩融合分数，原始相似度信息会丢失——这是框架版和手写版的差异点）
    dist_map = {n.node_id: 1.0 - n.score for n in _vector_retriever.retrieve(query)}

    fused = _fusion.retrieve(query)[:recall_k]
    reranked = _get_reranker().postprocess_nodes(fused, query_str=query)[:k]

    out = []
    for n in reranked:
        orig = _orig.get(n.node_id)          # 换回未分词的干净原文
        md = orig.metadata if orig else n.metadata
        item = {
            "id": n.node_id,
            "text": orig.get_content() if orig else n.get_content(),
            "source": md.get("file_name", ""),
            "page": int(md.get("page_label", 1)),
        }
        if n.node_id in dist_map:            # 纯 BM25 命中不给 dist，和手写版一致
            item["dist"] = dist_map[n.node_id]
        out.append(item)
    return out

if __name__ == "__main__":
    build_index()
