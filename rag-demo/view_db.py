"""查看 chroma_db 内容的小工具

用法:
    python view_db.py                  # 概览: 集合、条数、按来源统计、前 3 条示例
    python view_db.py 年假             # 按内容搜索(包含"年假"的块)
    python view_db.py --page 2         # 看第 2 页的所有块
    python view_db.py --source 薪酬    # 看文件名含"薪酬"的所有块
"""
import sys
import chromadb

DB = r"E:\xuexi\llm-learn\rag-demo\chroma_db"
COLLECTION = "kb_v2"

client = chromadb.PersistentClient(path=DB)
col = client.get_collection(COLLECTION)


def show(res):
    for i, d, m in zip(res["ids"], res["documents"], res["metadatas"]):
        print(f"[{i}] 第{m['page']}页 chunk{m['chunk']}")
        print(f"    {d[:80]}{'...' if len(d) > 80 else ''}")
    if not res["ids"]:
        print("(没有匹配的记录)")


if len(sys.argv) > 1 and sys.argv[1] == "--page":
    show(col.get(where={"page": int(sys.argv[2])}, include=["documents", "metadatas"]))
elif len(sys.argv) > 1 and sys.argv[1] == "--source":
    all_data = col.get(include=["metadatas", "documents"])
    hits = {"ids": [], "documents": [], "metadatas": []}
    for i, d, m in zip(all_data["ids"], all_data["documents"], all_data["metadatas"]):
        if sys.argv[2] in m["source"]:
            hits["ids"].append(i); hits["documents"].append(d); hits["metadatas"].append(m)
    show(hits)
elif len(sys.argv) > 1:
    show(col.get(where_document={"$contains": sys.argv[1]}, include=["documents", "metadatas"]))
else:
    print(f"集合 {COLLECTION}: 共 {col.count()} 条\n")
    print("=== 按来源统计 ===")
    from collections import Counter
    data = col.get(include=["metadatas"])
    for src, n in Counter(m["source"] for m in data["metadatas"]).items():
        print(f"  {n:3d}  {src}")
    print("\n=== 前 3 条示例 ===")
    show(col.peek(3))
