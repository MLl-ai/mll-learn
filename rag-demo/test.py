from rag import vector_search
for r in vector_search("RAG是什么", 3):
    print(round(r["dist"], 3), r["source"], r["text"][:60])