import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import chromadb
from sentence_transformers import SentenceTransformer

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, TextStreamer


LLM_PATH = r"E:\xuexi\llm-learn\Qwen3-0.6B"
EMB_PATH = r"E:\xuexi\llm-learn\embeddinggemma-2"
TOP_K = 3
MAX_DISTANCE = 0.6  # 0-1 之间，值越小越相似
MAX_HISTORY_TURNS = 3 # 只保留最近几轮对话

SYSTEM_PROMPT = (
    "你是知识库问答助手。仅根据下面提供的知识库内容回答，"
    "知识库里没有的信息就回答不知道。回答保持简短。"
)

# ---------- 加载模型 ----------
llm_tokenizer = AutoTokenizer.from_pretrained(LLM_PATH)
llm = AutoModelForCausalLM.from_pretrained(LLM_PATH, dtype=torch.float32).eval()
model = SentenceTransformer(EMB_PATH)

# ---------- 向量库 ----------
# client = chromadb.Client()
client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_or_create_collection(
    name="chat_kb",
    embedding_function=None,
    metadata={"hnsw:space": "cosine"}, # 余弦距离
)

# 知识库（你可以替换成任何内容）
docs = [
    "embeddinggemma-2 谷歌开源的文本嵌入模型，用于把文本转成向量。",
    "chromadb 是一个轻量级的向量数据库，适合本地 RAG 应用。",
    "Python 3.11 是目前 AI 生态最稳定的版本。",
    "RAG 是检索增强生成，先检索相关知识，再让大模型生成回答。",
]

ids = [f"doc_{i}" for i in range(len(docs))]

collection.upsert(
    documents=docs,
    embeddings=model.encode(docs).tolist(),
    ids=ids
)

# ---------- 函数拆分 ----------
def retrieve(query):
    q_emb = model.encode_query(query).tolist()
    res = collection.query(query_embeddings=[q_emb], n_results=TOP_K)
    pairs = list(zip(res["documents"][0], res["distances"][0]))
    return [(d, dist) for d, dist in pairs if dist <= MAX_DISTANCE], pairs

def generate(messages):
    text = llm_tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    inputs = llm_tokenizer([text], return_tensors="pt")
    streamer = TextStreamer(llm_tokenizer, skip_prompt=True, skip_special_tokens=True)
    with torch.inference_mode():
        out = llm.generate(**inputs, max_new_tokens=200, do_sample=False,
                           repetition_penalty=1.1, streamer=streamer)
    return llm_tokenizer.decode(out[0][inputs["input_ids"].shape[1]:],
                                skip_special_tokens=True)

# ---------- 聊天循环 ----------
history = []   # 只存 (问题, 回答)，不存检索内容，避免 prompt 越来越长
print("🤖 聊天demo启动！输入 'quit' 退出")
while True:
    query = input("\n用户：").strip()
    if query.lower() == "quit":
        break
    if not query:
        continue

    hits, all_pairs = retrieve(query)
    print("[调试] 检索结果(距离越小越相似):")
    for d, dist in all_pairs:
        print(f"   {dist:.3f}  {d[:30]}...")

    # if not hits:
    #     print("🤖 回答: 知识库中没有相关信息，我不知道。")
    #     continue

    context = "\n".join(f"- {d}" for d, _ in hits)
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for q, a in history[-MAX_HISTORY_TURNS:]:
        messages += [{"role": "user", "content": q},
                     {"role": "assistant", "content": a}]
    messages.append({"role": "user",
                     "content": f"【知识库内容】\n{context}\n\n问题：{query}"})

    print("🤖 回答: ", end="")
    answer = generate(messages)
    history.append((query, answer))