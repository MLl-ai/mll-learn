import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

from pathlib import Path

from peft import PeftModel
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, TextStreamer

# from rag import collection, emb_model, vector_search, search_pipeline  # 手写版检索
from rag_lidx import collection, search_pipeline                         # llama_index 版检索


LLM_PATH = r"E:\xuexi\llm-learn\Qwen3-0.6B"
ADAPTER_PATH = str(Path(__file__).resolve().parent / "lora_out")
MAX_DISTANCE = 0.6  # 0-1 之间，值越小越相似；纯 BM25 命中没有 dist，直接放行
MAX_HISTORY_TURNS = 3 # 只保留最近几轮对话

SYSTEM_PROMPT = (
    "你是公司制度问答助手。公司制度相关的问题根据【知识库内容】回答，不要编造。"
    "若条款分档（例如按工作年限分别规定天数），必须把每一档都列出来，不能只答其中一档。"
)

# ---------- 加载模型 ----------
# 向量模型 emb_model 由 rag.py 统一加载，这里直接复用，避免重复占内存
llm_tokenizer = AutoTokenizer.from_pretrained(LLM_PATH)
llm = AutoModelForCausalLM.from_pretrained(LLM_PATH, dtype=torch.float32).eval()
llm = PeftModel.from_pretrained(llm, ADAPTER_PATH)

# ---------- 函数拆分 ----------
def retrieve(query):
    """检索真实知识库（ingest.py 已入库），返回 (过滤后命中, 全部命中)"""
    # hits = vector_search(query, k=TOP_K)
    hits = search_pipeline(query)
    kept = [h for h in hits if h.get("dist", 0.0) <= MAX_DISTANCE]
    return kept, hits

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
print(f"🤖 制度知识库问答启动！当前知识库 {collection.count()} 个块，输入 'quit' 退出")
while True:
    query = input("\n用户：").strip()
    if query.lower() == "quit":
        break
    if not query:
        continue

    hits, all_pairs = retrieve(query)
    print("[调试] 检索结果(距离越小越相似):")
    for h in all_pairs:
        print(f"   {h.get('dist', float('nan')):.3f}  {h['source']} 第{h['page']}页  {h['text'][:30]}...")

    # if not hits:
    #     print("🤖 回答: 知识库中没有相关信息，我不知道。")
    #     continue

    context = "\n".join(
        f"【{h['source']} 第{h['page']}页】{h['text']}" for h in hits
    )
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for q, a in history[-MAX_HISTORY_TURNS:]:
        messages += [{"role": "user", "content": q},
                     {"role": "assistant", "content": a}]
    messages.append({"role": "user",
                     "content": f"【知识库内容】\n{context}\n\n问题：{query}"})

    print("🤖 回答: ", end="")
    answer = generate(messages).strip()
    if len(answer) < 4:   # 小模型偶尔只吐空行/标点，兜底给原文
        print("\n（未生成有效回答，以下为检索原文）")
        for h in hits:
            print(f"- 【{h['source']} 第{h['page']}页】{h['text']}")

    # 出处由代码拼接，不依赖模型输出，保证一定有、且格式统一
    sources = []
    for h in hits:
        tag = f"{h['source']} 第{h['page']}页"
        if tag not in sources:
            sources.append(tag)
    if sources:
        print("依据：" + "；".join(sources))

    history.append((query, answer))
