# test_lora_compare.py — 冒烟测试：同一批问题对比基座 vs LoRA 微调后的回答
# 用法: python test_lora_compare.py [每个 kind 抽几条，默认 1]
import json, sys
from collections import defaultdict

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

BASE = r"E:\xuexi\llm-learn\Qwen3-0.6B"
ADAPTER = "lora_out"
VAL = "lora_data/val.jsonl"
N_PER_KIND = int(sys.argv[1]) if len(sys.argv) > 1 else 1
MAX_NEW = 100

tok = AutoTokenizer.from_pretrained(BASE)
model = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.float32)
model.eval()

rows = [json.loads(l) for l in open(VAL, encoding="utf-8")]
raw = [json.loads(l) for l in open("lora_data/raw.jsonl", encoding="utf-8")]
kind_of = {json.dumps(r["messages"], ensure_ascii=False): r["kind"] for r in raw}
by_kind = defaultdict(list)
for r in rows:
    k = kind_of.get(json.dumps(r["messages"], ensure_ascii=False), "?")
    by_kind[k].append(r)
picks = [r for k in ["grounded", "general", "unknown", "chitchat"] for r in by_kind[k][:N_PER_KIND]]
print(f"抽取 {len(picks)} 条测试（每类 {N_PER_KIND} 条）\n")


def gen(messages):
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    ids = tok(prompt, return_tensors="pt", add_special_tokens=False)
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=MAX_NEW, do_sample=False,
                             repetition_penalty=1.1, pad_token_id=tok.pad_token_id)
    text = tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
    return text.strip()


for r in picks:
    q = r["messages"][-2]["content"].split("问题：")[-1].strip()
    msgs = r["messages"][:-1]
    print("=" * 60)
    print("Q:", q[:80])
    print("【基座】", gen(msgs)[:150])
    model = PeftModel.from_pretrained(model, ADAPTER)   # 挂 adapter（同一基座，省内存）
    print("【微调】", gen(msgs)[:150])
    model = model.unload()                              # 摘掉 adapter 还原基座
print("=" * 60)
