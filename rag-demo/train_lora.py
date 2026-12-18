# train_lora.py — Qwen3-0.6B LoRA 微调（CPU 版）
# 数据：lora_data/train.jsonl（messages 格式），只对 assistant 答案部分计算损失。
# 产物：lora_out/ 下的 LoRA adapter，推理时挂到基座模型上使用。
import json
from pathlib import Path

import torch
from torch.utils.data import Dataset
from transformers import (AutoModelForCausalLM, AutoTokenizer, Trainer,
                          TrainingArguments)
from peft import LoraConfig, TaskType, get_peft_model

BASE = r"E:\xuexi\llm-learn\Qwen3-0.6B"
DATA = Path("lora_data") / "train.jsonl"
OUT = Path("lora_out")
MAX_LEN = 900
EPOCHS = 3
LR = 1e-4
BATCH = 1          # CPU 内存有限：小 batch + 梯度累积 + 梯度检查点
ACCUM = 4

tok = AutoTokenizer.from_pretrained(BASE)
model = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.float32)
model.config.use_cache = False

lora_cfg = LoraConfig(
    task_type=TaskType.CAUSAL_LM, r=8, lora_alpha=16, lora_dropout=0.05,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
)
model = get_peft_model(model, lora_cfg)
model.print_trainable_parameters()


class ChatDataset(Dataset):
    def __init__(self, path):
        self.rows = [json.loads(l)["messages"] for l in open(path, encoding="utf-8")]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        msgs = self.rows[i]
        # prompt 部分含 chat template 的固定头（含空思考块），全部 mask 掉
        prompt_text = tok.apply_chat_template(msgs[:-1], tokenize=False,
                                              add_generation_prompt=True)
        prompt_ids = tok(prompt_text, add_special_tokens=False)["input_ids"]
        answer_ids = tok(msgs[-1]["content"], add_special_tokens=False)["input_ids"]
        answer_ids = answer_ids + [tok.eos_token_id]          # <|im_end|>
        input_ids = (prompt_ids + answer_ids)[:MAX_LEN]
        labels = ([-100] * len(prompt_ids) + answer_ids)[:MAX_LEN]
        return {"input_ids": input_ids, "labels": labels,
                "attention_mask": [1] * len(input_ids)}


def collate(batch):
    pad = tok.pad_token_id
    maxlen = max(len(b["input_ids"]) for b in batch)
    out = {"input_ids": [], "labels": [], "attention_mask": []}
    for b in batch:
        n = maxlen - len(b["input_ids"])
        out["input_ids"].append(b["input_ids"] + [pad] * n)
        out["labels"].append(b["labels"] + [-100] * n)
        out["attention_mask"].append(b["attention_mask"] + [0] * n)
    return {k: torch.tensor(v) for k, v in out.items()}


args = TrainingArguments(
    output_dir=str(OUT),
    per_device_train_batch_size=BATCH,
    gradient_accumulation_steps=ACCUM,
    gradient_checkpointing=True,
    gradient_checkpointing_kwargs={"use_reentrant": False},
    num_train_epochs=EPOCHS,
    learning_rate=LR,
    lr_scheduler_type="cosine",
    warmup_steps=4,
    logging_steps=5,
    save_strategy="no",
    report_to=[],
    use_cpu=True,
    dataloader_num_workers=0,
)

trainer = Trainer(model=model, args=args,
                  train_dataset=ChatDataset(DATA), data_collator=collate)
trainer.train()

OUT.mkdir(exist_ok=True)
model.save_pretrained(OUT)
tok.save_pretrained(OUT)
print("LoRA adapter 已保存到", OUT.resolve())
