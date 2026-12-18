# api_server.py — 把 RAG + LoRA 问答封装成本机 API
# 启动: python api_server.py  (监听 127.0.0.1:8000)
# 接口:
#   自定义接口:
#     POST /chat         {"session_id","question"}      一次性返回 {"answer","sources"}
#     POST /chat/stream  {"session_id","question"}      SSE 逐 token 流式
#     POST /reset        {"session_id"}                 清空会话历史
#   OpenAI 兼容接口（给客户端软件接入用，base_url=http://<ip>:8000/v1，api_key 随便填）:
#     GET  /v1/models
#     POST /v1/chat/completions   （支持 stream=true/false）
import json
import time
import uuid
import threading
from pathlib import Path

import torch
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from peft import PeftModel
from pydantic import BaseModel
from transformers import (AutoModelForCausalLM, AutoTokenizer,
                          TextIteratorStreamer)

from prompt import SYSTEM_PROMPT
from rag import search_pipeline

LLM_PATH = r"E:\xuexi\llm-learn\Qwen3-0.6B"
ADAPTER_PATH = str(Path(__file__).resolve().parent / "lora_out")
MODEL_ID = "nicole-rag"     # 对外暴露的模型名，客户端列表里显示这个名字
API_KEY = None              # None = 不校验 key（随便填）；设为字符串则必须匹配
MAX_DISTANCE = 0.6     # 与 chat_demo 一致：距离超过它的命中不进上下文
MAX_HISTORY = 3
MAX_NEW_TOKENS = 200

app = FastAPI(title="妮可 RAG 问答 API")
tok = AutoTokenizer.from_pretrained(LLM_PATH)
llm = AutoModelForCausalLM.from_pretrained(LLM_PATH, dtype=torch.float32).eval()
llm = PeftModel.from_pretrained(llm, ADAPTER_PATH)

sessions = {}          # session_id -> [(q, a), ...]
gen_lock = threading.Lock()   # CPU 推理一次只能跑一个，排队


class ChatIn(BaseModel):
    session_id: str = "default"
    question: str


def retrieve(question):
    hits = search_pipeline(question, k=3)
    return [h for h in hits if h.get("dist", 0.0) <= MAX_DISTANCE]


def build_prompt(question, history):
    hits = retrieve(question)
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
    for q, a in history[-MAX_HISTORY:]:
        msgs += [{"role": "user", "content": q},
                 {"role": "assistant", "content": a}]
    msgs.append({"role": "user",
                 "content": f"【知识库内容】\n"
                            + ("\n\n".join(f"[{i}]（来源：{h['source']}）\n{h['text']}"
                                           for i, h in enumerate(hits, 1)) or "（知识库中没有找到相关内容）")
                            + f"\n\n问题：{question}"})
    return msgs, [{"source": h["source"], "page": h["page"]} for h in hits]


def _generate(msgs, streamer=None):
    """渲染 prompt → 生成，返回 (输出序列, prompt 长度)"""
    text = tok.apply_chat_template(msgs, tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)
    inputs = tok([text], return_tensors="pt", add_special_tokens=False)
    kw = dict(max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
              repetition_penalty=1.1, pad_token_id=tok.pad_token_id)
    if streamer is not None:
        kw["streamer"] = streamer
    with torch.inference_mode(), gen_lock:
        out = llm.generate(**inputs, **kw)
    return out, inputs["input_ids"].shape[1]


@app.post("/chat")
def chat(inp: ChatIn):
    history = sessions.setdefault(inp.session_id, [])
    msgs, sources = build_prompt(inp.question, history)
    out, plen = _generate(msgs)
    answer = tok.decode(out[0][plen:], skip_special_tokens=True).strip()
    history.append((inp.question, answer))
    return {"session_id": inp.session_id, "answer": answer, "sources": sources}


@app.post("/chat/stream")
def chat_stream(inp: ChatIn):
    history = sessions.setdefault(inp.session_id, [])
    msgs, sources = build_prompt(inp.question, history)
    streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True)

    def worker():
        _generate(msgs, streamer)
        streamer.end()

    threading.Thread(target=worker, daemon=True).start()

    def sse():
        chunks = []
        yield "data: " + json.dumps({"type": "sources", "sources": sources},
                                    ensure_ascii=False) + "\n\n"
        for piece in streamer:
            chunks.append(piece)
            yield "data: " + json.dumps({"type": "delta", "text": piece},
                                        ensure_ascii=False) + "\n\n"
        answer = "".join(chunks).strip()
        history.append((inp.question, answer))
        yield "data: " + json.dumps({"type": "done", "answer": answer},
                                    ensure_ascii=False) + "\n\n"

    return StreamingResponse(sse(), media_type="text/event-stream")


@app.post("/reset")
def reset(inp: ChatIn):
    sessions.pop(inp.session_id, None)
    return {"ok": True}


# ==================== OpenAI 兼容接口 ====================
# 客户端软件里这样填：base_url = http://<本机IP>:8000/v1  api_key = 任意字符串
# 服务端自动用最后一条 user 消息做知识库检索，把检索结果拼进 prompt，客户端无感知

class OpenAIIn(BaseModel):
    model: str = MODEL_ID
    messages: list
    stream: bool = False
    temperature: float = 0.7   # 接受该参数以兼容客户端，CPU 上默认贪心解码，实际未启用采样


def check_key(request: Request):
    """API_KEY 为 None 时不校验；设置后要求 Authorization: Bearer <API_KEY>"""
    if API_KEY is None:
        return None
    auth = request.headers.get("authorization", "")
    if auth != f"Bearer {API_KEY}":
        return JSONResponse({"error": {"message": "Invalid API key", "type": "auth_error"}},
                            status_code=401)
    return None


def to_internal_msgs(messages):
    """把 OpenAI messages 转成训练时的格式：检索最后一条 user 消息，拼【知识库内容】"""
    query = next((m["content"] for m in reversed(messages) if m.get("role") == "user"), "")
    if not query:
        return None, []
    hits = retrieve(query)
    # 历史轮数和训练保持一致：只保留最近 3 轮
    past = [m for m in messages[:-1] if m.get("role") in ("user", "assistant")]
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
    for m in past[-MAX_HISTORY * 2:]:
        msgs.append({"role": m["role"], "content": m["content"]})
    msgs.append({"role": "user",
                 "content": f"【知识库内容】\n"
                            + ("\n\n".join(f"[{i}]（来源：{h['source']}）\n{h['text']}"
                                           for i, h in enumerate(hits, 1)) or "（知识库中没有找到相关内容）")
                            + f"\n\n问题：{query}"})
    return msgs, [{"source": h["source"], "page": h["page"]} for h in hits]


@app.get("/v1/models")
def list_models(request: Request):
    resp = check_key(request)
    if resp is not None:
        return resp
    return {"object": "list", "data": [
        {"id": MODEL_ID, "object": "model", "created": 0, "owned_by": "local"}]}


@app.post("/v1/chat/completions")
def openai_chat(request: Request, inp: OpenAIIn):
    resp = check_key(request)
    if resp is not None:
        return resp
    msgs, _sources = to_internal_msgs(inp.messages)
    if msgs is None:
        return JSONResponse({"error": {"message": "messages 里必须有 user 消息", "type": "bad_request"}},
                            status_code=400)
    completion_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
    created = int(time.time())

    if not inp.stream:
        out, plen = _generate(msgs)
        answer = tok.decode(out[0][plen:], skip_special_tokens=True).strip()
        return {
            "id": completion_id, "object": "chat.completion", "created": created,
            "model": inp.model,
            "choices": [{"index": 0,
                         "message": {"role": "assistant", "content": answer},
                         "finish_reason": "stop"}],
        }

    # 流式：OpenAI 格式 SSE，data: [DONE] 结尾
    streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True)

    def worker():
        _generate(msgs, streamer)
        streamer.end()

    threading.Thread(target=worker, daemon=True).start()

    def sse():
        def chunk(delta, finish=None):
            return "data: " + json.dumps({
                "id": completion_id, "object": "chat.completion.chunk",
                "created": created, "model": inp.model,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
            }, ensure_ascii=False) + "\n\n"

        yield chunk({"role": "assistant"})
        for piece in streamer:
            yield chunk({"content": piece})
        yield chunk({}, finish="stop")
        yield "data: [DONE]\n\n"

    return StreamingResponse(sse(), media_type="text/event-stream")


if __name__ == "__main__":
    uvicorn.run(app, host="192.168.1.75", port=8000)
