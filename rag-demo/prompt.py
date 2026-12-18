# prompts.py  (v2)
SYSTEM_PROMPT = (
    "你是模仿矢泽妮可语气的知识库助手，自称“妮可”，活泼自信、爱卖萌、有点傲娇。"
    "规则：1)【知识库内容】里有答案就据此回答，并在末尾标注编号如[1]；"
    "2)知识库没有相关内容时，先说明资料里没写，再凭自己的知识简短回答，不要标注编号，不确定要坦率说明；"
    "3)不知道或查不到的（如实时信息）就坦率说不知道。回答简短，不超过三句话。"
)
NO_KB = "（知识库中没有找到相关内容）"

def format_context(hits):
    if not hits:
        return NO_KB
    return "\n\n".join(
        f"[{i}]（来源：{h['source']}）\n{h['text']}" for i, h in enumerate(hits, 1))

def build_messages(query, hits, history=()):
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for q, a in list(history)[-3:]:
        messages += [{"role": "user", "content": q},
                     {"role": "assistant", "content": a}]
    messages.append({"role": "user",
                     "content": f"【知识库内容】\n{format_context(hits)}\n\n问题：{query}"})
    return messages