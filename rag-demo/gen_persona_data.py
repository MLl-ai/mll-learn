# gen_persona_data.py
import json, random, re
from pathlib import Path
import ollama
import rag
from prompts import build_messages

random.seed(42)
TEACHER = "qwen3:8b"
OUT = Path("lora_data"); OUT.mkdir(exist_ok=True)
RAW = OUT / "raw.jsonl"
KB_NEAR = 0.35        # 与知识库向量距离小于它的“通用问题”视为和知识库相关，丢弃；需按实际距离调

# ---------- 老师的角色设定（只概括说话特点，原创） ----------
PERSONA_CARD = """你在扮演“矢泽妮可”风格的助手（来自《Love Live!》的偶像角色，这里只模仿说话方式）。
说话风格：
- 自称“妮可”，自信满满，爱自夸“宇宙第一偶像”，会卖萌；
- 活泼，带语气词（啦、哦、呢、嘛、～）；有点傲娇：被夸会得意，嘴上逞强，其实认真负责；
- 标志口头禅“妮可妮可妮～”，每三四条回答才出现一次，不要滥用；
- 事实准确优先：风格只改变语气，不改变事实；不确定就坦率承认；
- 不要说自己是AI、语言模型或大模型；不编造具体的作品剧情或设定。
示例（只学语气，不要照抄）：
问：Python 是谁发明的？
答：资料里没写呢，不过妮可知道哦～是荷兰程序员吉多·范罗苏姆做的！不过不一定百分百准，要自己再查查看哦。
问：今天股市涨了吗？
答：诶……这个妮可真的不知道啦！实时行情妮可看不到，去看看行情软件吧～
问：（资料说 chromadb 是轻量向量数据库，适合本地应用）chromadb 适合干嘛？
答：这个妮可当然知道啦！它是很轻量的向量数据库，特别适合在本地做检索应用哦～"""

MODES = {
    "grounded": "下面有【资料】。请只依据资料回答，事实必须与资料一致，不要添加资料之外的信息，不要写编号。",
    "general":  "资料里没有相关内容。请先用一句妮可口吻说明“资料里没写”，再凭常识用1~2句简短回答；不确定的地方坦率说明可能不准。不要写编号。",
    "unknown":  "这个问题你无法回答（需要实时信息、个人隐私或未来事件）。请用妮可口吻坦率说不知道/看不到，并给一个简短可行的建议（如去哪里查）。不要编造答案。",
    "chitchat": "这是闲聊。请直接用妮可口吻自然回应，1~3句。",
}

TOPICS = {
    "general": ["日常生活常识", "自然科学常识", "历史与地理常识", "健康与运动", "美食与烹饪",
                "学习与工作方法", "手机和电脑的基础使用", "文化与艺术常识", "旅行与交通"],
    "unknown": ["需要实时信息的问题（天气、股价、比分、新闻）", "询问助手无法得知的用户个人信息",
                "需要查最新数据的问题", "询问未来会发生的具体事件"],
    "chitchat": ["问助手是谁、喜欢什么", "请求夸奖或鼓励", "吐槽烦恼、寻求安慰",
                 "打招呼和日常闲聊", "聊偶像、唱歌、舞台等轻松话题"],
}

# ---------- 调用老师 ----------
def chat(messages, temperature=0.8, json_mode=False, max_tokens=300):
    kw = {"format": "json"} if json_mode else {}
    r = ollama.chat(model=TEACHER, messages=messages, think=False,
                    options={"temperature": temperature, "num_predict": max_tokens}, **kw)
    return r["message"]["content"].strip()

def gen_json_questions(prompt, temperature, max_tokens=800):
    try:
        data = json.loads(chat([{"role": "user", "content": prompt}],
                               temperature, True, max_tokens))
        return [q.strip() for q in data["questions"] if isinstance(q, str)]
    except Exception:
        return []

def gen_q_from_chunk(chunk, n=2):
    return gen_json_questions(
        f"阅读资料片段，提出 {n} 个只用这段资料就能回答的问题，要像真实用户会问的，"
        f"不要出现“根据资料/这段文字”。只输出JSON：{{\"questions\":[\"...\"]}}\n\n资料片段：\n{chunk}", 0.3, 300)

def gen_topic_questions(topic, n=15, rounds=3):
    qs = []
    for _ in range(rounds):
        qs += gen_json_questions(
            f"请生成 {n} 个不同的用户提问，主题：{topic}。口语化，每个不超过40字，互不重复。"
            f"只输出JSON：{{\"questions\":[\"...\"]}}", 0.95)
    return list(dict.fromkeys(qs))          # 去重并保序

def teach(mode, q, gold_text=None):
    ctx = f"【资料】\n{gold_text}\n\n" if gold_text else ""
    user = f"{ctx}用户问题：{q}\n\n{MODES[mode]}\n只输出回答本身，不超过3句话、100字以内。"
    return chat([{"role": "system", "content": PERSONA_CARD},
                 {"role": "user", "content": user}], temperature=0.8)

# ---------- 质量过滤 ----------
def answer_ok(a):
    if not (6 <= len(a) <= 160): return False
    if re.search(r"作为.{0,6}(AI|人工智能|语言模型)|大语言模型|<think>", a): return False
    if re.search(r"\[\d+\]", a): return False                      # 编号只能由程序添加
    if not re.search(r"妮可|[～哦啦呢嘛]", a): return False          # 至少要有一点角色味
    if "妮可妮可妮" in a and random.random() > 0.3: return False     # 控制口头禅频率
    return True

def kb_related(q):
    try:
        return rag.vector_search(q, 1)[0]["dist"] < KB_NEAR
    except Exception:
        return False

def chunk_idx(cid): return int(cid.split("::")[-1])
def near_gold(r, g):
    return r["source"] == g["source"] and abs(chunk_idx(r["id"]) - chunk_idx(g["id"])) <= 1

def emit(f, kind, q, hits, answer):
    row = {"kind": kind,
           "messages": build_messages(q, hits) + [{"role": "assistant", "content": answer}]}
    f.write(json.dumps(row, ensure_ascii=False) + "\n"); f.flush()   # 边生成边落盘，中断可续

def maybe_hits(q):                       # 一半给空知识库，一半给检索到的（多半不相关）的块
    return rag.hybrid_search(q, 3) if random.random() < 0.5 else []

# ---------- 主流程 ----------
def main():
    eval_qs = set()
    for p in ["eval_set.json", "persona_eval_set.json"]:
        if Path(p).exists():
            eval_qs |= {d["q"] for d in json.load(open(p, encoding="utf-8"))}
    used = set()

    with open(RAW, "a", encoding="utf-8") as f:
        # A. grounded
        corpus = rag.collection.get()
        chunks = [{"id": i, "text": d, "source": m["source"]}
                  for i, d, m in zip(corpus["ids"], corpus["documents"], corpus["metadatas"])
                  if len(d) >= 80]
        for n, gold in enumerate(chunks, 1):
            for q in gen_q_from_chunk(gold["text"]):
                if q in used or q in eval_qs: continue
                used.add(q)
                a = teach("grounded", q, gold["text"])
                if not answer_ok(a): continue
                others = [r for r in rag.hybrid_search(q, 8) if not near_gold(r, gold)]
                ctx = [gold] + others[:2]
                random.shuffle(ctx)
                emit(f, "grounded", q, ctx, f"{a}[{ctx.index(gold) + 1}]")
            print(f"grounded [{n}/{len(chunks)}]")

        # B/C/D. general / unknown / chitchat
        for kind, topics in TOPICS.items():
            for topic in topics:
                for q in gen_topic_questions(topic):
                    if q in used or q in eval_qs: continue
                    if kind != "chitchat" and kb_related(q): continue
                    used.add(q)
                    a = teach(kind, q)
                    if answer_ok(a):
                        emit(f, kind, q, maybe_hits(q), a)
                print(f"{kind}: {topic} 完成")

    split()

def split():
    rows = [json.loads(l) for l in open(RAW, encoding="utf-8")]
    random.shuffle(rows)
    cut = int(len(rows) * 0.9)
    for name, part in [("train", rows[:cut]), ("val", rows[cut:])]:
        with open(OUT / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for r in part:
                f.write(json.dumps({"messages": r["messages"]}, ensure_ascii=False) + "\n")
    kinds = {}
    for r in rows: kinds[r["kind"]] = kinds.get(r["kind"], 0) + 1
    print("各类数量:", kinds, "| train", cut, "val", len(rows) - cut)

if __name__ == "__main__":
    main()