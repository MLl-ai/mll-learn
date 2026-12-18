import re
from collections import Counter
from pathlib import Path
from pypdf import PdfReader
from rag import collection, emb_model

# ---------- 1. 读文件 ----------
def read_pages(path: Path):
    """返回 [(页码, 文本), ...]，页码从 1 开始"""
    if path.suffix.lower() == ".pdf":
        reader = PdfReader(str(path))
        return [(i + 1, p.extract_text() or "") for i, p in enumerate(reader.pages)]
    return [(1, path.read_text(encoding="utf-8"))]

# ---------- 2. 清噪 ----------
def _lines(text):
    return [ln.strip() for ln in text.splitlines() if ln.strip()]

def compress(lines):
    """去掉空行、压缩行内多余空白，避免浪费 chunk 配额"""
    out = []
    for ln in lines:
        ln = re.sub(r"[ \t\u3000]{2,}", " ", ln).strip()
        if ln:
            out.append(ln)
    return "\n".join(out)

def strip_headers_footers(pages, edge=3, min_ratio=0.8):
    """删除在多数页面开头/结尾 edge 行内重复出现的行（页眉、页脚、页码）"""
    if len(pages) < 3:
        return [(no, compress(_lines(text))) for no, text in pages]

    counter = Counter()
    for _, text in pages:
        lines = _lines(text)
        for ln in set(lines[:edge] + lines[-edge:]):
            counter[ln] += 1

    threshold = max(2, int(len(pages) * min_ratio + 0.5))
    junk = {ln for ln, c in counter.items() if c >= threshold}

    cleaned = []
    for no, text in pages:
        lines = _lines(text)
        n = len(lines)
        kept = [ln for i, ln in enumerate(lines)
                if not (ln in junk and (i < edge or i >= n - edge))]
        cleaned.append((no, compress(kept)))
    return cleaned

# ---------- 3. 切分 ----------
def split_units(text, max_len):
    """先拆成不超过 max_len 的最小单元：段落 → 句子 → 硬切"""
    units = []
    for para in re.split(r"\n\s*\n", text):
        para = para.strip()
        if not para:
            continue
        for sent in re.split(r"(?<=[。！？!?；;\n])", para):
            sent = sent.strip()
            if not sent:
                continue
            while len(sent) > max_len:
                units.append(sent[:max_len])
                sent = sent[max_len:]
            units.append(sent)
    return units

def split_text(text, chunk_size=300, overlap=50):
    units = split_units(text, chunk_size)
    chunks, cur, cur_len = [], [], 0
    for u in units:
        if cur and cur_len + len(u) > chunk_size:
            chunks.append("".join(cur))
            tail, t1 = [], 0
            for x in reversed(cur):
                if t1 + len(x) > overlap:
                    break
                tail.insert(0, x)
                t1 += len(x)
            cur, cur_len = tail, t1
        cur.append(u)
        cur_len += len(u)
    if cur:
        chunks.append("".join(cur))
    return chunks

# ---------- 4. 入库 ----------
DATA_DIR = Path(__file__).resolve().parent / "data"

def ingest(data_dir=DATA_DIR, chunk_size=300, overlap=50):
    for path in sorted(Path(data_dir).glob("*")):
        if path.suffix.lower() not in [".txt", ".pdf", ".md"]:
            continue

        # 按页切，每块记住来源页码
        records = []
        for page_no, text in strip_headers_footers(read_pages(path)):
            for chunk in split_text(text, chunk_size, overlap):
                records.append((page_no, chunk))

        if not records:
            print(f"{path.name}: 没提取到文字（扫描版 PDF 需要先 OCR）")
            continue

        collection.delete(where={"source": path.name})
        chunks = [c for _, c in records]
        embs = emb_model.encode_document(
            chunks, batch_size=16, show_progress_bar=True
        ).tolist()

        collection.add(
            ids=[f"{path.name}_{i}" for i in range(len(chunks))],
            documents=chunks,
            metadatas=[{"source": path.name, "page": p, "chunk": i}
                       for i, (p, _) in enumerate(records)],
            embeddings=embs
        )
        print(f"✅ {path.name}: {len(chunks)} 个块，覆盖 {len({p for p, _ in records})} 页")

if __name__ == "__main__":
    ingest()
