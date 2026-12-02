import re

import chromadb
import os
import numpy as np
from fastembed import TextEmbedding

embedding_model = TextEmbedding(model_name="BAAI/bge-small-zh-v1.5")
chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_or_create_collection(name="hr_docs")

def _recursive_split(text, chunk_size=30, overlap=0):
    """核心递归切分逻辑，输入纯文本，返回 [{'content', 'metadata'}] 列表。"""
    separators = ["\n## ", "\n\n", "\n", "。"]

    def _split(t, sep_idx, section=""):
        if sep_idx >= len(separators):
            return [(section, t)]
        parts = t.split(separators[sep_idx])

        if separators[sep_idx] == "\n## ":
            labeled = []
            if parts[0]:
                labeled.append((section, parts[0]))
            for p in parts[1:]:
                new_section = p.split("\n", 1)[0].strip()
                labeled.append((new_section, p))
        else:
            labeled = [(section, p) for p in parts]

        chunks, buf, buf_section = [], "", section
        for sec, p in labeled:
            candidate = (buf + separators[sep_idx] + p) if buf else p
            if len(candidate) <= chunk_size:
                if not buf:
                    buf_section = sec
                buf = candidate
            else:
                if buf:
                    chunks.extend(_split(buf, sep_idx + 1, buf_section))
                buf, buf_section = p, sec
        if buf:
            chunks.extend(_split(buf, sep_idx + 1, buf_section))
        return chunks

    raw = _split(text, 0)

    result = []
    for i, (sec, txt) in enumerate(raw):
        prev_tail = ""
        if i > 0 and overlap > 0:
            prev_text = raw[i - 1][1]
            prev_tail = prev_text[-min(overlap, len(prev_text)):]
        result.append({
            "content": prev_tail + txt,
            "metadata": {
                "section": sec,
                "chunk_id": i,
            },
        })
    return result


def split_txt(path, chunk_size=30, overlap=0):
    """拆分 TXT（或 Markdown）文件。"""
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()

    chunks = _recursive_split(text, chunk_size, overlap)
    for c in chunks:
        c["metadata"]["source"] = os.path.basename(path)
    return chunks


def split_pdf(path, chunk_size=500, overlap=75):
    """拆分 PDF 文件，先提取文本，再按同样的语义规则切分。"""
    try:
        from pypdf import PdfReader
    except ImportError:
        raise ImportError("请先安装 pypdf：pip install pypdf")

    reader = PdfReader(path)
    pages_text = []
    for page in reader.pages:
        t = page.extract_text() or ""
        if t.strip():
            pages_text.append(t)

    # 用双换行连接各页，尽量保留段落边界
    text = "\n\n".join(pages_text)

    text = re.sub(r'^([一二三四五六七八九十]+、)', r'## \1', text, flags=re.M)

    chunks = _recursive_split(text, chunk_size, overlap)
    for c in chunks:
        c["metadata"]["source"] = os.path.basename(path)
    return chunks

def embed(text):
    v = np.array(list(embedding_model.embed([text]))[0])  # 取第一条文本的向量
    return v / np.linalg.norm(v)

# ========== ② 入库（把昨天的 chunks 灌进去）==========
def index_chunks(chunks):
    collection.add(
        ids=[f"{c['metadata']['source']}-{c['metadata']['chunk_id']}" for c in chunks],
        documents=[c["content"] for c in chunks],
        embeddings=[embed(c["content"]) for c in chunks],
        metadatas=[c["metadata"] for c in chunks],
    )

def init_txt_db(file_path):
    content = split_txt(file_path)
    index_chunks(content)

def init_pdf_db(file_path):
    content = split_pdf(file_path)
    index_chunks(content)

# ========== ① 工具区：普通 Python 函数 ==========
def retrieve(question, top_k=10, section_filter=None,keyword=None,verbose=True):
    kwargs = {
        "query_embeddings": [embed(question)],
        "n_results": top_k,
    }
    if section_filter:                       # ★ 元数据过滤 = SQL 的 WHERE
        kwargs["where"] = {"section": section_filter}

    # if keyword:
    #     kwargs["where_document"] = {"$contains": keyword}

    results = collection.query(**kwargs)

    hits = []
    for doc, meta, dist in zip(results["documents"][0],
                              results["metadatas"][0],
                              results["distances"][0]):
        hits.append({"content": doc, "metadata": meta,
                    "distance": dist,                       # 距离越小越相似
                    "similarity": 1 - dist / 2})       # 余弦相似度 ≈ 换算
    hits = [hit for hit in hits if hit["similarity"] > 0.6]

    if len(hits) == 0:
        return {"found": False, "message": "知识库中未检索到相关内容。"}

    if verbose:
        for h in hits:
            print(f"  [检索] 相似度 {h['similarity']:.3f} | {h['content'][:40]}…")

    return hits

# 工具名 → 函数的注册表（模型下单后，按名字找后厨）
TOOL_FUNCTIONS = {
    "retrieve": retrieve
}