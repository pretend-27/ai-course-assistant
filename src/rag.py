"""RAG 核心：向量库构建、混合检索、检索增强问答、消融对照。

技术点：
- 用 Ollama 的 nomic-embed-text 生成句向量
- 用 ChromaDB 做本地持久化向量库
- 检索支持 向量 / 关键词(BM25) / 混合(RRF融合) 三种模式
- use_rag=False 时直接问大模型，作为消融实验的对照组
"""
import math
import re
from collections import Counter

import ollama
import chromadb
from chromadb.config import Settings

from config import (
    CHROMA_DIR, LLM_MODEL, EMBED_MODEL, TOP_K, TEMPERATURE,
)

SYSTEM_PROMPT = """你是《人工智能及其应用》课程的智能学习助手。
请严格依据提供的课程资料回答问题，不要编造资料中没有的内容。
如果资料不足以回答，请明确说明"资料中未找到相关内容"。
回答要简洁、条理清晰，并指出所依据的资料来源。"""

NO_RAG_PROMPT = """你是《人工智能及其应用》课程的智能学习助手。
请根据你的知识回答问题，回答要简洁、条理清晰。"""


def embed(texts: list[str]) -> list[list[float]]:
    """调用 Ollama 的 embedding 接口，把文本转成向量。"""
    result = ollama.embed(model=EMBED_MODEL, input=texts)
    return result["embeddings"]


def build_index(chunks: list[dict], rebuild: bool = False) -> chromadb.Collection:
    """把文本片段向量化后存入 ChromaDB。

    rebuild=True 会清空旧库重建，避免重复插入。
    元数据保留 source 与 chunk_id，供片段级引用溯源使用。
    """
    client = chromadb.PersistentClient(
        path=str(CHROMA_DIR), settings=Settings(anonymized_telemetry=False)
    )
    try:
        client.delete_collection("course_kb")
    except Exception:
        pass
    collection = client.create_collection("course_kb")

    texts = [c["text"] for c in chunks]
    vectors = embed(texts)
    collection.add(
        ids=[f"chunk_{c['source']}_{c['chunk_id']}" for c in chunks],
        documents=texts,
        embeddings=vectors,
        metadatas=[{"source": c["source"], "chunk_id": c.get("chunk_id", 0)} for c in chunks],
    )
    return collection


# ---------- 关键词检索（轻量 BM25，纯标准库实现） ----------
def _tokenize(text: str) -> list[str]:
    """中文取二元组 + 英文/数字取词，兼顾术语与语义。"""
    text = text.lower()
    latin = re.findall(r"[a-z0-9]+", text)
    cjk = "".join(re.findall(r"[\u4e00-\u9fff]", text))
    bigrams = [cjk[i:i + 2] for i in range(len(cjk) - 1)]
    if len(cjk) == 1:
        bigrams = [cjk]
    return latin + bigrams


def _bm25_ranked(collection, query: str, k: int) -> list[dict]:
    """对库内全部片段做 BM25 打分，返回前 k 个。"""
    data = collection.get(include=["documents", "metadatas"])
    docs = data.get("documents") or []
    metas = data.get("metadatas") or []
    ids = data.get("ids") or []
    if not docs:
        return []

    tokenized = [_tokenize(d) for d in docs]
    q_tokens = _tokenize(query)
    n = len(docs)
    avgdl = sum(len(d) for d in tokenized) / n or 1.0
    k1, b = 1.5, 0.75

    df = Counter()
    for d in tokenized:
        for t in set(d):
            df[t] += 1

    scored = []
    for idx, d in enumerate(tokenized):
        freq = Counter(d)
        dl = len(d)
        score = 0.0
        for t in q_tokens:
            if t not in freq:
                continue
            idf = math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
            score += idf * freq[t] * (k1 + 1) / (freq[t] + k1 * (1 - b + b * dl / avgdl))
        if score > 0:
            scored.append((score, idx))
    scored.sort(key=lambda x: -x[0])
    hits = []
    for score, idx in scored[:k]:
        meta = metas[idx] if idx < len(metas) and metas[idx] else {}
        hits.append({
            "text": docs[idx],
            "source": meta.get("source", "未知来源"),
            "chunk_id": meta.get("chunk_id", ""),
            "doc_id": ids[idx],
            "bm25_score": round(score, 3),
        })
    return hits


def _vector_ranked(collection, query: str, k: int) -> list[dict]:
    """向量相似度检索，返回前 k 个。"""
    q_vec = embed([query])[0]
    result = collection.query(
        query_embeddings=[q_vec],
        n_results=min(k, collection.count()),
    )
    hits = []
    for doc, meta, dist, cid in zip(
        result["documents"][0], result["metadatas"][0],
        result["distances"][0], result["ids"][0],
    ):
        meta = meta or {}
        hits.append({
            "text": doc,
            "source": meta.get("source", "未知来源"),
            "chunk_id": meta.get("chunk_id", ""),
            "doc_id": cid,
            "distance": round(float(dist), 4),
        })
    return hits


def retrieve(collection: chromadb.Collection, query: str, top_k: int = TOP_K,
             mode: str = "vector") -> list[dict]:
    """检索与问题最相关的片段。

    mode: vector（向量相似度）/ keyword（BM25）/ hybrid（RRF 融合）
    """
    if mode == "keyword":
        return _bm25_ranked(collection, query, top_k)
    if mode in ("vector", "hybrid") and collection.count() == 0:
        return []

    if mode == "hybrid":
        pool = max(top_k * 2, 8)
        vec_hits = _vector_ranked(collection, query, min(pool, collection.count()))
        kw_hits = _bm25_ranked(collection, query, pool)
        fused: dict[str, dict] = {}
        scores: dict[str, float] = {}
        for hits in (vec_hits, kw_hits):
            for rank, h in enumerate(hits):
                key = h["doc_id"]
                scores[key] = scores.get(key, 0.0) + 1.0 / (60 + rank + 1)
                if key not in fused:
                    fused[key] = dict(h)
        order = sorted(fused, key=lambda key: -scores[key])
        out = []
        for key in order[:top_k]:
            item = fused[key]
            item["score"] = round(scores[key], 4)
            out.append(item)
        return out

    return _vector_ranked(collection, query, top_k)


def answer(question: str, collection=None, use_rag: bool = True,
           history: list[dict] | None = None, model: str | None = None,
           retrieval_mode: str = "vector") -> dict:
    """回答问题。use_rag=False 即为消融实验中的"无 RAG"对照组。

    返回 {"answer": 回答文本, "sources": 来源列表, "context": 检索上下文, "hits": 命中片段}
    """
    context = ""
    sources = []
    hits: list[dict] = []
    if use_rag and collection is not None:
        hits = retrieve(collection, question, mode=retrieval_mode)
        context = "\n\n".join(
            f"【来源：{h['source']}】\n{h['text']}" for h in hits
        )
        sources = list(dict.fromkeys(h["source"] for h in hits))

    messages = []
    if history:
        messages.extend(history[-6:])  # 保留最近 3 轮对话，控制上下文长度
    if use_rag:
        user_content = f"参考资料：\n{context}\n\n问题：{question}"
        system = SYSTEM_PROMPT
    else:
        user_content = question
        system = NO_RAG_PROMPT
    messages.append({"role": "user", "content": user_content})

    chosen = model or LLM_MODEL
    # 对推理模型关闭思考链，显著加快响应且避免答案被思考内容污染
    options = {"temperature": TEMPERATURE}
    if "qwen3" in chosen:
        options["think"] = False
    response = ollama.chat(
        model=chosen,
        messages=[{"role": "system", "content": system}] + messages,
        options=options,
    )
    content = response["message"]["content"]
    # qwen3.5 是推理模型，可能把 思考过程一起输出，只保留最终答案部分
    if "</" + "think>" in content:
        content = content.split("</" + "think>", 1)[1].strip()
    return {"answer": content, "sources": sources, "context": context, "hits": hits}
