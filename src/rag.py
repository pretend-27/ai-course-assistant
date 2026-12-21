"""RAG 核心：向量库构建、检索增强问答、消融对照。

技术点：
- 用 Ollama 的 nomic-embed-text 生成句向量
- 用 ChromaDB 做本地持久化向量库
- use_rag=False 时直接问大模型，作为消融实验的对照组
"""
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
        metadatas=[{"source": c["source"]} for c in chunks],
    )
    return collection


def retrieve(collection: chromadb.Collection, query: str, top_k: int = TOP_K) -> list[dict]:
    """检索与问题最相关的片段。"""
    q_vec = embed([query])[0]
    result = collection.query(
        query_embeddings=[q_vec],
        n_results=min(top_k, collection.count()),
    )
    hits = []
    for doc, meta, dist in zip(
        result["documents"][0], result["metadatas"][0], result["distances"][0]
    ):
        hits.append({"text": doc, "source": meta["source"], "distance": dist})
    return hits


def answer(question: str, collection=None, use_rag: bool = True,
           history: list[dict] | None = None, model: str | None = None) -> dict:
    """回答问题。use_rag=False 即为消融实验中的"无 RAG"对照组。

    返回 {"answer": 回答文本, "sources": 来源列表, "context": 检索上下文}
    """
    context = ""
    sources = []
    if use_rag and collection is not None:
        hits = retrieve(collection, question)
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
    # qwen3.5 是推理模型，可能把 <think>...</think> 思考过程一起输出，
    # 只保留最终答案部分，避免界面和评测结果被思考内容污染。
    if "</think>" in content:
        content = content.split("</think>", 1)[1].strip()
    return {"answer": content, "sources": sources, "context": context}
