"""学习辅助工具：基于课程资料的自动出题（随堂自测）。

实现方式：先检索与主题相关的课程片段，再把片段交给本地大模型，
要求其输出结构化的 3 道单项选择题（含答案与解析），供界面判分使用。
"""
import json
import re

import ollama

from config import LLM_MODEL, TEMPERATURE
from rag import retrieve

QUIZ_SYSTEM = """你是《人工智能及其应用》课程的出题助手。
请只依据提供的课程资料出题，不要超出资料范围，不要出资料中没有依据的知识点。
严格输出一个 JSON 对象，不要输出解释、不要用 Markdown 代码块。格式如下：
{"topic": "主题", "questions": [{"question": "题干", "options": ["A. 选项内容", "B. 选项内容", "C. 选项内容", "D. 选项内容"], "answer": "A", "explanation": "一句话解析"}]}
要求：共出 {n} 道单项选择题；每题 4 个选项；answer 只能是 A/B/C/D；各题覆盖不同知识点，不要出重复题。"""


def _strip_think(content: str) -> str:
    marker = "</" + "think>"
    if marker in content:
        content = content.split(marker, 1)[1]
    return content.strip()


def _parse_quiz(content: str) -> dict:
    """把模型输出解析成结构化题目。"""
    content = _strip_think(content)
    content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content, flags=re.S).strip()
    data = None
    try:
        data = json.loads(content)
    except Exception:
        start, end = content.find("{"), content.rfind("}")
        if start >= 0 and end > start:
            data = json.loads(content[start:end + 1])
    if isinstance(data, list):
        data = {"topic": "", "questions": data}
    if not isinstance(data, dict) or not isinstance(data.get("questions"), list):
        raise ValueError("模型输出不是合法的题目 JSON")
    questions = []
    for q in data["questions"]:
        if not isinstance(q, dict):
            continue
        opts = q.get("options") or []
        if not isinstance(opts, list) or len(opts) != 4:
            continue
        ans = str(q.get("answer", "")).strip().upper()[:1]
        if ans not in ("A", "B", "C", "D"):
            continue
        questions.append({
            "question": str(q.get("question", "")).strip(),
            "options": [str(o).strip() for o in opts],
            "answer": ans,
            "explanation": str(q.get("explanation", "")).strip(),
        })
    if not questions:
        raise ValueError("模型没有返回有效题目")
    return {"topic": str(data.get("topic", "")).strip(), "questions": questions}


def generate_quiz(collection, topic: str, n: int = 3, model: str | None = None,
                  retrieval_mode: str = "hybrid") -> dict:
    """围绕 topic 检索课程资料并生成 n 道单项选择题。

    返回 {"topic": ..., "questions": [...], "sources": [...]}
    """
    hits = retrieve(collection, topic, mode=retrieval_mode)
    if not hits:
        raise ValueError("知识库中没有检索到与主题相关的资料，请换个说法或先重建知识库。")
    context = "\n\n".join(f"【来源：{h['source']}】\n{h['text']}" for h in hits)
    messages = [
        {"role": "system", "content": QUIZ_SYSTEM.replace("{n}", str(n))},
        {"role": "user", "content": f"参考资料：\n{context}\n\n请围绕「{topic}」出 {n} 道单项选择题。"},
    ]
    chosen = model or LLM_MODEL
    options = {"temperature": max(TEMPERATURE, 0.4)}
    if "qwen3" in chosen:
        options["think"] = False
    response = ollama.chat(
        model=chosen,
        messages=messages,
        format="json",
        options=options,
    )
    quiz = _parse_quiz(response["message"]["content"])
    quiz["questions"] = quiz["questions"][:n]
    quiz["topic"] = quiz["topic"] or topic
    quiz["sources"] = list(dict.fromkeys(h["source"] for h in hits))
    return quiz
