"""课程学习助手 Web 界面（Streamlit）。

三个核心功能模块：
1. 知识库问答 —— 基于课程资料的 RAG 检索增强问答
2. 知识点讲解 —— 用指定深度讲解某个概念
3. 习题解析 —— 输入题目，分步给出解析思路

侧边栏提供"有/无 RAG"开关，用于现场演示消融对照。
"""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import CHROMA_DIR, LLM_MODEL, DATA_RAW
from data_loader import load_all_documents
from rag import answer, build_index

st.set_page_config(page_title="课程学习助手", page_icon="📚", layout="wide")
st.title("📚 《人工智能及其应用》课程学习助手")
st.caption("基于本地 Ollama + RAG 检索增强生成 · 个人课程期末大作业")


# ---------- 侧边栏：模型配置与知识库管理 ----------
with st.sidebar:
    st.header("⚙️ 设置")
    st.write(f"**生成模型**：{LLM_MODEL}")
    use_rag = st.toggle("启用 RAG 检索增强", value=True,
                        help="关闭后直接问模型，用于对照演示")
    st.divider()
    st.subheader("知识库")
    st.write(f"资料目录：`data/raw/`")
    files = [p.name for p in DATA_RAW.iterdir()
             if p.suffix.lower() in {".txt", ".docx", ".pdf"}] if DATA_RAW.exists() else []
    st.write(f"已放入 {len(files)} 份资料")
    if st.button("🔄 构建/重建知识库"):
        with st.spinner("正在切分文档并向量化，请稍候…"):
            chunks = load_all_documents()
            if not chunks:
                st.error("data/raw/ 下没有可用资料，请先放入课件或教材。")
            else:
                build_index(chunks, rebuild=True)
                st.success(f"构建完成：{len(chunks)} 个片段")
                st.rerun()  # 重建后刷新，重新获取新集合，避免旧对象失效
    st.caption("首次使用需先构建知识库；资料更新后需重建。")


def get_collection():
    """实时获取已持久化的向量库。

    不用 st.cache_resource 缓存：知识库重建（删除并新建集合）后，
    缓存的旧集合对象会失效并报 NotFoundError，因此每次重新获取。
    """
    import chromadb
    from chromadb.config import Settings
    if not (CHROMA_DIR / "chroma.sqlite3").exists():
        return None
    client = chromadb.PersistentClient(
        path=str(CHROMA_DIR), settings=Settings(anonymized_telemetry=False)
    )
    try:
        return client.get_collection("course_kb")
    except Exception:
        return None


collection = get_collection()

# 集合对象可能因重建而失效，调用 count() 时兜底处理
try:
    kb_ready = collection is not None and collection.count() > 0
except Exception:
    kb_ready = False
    collection = get_collection()  # 再取一次，拿到新集合

if not kb_ready:
    st.warning("⚠️ 知识库尚未构建。请先把课程资料放入 `data/raw/`，再点击侧边栏的「构建知识库」。")
    st.info("支持 txt / docx / pdf 格式。没有资料时也可以先关闭 RAG 直接用模型问答。")


# ---------- 三个核心功能，用标签页组织的 ----------
tab1, tab2, tab3 = st.tabs(["💬 知识库问答", "💡 知识点讲解", "📝 习题解析"])


def render_chat(key: str, placeholder: str, prefix: str = ""):
    """通用对话渲染逻辑，支持多轮上下文。"""
    if f"messages_{key}" not in st.session_state:
        st.session_state[f"messages_{key}"] = []
    msgs = st.session_state[f"messages_{key}"]
    for m in msgs:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m["role"] == "assistant" and m.get("sources"):
                st.caption("来源：" + "、".join(m["sources"]))
    if prompt := st.chat_input(placeholder, key=f"input_{key}"):
        full_q = prefix + prompt
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            with st.spinner("思考中…"):
                res = answer(full_q, collection if use_rag else None,
                             use_rag=use_rag, history=msgs)
            st.markdown(res["answer"])
            if res["sources"]:
                st.caption("来源：" + "、".join(res["sources"]))
        msgs.append({"role": "user", "content": prompt})
        msgs.append({"role": "assistant", "content": res["answer"],
                     "sources": res["sources"]})


with tab1:
    st.subheader("知识库问答")
    st.write("基于课程资料回答你的问题，答案会标注资料来源。可关闭侧边栏 RAG 开关对比效果。")
    # 支持通过 URL 参数直接提问：/?q=问题（便于演示和分享，只对当前会话首次生效）
    q_param = st.query_params.get("q")
    if q_param and not st.session_state.get("messages_qa"):
        with st.spinner("思考中…"):
            res = answer(q_param, collection if use_rag else None, use_rag=use_rag)
        st.session_state["messages_qa"] = [
            {"role": "user", "content": q_param},
            {"role": "assistant", "content": res["answer"], "sources": res["sources"]},
        ]
    render_chat("qa", "例如：RAG 的基本流程是什么？")

with tab2:
    st.subheader("知识点讲解")
    st.write("输入一个概念，助手会用结构化方式讲解其定义、要点与应用场景。")
    depth = st.select_slider("讲解深度", ["简明", "标准", "深入"], value="标准")
    render_chat(
        "explain", "例如：什么是 Transformer 注意力机制？",
        prefix=f"请以「{depth}」的深度，从定义、核心要点、应用场景三个方面讲解：",
    )

with tab3:
    st.subheader("习题解析")
    st.write("输入题目，助手会分步给出解题思路，而不是只给答案。")
    render_chat(
        "exercise", "例如：请解析这道关于向量检索的题目…",
        prefix="请分步讲解这道题的解题思路，并说明用到的知识点：",
    )
