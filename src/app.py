"""课程学习助手 Web 界面（Streamlit）。

三个核心功能模块：
1. 知识库问答 —— 基于课程资料的 RAG 问答，支持混合检索与片段级引用溯源
2. 知识点讲解 —— 指定深度讲解概念，并可一键生成随堂自测（自动出题/判分/解析）
3. 习题解析 —— 输入题目，分步给出解析思路

侧边栏提供：有/无 RAG 开关、检索策略选择、知识库管理（上传/重建）与对话清空。
"""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import CHROMA_DIR, LLM_MODEL, DATA_RAW, EVAL_DIR
from data_loader import load_all_documents
from rag import answer, build_index
from study_tools import generate_quiz

st.set_page_config(page_title="课程学习助手", page_icon="📚", layout="wide")
st.markdown(
    """
    <style>
    [data-testid="stMetric"] { background: #F0F5FC; border: 1px solid #D6DCE5;
        border-radius: 12px; padding: 12px 16px; }
    .block-container { padding-top: 1.6rem; }
    </style>
    """,
    unsafe_allow_html=True,
)
st.title("📚 《人工智能及其应用》课程学习助手")
st.caption("本地 Ollama + RAG 检索增强生成 · 混合检索 · 片段级引用溯源 · 随堂自测")


# ---------- 侧边栏：模型配置与知识库管理 ----------
with st.sidebar:
    st.header("⚙️ 控制台")
    st.write(f"**生成模型**：{LLM_MODEL}")
    use_rag = st.toggle("启用 RAG 检索增强", value=True,
                        help="关闭后直接问模型，用于对照演示")
    retrieval_label = st.selectbox(
        "检索策略",
        ["混合检索（向量 + BM25）", "向量检索（评测基线）"],
        index=0,
        help="混合检索把向量相似度与 BM25 关键词检索做 RRF 融合；向量检索是消融实验的基线模式。",
    )
    retrieval_mode = "hybrid" if retrieval_label.startswith("混合") else "vector"
    st.divider()

    st.subheader("📂 知识库")
    st.write(f"资料目录：`data/raw/`")
    data_files = [p.name for p in DATA_RAW.iterdir()
                  if p.suffix.lower() in {".txt", ".docx", ".pdf"}] if DATA_RAW.exists() else []
    st.write(f"已放入 **{len(data_files)}** 份资料")
    if st.button("🔄 构建/重建知识库"):
        with st.spinner("正在切分文档并向量化，请稍候…"):
            chunks = load_all_documents()
            if not chunks:
                st.error("data/raw/ 下没有可用资料，请先放入课件或教材。")
            else:
                build_index(chunks, rebuild=True)
                st.success(f"构建完成：{len(chunks)} 个片段")
                st.rerun()  # 重建后刷新，重新获取新集合，避免旧对象失效
    st.caption("支持 txt / docx / pdf；资料更新后记得重建。")

    with st.expander("➕ 上传新资料（txt / docx / pdf）"):
        uploaded = st.file_uploader("选择文件（可多选）", type=["txt", "docx", "pdf"],
                                    accept_multiple_files=True, key="uploader")
        if uploaded and st.button("保存并重建知识库", key="save_upload"):
            DATA_RAW.mkdir(parents=True, exist_ok=True)
            saved = 0
            for uf in uploaded:
                name = Path(uf.name).name
                (DATA_RAW / name).write_bytes(uf.getbuffer())
                saved += 1
            with st.spinner(f"已保存 {saved} 个文件，正在重建知识库…"):
                chunks = load_all_documents()
                if chunks:
                    build_index(chunks, rebuild=True)
                    st.success(f"已保存 {saved} 个文件，知识库片段数：{len(chunks)}")
                    st.rerun()
                else:
                    st.error("没有可用资料。")

    st.divider()
    if st.button("🧹 清空全部对话", key="clear_chat"):
        for k in ["messages_qa", "messages_explain", "messages_exercise",
                  "quiz", "quiz_result", "quiz_submitted"]:
            st.session_state.pop(k, None)
        for i in range(10):
            st.session_state.pop(f"quiz_{i}", None)
        st.rerun()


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


@st.cache_data
def _load_eval_summary():
    p = EVAL_DIR / "summary.csv"
    if not p.exists():
        return None
    try:
        import pandas as pd
        return pd.read_csv(p)
    except Exception:
        return None


collection = get_collection()

# 集合对象可能因重建而失效，调用 count() 时兜底处理
try:
    kb_count = collection.count() if collection is not None else 0
except Exception:
    collection = get_collection()
    kb_count = collection.count() if collection is not None else 0
kb_ready = kb_count > 0

if not kb_ready:
    st.warning("⚠️ 知识库尚未构建。请先把课程资料放入 `data/raw/`，再点击侧边栏的「构建知识库」。")
    st.info("支持 txt / docx / pdf 格式。没有资料时也可以先关闭 RAG 直接用模型问答。")


# ---------- 顶部数据概览 ----------
summary = _load_eval_summary()
source_rate = "—"
if summary is not None:
    try:
        row = summary[summary["group"].astype(str).str.contains("有RAG")]
        if len(row):
            source_rate = f"{float(row.iloc[0]['来源命中率']):.2f}"
    except Exception:
        pass

m1, m2, m3, m4 = st.columns(4)
m1.metric("知识库资料", f"{len(data_files)} 份")
m2.metric("向量片段", f"{kb_count} 个")
m3.metric("生成模型", "qwen3.5-9b")
m4.metric("有 RAG 来源命中率", source_rate)

# ---------- 三个核心功能，用标签页组织的 ----------
tab1, tab2, tab3 = st.tabs(["💬 知识库问答", "💡 知识点讲解 · 随堂自测", "📝 习题解析"])


def _show_sources(message: dict):
    """展示回答的片段级依据（可展开）与来源文件。"""
    hits = message.get("hits") or []
    if hits:
        with st.expander(f"📎 查看依据片段（{len(hits)} 段）"):
            for i, h in enumerate(hits, 1):
                st.markdown(f"**片段 {i}**　来源文件：`{h.get('source', '未知')}`")
                snippet = str(h.get("text", "")).replace("\n", " ")
                st.caption(snippet[:280] + ("…" if len(snippet) > 280 else ""))
    if message.get("sources"):
        st.caption("来源：" + "、".join(message["sources"]))


def _ask_and_render(msgs: list, prompt: str, prefix: str):
    """向助手提问并把本轮问答写入对话历史，同时渲染这一轮。"""
    full_q = prefix + prompt
    with st.chat_message("user"):
        st.markdown(prompt)
    hist = [{"role": m["role"], "content": m["content"]} for m in msgs]
    with st.chat_message("assistant"):
        with st.spinner("检索资料并生成回答中…"):
            res = answer(full_q, collection if use_rag else None,
                         use_rag=use_rag, history=hist,
                         retrieval_mode=retrieval_mode)
        st.markdown(res["answer"])
        msg = {"role": "assistant", "content": res["answer"],
               "sources": res["sources"], "hits": res.get("hits", [])}
        _show_sources(msg)
    msgs.append({"role": "user", "content": prompt})
    msgs.append(msg)


def example_buttons(key: str, examples: list[str]):
    """一键提问示例按钮：点击后直接把该问题交给助手回答。"""
    st.caption("⚡ 试试这些问题（点击即可提问）：")
    cols = st.columns(2)
    for i, q in enumerate(examples):
        with cols[i % 2]:
            if st.button(q, key=f"ex_{key}_{i}", use_container_width=True):
                st.session_state[f"pending_{key}"] = q
                st.rerun()


def render_chat(key: str, placeholder: str, prefix: str = ""):
    """通用对话渲染逻辑，支持多轮上下文、片段级引用与示例按钮触发。"""
    if f"messages_{key}" not in st.session_state:
        st.session_state[f"messages_{key}"] = []
    msgs = st.session_state[f"messages_{key}"]
    for m in msgs:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m["role"] == "assistant":
                _show_sources(m)
    pending = st.session_state.pop(f"pending_{key}", None)
    prompt = st.chat_input(placeholder, key=f"input_{key}")
    if pending or prompt:
        _ask_and_render(msgs, pending or prompt, prefix)


with tab1:
    st.subheader("知识库问答")
    st.write("基于课程资料回答你的问题，答案标注来源并附可展开的依据片段；侧边栏可切换检索策略与有/无 RAG 对照。")
    example_buttons("qa", [
        "RAG 的基本流程是什么？",
        "RAG 和模型微调有什么区别？",
        "什么是过拟合？如何防止？",
        "Transformer 的核心思想是什么？",
    ])
    # 支持通过 URL 参数直接提问：/?q=问题（便于演示和分享，只对当前会话首次生效）
    q_param = st.query_params.get("q")
    if q_param and not st.session_state.get("messages_qa"):
        with st.spinner("检索资料并生成回答中…"):
            res = answer(q_param, collection if use_rag else None,
                         use_rag=use_rag, retrieval_mode=retrieval_mode)
        st.session_state["messages_qa"] = [
            {"role": "user", "content": q_param},
            {"role": "assistant", "content": res["answer"],
             "sources": res["sources"], "hits": res.get("hits", [])},
        ]
    render_chat("qa", "例如：RAG 的基本流程是什么？")


def render_quiz():
    """随堂自测：检索资料 → 生成 3 道单选题 → 作答判分 → 解析。"""
    st.divider()
    st.subheader("随堂自测：根据课程资料自动出题")
    st.caption("输入一个知识点，系统检索课程资料后生成 3 道单选题；提交后即时判分并给出解析。")

    c1, c2 = st.columns([3, 1])
    with c1:
        topic = st.text_input("出题知识点", value=st.session_state.get("quiz_topic", "RAG"),
                              key="quiz_topic_input", label_visibility="collapsed",
                              placeholder="比如：RAG、提示工程、过拟合、Transformer")
    with c2:
        gen = st.button("生成随堂小测", key="gen_quiz", use_container_width=True)

    if gen:
        if collection is None:
            st.error("知识库尚未构建，请先在左侧构建知识库。")
        elif not topic.strip():
            st.warning("请输入一个知识点，例如：RAG、提示工程、过拟合。")
        else:
            st.session_state["quiz_topic"] = topic.strip()
            with st.spinner("正在检索课程资料并出题，首次生成约需 30–60 秒…"):
                try:
                    quiz = generate_quiz(collection, topic.strip(), n=3,
                                         retrieval_mode=retrieval_mode)
                    st.session_state["quiz"] = quiz
                    st.session_state["quiz_submitted"] = False
                    st.session_state["quiz_result"] = {}
                    for i in range(10):
                        st.session_state.pop(f"quiz_{i}", None)
                except Exception as e:
                    st.error(f"出题失败：{e}")

    quiz = st.session_state.get("quiz")
    if not quiz:
        return
    st.markdown(f"**主题：{quiz.get('topic') or st.session_state.get('quiz_topic', '')}**")
    if quiz.get("sources"):
        st.caption("出题依据：" + "、".join(quiz["sources"]))

    submitted = st.session_state.get("quiz_submitted", False)
    if not submitted:
        for i, q in enumerate(quiz["questions"]):
            st.markdown(f"**第 {i + 1} 题：** {q['question']}")
            st.radio("请选择答案", q["options"], key=f"quiz_{i}",
                     label_visibility="collapsed", index=None)
        if st.button("提交答案", key="submit_quiz"):
            result = {"score": 0, "detail": [], "total": len(quiz["questions"])}
            for i, q in enumerate(quiz["questions"]):
                sel = st.session_state.get(f"quiz_{i}")
                sel_letter = sel.strip()[0].upper() if sel else ""
                ok = sel_letter == q["answer"]
                result["score"] += int(ok)
                result["detail"].append({"selected": sel_letter or "未作答",
                                          "correct": q["answer"], "ok": ok})
            st.session_state["quiz_result"] = result
            st.session_state["quiz_submitted"] = True
            st.rerun()
    else:
        result = st.session_state.get("quiz_result", {})
        st.success(f"得分：{result.get('score', 0)} / {result.get('total', 3)}")
        for i, q in enumerate(quiz["questions"]):
            d = (result.get("detail") or [{}] * 3)[i] if i < len(result.get("detail", [])) else {}
            st.markdown(f"**第 {i + 1} 题：** {q['question']}")
            if d.get("ok"):
                st.markdown("✅ 回答正确")
            else:
                st.markdown(f"❌ 回答错误（你选 {d.get('selected', '未作答')}，正确答案 {q['answer']}）")
            for opt in q["options"]:
                st.caption(opt)
            if q.get("explanation"):
                st.info(q["explanation"])
        if st.button("再测一次", key="reset_quiz"):
            st.session_state["quiz_submitted"] = False
            st.session_state["quiz_result"] = {}
            for i in range(len(quiz["questions"])):
                st.session_state.pop(f"quiz_{i}", None)
            st.rerun()


with tab2:
    st.subheader("知识点讲解")
    st.write("输入一个概念，助手会用结构化方式讲解其定义、要点与应用场景。")
    depth = st.select_slider("讲解深度", ["简明", "标准", "深入"], value="标准")
    example_buttons("explain", [
        "Transformer 注意力机制",
        "过拟合",
        "提示工程",
        "智能体 ReAct",
    ])
    render_chat(
        "explain", "例如：什么是 Transformer 注意力机制？",
        prefix=f"请以「{depth}」的深度，从定义、核心要点、应用场景三个方面讲解：",
    )
    render_quiz()

with tab3:
    st.subheader("习题解析")
    st.write("输入题目，助手会分步给出解题思路，而不是只给答案。")
    example_buttons("exercise", [
        "为什么 RAG 能减少大模型幻觉？",
        "对比向量检索与 BM25 的优缺点",
        "梯度下降与反向传播是什么关系？",
        "解释准确率、召回率与 F1 的区别",
    ])
    render_chat(
        "exercise", "例如：请解析这道关于向量检索的题目…",
        prefix="请分步讲解这道题的解题思路，并说明用到的知识点：",
    )
