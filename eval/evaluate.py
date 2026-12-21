"""自动评测脚本：覆盖有 RAG / 无 RAG 两组对照。

指标定义（均为可计算指标）：
1. 关键词命中率：回答中包含预期关键词的比例（衡量内容正确性）
2. 来源命中率：回答标注的来源与预期资料一致的比例（衡量检索准确性，仅 RAG 组）
3. 失败拒答率：对资料中没有答案的问题，正确表明"未找到"的比例（衡量忠实度）

运行方式：
    python eval/evaluate.py
输出：eval/results.csv 与 eval/results.png，全部可由本脚本复现。
"""
import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from config import EVAL_DIR, CHROMA_DIR
from data_loader import load_all_documents
from rag import answer, build_index

# 中文字体设置，避免图表方块字
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def build_or_load_collection():
    """若向量库不存在则自动构建，保证脚本可独立复现。"""
    import chromadb
    from chromadb.config import Settings
    client = chromadb.PersistentClient(
        path=str(CHROMA_DIR), settings=Settings(anonymized_telemetry=False)
    )
    try:
        coll = client.get_collection("course_kb")
        if coll.count() > 0:
            return coll
    except Exception:
        pass
    chunks = load_all_documents()
    return build_index(chunks, rebuild=True)


def keyword_hit(answer_text: str, keywords: list[str]) -> bool:
    """关键词命中：任意关键词出现在回答中即算命中。"""
    return any(k.lower() in answer_text.lower() for k in keywords)


def refusal_hit(answer_text: str) -> bool:
    """失败问题正确拒答：回答中包含明确的未找到信号。"""
    signals = ["未找到", "没有找到", "资料中", "没有提及", "未提及", "不包含", "无法回答", "没有相关"]
    return any(s in answer_text for s in signals)


def run_group(name: str, cases: list[dict], collection, use_rag: bool, model: str) -> list[dict]:
    """跑一组评测，返回逐条结果。"""
    rows = []
    for case in cases:
        t0 = time.time()
        res = answer(case["question"], collection if use_rag else None,
                     use_rag=use_rag, model=model)
        latency = time.time() - t0
        text = res["answer"]
        is_failure = case["category"] == "failure"

        if is_failure:
            correct = refusal_hit(text)
            kw_hit = False
        else:
            kw_hit = keyword_hit(text, case["keywords"])
            correct = kw_hit
        src_hit = (case["expected_source"] in res["sources"]) if (use_rag and case["expected_source"]) else None

        rows.append({
            "group": name, "id": case["id"], "category": case["category"],
            "question": case["question"], "answer": text,
            "keyword_hit": int(kw_hit), "source_hit": int(src_hit) if src_hit is not None else None,
            "correct": int(correct), "latency_s": round(latency, 2),
        })
        print(f"[{name}] {case['id']} 正确={correct} 耗时={latency:.1f}s")
    return rows


def summarize(rows: list[dict], group: str) -> dict:
    """汇总一组指标。"""
    g = [r for r in rows if r["group"] == group]
    normal = [r for r in g if r["category"] != "failure"]
    failure = [r for r in g if r["category"] == "failure"]
    return {
        "group": group,
        "关键词命中率": round(sum(r["keyword_hit"] for r in normal) / max(len(normal), 1), 3),
        "来源命中率": round(
            sum((r["source_hit"] or 0) for r in normal) / max(len(normal), 1), 3
        ),
        "失败拒答率": round(sum(r["correct"] for r in failure) / max(len(failure), 1), 3),
        "平均响应时间(s)": round(sum(r["latency_s"] for r in g) / max(len(g), 1), 2),
    }


def main():
    parser = argparse.ArgumentParser(description="课程学习助手自动评测")
    parser.add_argument("--model", default="qwen:1.8b",
                        help="评测所用模型，默认 qwen:1.8b（轻量快速）；可传 qwen3.5-9b-local")
    args = parser.parse_args()

    EVAL_DIR.mkdir(exist_ok=True)
    cases = json.loads((EVAL_DIR / "eval_set.json").read_text(encoding="utf-8"))
    print(f"加载评测集：{len(cases)} 条，评测模型：{args.model}")
    collection = build_or_load_collection()

    print("\n=== 对照组：无 RAG ===")
    rows_a = run_group("无RAG", cases, collection, use_rag=False, model=args.model)
    print("\n=== 实验组：有 RAG ===")
    rows_b = run_group("有RAG", cases, collection, use_rag=True, model=args.model)

    all_rows = rows_a + rows_b
    pd.DataFrame(all_rows).to_csv(EVAL_DIR / "results.csv", index=False, encoding="utf-8-sig")

    summary = pd.DataFrame([summarize(all_rows, "无RAG"), summarize(all_rows, "有RAG")])
    summary.to_csv(EVAL_DIR / "summary.csv", index=False, encoding="utf-8-sig")
    print("\n=== 指标汇总 ===")
    print(summary.to_string(index=False))

    # 结果图：两组核心指标对比
    metrics = ["关键词命中率", "失败拒答率", "来源命中率"]
    x = range(len(metrics))
    w = 0.35
    fig, ax = plt.subplots(figsize=(8, 5))
    a = [summary.loc[0, m] for m in metrics]
    b = [summary.loc[1, m] for m in metrics]
    ax.bar([i - w/2 for i in x], a, w, label="无 RAG")
    ax.bar([i + w/2 for i in x], b, w, label="有 RAG")
    ax.set_xticks(list(x)); ax.set_xticklabels(metrics)
    ax.set_ylim(0, 1.05); ax.set_ylabel("指标值")
    ax.set_title("有 / 无 RAG 消融实验结果对比")
    ax.legend(); ax.grid(axis="y", alpha=0.3)
    for i, v in enumerate(a):
        ax.text(i - w/2, v + 0.02, f"{v:.2f}", ha="center", fontsize=9)
    for i, v in enumerate(b):
        ax.text(i + w/2, v + 0.02, f"{v:.2f}", ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(EVAL_DIR / "results.png", dpi=150)
    print(f"\n结果已保存：{EVAL_DIR/'results.csv'}, {EVAL_DIR/'summary.csv'}, {EVAL_DIR/'results.png'}")


if __name__ == "__main__":
    main()
