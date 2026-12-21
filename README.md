# 课程学习助手：基于本地 Ollama 与 RAG 的《人工智能及其应用》学习辅助系统

本项目为浙江树人学院《人工智能及其应用》研究生课程期末大作业。

面向课程学习场景，构建了一个带 Web 交互界面的大模型应用系统。系统以课程资料为知识库，采用 RAG（检索增强生成）技术提供有据可依的问答，并支持知识点讲解与习题解析。项目使用本地 Ollama 模型，无需云端 API 费用。

## 环境依赖

- Python 3.10+（本项目在 3.13 下验证）
- Ollama 0.40+（[https://ollama.com](https://ollama.com)）
- 模型：`qwen3.5-9b-local`（生成）、`nomic-embed-text`（向量化）

## 启动步骤

1. 安装 Python 依赖：

   ```bash
   pip install -r requirements.txt
   ```

2. 准备模型（首次运行）：

   ```bash
   ollama pull qwen3.5-9b-local
   ollama pull nomic-embed-text
   ```

3. 放入课程资料：把课件/教材/笔记（txt / docx / pdf）复制到 `data/raw/`。

4. 启动 Web 界面：

   ```bash
   cd src
   streamlit run app.py
   ```

   浏览器访问终端显示的地址（默认 http://localhost:8501）。首次使用请在侧边栏点击「构建知识库」。

5. 运行自动评测（可选）：

   ```bash
   # 默认用轻量模型 qwen:1.8b（快）
   python eval/evaluate.py
   # 用主力模型评测（更准，耗时更长）
   python eval/evaluate.py --model qwen3.5-9b-local
   ```

   结果输出到 `eval/results.csv`、`eval/summary.csv` 和 `eval/results.png`。
   评测含"有 RAG / 无 RAG"两组对照，共 44 次调用。

## 功能说明

系统包含 3 个可独立演示的核心功能模块：

1. **知识库问答**：基于课程资料检索增强生成，答案标注资料来源。
2. **知识点讲解**：按简明/标准/深入三个深度，结构化讲解概念。
3. **习题解析**：分步给出解题思路，而非只给答案。

侧边栏提供「有/无 RAG」开关，可现场演示消融对照。

也支持通过 URL 参数直接提问（便于演示或分享示例问题）：

```
http://localhost:8501/?q=RAG 的基本流程是什么？
```

## 目录结构

```
ai-course-assistant/
├── src/                    # 源代码
│   ├── config.py           # 全局配置（模型、参数、路径）
│   ├── data_loader.py      # 资料加载与切分
│   ├── rag.py              # 向量库、检索、问答核心
│   └── app.py              # Streamlit Web 界面
├── data/
│   ├── raw/                # 原始课程资料（用户放入）
│   └── chroma_db/          # 向量库持久化目录
├── eval/
│   ├── eval_set.json       # 22 条评测样本（正常/边界/失败）
│   ├── evaluate.py         # 自动评测与消融实验脚本
│   └── results.*           # 评测结果（脚本生成）
├── requirements.txt        # 依赖清单
└── README.md               # 本文件
```

## 技术选型

- **生成模型**：Ollama 本地部署 qwen3.5-9b-local，数据不出本机、无 Token 费用。
- **向量模型**：nomic-embed-text，轻量且中文效果可接受。
- **向量库**：ChromaDB，本地持久化、易于复现。
- **Web 框架**：Streamlit，快速构建可交互界面。

备选方案取舍：云端 API（如 GPT）效果可能更好，但需费用且数据外传，不符合课程"可控可复现"要求；纯关键词检索（BM25）无需向量模型，但无法捕捉语义相似，故未采用。

## AI 使用声明

本项目使用 AI 编程助手 WorkBuddy（桌面版 5.13.2）辅助进行技术方案讨论、代码骨架编写、调试分析与文档初稿整理；本人负责确定选题与功能设计、环境准备、GitHub 仓库创建与提交、按 README 复现运行、核对评测数据及最终修改。代表性提示词与核验过程详见实验报告第五节。
