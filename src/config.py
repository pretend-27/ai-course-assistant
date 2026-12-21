"""项目全局配置。

所有可调整的参数集中在这里，便于复现实验和答辩时说明设计取舍。
"""
from pathlib import Path

# 项目根目录（本文件位于 src/ 下，向上两级即根目录）
ROOT = Path(__file__).resolve().parent.parent

# 数据路径
DATA_RAW = ROOT / "data" / "raw"        # 原始课程资料（pdf/docx/txt）
DATA_PROCESSED = ROOT / "data" / "processed"  # 切分后的文本片段
CHROMA_DIR = ROOT / "data" / "chroma_db"      # 向量库持久化目录

# Ollama 模型配置
LLM_MODEL = "qwen3.5-9b-local"   # 主力生成模型（本地已安装）
EMBED_MODEL = "nomic-embed-text" # 向量化模型（需 pull，见 README）
FALLBACK_LLM = "qwen:1.8b"       # 轻量模型，用于对照实验

# 检索与生成参数
CHUNK_SIZE = 500        # 每个文本片段的字符数
CHUNK_OVERLAP = 80      # 相邻片段的重叠字符数
TOP_K = 4               # 检索返回的最相关片段数
TEMPERATURE = 0.3       # 生成温度，越低越稳定

# 评测输出路径
EVAL_DIR = ROOT / "eval"
