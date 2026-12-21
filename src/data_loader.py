"""课程资料加载与切分。

支持 pdf / docx / txt 三种格式，把长文档切成带重叠的片段，
便于后续向量化与检索。这是 RAG 的第一步（数据 ingestion）。
"""
from pathlib import Path

from config import DATA_RAW, CHUNK_SIZE, CHUNK_OVERLAP


def load_txt(path: Path) -> str:
    """读取纯文本文件，尝试多种常见编码。"""
    for enc in ("utf-8", "gbk", "utf-16"):
        try:
            return path.read_text(encoding=enc)
        except UnicodeDecodeError:
            continue
    raise UnicodeDecodeError("无法识别文件编码", str(path), 0, 1, "")


def load_docx(path: Path) -> str:
    """读取 Word 文档的正文段落。"""
    from docx import Document

    doc = Document(str(path))
    parts = [p.text for p in doc.paragraphs if p.text.strip()]
    # 同时抽取表格里的文字
    for table in doc.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells:
                parts.append(" | ".join(cells))
    return "\n".join(parts)


def load_pdf(path: Path) -> str:
    """读取 PDF 的每一页文本。"""
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def load_document(path: Path) -> str:
    """按扩展名分派到对应加载器。"""
    suffix = path.suffix.lower()
    if suffix == ".txt":
        return load_txt(path)
    if suffix == ".docx":
        return load_docx(path)
    if suffix == ".pdf":
        return load_pdf(path)
    raise ValueError(f"暂不支持的文件格式: {suffix}")


def split_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """把长文本按字符数切分，相邻片段保留重叠，避免语义被截断。"""
    text = text.replace("\r\n", "\n").strip()
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = end - overlap
    return chunks


def load_all_documents() -> list[dict]:
    """加载 data/raw 下全部资料，返回切分后的片段列表。

    每个片段形如 {"text": ..., "source": 文件名, "chunk_id": 序号}，
    source 用于回答时标注出处，提升可核查性。
    """
    all_chunks = []
    for path in sorted(DATA_RAW.iterdir()):
        if path.suffix.lower() not in {".txt", ".docx", ".pdf"}:
            continue
        text = load_document(path)
        for i, chunk in enumerate(split_text(text)):
            all_chunks.append({"text": chunk, "source": path.name, "chunk_id": i})
    return all_chunks


if __name__ == "__main__":
    chunks = load_all_documents()
    print(f"共加载 {len(chunks)} 个片段")
    for c in chunks[:3]:
        print(f"[{c['source']}#{c['chunk_id']}] {c['text'][:100]}...")
