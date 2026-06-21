from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

SUPPORTED_EXTENSIONS = {".md", ".txt"}


def load_portfolio_documents(data_dir="data"):
    root = Path(data_dir)
    if not root.exists():
        return []

    documents = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue

        content = path.read_text(encoding="utf-8").strip()
        if not content:
            continue

        title = get_document_title(content, path)
        documents.append(
            Document(
                page_content=content,
                metadata={"source": path.name, "path": str(path), "title": title},
            )
        )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=900,
        chunk_overlap=150,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    for chunk in chunks:
        source = chunk.metadata.get("source", "unknown")
        title = chunk.metadata.get("title", source)
        chunk.page_content = f"Источник: {source}\nДокумент: {title}\n\n{chunk.page_content}"

    return chunks


def get_document_title(content, path):
    for line in content.splitlines():
        line = line.strip()
        if line.startswith("#"):
            return line.lstrip("#").strip()
        if line:
            return line

    return path.stem
