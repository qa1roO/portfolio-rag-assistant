from functools import lru_cache
import os
from pathlib import Path

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEndpointEmbeddings

from app.file_loader import load_portfolio_documents

DATA_DIR = Path("data")
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


@lru_cache(maxsize=1)
def get_documents():
    return tuple(load_portfolio_documents(DATA_DIR))


@lru_cache(maxsize=1)
def get_vector_store():
    documents = list(get_documents())
    if not documents:
        raise RuntimeError("В папке data нет документов для поиска.")

    try:
        embeddings = HuggingFaceEndpointEmbeddings(
            model=os.getenv("HUGGINGFACE_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL),
            task="feature-extraction",
            provider=os.getenv("HUGGINGFACE_PROVIDER", "auto"),
        )
        return Chroma.from_documents(documents=documents, embedding=embeddings)
    except Exception as exc:
        raise RuntimeError("Не удалось построить векторный индекс через Hugging Face.") from exc


def retrieve_documents(question, k=4):
    fetch_k = int(os.getenv("RETRIEVAL_FETCH_K", 12))
    return get_vector_store().max_marginal_relevance_search(
        question,
        k=k,
        fetch_k=fetch_k,
    )
