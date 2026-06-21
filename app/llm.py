import logging
import os
from functools import lru_cache
from typing import Any

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint

from app.search import retrieve_documents


load_dotenv()

logger = logging.getLogger(__name__)

MAX_CONTEXT_DOCS = int(os.getenv("MAX_CONTEXT_DOCS", "5"))
MAX_CHARS_PER_DOC = int(os.getenv("MAX_CHARS_PER_DOC", "2000"))


SYSTEM_PROMPT = """Ты Ассистент по портфолио человека.
Отвечай на русском языке только на основе найденного контекста о резюме и проектах.
Если данных недостаточно, честно скажи, чего не хватает.
Фрагменты контекста отсортированы по релевантности: в первую очередь используй верхние источники.
Не придумывай источники и факты, которых нет в контексте.
"""


def answer_question(question: str) -> dict[str, Any]:
    documents = retrieve_documents(question)

    if not documents:
        raise RuntimeError("Не найдены релевантные документы.")

    selected_documents = documents[:MAX_CONTEXT_DOCS]
    context = format_documents(selected_documents)
    answer = generate_answer(question, context)

    return {
        "question": question,
        "answer": answer,
        "sources": [
            format_source(index, document)
            for index, document in enumerate(selected_documents, start=1)
        ],
    }


def generate_answer(question: str, context: str) -> str:
    try:
        response = get_chat_model().invoke(
            [
                SystemMessage(content=SYSTEM_PROMPT),
                HumanMessage(
                    content=(
                        f"Вопрос: {question}\n\n"
                        f"Контекст:\n{context}\n\n"
                        "Дай краткий конкретный ответ по сути вопроса. "
                        "Не ограничивайся списком источников, если в контексте есть факты для ответа. "
                        "В конце перечисли только источники, которые подтверждают ответ."
                    )
                ),
            ]
        )
        return str(response.content)
    except Exception as exc:
        logger.exception("Hugging Face generation failed")
        raise RuntimeError("Не удалось получить ответ от Hugging Face.") from exc


@lru_cache(maxsize=1)
def get_chat_model() -> ChatHuggingFace:
    if not os.getenv("HUGGINGFACEHUB_API_TOKEN"):
        raise RuntimeError("Не задан HUGGINGFACEHUB_API_TOKEN.")

    endpoint = HuggingFaceEndpoint(
        repo_id=os.getenv("HUGGINGFACE_MODEL", "Qwen/Qwen2.5-7B-Instruct"),
        task="text-generation",
        max_new_tokens=int(os.getenv("HUGGINGFACE_MAX_NEW_TOKENS", "512")),
        do_sample=False,
        repetition_penalty=1.03,
        provider=os.getenv("HUGGINGFACE_PROVIDER", "auto"),
    )

    return ChatHuggingFace(llm=endpoint)


def format_documents(documents: list[Document]) -> str:
    formatted_documents = []

    for index, document in enumerate(documents, start=1):
        source = document.metadata.get("source", "unknown")
        content = document.page_content[:MAX_CHARS_PER_DOC]

        formatted_documents.append(
            f"[Источник {index}: {source}]\n{content}"
        )

    return "\n\n".join(formatted_documents)


def format_source(index: int, document: Document) -> dict[str, str | int]:
    return {
        "id": index,
        "source": document.metadata.get("source", "unknown"),
        "preview": document.page_content[:240].replace("\n", " "),
    }