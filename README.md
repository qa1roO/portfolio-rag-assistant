# DS Portfolio Assistant

RAG-сервис для ответов на вопросы по резюме и проектам. Ассистент читает `.txt`/`.md` файлы из `data/`, ищет релевантные фрагменты через Hugging Face embeddings + Chroma и генерирует ответ. 

**Стек:** Python, FastAPI, LangChain, Chroma, HuggingFace, Docker.

## Запуск

```bash
git clone <repo-url>
cd portfolio-rag-assistant

python -m venv venv
```

Windows:

```powershell
.\venv\Scripts\activate
copy .env.example .env
```

macOS/Linux:

```bash
source venv/bin/activate
cp .env.example .env
```


```bash
pip install -e .
uvicorn app.main:app --reload
```

Swagger UI:

```text
http://127.0.0.1:8000/docs
```

## Docker

```bash
docker build -t ds-portfolio-assistant .
docker run --rm -p 8000:8000 --env-file .env ds-portfolio-assistant
```
