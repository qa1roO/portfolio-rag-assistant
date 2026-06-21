from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.llm import answer_question


app = FastAPI(title="Portfolio Assistant")


class AskRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=3,
        examples=["Есть ли у кандидата опыт связанный с NLP?"],
    )


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask")
def ask(payload: AskRequest):
    question = payload.question.strip()

    try:
        return answer_question(question)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc