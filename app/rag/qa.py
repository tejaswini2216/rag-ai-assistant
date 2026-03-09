from app.rag.llm import ask_llm


def build_prompt(question: str, contexts: list) -> str:
    context_text = "\n\n".join(
        [f"Source: {c['source']}\n{c['text']}" for c in contexts]
    )

    return f"""
Use the context below to answer the question.
If the answer is not present in the context, say you do not know.

Context:
{context_text}

Question:
{question}
"""


async def answer_question(question: str, retriever, top_k: int):
    contexts = retriever.search(question, top_k=top_k)
    prompt = build_prompt(question, contexts)
    answer = await ask_llm(prompt)
    return answer, contexts