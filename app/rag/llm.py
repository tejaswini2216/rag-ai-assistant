import httpx

from app.config import settings


async def ask_llm(prompt: str) -> str:
    if not settings.OPENAI_API_KEY:
        return "Demo mode: OpenAI API key not set.\n\nRetrieved context:\n" + prompt[:1500]

    headers = {
        "Authorization": f"Bearer {settings.OPENAI_API_KEY}"
    }

    payload = {
        "model": settings.OPENAI_MODEL,
        "messages": [
            {
                "role": "system",
                "content": "Answer only from the provided context. If not found, say you do not know.",
            },
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.2,
    }

    async with httpx.AsyncClient(timeout=60) as client:
        response = await client.post(
            "https://api.openai.com/v1/chat/completions",
            headers=headers,
            json=payload,
        )
        response.raise_for_status()
        data = response.json()
        return data["choices"][0]["message"]["content"]