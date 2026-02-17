import os
from typing import List, Dict
from openai import OpenAI

DEFAULT_MODEL = "gpt-4o-mini"


def get_openai_client() -> OpenAI:
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "OPENAI_API_KEY is not set.\n"
            "Set it like:\n"
            "  export OPENAI_API_KEY='sk-...'\n"
            "Then restart Streamlit."
        )
    return OpenAI(api_key=api_key)


def build_context(results: List[Dict], top_n: int = 3) -> str:
    if not results:
        return "No relevant foods were found in the database."

    lines = ["Retrieved foods from the database:"]
    for i, r in enumerate(results[:top_n], 1):
        score = float(r.get("similarity_score", 0.0)) * 100
        lines.append(
            f"{i}) {r.get('food_name','Unknown')} | "
            f"{r.get('cuisine_type','Unknown')} | "
            f"{r.get('food_calories_per_serving','N/A')} cal | "
            f"{score:.1f}% match"
        )
    return "\n".join(lines)


def generate_rag_answer(client: OpenAI, query: str, results: List[Dict], model: str = DEFAULT_MODEL) -> str:
    context = build_context(results, top_n=3)

    prompt = f"""You are a friendly food recommendation assistant.
Use ONLY the retrieved foods below. Do not invent foods not in the list.

User request: "{query}"

{context}

Write a short, helpful response that:
- recommends 2–3 items from the retrieved list
- explains why they match
- mentions cuisine/calories when useful
"""

    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "You help users pick foods based on a database."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.5,
        max_tokens=350,
    )

    text = resp.choices[0].message.content.strip()
    return text if text else "I couldn’t generate a response. Try another query."
