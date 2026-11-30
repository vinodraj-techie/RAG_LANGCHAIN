
from langchain_google_genai import ChatGoogleGenerativeAI

from src.config import GOOGLE_API_KEY, GOOGLE_MODEL


def load_llm():

    if not GOOGLE_API_KEY:
        raise ValueError("GOOGLE_API_KEY is missing from .env")

    if not GOOGLE_MODEL:
        raise ValueError("GOOGLE_MODEL is missing from .env")

    llm = ChatGoogleGenerativeAI(
        model=GOOGLE_MODEL,
        google_api_key=GOOGLE_API_KEY,
        temperature=0.2
    )

    return llm

def generate_answer(llm, prompt):

    response = llm.invoke(prompt)

    if isinstance(response.content, str):
        return response.content

    if isinstance(response.content, list):
        return "\n".join(
            block["text"]
            for block in response.content
            if block.get("type") == "text"
        )

    return str(response.content)