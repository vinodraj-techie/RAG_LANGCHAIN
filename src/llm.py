
import logging

from langchain_google_genai import ChatGoogleGenerativeAI

from src.config import (
    GOOGLE_API_KEY,
    GOOGLE_MODEL
)


logger = logging.getLogger(__name__)


def load_llm():

    if not GOOGLE_API_KEY:
        raise ValueError("GOOGLE_API_KEY is missing from .env")

    if not GOOGLE_MODEL:
        raise ValueError("GOOGLE_MODEL is missing from .env")

    try:
        logger.info("Loading Gemini model: %s", GOOGLE_MODEL)

        llm = ChatGoogleGenerativeAI(
            model=GOOGLE_MODEL,
            google_api_key=GOOGLE_API_KEY,
            temperature=0.2,
            max_retries=2,
            timeout=60
        )

        logger.info("Gemini model initialized successfully.")

        return llm

    except Exception:
        logger.exception("Failed to initialize Gemini model.")
        raise


def generate_answer(llm, prompt):

    if not prompt or not str(prompt).strip():
        raise ValueError("Prompt cannot be empty.")

    try:
        logger.info("Generating answer using Gemini...")

        response = llm.invoke(prompt)

        content = response.content

        if isinstance(content, str):
            answer = content.strip()

        elif isinstance(content, list):
            text_blocks = [
                block["text"]
                for block in content
                if isinstance(block, dict)
                and block.get("type") == "text"
                and isinstance(block.get("text"), str)
            ]

            answer = "\n".join(text_blocks).strip()

        else:
            answer = str(content).strip()

        if not answer:
            raise ValueError("Gemini returned an empty response.")

        logger.info("Answer generated successfully.")

        return answer

    except Exception:
        logger.exception("Failed to generate answer.")
        raise
