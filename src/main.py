
from langchain_chroma import Chroma

from src.config import CHROMA_DB_DIR
from src.embedding import load_embedding_model
from src.retrieval import retrieve_documents
from src.prompt import create_prompt
from src.llm import load_llm, generate_answer


def initialize_rag():

    print("Loading embedding model...")
    embedding_model = load_embedding_model()

    print("Connecting to ChromaDB...")
    vector_store = Chroma(
        collection_name="advanced_rag",
        embedding_function=embedding_model,
        persist_directory=str(CHROMA_DB_DIR)
    )

    print("Total records:", vector_store._collection.count())

    print("Loading Gemini...")
    llm = load_llm()

    return vector_store, llm


def answer_question(vector_store, llm, question):

    # Step 1: Retrieve relevant documents
    retrieved_docs = retrieve_documents(
        vector_store,
        question
    )

    if not retrieved_docs:
        return "No relevant documents were retrieved."

    # Step 2: Combine retrieved chunks
    context = "\n\n".join(
        doc.page_content for doc in retrieved_docs
    )

    # Step 3: Create prompt
    prompt = create_prompt(
        context,
        question
    )

    # Step 4: Generate answer
    answer = generate_answer(
        llm,
        prompt
    )

    return answer


def main():

    vector_store, llm = initialize_rag()

    print("\n===== ADVANCED RAG APPLICATION =====")

    while True:

        question = input("\nAsk a question (exit to quit): ")

        if question.strip().lower() == "exit":
            print("Goodbye!")
            break

        if not question.strip():
            print("Please enter a question.")
            continue

        print("\nGenerating answer...\n")

        answer = answer_question(
            vector_store,
            llm,
            question
        )

        print("===== ANSWER =====")
        print(answer)


if __name__ == "__main__":
    main()
