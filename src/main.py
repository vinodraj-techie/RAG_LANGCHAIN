
from pathlib import Path

from langchain_chroma import Chroma

from src.config import CHROMA_DB_DIR
from src.embedding import load_embedding_model
from src.retrieval import retrieve_documents
from src.prompt import create_prompt
from src.llm import load_llm, generate_answer


def initialize_rag():
    """Initialize the embedding model, vector database, and LLM."""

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

    print("RAG components initialized successfully.")

    return vector_store, llm


def extract_sources(retrieved_docs):
    """Extract unique source filenames and human-readable page numbers."""

    sources = []
    seen_sources = set()

    for doc in retrieved_docs:
        metadata = doc.metadata or {}

        source_path = metadata.get("source", "Unknown source")
        page_number = metadata.get("page")

        filename = Path(str(source_path)).name

        # PyPDFLoader page numbers start at 0.
        # Convert them to human-readable page numbers.
        if page_number is not None:
            try:
                page_number = int(page_number) + 1
            except (TypeError, ValueError):
                page_number = None

        source_key = (filename, page_number)

        if source_key not in seen_sources:
            seen_sources.add(source_key)

            sources.append({
                "filename": filename,
                "page": page_number
            })

    return sources


def answer_question(vector_store, llm, question):
    """Retrieve relevant documents and generate a grounded answer."""

    if not question or not question.strip():
        return {
            "answer": "Please enter a valid question.",
            "sources": []
        }

    # Step 1: Retrieve relevant documents
    retrieved_docs = retrieve_documents(
        vector_store,
        question
    )

    if not retrieved_docs:
        return {
            "answer": "No relevant documents were retrieved. "
                      "Please try asking a question related to the documents.",
            "sources": []
        }

    # Step 2: Combine retrieved chunks
    context = "\n\n".join(
        doc.page_content for doc in retrieved_docs
    )

    # Step 3: Create the prompt
    prompt = create_prompt(
        context,
        question
    )

    # Step 4: Generate the answer
    answer = generate_answer(
        llm,
        prompt
    )

    # Step 5: Extract source citations
    sources = extract_sources(retrieved_docs)

    return {
        "answer": answer,
        "sources": sources
    }


def main():
    """Run the command-line version of the RAG application."""

    vector_store, llm = initialize_rag()

    print("\n===== ADVANCED RAG APPLICATION =====")

    while True:
        question = input("\nAsk a question (type 'exit' to quit): ")

        if question.strip().lower() == "exit":
            print("Goodbye!")
            break

        if not question.strip():
            print("Please enter a question.")
            continue

        print("\nGenerating answer...\n")

        try:
            result = answer_question(
                vector_store,
                llm,
                question
            )

            print("===== ANSWER =====")
            print(result["answer"])

            print("\n===== SOURCES =====")

            if result["sources"]:
                for source in result["sources"]:
                    if source["page"] is not None:
                        print(
                            f"- {source['filename']} "
                            f"(Page {source['page']})"
                        )
                    else:
                        print(f"- {source['filename']}")
            else:
                print("No sources available.")

        except Exception as error:
            print(f"An error occurred: {error}")


if __name__ == "__main__":
    main()
