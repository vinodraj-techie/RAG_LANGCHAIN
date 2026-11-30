
from langchain_chroma import Chroma

from src.config import CHROMA_DB_DIR
from src.embedding import load_embedding_model
from src.retrieval import retrieve_documents
from src.prompt import create_prompt
from src.llm import load_llm, generate_answer


# Load embedding model
print("Loading embedding model...")
embedding_model = load_embedding_model()


# Connect to existing ChromaDB
print("\nConnecting to ChromaDB...")

vector_store = Chroma(
    collection_name="advanced_rag",
    embedding_function=embedding_model,
    persist_directory=str(CHROMA_DB_DIR)
)

print("Total records:", vector_store._collection.count())


# Load Gemini
print("\nLoading Gemini...")
llm = load_llm()


print("\n===== RAG QUESTION ANSWERING SYSTEM =====")

while True:

    question = input("\nAsk a question (type 'exit' to quit): ")

    if question.strip().lower() == "exit":
        print("Exiting...")
        break

    if not question.strip():
        print("Please enter a valid question.")
        continue

    # Step 1: Retrieve relevant chunks
    print("\nRetrieving relevant documents...")

    retrieved_docs = retrieve_documents(
        vector_store,
        question
    )

    if not retrieved_docs:
        print("No relevant documents found.")
        continue

    # Step 2: Build context
    context = "\n\n".join(
        doc.page_content for doc in retrieved_docs
    )

    # Step 3: Build prompt
    prompt = create_prompt(
        context,
        question
    )

    # Step 4: Generate answer
    print("\nGenerating answer...")

    answer = generate_answer(
        llm,
        prompt
    )

    print("\n===== ANSWER =====")
    print(answer)
