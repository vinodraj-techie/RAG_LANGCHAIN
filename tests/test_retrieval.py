
from langchain_chroma import Chroma

from src.config import CHROMA_DB_DIR
from src.embedding import load_embedding_model
from src.retrieval import retrieve_documents


print("Loading embedding model...")
embedding_model = load_embedding_model()


print("\nConnecting to existing ChromaDB...")
vector_store = Chroma(
    collection_name="advanced_rag",
    embedding_function=embedding_model,
    persist_directory=str(CHROMA_DB_DIR)
)


print("\nTotal records in ChromaDB:")
print(vector_store._collection.count())


print("\n===== RAG RETRIEVAL SYSTEM =====")

while True:

    query = input("\nAsk a question (type 'exit' to quit): ")

    if query.lower().strip() == "exit":
        print("Exiting...")
        break

    if not query.strip():
        print("Please enter a valid question.")
        continue

    print("\nSearching relevant documents...")

    results = retrieve_documents(
        vector_store,
        query
    )

    if not results:
        print("No relevant documents found.")
        continue

    print(f"\nRetrieved {len(results)} chunks:")

    for i, doc in enumerate(results, start=1):

        print(f"\n--- Result {i} ---")
        print(doc.page_content)
        print("\nSource:", doc.metadata.get("source"))
        print("Page:", doc.metadata.get("page_label"))
