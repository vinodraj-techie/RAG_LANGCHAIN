
import json
from pathlib import Path

from langchain_chroma import Chroma

from src.config import CHROMA_DB_DIR, TOP_K
from src.embedding import load_embedding_model
from src.retrieval import retrieve_documents


PROJECT_ROOT = Path(__file__).resolve().parent.parent

EVALUATION_FILE = (
    PROJECT_ROOT / "tests" / "evaluation_dataset.json"
)


def load_evaluation_dataset():

    with open(EVALUATION_FILE, "r", encoding="utf-8") as file:
        dataset = json.load(file)

    questions = dataset.get("questions", [])

    if not questions:
        raise ValueError("Evaluation dataset contains no questions.")

    for item in questions:

        if not item.get("question"):
            raise ValueError(
                f"Missing question in evaluation item: {item}"
            )

        if not item.get("expected_sources"):
            raise ValueError(
                f"Missing expected_sources for {item.get('id')}"
            )

    return dataset


def get_filename(source):

    # Handle both Windows and Unix-style paths
    return str(source).replace("\\", "/").rsplit("/", 1)[-1]


def evaluate_retrieval(vector_store, dataset):

    questions = dataset["questions"]

    k = dataset.get("k", TOP_K)

    total_questions = len(questions)
    successful_hits = 0

    print("\n========== RAG RETRIEVAL EVALUATION ==========")

    for item in questions:

        question_id = item["id"]
        query = item["question"]

        expected_sources = {
            filename.lower()
            for filename in item["expected_sources"]
        }

        # Use raw top-K retrieval.
        # This intentionally measures retrieval before
        # relevance-threshold filtering.
        retrieved_docs = retrieve_documents(vector_store, query)

        retrieved_sources = []

        for doc in retrieved_docs:

            source = get_filename(
                doc.metadata.get("source", "Unknown")
            )

            page = doc.metadata.get("page")

            # Convert zero-based page to human-readable page
            if page is not None:
                page = int(page) + 1

            retrieved_sources.append({
                "filename": source,
                "page": page
            })

        retrieved_filenames = {
            source["filename"].lower()
            for source in retrieved_sources
        }

        matched_sources = (
            expected_sources.intersection(retrieved_filenames)
        )

        hit = len(matched_sources) > 0

        if hit:
            successful_hits += 1
            status = "HIT"
        else:
            status = "MISS"

        print(f"\n{question_id}: {status}")
        print(f"Question: {query}")

        print("Expected sources:", ", ".join(expected_sources))

        print("Retrieved results:")

        if retrieved_sources:
            for rank, source in enumerate(
                retrieved_sources,
                start=1
            ):
                print(
                    f"  {rank}. {source['filename']} "
                    f"(Page {source['page']})"
                )
        else:
            print("  No documents retrieved.")

    hit_rate = successful_hits / total_questions

    print("\n========== EVALUATION SUMMARY ==========")

    print(f"Total questions: {total_questions}")
    print(f"Successful hits: {successful_hits}")
    print(f"Misses: {total_questions - successful_hits}")
    print(f"Hit Rate@{k}: {hit_rate:.2%}")

    return hit_rate


def main():

    dataset = load_evaluation_dataset()

    print("Loading embedding model...")
    embedding_model = load_embedding_model()

    print("Connecting to ChromaDB...")

    vector_store = Chroma(
        collection_name="advanced_rag",
        embedding_function=embedding_model,
        persist_directory=str(CHROMA_DB_DIR)
    )

    record_count = vector_store._collection.count()

    print("Total records:", record_count)

    if record_count == 0:
        raise RuntimeError(
            "ChromaDB is empty. Run python ingest.py first."
        )

    evaluate_retrieval(
        vector_store,
        dataset
    )


if __name__ == "__main__":
    main()
