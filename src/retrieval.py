
import re

from rank_bm25 import BM25Okapi
from langchain_core.documents import Document
from sentence_transformers import CrossEncoder


from src.config import (
    TOP_K,
    CANDIDATE_K,
    RERANKER_MODEL
)


# Retrieve more candidates than the final number of results.
CANDIDATE_K = max(TOP_K * 3, 10)

RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

_BM25_CACHE = {}
_RERANKER = None


def tokenize(text):
    """Convert text into lowercase word tokens."""
    return re.findall(r"\b\w+\b", text.lower())


def build_bm25_index(vector_store):
    """Build and cache a BM25 index from ChromaDB."""

    cache_key = id(vector_store)
    record_count = vector_store._collection.count()

    cached = _BM25_CACHE.get(cache_key)

    if cached and cached["record_count"] == record_count:
        return cached["documents"], cached["bm25"]

    print("Building BM25 index from ChromaDB...")

    stored_data = vector_store.get(
        include=["documents", "metadatas"]
    )

    documents = []

    for content, metadata in zip(
        stored_data["documents"],
        stored_data["metadatas"]
    ):
        if content:
            documents.append(
                Document(
                    page_content=content,
                    metadata=metadata or {}
                )
            )

    if not documents:
        raise ValueError("No documents found in ChromaDB.")

    tokenized_documents = [
        tokenize(doc.page_content)
        for doc in documents
    ]

    bm25 = BM25Okapi(tokenized_documents)

    _BM25_CACHE[cache_key] = {
        "record_count": record_count,
        "documents": documents,
        "bm25": bm25
    }

    print(f"BM25 index created: {len(documents)} documents")

    return documents, bm25


def reciprocal_rank_fusion(
    vector_results,
    bm25_results,
    k=60
):
    """Combine vector and BM25 rankings using RRF."""

    scores = {}
    documents = {}

    for result_list in [vector_results, bm25_results]:

        for rank, doc in enumerate(result_list, start=1):

            doc_id = (
                doc.metadata.get("source", ""),
                doc.metadata.get("page", ""),
                doc.page_content
            )

            scores[doc_id] = scores.get(doc_id, 0) + (
                1 / (k + rank)
            )

            documents[doc_id] = doc

    ranked_ids = sorted(
        scores,
        key=lambda doc_id: scores[doc_id],
        reverse=True
    )

    return [documents[doc_id] for doc_id in ranked_ids]


def load_reranker():
    """Load the cross-encoder model once."""

    global _RERANKER

    if _RERANKER is None:
        print("Loading reranker model...")

        _RERANKER = CrossEncoder(
            RERANKER_MODEL
        )

        print("Reranker model loaded.")

    return _RERANKER


def rerank_documents(query, documents):
    """Score and reorder candidate documents."""

    if not documents:
        return []

    reranker = load_reranker()

    # Each pair contains the question and one document.
    pairs = [
        (query, doc.page_content)
        for doc in documents
    ]

    scores = reranker.predict(pairs)

    scored_documents = list(zip(documents, scores))

    # Sort by relevance score, highest first.
    scored_documents.sort(
        key=lambda item: float(item[1]),
        reverse=True
    )

    print("\nReranking scores:")

    for rank, (doc, score) in enumerate(
        scored_documents,
        start=1
    ):
        print(
            f"{rank}. Score: {float(score):.4f} | "
            f"Source: {doc.metadata.get('source', 'Unknown')}"
        )

    return [
        doc
        for doc, score in scored_documents[:TOP_K]
    ]


def retrieve_documents(vector_store, query):
    """Perform hybrid retrieval followed by reranking."""

    print("\n========== HYBRID RETRIEVAL ==========")

    # 1. Vector search
    vector_results = vector_store.similarity_search(
        query,
        k=CANDIDATE_K
    )

    print(
        f"Vector search returned: {len(vector_results)}"
    )

    # 2. BM25 keyword search
    documents, bm25 = build_bm25_index(vector_store)

    query_tokens = tokenize(query)

    bm25_scores = bm25.get_scores(query_tokens)

    top_indices = sorted(
        range(len(bm25_scores)),
        key=lambda index: bm25_scores[index],
        reverse=True
    )[:CANDIDATE_K]

    bm25_results = [
        documents[index]
        for index in top_indices
        if bm25_scores[index] > 0
    ]

    print(
        f"BM25 search returned: {len(bm25_results)}"
    )

    # 3. Combine results using RRF
    hybrid_results = reciprocal_rank_fusion(
        vector_results,
        bm25_results
    )

    candidates = hybrid_results[:CANDIDATE_K]

    print(
        f"Unique hybrid candidates: {len(candidates)}"
    )

    # 4. Rerank candidates using CrossEncoder
    print("\n========== RERANKING ==========")

    final_results = rerank_documents(
        query,
        candidates
    )

    print(
        f"\nFinal documents selected: {len(final_results)}"
    )

    return final_results
