
# Advanced RAG Pipeline with LangChain

An end-to-end Retrieval-Augmented Generation (RAG) application built using LangChain, ChromaDB, Hugging Face embeddings, and Google Gemini.

The application allows users to ask questions about a collection of PDF documents. It retrieves relevant document chunks from a vector database and uses an LLM to generate context-aware answers.

A Streamlit frontend provides an interactive interface for querying the knowledge base.

## Project Overview

This project demonstrates the complete RAG workflow:

1. Load PDF documents.
2. Split documents into smaller chunks.
3. Generate vector embeddings.
4. Store embeddings in ChromaDB.
5. Retrieve relevant chunks based on user queries.
6. Construct prompts using retrieved context.
7. Generate answers using Google Gemini.
8. Display answers through a Streamlit interface.

## Architecture

```text
                 PDF Documents
                       |
                       v
                  Ingestion
                       |
                       v
                    Chunking
                       |
                       v
                   Embeddings
                       |
                       v
                   ChromaDB
                       |
                       |
User Question --------+
       |
       v
   Retrieval
       |
       v
Retrieved Context
       |
       v
  Prompt Creation
       |
       v
  Google Gemini
       |
       v
  Generated Answer
       |
       v
 Streamlit Frontend
```

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| LangChain | RAG application orchestration |
| ChromaDB | Vector database |
| Hugging Face | Local embedding model |
| all-MiniLM-L6-v2 | Text embedding generation |
| Google Gemini | LLM for answer generation |
| PyPDF | PDF document loading |
| Streamlit | Frontend interface |
| Python-dotenv | Environment variable management |

## Project Structure

```text
Advanced_RAG_LangChain/
│
├── documents/
│   └── raw/                 # Input PDF documents
│
├── storage/
│   └── chroma_db/           # Persistent vector database
│
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── ingestion.py
│   ├── chunking.py
│   ├── embeddings.py
│   ├── vector_store.py
│   ├── retrieval.py
│   ├── prompt.py
│   ├── llm.py
│   └── main.py
│
├── tests/
│   ├── test_ingestion.py
│   ├── test_chunking.py
│   ├── test_embeddings.py
│   ├── test_retrieval.py
│   ├── test_llm.py
│   └── test_similarity_scores.py
│
├── app.py
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/Advanced_RAG_LangChain.git

cd Advanced_RAG_LangChain
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root.

Add your Google Gemini API credentials:

```env
GOOGLE_API_KEY=your_google_api_key
GOOGLE_MODEL=your_available_gemini_model
```

Never commit your actual `.env` file or expose your API key.

### 5. Add PDF documents

Place your PDF documents inside:

```text
documents/raw/
```

### 6. Build the vector database

Run the ingestion, chunking, embedding, and vector storage stages using the corresponding project modules.

Ensure that your ChromaDB collection is populated before starting the application.

### 7. Run the Streamlit application

```bash
streamlit run app.py
```

Open the local URL displayed in your terminal, usually:

```text
http://localhost:8501
```

## RAG Configuration

The current project uses the following configuration:

| Parameter | Value |
|---|---|
| Chunk Size | 500 |
| Chunk Overlap | 100 |
| Top K Retrieval | 3 |
| Embedding Model | all-MiniLM-L6-v2 |
| Vector Database | ChromaDB |
| LLM Provider | Google Gemini |

## Current Features

- PDF document ingestion
- Recursive text splitting
- Local embedding generation
- Persistent vector storage
- Semantic similarity search
- Context-based prompt generation
- LLM-powered question answering
- Interactive Streamlit frontend

## Learning Roadmap

Planned improvements:

- Similarity score analysis
- Maximum Marginal Relevance (MMR)
- Metadata filtering
- Query rewriting
- Document reranking
- Context compression
- Retrieval evaluation
- Answer quality evaluation
- Conversational RAG
- Agentic RAG using LangGraph

## Future Enhancements

- Multiple document upload through Streamlit
- Source citations with document names and page numbers
- Chat history and conversational memory
- Retrieval configuration controls
- Advanced RAG evaluation metrics

## Disclaimer

This project is developed for learning and experimentation with Retrieval-Augmented Generation and agentic AI concepts.

The accuracy of generated answers depends on document quality, retrieval performance, and the language model.

## Author

Developed as a hands-on project to understand and implement Retrieval-Augmented Generation using Python and LangChain.
