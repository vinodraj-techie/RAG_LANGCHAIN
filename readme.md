
# RAG LangChain – Document Question Answering System

A Retrieval-Augmented Generation (RAG) application built using Python, LangChain, ChromaDB, Hugging Face embeddings, Google Gemini, and Streamlit.

The application allows users to upload and process PDF documents, retrieve relevant information using semantic similarity search, and generate context-aware answers using a Large Language Model.

## Features

- PDF document ingestion
- Text extraction from PDF documents
- Recursive text chunking
- Semantic embeddings using Hugging Face
- Persistent vector storage using ChromaDB
- Similarity-based document retrieval
- Context-grounded answer generation using Gemini
- Interactive Streamlit interface
- Source document and page attribution (to be implemented)

## Tech Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| RAG Framework | LangChain |
| PDF Processing | PyPDF |
| Text Splitting | RecursiveCharacterTextSplitter |
| Embedding Model | all-MiniLM-L6-v2 |
| Vector Database | ChromaDB |
| LLM | Google Gemini |
| Frontend | Streamlit |

## Project Structure

```text
RAG_LANGCHAIN/
│
├── documents/
│   └── raw/
│       └── *.pdf
│
├── storage/
│   └── chroma_db/
│
├── src/
│   ├── config.py
│   ├── ingestion.py
│   ├── chunking.py
│   ├── embedding.py
│   ├── vector_store.py
│   ├── retrieval.py
│   ├── prompt.py
│   ├── llm.py
│   └── main.py
│
├── tests/
│   └── test_retrieval_eval.py
│
├── app.py
├── ingest.py
├── requirements.txt
├── .env.example
├── .gitignore
└── readme.md
```

## How the RAG Pipeline Works

1. Document Ingestion:
   PDF files are loaded and their text is extracted.

2. Text Chunking:
   Extracted text is divided into smaller chunks using RecursiveCharacterTextSplitter.

3. Embedding Generation:
   Each chunk is converted into a numerical vector using a Hugging Face embedding model.

4. Vector Storage:
   Generated embeddings and their associated text are stored in ChromaDB.

5. Retrieval:
   When a user submits a question, the system searches for semantically similar document chunks.

6. Answer Generation:
   Retrieved context is passed to Google Gemini to generate an answer.

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/vinodraj-techie/RAG_LANGCHAIN.git

cd RAG_LANGCHAIN
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file in the project root.

Copy the contents of `.env.example` into `.env`.

Add your Google Gemini API key and a currently supported Gemini model name.

### 5. Add PDF Documents

Place your PDF documents inside:

```text
documents/raw/
```

### 6. Run Document Ingestion

Execute:

```bash
python ingest.py
```

This will:

- Load PDF documents.
- Extract text from pages.
- Split documents into chunks.
- Generate embeddings.
- Store the chunks in ChromaDB.

### 7. Launch the Application

```bash
streamlit run app.py
```

Open the local URL displayed in your terminal.

## Configuration

The main configuration settings are available in:

```text
src/config.py
```

You can configure:

- Chunk size
- Chunk overlap
- Number of retrieved documents
- Embedding model
- ChromaDB storage location
- Gemini model

## Current Limitations

- Retrieval currently relies on semantic similarity search.
- Retrieval quality depends on document quality and chunking strategy.
- Answer quality depends on the relevance of retrieved context.
- The evaluation pipeline and advanced retrieval improvements are being developed.

## Future Improvements

- Relevance-score filtering
- Source citations with document names and page numbers
- Chat history and conversational memory
- Retrieval configuration controls
- Advanced RAG evaluation metrics

## Disclaimer

This project is developed for learning and experimentation with Retrieval-Augmented Generation and agentic AI concepts.

The accuracy of generated answers depends on document quality, retrieval performance, and the language model.

## Author

Developed as a hands-on project to understand and implement Retrieval-Augmented Generation using Python and LangChain.
