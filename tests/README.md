# Intelligent Research & Knowledge Assistant

## 1. Project Overview

The **Intelligent Research & Knowledge Assistant** is an AI-powered application that allows users to upload PDF documents, ask questions about their content, and receive answers supported by relevant sources.

The system uses a **Hybrid Retrieval-Augmented Generation (RAG)** approach to improve information retrieval and answer accuracy.

It combines semantic search, keyword-based search, reranking, multi-hop retrieval, and source verification.

## 2. Main Features

- **PDF Processing:** Extracts text from PDF documents using PyMuPDF and OCR.
- **Text Chunking:** Splits extracted text into smaller overlapping chunks.
- **Text Embeddings:** Converts text chunks into numerical vectors using Sentence Transformers.
- **Vector Database:** Stores and retrieves embeddings using Qdrant.
- **Keyword Search:** Uses BM25 to retrieve relevant text based on keywords.
- **Hybrid Search:** Combines semantic and keyword search using Reciprocal Rank Fusion (RRF).
- **Cross-Encoder Reranking:** Reorders retrieved results based on their relevance to the question.
- **Multi-Hop Retrieval:** Decomposes complex questions into smaller sub-questions and retrieves information for each one.
- **Answer Generation:** Uses the local Qwen2.5:3b model through Ollama to generate answers.
- **Source Verification:** Checks whether generated claims are supported by the retrieved document content.
- **LangGraph Workflow:** Organizes the retrieval, answer generation, and verification stages.
- **Streamlit Interface:** Provides an interactive user interface.

## 3. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Streamlit | User interface |
| PyMuPDF | PDF text extraction |
| Tesseract OCR | Text extraction from scanned pages |
| Sentence Transformers | Text embeddings |
| Qdrant | Vector database |
| BM25 | Keyword-based retrieval |
| Reciprocal Rank Fusion | Hybrid search |
| Cross-Encoder | Result reranking |
| Ollama | Local language model execution |
| Qwen2.5:3b | Answer generation and verification |
| LangGraph | Workflow orchestration |

## 4. System Architecture

The system follows this pipeline:

1. User uploads a PDF document.
2. The system extracts text from the document.
3. Extracted text is divided into overlapping chunks.
4. Each chunk is converted into an embedding.
5. Embeddings are stored in Qdrant.
6. BM25 creates a keyword-based search index.
7. The user enters a question.
8. Hybrid Search retrieves relevant chunks using semantic and keyword search.
9. Reciprocal Rank Fusion combines the retrieval results.
10. Cross-Encoder reranks the retrieved chunks.
11. Multi-Hop Retrieval decomposes complex questions when needed.
12. Ollama generates an answer using the retrieved context.
13. Source Verification checks the answer against the available evidence.
14. The application displays the answer and its supporting source pages.

## 5. Project Structure

```text
Intelligent-Research-Assistant/
│
├── app/
│   ├── main.py
│   ├── pdf_processor.py
│   ├── chunker.py
│   ├── embedder.py
│   ├── vector_store.py
│   ├── llm.py
│   ├── bm25_search.py
│   ├── hybrid_search.py
│   ├── reranker.py
│   ├── multi_hop.py
│   ├── source_verifier.py
│   └── workflow.py
│
├── data/
│   ├── pdfs/
│   ├── processed/
│   └── qdrant_db/
│
├── tests/
│
├── requirements.txt
├── README.md
└── .gitignore
```

## 6. Installation

### Step 1: Clone the repository

```bash
git clone <repository-url>
cd Intelligent-Research-Assistant
```

### Step 2: Create a virtual environment

```bash
python -m venv .venv
```

### Step 3: Activate the environment

**Windows PowerShell:**

```powershell
.\.venv\Scripts\Activate.ps1
```

### Step 4: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 5: Install and run Ollama

Install Ollama and download the required model:

```bash
ollama pull qwen2.5:3b
```

Make sure Ollama is running before starting the application.

## 7. Running the Application

From the project root directory, execute:

```bash
python -m streamlit run app/main.py
```

The application will open in your browser.

## 8. How to Use

1. Open the application.
2. Upload a PDF document.
3. Wait for the document processing and indexing stages to finish.
4. Enter a question related to the uploaded document.
5. View the generated answer.
6. Review the retrieved sources and page numbers.
7. Check the source verification results to understand whether the answer claims are supported by the document.

## 9. Retrieval Methods

### Semantic Search
Uses embeddings to find text with similar meanings, even when the exact keywords are different.

### BM25 Search
Retrieves relevant documents based on keyword matching.

### Hybrid Search
Combines semantic search and BM25 to improve retrieval coverage.

### Reciprocal Rank Fusion (RRF)
Combines the rankings from different retrieval methods into one ranked list.

### Cross-Encoder Reranking
Evaluates the relevance between the question and retrieved chunks to improve their ordering.

### Multi-Hop Retrieval
Breaks complex questions into smaller questions and retrieves relevant information for each part.

## 10. Answer Generation and Verification

The application uses the Qwen2.5:3b model locally through Ollama.

The retrieved document chunks are provided as context to generate answers.

The Source Verification component evaluates the generated factual claims against the retrieved evidence and identifies their support status.

## 11. Project Goal

The main goal of this project is to build an intelligent research assistant that helps users search and understand information inside PDF documents efficiently, while providing relevant sources and an additional verification stage to improve answer reliability.

---

**Project Name:** Intelligent Research & Knowledge Assistant  
**Category:** Generative AI / Retrieval-Augmented Generation (RAG)
## Notes

-The LLM runs locally using Ollama.
-The current configuration uses CPU execution for Qwen2.5:3b.
-Embedding and reranking models may be downloaded automatically on first use.
-Uploaded PDFs and the local Qdrant database are not included in the repository.