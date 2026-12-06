# Multi-Document Conversational Question Answering System

A Retrieval-Augmented Generation (RAG) application that allows users to upload multiple PDF documents and interact with them through a conversational AI interface. The application retrieves relevant document content using semantic similarity search and generates context-aware responses using Google Gemini.

## Overview

This project implements an end-to-end RAG pipeline using LangChain and LangGraph. Users can upload multiple PDF documents, ask questions about their contents, and receive answers grounded in the uploaded knowledge base.

The application also provides document-level and page-level source attribution to help users identify where retrieved information originated.

## Features

- **Multiple PDF Uploads:** Upload multiple PDF documents for a single knowledge base.
- **Automated Document Processing:** Extract text from uploaded PDFs using PyPDFDirectoryLoader.
- **Recursive Text Chunking:** Split documents into manageable chunks with configurable overlap.
- **Semantic Embeddings:** Generate document embeddings using the BAAI/bge-m3 embedding model.
- **Vector Storage:** Store document embeddings using LangChain's InMemoryVectorStore.
- **Similarity-Based Retrieval:** Retrieve the three most relevant document chunks for a given query.
- **Conversational AI:** Interact with uploaded documents through a chatbot interface.
- **Agent-Based Retrieval:** Use LangChain agents and LangGraph to orchestrate retrieval and response generation.
- **Conversation Memory:** Maintain conversational context using LangGraph's InMemorySaver.
- **Source Attribution:** Include document filenames and page numbers in retrieved context.

## Architecture

The application follows a Retrieval-Augmented Generation pipeline.

### 1. Document Ingestion
Users upload one or more PDF documents through the Streamlit interface. PyPDFDirectoryLoader extracts their textual content and associated metadata.

### 2. Text Splitting
The extracted documents are divided into smaller chunks using RecursiveCharacterTextSplitter.

Configuration:
- Chunk size: 1000 characters
- Chunk overlap: 200 characters

### 3. Embedding Generation
The document chunks are converted into vector representations using the BAAI/bge-m3 embedding model through HuggingFaceEmbeddings.

### 4. Vector Storage
The generated embeddings and corresponding document chunks are stored in LangChain's InMemoryVectorStore.

### 5. Retrieval
When a user submits a query, the agent invokes the `retrieve_context` tool.

The tool:
- Performs semantic similarity search.
- Retrieves the top 3 relevant chunks.
- Extracts the source filename and page number from document metadata.
- Returns the retrieved content along with its source information.

### 6. Response Generation
The retrieved context is passed to Google Gemini, which generates a response based on the available document information.

The system prompt instructs the agent to:
- Always retrieve relevant context before answering.
- Answer using the uploaded knowledge base.
- Indicate when the available information is insufficient.
- Provide document names and page numbers.

### 7. Conversational Memory
LangGraph's InMemorySaver maintains conversation state across agent invocations using a thread identifier.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Interactive chatbot interface |
| LangChain | Document processing, tools and agent implementation |
| LangGraph | Agent orchestration and conversation checkpointing |
| Google Gemini | Large Language Model |
| Hugging Face | Embedding model integration |
| BAAI/bge-m3 | Semantic embedding generation |
| InMemoryVectorStore | Vector storage and similarity search |
| PyPDFDirectoryLoader | PDF document loading |

## Project Structure

```text
Multi-Document-RAG/
│
├── app.py
├── documents/
├── assets/
│   ├── architecture.png
│   └── application.png
│
├── .env.example
├── .gitignore
├── requirements.txt
├── pyproject.toml
├── uv.lock
└── README.md
```

## Installation and Setup

### Prerequisites

- Python 3.10 or later
- uv package manager
- Google Gemini API key
- Internet connection for downloading the embedding model

### 1. Clone the repository

```bash
git clone <YOUR_REPOSITORY_URL>
cd Multi-Document-RAG
```

### 2. Create a virtual environment

```bash
uv venv
```

Activate the environment:

**Linux/macOS:**
```bash
source .venv/bin/activate
```

**Windows:**
```powershell
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
uv sync
```

Alternatively, if using requirements.txt:

```bash
uv pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root directory.

```env
GOOGLE_API_KEY=your_google_gemini_api_key
```

You can obtain an API key through Google AI Studio.

### 5. Run the application

```bash
uv run streamlit run app.py
```

The application will open in your browser.

## Embedding Model

This project uses **BAAI/bge-m3**, a multilingual embedding model developed by the Beijing Academy of Artificial Intelligence.

The model is automatically downloaded from Hugging Face when the application is executed for the first time.

Model repository: https://huggingface.co/BAAI/bge-m3

The downloaded model is cached locally and reused during subsequent executions.

## Current Limitations

- Supports PDF documents only.
- Uses in-memory vector storage; embeddings are not persisted between application restarts.
- Retrieval is limited to the top 3 chunks.
- Conversation memory is maintained in memory and is not persistent across application restarts.
- Retrieval quality depends on document quality, chunking configuration and embedding performance.
- Scanned PDFs requiring OCR are not explicitly supported.
- The application has limited error handling for invalid documents and API failures.

## Future Improvements

Potential areas for further development include:

- Persistent vector databases such as ChromaDB or FAISS.
- Hybrid search combining semantic and keyword retrieval.
- Cross-encoder reranking for improved retrieval relevance.
- Query transformation and multi-query retrieval.
- RAG evaluation using metrics such as faithfulness, answer relevancy and context precision.
- Improved document management and session isolation.
- Support for additional document formats.
- More robust citation validation.

## License

This project is open-source. Add an appropriate license if you intend to permit reuse and redistribution.