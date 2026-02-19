# RAG LangGraph Mini Agent

A production-style Retrieval-Augmented Generation (RAG) pipeline implemented using LangGraph, featuring:
- Structured state management
- Conditional agent routing
- Safe abstention behavior
- Faithfulness (groundedness) evaluation
- Minimal implementation with clear separation of concerns

## 🚀 Project Goal
This project demonstrates how to build a grounded, hallucination-aware RAG system using:
- **LangGraph** for agent orchestration
- **FAISS** vector store for semantic retrieval
- **OpenAI embeddings** for document encoding
- **LLM-based generation** (gpt-4o-mini)
- **LLM-as-a-judge** for faithfulness evaluation
- Safe fallback logic for unsupported queries

The system only answers when evidence is retrieved. Otherwise, it returns "I don't know."

## 🧠 Architecture
Pipeline flow:

```code
retrieve → decide
               ↙        ↘
         generate     no_context
             ↓
         evaluate
             ↓
            END
```

**Key Components**
- **Retrieval:** Top-k semantic search using FAISS
- **Generation:** Strict context-grounded prompting
- **Evaluation:** Post-generation faithfulness validation
- **Safe Abstention:** Immediate fallback when context is insufficient


## 🛠 Tech Stack
- Python
- LangGraph
- LangChain
- FAISS
- OpenAI Embeddings
- LLM (gpt-4o-mini)
- dotenv

## Installation
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
## Create .env file:
```bash
OPENAI_API_KEY=your_api_key_here
```
## Run:
```bash
python app.py
```

## Project Structure

```
├── README.md            # Project overview
├── requirements.txt     # Python dependencies
├── .env.example         # Environment variable template
├── app.py               # Entry point (runs the graph pipeline)
└── src/
    ├── __init__.py
    ├── config.py        # Model & configuration settings
    ├── data.py          # Demo knowledge base documents
    └── rag_graph.py     # LangGraph pipeline (retrieve → generate → evaluate)
```