# 🧠 Modular RAG System

> **Advanced Retrieval-Augmented Generation with Reasoning, Elimination, and Review Modules**

A production-ready RAG system built with a modular architecture. It features eager-loading for fast startups (10-15s), advanced reasoning capabilities ("Thinking Module"), and automated answer quality review.

---

## ✨ Key Features

| Feature                   | Description                                                                                                                                 |
| :------------------------ | :------------------------------------------------------------------------------------------------------------------------------------------ |
| **🚀 Hybrid Retrieval**   | Combines **Vector Search** (Semantic) and **Graph RAG** (Relational) for maximum context coverage.                                          |
| **🤔 Thinking Module**    | Plans the answer strategy _before_ generating text. Identifies if the query is factual, analytical, or comparative and adjusts accordingly. |
| **🧹 Elimination Module** | Intelligently removes irrelevant or duplicate chunks using **MMR (Maximal Marginal Relevance)** to ensure diverse context.                  |
| **✅ Review Module**      | Automatically critiques generated answers for hallucinations, grounding, and completeness.                                                  |
| **💾 History & Memory**   | Maintains conversation context for follow-up questions.                                                                                     |
| **⚡ Eager Loading**      | Heavy models load in the background, allowing the core API to serve requests almost immediately.                                            |

---

## 🛠️ Installation

### Prerequisites

- Python 3.9+
- Microsoft Visual C++ Build Tools (for some dependencies)

### 1. Setup Environment

```bash
# Install dependencies
pip install -r requirements.txt

# Download required spaCy model
python -m spacy download en_core_web_sm
```

### 2. Start the System

Simply run the startup script:

```bash
START.bat
```

_Wait ~15 seconds for the system to initialize._

---

## 🚀 Usage

### 🖥️ Frontend (Streamlit)

The frontend will automatically launch at `http://localhost:8501`.

- **Upload**: Drag and drop PDF/TXT files.
- **Configure**: Toggle "Thinking", "Review", or "Graph Mode" in the sidebar.
- **Chat**: Interact with your documents naturally.

### 🔌 API Endpoints

The backend runs at `http://localhost:8000`.

#### Query Endpoint

`POST /query`

```json
{
  "query": "Compare the performance of Model A and Model B",
  "mode": "hybrid",
  "enable_thinking": true,
  "enable_review": true
}
```

#### System Status

`GET /debug/state`
Check which modules are active and view system statistics.

---

## 🏗️ Architecture

```mermaid
graph TD
    User[User Query] --> API[FastAPI Gateway]
    API --> TM[Thinking Module]
    TM --> Strategy[Query Strategy]
    Strategy --> Ret[Hybrid Retriever]
    Ret --> Vector[Vector Store]
    Ret --> Graph[Graph RAG]
    Vector & Graph --> Chunks[Raw Chunks]
    Chunks --> Elim[Elimination Module]
    Elim --> Clean[Refined Context]
    Clean --> LLM[Answer Generator]
    LLM --> Ans[Draft Answer]
    Ans --> Rev[Review Module]
    Rev --> Final[Final Answer]
```

---

## 🧪 Advanced Configuration

You can fine-tune the system in `src/modules/config.py`:

- **Embedding Model**: Default `sentence-transformers/all-MiniLM-L6-v2`
- **Chunking**: Adjust `chunk_size` (default 500) and `overlap`.
- **Generation**: Toggle between local LLMs or OpenAI.

---

## 🐛 Troubleshooting

| Issue              | Solution                                                                    |
| :----------------- | :-------------------------------------------------------------------------- |
| **System Slow?**   | First run downloads models (~500MB). Subsequent runs are faster.            |
| **Graph Empty?**   | Graph RAG requires entities to be extracted. Upload more complex documents. |
| **Import Errors?** | Ensure you are running from the project root. Use `START.bat`.              |

---

## 📝 License

[MIT](LICENSE)
