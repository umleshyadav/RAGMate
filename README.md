# 🧠 RAGMate (RAG Intelligence Studio)

> **An advanced Retrieval-Augmented Generation (RAG) platform with multi-source ingestion (PDFs, Webpages, YouTube Videos), semantic ChromaDB search, and real-time streaming LLM synthesis.**

[![Live Demo](https://img.shields.io/badge/Live_Demo-Streamlit_Cloud-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://ragmate.streamlit.app/)
[![Author](https://img.shields.io/badge/Author-Umlesh%20Yadav-blue?style=for-the-badge&logo=github)](https://github.com/umleshyadav)
[![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.65-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![LangChain](https://img.shields.io/badge/LangChain-Enabled-1C3C3C?style=for-the-badge)](https://langchain.com/)

---

### 🌐 Live Application
Experience the platform live in your browser:  
👉 **[https://ragmate.streamlit.app/](https://ragmate.streamlit.app/)**

---

## 🚀 Key Features

- **Multi-Source Document Ingestion**:
  - 📄 **PDFs**: Full text parsing and chunking (`pypdf`).
  - 📝 **Plain Text**: Supports notes, documentation, and raw transcripts.
  - 🌐 **Web Pages**: Clean webpage scraping and content extraction (`BeautifulSoup` + `WebBaseLoader` fallback).
  - 📺 **YouTube Videos**: Native video transcript extraction across languages (including auto-generated Hindi & English captions via `youtube-transcript-api`).
- **Semantic Vector Storage & Hybrid Retrieval**:
  - Powered by **ChromaDB** semantic search combined with IDF keyword matching (Reciprocal Rank Fusion).
  - Embeddings generated via `sentence-transformers/all-MiniLM-L6-v2` (384-dimensional dense vectors).
- **ChatGPT-Style Streaming**:
  - Token-by-token streaming via `st.write_stream` and `llm.stream()` for sub-500ms time-to-first-token.
- **Glassmorphic UI**:
  - Interactive telemetry metrics, document preview, YouTube player, and source citation inspector.

---

## 🏗️ System Architecture

```mermaid
graph TD
    A[Data Sources: PDF / TXT / Web / YouTube] --> B[LangChain Document Loaders]
    B --> C[Recursive Character Text Splitter]
    C --> D[HuggingFace Embeddings: all-MiniLM-L6-v2]
    D --> E[(ChromaDB Vector Store)]
    
    F[User Query] --> G[Hybrid Search: ChromaDB + Keyword IDF]
    E --> G
    G --> H[Top-K Relevant Chunks]
    
    H --> I[Prompt Template + Context]
    F --> I
    I --> J[Google Gemini: gemini-3.5-flash-lite]
    J --> K[Real-time Token Stream to Streamlit UI]
```

---

## 🛠️ Tech Stack

- **Framework**: LangChain (`langchain`, `langchain-community`, `langchain-chroma`, `langchain-google-genai`)
- **LLM**: Google Gemini (`gemini-3.5-flash-lite`)
- **Vector Database**: ChromaDB
- **Embeddings**: HuggingFace (`sentence-transformers/all-MiniLM-L6-v2`)
- **Frontend**: Streamlit
- **Package Manager**: `uv`

---

## ⚙️ Installation & Setup

### 1. Clone the Repository
```bash
git clone https://github.com/umleshyadav/RAGMate.git
cd RAGMate
```

### 2. Configure Environment Variables
Copy `.env.example` to `.env`:
```bash
cp .env.example .env
```
Fill in your actual API key:
```env
GOOGLE_API_KEY="your-gemini-api-key"
```

### 3. Install Dependencies
Using [`uv`](https://github.com/astral-sh/uv):
```bash
uv sync
```

---

## 🖥️ Running the Application

### Launch Interactive Web App
```bash
uv run streamlit run app.py
```
Open **[http://localhost:8501](http://localhost:8501)** in your browser.

### Run CLI Pipelines
- **Test Main RAG Pipeline**:
  ```bash
  uv run python main.py
  ```
- **Test Vector Store Search**:
  ```bash
  uv run python "vector store/db.py"
  ```
- **Test PDF Loader**:
  ```bash
  uv run python "documents loader/pdf.py"
  ```

---

## 📜 License
This project is open-source and available under the [MIT License](LICENSE).

---

<p align="center">
  <b>Created with ❤️ by <a href="https://github.com/umleshyadav">Umlesh Yadav</a></b>
</p>

